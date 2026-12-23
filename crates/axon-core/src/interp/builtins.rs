//! The builtin dispatch for the interpreter (R0 slice 6 — extracted verbatim
//! from `interp.rs`, zero behavior change). `call_builtin` is the ~2400-line
//! `match name { … }` that IS the I-2 reference semantics for every builtin
//! (println, arr_*, dict_*, str_*, ai_*, goal_*, …). Moved as ONE method into
//! a second inherent-impl block; its function-local `want` closure and `ok!`
//! macro travel with it unchanged (no promotion needed — the finer category
//! split the R0 spec floated is deliberately NOT done, keeping this a pure
//! move). `self.<method>` (incl. the already-split goal.rs methods) and the
//! parent's private `Interp` fields resolve across the module boundary;
//! `use super::*` pulls in Value/Flow + the free helpers (display, as_*,
//! emit_stdout, fmt_g, append_*_jsonl, values_equal, …).

use super::*;

/// R28 — ensure the crate is accessible by name in this module.
#[allow(unused_imports)]
use axon_audit;

/// AUDIT T3 (findings OSK-P4-C2 / F014 / F040). Returns `Some(message)` if this
/// builtin call violates the active sandbox's path/host SCOPE.
///
/// The effect row check above answers "may this program do FS at all". This
/// answers "may it do FS *to this path*" — the question the grant actually
/// asked and which nothing downstream was asking. Matching reuses the static
/// `@[contained]` helpers verbatim, including their refusal of any `..`
/// component, so the compile-time and runtime layers cannot drift.
/// Walk a dot-separated JSON path, shared by every `json_path_*` builtin.
///
/// R42 T5 factored this out of `json_path_str`, which owned the only copy. Four
/// more path builtins would have meant four more copies of the same twenty lines
/// — and the array-index branch is exactly the part a copy would have got subtly
/// wrong, since it is the reason `json_path_str("a.1")` already worked when the
/// spec claimed arrays were unreachable.
///
/// `who` carries the caller's name so error text stays byte-identical to what
/// `json_path_str` produced before the refactor; tests assert on it.
/// A SHORT type tag for a `Value`, for error messages that must not recurse.
///
/// R42 T6: `format!("{value:?}")` on a closure walks its captured environment,
/// which can contain the very dict being serialized — a stack overflow rather
/// than an error message. Any diagnostic naming an arbitrary value needs a tag,
/// not a rendering.
/// The time a PROGRAM observes — the single resolution point for every builtin
/// that reads a clock.
///
/// There are two clocks in this crate and they are not interchangeable:
///
///   * `interp::now_ms()` (private) is the REAL clock. It stamps the provenance
///     log's `ts_ms` and seeds the RNG, and it must stay real — a log that lies
///     about when it was written is useless for an audit.
///   * this function is the program's view, which a virtual clock (`AXON_CLOCK`,
///     or `trace --replay` anchoring to a recorded run) may override so a program
///     that reads the time is replayable.
///
/// Every builtin exposing time to Axon code MUST come through here. `temporal_now`,
/// `temporal_new` and `temporal_is_valid` originally called the private helper
/// directly, which had two consequences: a program using `Temporal<T>` was not
/// replayable, and — worse — mixing `now_ms()` with `temporal_*` gave the program
/// TWO DISAGREEING TIMELINES, since one was virtual and the other real. A
/// `created_ms` from the real clock compared against a virtual `now_ms()` is
/// arbitrary garbage, and nothing would have reported it.
/// Rebuild an extract target's answer from a replay-cache entry: `"<value>"`
/// for `ai_extract_{i64,f64,bool}`, `"<value>|<confidence>"` for the
/// `Uncertain` targets ([`extract_cache_entry`] writes both forms).
///
/// A malformed entry is an `Err` VALUE, not a panic: the cache is a file a user can
/// hand-edit or truncate, and a corrupt line must not take the program down. It is
/// also not silently ignored — falling through to a live call would turn a broken
/// replay into an unreproducible run, which is the failure this whole path exists
/// to prevent, so the error names the cache and the key.
fn replay_extract(cached: &str, who: &str) -> Value {
    let scalar = |v: &str| -> Option<Value> {
        let v = v.trim();
        match who {
            "ai_extract_i64" | "ai_extract_uncertain_i64" => v.parse::<i64>().ok().map(Value::Int),
            "ai_extract_f64" | "ai_extract_uncertain_f64" => {
                v.parse::<f64>().ok().map(Value::Float)
            }
            "ai_extract_bool" => v.parse::<bool>().ok().map(Value::Bool),
            _ => None,
        }
    };
    let uncertain = who.starts_with("ai_extract_uncertain_");
    let parsed = if uncertain {
        cached.split_once('|').and_then(|(v, c)| {
            let conf = c.trim().parse::<f64>().ok()?;
            Some(make_uncertain_ai(scalar(v)?, conf))
        })
    } else {
        scalar(cached)
    };
    match parsed {
        Some(v) => Value::Ok(VBox::new(v)),
        None => {
            let shape = if uncertain {
                "<value>|<confidence>"
            } else {
                "<value>"
            };
            Value::Err(VBox::new(Value::Str(Rc::new(format!(
                "{who}: malformed AXON_AI_REPLAY entry {cached:?} (expected \"{shape}\") \
                 — delete the cache to re-record rather than replaying a corrupt one"
            )))))
        }
    }
}

/// An extract target's answer: the `Ok` payload (`Uncertain` when the model
/// reported a `confidence`) and its replay-cache form, the inverse of
/// [`replay_extract`]. `value` is an `Int`, `Float` or `Bool`.
fn extract_answer(value: Value, confidence: Option<f64>) -> (Value, String) {
    let scalar = match &value {
        Value::Int(n) => n.to_string(),
        Value::Float(x) => x.to_string(),
        Value::Bool(b) => b.to_string(),
        _ => String::new(),
    };
    match confidence {
        Some(c) => (make_uncertain_ai(value, c), format!("{scalar}|{c}")),
        None => (value, scalar),
    }
}

fn program_now_ms() -> i64 {
    if let Some(t) = crate::clock::now_ms() {
        return t;
    }
    crate::host::with_host(|h| h.now_ms())
}

/// The monotonic nanosecond clock a PROGRAM observes (`now_ns`). Same precedence
/// as [`program_now_ms`]: a virtual clock wins (the shared ms timeline read as
/// ns since its start, `crate::clock::now_ns`), otherwise the host — which is
/// where record and replay journal it.
fn program_now_ns() -> i64 {
    if let Some(t) = crate::clock::now_ns() {
        return t;
    }
    crate::host::with_host(|h| h.now_ns())
}

fn value_type_tag(v: &Value) -> &'static str {
    match v {
        Value::Int(_) | Value::SizedInt { .. } => "i64",
        Value::Float(_) => "f64",
        Value::Bool(_) => "bool",
        Value::Str(_) => "str",
        Value::Array(_) => "array",
        Value::Tuple(_) => "tuple",
        Value::Dict(_) => "Dict",
        Value::Struct { .. } => "struct",
        Value::Enum { .. } => "enum",
        Value::Closure { .. } => "closure",
        Value::Unit => "()",
        _ => "value",
    }
}

fn json_walk<'a>(
    root: &'a serde_json::Value,
    path: &str,
    who: &str,
) -> std::result::Result<&'a serde_json::Value, String> {
    let mut cur = root;
    for key in path.split('.') {
        match cur {
            serde_json::Value::Object(map) => match map.get(key) {
                Some(next) => cur = next,
                None => return Err(format!("{who}: key {key:?} not found")),
            },
            serde_json::Value::Array(arr) => match key.parse::<usize>() {
                Ok(idx) => match arr.get(idx) {
                    Some(next) => cur = next,
                    None => {
                        return Err(format!(
                            "{who}: array index {idx} out of bounds (len {})",
                            arr.len()
                        ))
                    }
                },
                Err(_) => return Err(format!("{who}: array requires numeric index, got {key:?}")),
            },
            _ => return Err(format!("{who}: cannot index into scalar at key {key:?}")),
        }
    }
    Ok(cur)
}

/// Parse a JSON document, or return a caller-prefixed E2201 error string.
///
/// E2201 is a PREFIX inside the `Err` value, not a diagnostic: every JSON builtin
/// returns `Result`, so its failures are values and there is no diagnostic for a
/// code to attach to (R42 §4).
fn json_root(src: &str, who: &str) -> std::result::Result<serde_json::Value, String> {
    serde_json::from_str(src).map_err(|e| format!("{who}: E2201 {e}"))
}

/// The first of `effects` the sandbox's ceiling does not allow, if any.
///
/// ONE implementation of "is this effect within the ceiling", because there
/// are now two consumers with DIFFERENT remedies: `pre_effect_gate` refuses
/// the call (exit 8), while the provenance writer suppresses its write and
/// lets the program continue. Asking the question in two places would be the
/// duplication this file has been bitten by before — the same defect then has
/// to be fixed twice and can be fixed once.
pub(super) fn first_effect_outside_ceiling<'a>(
    sb: &SandboxEntry,
    effects: &[&'a str],
) -> Option<&'a str> {
    effects.iter().copied().find(|e| !sb.allows(e))
}

/// C-1 (O-GV-08): the RESOLVED half of an fs scope check, run after the
/// lexical test admitted `path`. `roots` are the scope's pinned grant roots
/// (`None` = that kind is unscoped: nothing is resolved, no syscall). The
/// answer is the reason the path escapes, or `None` when it stays inside or
/// cannot be traversed (the op then returns its own `Err`: a missing file or
/// a link loop is not a violation).
#[cfg(unix)]
pub(super) fn resolved_escape(
    roots: Option<&[std::path::PathBuf]>,
    path: &str,
    follow: bool,
) -> Option<&'static str> {
    use crate::path_scope::{admits, resolve_for_scope, Resolution};
    let roots = roots?;
    match resolve_for_scope(path, follow) {
        Resolution::MagicLink => Some("through a /proc magic link"),
        // Any grant's root, not only the one that matched by text: a link
        // from one granted prefix into another stays inside the scope.
        Resolution::Real(r) if admits(roots, &r) => None,
        Resolution::Real(_) => Some("through a symbolic link"),
        Resolution::Opaque => None,
    }
}

fn scope_violation(name: &str, args: &[Value], sb: &SandboxEntry) -> Option<String> {
    use crate::capabilities as caps;
    let deny = |what: &str, val: &str, list: &[String]| {
        Some(format!(
            "builtin `{name}` is not permitted to {what} `{val}`: the active sandbox \
             restricts it to {list:?} (principal handle {})",
            sb.principal
        ))
    };
    #[cfg(unix)]
    let deny_resolved = |what: &str, val: &str, list: &[String], why: &str| {
        deny(what, val, list)
            .map(|m| format!("{m}: it resolves outside every granted prefix ({why})"))
    };
    // Net: either the first arg IS the host/URL (http_*), or the host is
    // implicit and fixed (the AI builtins reach the Anthropic endpoint).
    if let Some(allow) = sb.scope.net.as_deref() {
        // A native-module connect carries its host in an argument too. This
        // branch keyed ONLY on `capability_of_builtin(name) == Some("net")`,
        // which returns None for `modbus_connect` — the module's capability
        // label is "modbus", not "net" — so the native dial was never checked.
        let native_idx = caps::native_net_host_arg(name);
        let host = match caps::ai_builtin_host(name) {
            Some(h) => Some(h.to_string()),
            None if caps::capability_of_builtin(name) == Some("net") => match args.first() {
                Some(Value::Str(s)) => Some(caps::host_of(s)),
                // A net call whose target we cannot read is refused, not waved
                // through — an unreadable target is exactly the case a scope
                // exists to stop.
                _ => Some(String::from("<dynamic>")),
            },
            None => match native_idx {
                Some(i) => match args.get(i) {
                    Some(Value::Str(s)) => Some(caps::host_of(s)),
                    _ => Some(String::from("<dynamic>")),
                },
                None => None,
            },
        };
        if let Some(h) = host {
            if !allow.iter().any(|g| caps::host_matches_glob(&h, g)) {
                return deny("reach host", &h, allow);
            }
        }
    }
    // FS: read and write are scoped independently — a read grant must not
    // authorise a write to the same prefix.
    // PER-ARGUMENT, from the same table the static `@[contained]` checker uses.
    //
    // This previously asked `capability_of_builtin`, which yields ONE kind for
    // the whole call and has no arm for `file_copy`/`file_rename`. Unclassified
    // fell through `_ => None` to "no restriction", so a sandbox scoped to
    // ./out/ refused `write_file` with exit 8 and allowed
    // `file_copy("./secret.txt", "./exfil.txt")` to read a scope-denied file
    // and write outside the scope, exit 0 — reproduced end to end.
    //
    // `file_copy` is precisely why the per-argument table exists: arg 0 is a
    // READ and arg 1 is a WRITE, and checking one path against both kinds
    // leaves the other checked against nothing.
    // The durable store carries NO path argument, so the per-argument loop
    // below sees nothing to check and the call fell through to "no
    // restriction". Measured: a sandbox scoped with fs_write deny-all ("")
    // ran `dstore_apply` and wrote the log, exit 0 — a grant that says "no
    // filesystem writes" permitting a filesystem write.
    //
    // The real target IS knowable here, unlike at check time, so the scope is
    // asked about the actual directory the log lives in.
    if matches!(caps::capability_of_builtin(name), Some("dstore")) {
        let dir = store_dir_path()
            .map(|d| d.to_string_lossy().to_string())
            .unwrap_or_else(|| String::from("<no cache dir>"));
        // `dstore_open` replays the log (read) and the other two mutate it;
        // every one of the three is checked against BOTH scopes, because a
        // handle-taking call cannot be told apart by its arguments.
        for (what, allow, _roots) in [
            (
                "read path",
                sb.scope.fs_read.as_deref(),
                sb.scope.fs_read_roots.as_deref(),
            ),
            (
                "write path",
                sb.scope.fs_write.as_deref(),
                sb.scope.fs_write_roots.as_deref(),
            ),
        ] {
            let Some(allow) = allow else { continue };
            if !allow.iter().any(|p| caps::path_is_under(&dir, p)) {
                return deny(what, &dir, allow);
            }
            // C-1: the store directory itself may be a symlink out of the
            // grant (`$XDG_CACHE_HOME/axon/stores -> elsewhere`).
            #[cfg(unix)]
            if let Some(why) = resolved_escape(_roots, &dir, true) {
                return deny_resolved(what, &dir, allow, why);
            }
        }
    }
    if let Some(pairs) = caps::classify_call_paths(name) {
        for (kind, idx) in pairs {
            let allow = match kind {
                caps::IoKind::FsRead => sb.scope.fs_read.as_deref().map(|l| ("read path", l)),
                caps::IoKind::FsWrite => sb.scope.fs_write.as_deref().map(|l| ("write path", l)),
                // An environment read is an ambient secret channel. Under a
                // scoped sandbox whose read allowlist is EXPLICITLY empty
                // (deny-all) it is refused: `IO` (console output) must not
                // imply it. axon-os grants `IO` to every job and projects
                // `env_var` onto the fs_read axis at admission, so a job is
                // given the environment exactly when it is given a read
                // prefix. A non-empty or unrestricted read scope leaves it
                // as before. The AMBIENT entry (the `AXON_ALLOWED_FS_READ`
                // variable) is not such a sandbox: its consumers - cortex's
                // runtime fence sets it empty for every file that reads no
                // FILE - scope paths only, and `env` is a capability of its
                // own there, so it does not deny the environment.
                caps::IoKind::Env if !sb.ambient => sb
                    .scope
                    .fs_read
                    .as_deref()
                    .filter(|l| l.is_empty())
                    .map(|l| ("read the environment variable", l)),
                _ => None,
            };
            let Some((what, allow)) = allow else { continue };
            // An argument we cannot read is refused, not waved through — the
            // same rule the net check above already applies. A dynamic path is
            // exactly the case a scope exists to stop.
            let path = match args.get(idx) {
                Some(Value::Str(s)) => String::clone(s),
                _ => String::from("<dynamic>"),
            };
            if !allow.iter().any(|p| caps::path_is_under(&path, p)) {
                return deny(what, &path, allow);
            }
            // C-1 (O-GV-08): the text is inside a grant; the path must also
            // RESOLVE inside one, since the host follows every link.
            // rename(2) and mkdir(2) do not follow the final name, so those
            // two resolve the parent only; every other op follows.
            #[cfg(unix)]
            {
                let roots = match kind {
                    caps::IoKind::FsRead => sb.scope.fs_read_roots.as_deref(),
                    caps::IoKind::FsWrite => sb.scope.fs_write_roots.as_deref(),
                    _ => None,
                };
                let follow = !matches!(name, "file_rename" | "dir_create");
                if let Some(why) = resolved_escape(roots, &path, follow) {
                    return deny_resolved(what, &path, allow, why);
                }
            }
        }
    }
    None
}

/// F3 (Phase 9): map a raw capability kind (from `capability_of_builtin`) to its
/// effect-row tag for audit records. Unmapped kinds default to the raw cap name.
// `pub(crate)` so CODEGEN uses this exact mapping rather than a second copy.
// Native agent_action records carried no effect_row at all until the ABI was
// widened to pass one; deriving it again in axon-rt would have put the same
// rule in two crates, free to drift.
pub(crate) fn cap_to_effect_row(cap: &str) -> &'static str {
    // Matched against the labels `cap_label` ACTUALLY produces. It matched
    // `"fs"`, which is never one of them — the labels are `"fs:read"` and
    // `"fs:write"` — so the arm was dead and every filesystem agent action
    // logged `effect_row:"Other"` with `caps_used":"fs:read"` beside it. The
    // F3 contract says this field is the effect tag (FS/Net/Exec/AI); it was
    // reporting the one value that means "unknown".
    match cap {
        "fs:read" | "fs:write" | "fs" => "FS",
        // The durable store is a file under the cache dir.
        "dstore" => "FS",
        "net" | "ai" => "Net",
        "exec" => "Exec",
        // `env` has no ledger class of its own, and is deliberately not FS.
        _ => "Other",
    }
}

/// R28: the capability-audit-ledger `EffectKind` a builtin call exercises, or
/// `None` for a pure builtin (no ledger entry).
///
/// Prefers `capability_of_builtin` — the fine-grained `@[contained]`
/// classification (`fs:read`/`fs:write`/`net`/`exec`) already single-sourced
/// across the capability checker, the R10 capability-diff, and the R4
/// `@[agent]` action log — so e.g. `write_file` audits as `FS`, not the
/// generic `IO` the coarser Phase-6 effect row would give it. Builtins the
/// capability classifier doesn't cover (`println`, `random_i64`, `env_var`,
/// `goal_run`, ...) fall back to `builtin_effect_row`, picking its first
/// recognized tag.
///
/// A model call is `AI` before anything else. Its effect row is `[AI, Net]`
/// and `capability_of_builtin` calls it `net` (the call does reach a host),
/// so `ai_extract_uncertain_{i64,f64}` audited as `Net` while `ai_complete`
/// audited as `AI`: an R29 monitor allowing `IO,Net` killed an `ai_complete`
/// job and let the same job with `ai_extract_uncertain_i64` complete.
fn audit_effect_kind(name: &str) -> Option<axon_audit::EffectKind> {
    if crate::builtins::builtin_effect_row(name).contains(&"AI") {
        return Some(axon_audit::EffectKind::AI);
    }
    // Via the PER-ARGUMENT table: `capability_of_builtin` has no arm for
    // `file_copy`/`file_rename`, so those two audited as the coarse `IO` from
    // their effect row rather than as `FS`. A reviewer filtering the ledger
    // for filesystem activity did not see the one builtin that reads one path
    // and writes another.
    if let Some(cap) = crate::capabilities::capability_of_builtin_multi(name) {
        match cap {
            "fs:read" | "fs:write" => return Some(axon_audit::EffectKind::FS),
            "net" => return Some(axon_audit::EffectKind::Net),
            "exec" => return Some(axon_audit::EffectKind::Exec),
            _ => {} // e.g. "env" (env_var) — no matching ledger class, fall through
        }
    }
    crate::builtins::builtin_effect_row(name)
        .iter()
        .find_map(|&tag| match tag {
            "FS" => Some(axon_audit::EffectKind::FS),
            "Net" => Some(axon_audit::EffectKind::Net),
            "AI" => Some(axon_audit::EffectKind::AI),
            "Exec" => Some(axon_audit::EffectKind::Exec),
            "Random" => Some(axon_audit::EffectKind::Random),
            "IO" => Some(axon_audit::EffectKind::IO),
            _ => None, // e.g. "Time", "Chan" — not a ledger capability class
        })
}

/// Whether `call_builtin`'s pre-dispatch steps (effect gate, `@[agent]`
/// action log, audit ledger, replay feed, handler interception) are provably
/// inert for a callee called `name`: no effect row, no capability, no ledger
/// class. All three are pure functions of the name, so for an inert name that
/// `call_builtin` answered `Ok(None)` once, it always answers `Ok(None)` with
/// no side effect — which is what lets `eval_call` memoize the miss.
pub(super) fn builtin_dispatch_is_inert(name: &str) -> bool {
    crate::builtins::builtin_effect_row(name).is_empty()
        && crate::capabilities::capability_of_builtin_multi(name).is_none()
        && audit_effect_kind(name).is_none()
}

/// Phase 7 (R12 Slice 4): the durable-store NDJSON log path for store `key`:
/// `$XDG_CACHE_HOME/axon/stores/<key>.ndjson` (or under `$HOME/.cache`). Sibling
/// of the provenance log dir, so it reuses the same cache-root discovery. The key
/// is sanitized to a safe filename (non-alnum → `_`) so a store name can't escape
/// the stores dir. Returns None if no cache root is discoverable.
/// The directory every durable-store log lives in.
///
/// A sandbox scope is checked against THIS, not against the store key: the key
/// is not a path, so scoping on it would let `fs_write = ["k"]` authorise a
/// write to `$XDG_CACHE_HOME/axon/stores/k.ndjson`. `dstore_apply`'s first
/// argument is a handle anyway, so the key is not even available at the check.
/// The durable store bypasses the `AxonHost` seam, so the journal cannot see
/// it. Under `AXON_RECORD` that produced an EMPTY journal and exit 0 — a run
/// that wrote a file looking exactly like a run that touched nothing. Under
/// `AXON_REPLAY` it is worse: the rest of the run is served from the journal
/// while these calls read and write LIVE state, which is the precise hazard
/// replay exists to remove.
///
/// Closing it properly needs `file_remove` on `AxonHost` (`dstore_clear`
/// deletes the log), and that method is deliberately absent pending a TCB
/// decision reserved for a person (R42 §9 Q3). That decision is not made here.
/// What IS fixed is the silence: an operation the journal cannot represent
/// must not be reported as recorded.
fn dstore_journal_guard(name: &str) -> Option<String> {
    match crate::replay::mode() {
        crate::replay::Mode::Replaying => Some(format!(
            "[E1603] `{name}` cannot run under AXON_REPLAY: the durable store does \
             not go through the host journal, so this call would read and write \
             LIVE state while the rest of the run is served from the journal. \
             Replay the program without the durable store, or run it for real."
        )),
        crate::replay::Mode::Recording => {
            // Not fatal: recording is observation, and refusing would stop
            // runs that record fine apart from this. But the journal is
            // INCOMPLETE and must say so, once per run.
            use std::sync::atomic::{AtomicBool, Ordering};
            static WARNED: AtomicBool = AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                eprintln!(
                    "axon: warning: `{name}` bypasses the host journal, so this \
                     recording is INCOMPLETE — the durable store's reads and writes \
                     are absent from it and a replay of this journal will not \
                     reproduce them"
                );
            }
            None
        }
        crate::replay::Mode::Off => None,
    }
}

fn store_dir_path() -> Option<std::path::PathBuf> {
    store_log_path("_").map(|p| p.parent().map(|d| d.to_path_buf()).unwrap_or(p))
}

fn store_log_path(key: &str) -> Option<std::path::PathBuf> {
    let base = std::env::var("XDG_CACHE_HOME")
        .ok()
        .filter(|s| !s.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .map(|h| std::path::PathBuf::from(h).join(".cache"))
        })?;
    let safe: String = key
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let safe = if safe.is_empty() {
        "_".to_string()
    } else {
        safe
    };
    Some(
        base.join("axon")
            .join("stores")
            .join(format!("{safe}.ndjson")),
    )
}

/// The runtime error for a program-supplied element count (`arr_repeat`,
/// `arr_range`) whose storage the allocator refused. The reservation is
/// FALLIBLE: a count the allocator refuses is an ordinary runtime error
/// naming the builtin and the count, instead of a process abort — and
/// instead of the former silent cap at 1,048,576 elements, which made the
/// same source produce a shorter array than native (AX-05). R50 S13: both
/// builtins reserve their packed element size when they build a packed
/// array, so the parenthesised reason can differ from a 16-byte reservation.
fn alloc_array_err(builtin: &str, n: usize, e: std::collections::TryReserveError) -> Flow {
    Flow::Panic(format!("{builtin}: cannot allocate an array of {n} elements ({e})").into())
}

/// What a model call's `ai_call` record and cost are stamped with, from
/// [`Interp::ai_call_prologue`].
struct AiCallCtx {
    /// The calling fn's name (`""` in `main`'s top level).
    caller: String,
    /// The tier the call is routed, costed and recorded at.
    tier: crate::ai_routing::Tier,
    /// The deterministic pre-dispatch token estimate (prompt length / 4 + 1).
    est_tokens: i64,
    goal: String,
    principal: String,
}

/// Ceilings CE-6: the request framing a model call may add to its prompt's
/// bytes in input tokens, reserved against the run token cap.
const AI_REQUEST_FRAMING_TOKENS: i64 = 16;

/// Ceilings CE-6: the reply cap (`max_tokens`) every model request carries,
/// reserved against the run token cap before dispatch. The interpreter
/// without `asi-runtime` has no `axon-ai`, so the value is stated here and
/// pinned to the crate's at compile time when it is linked.
const AI_MAX_REPLY_TOKENS: i64 = 1024;
#[cfg(feature = "asi-runtime")]
const _: () = assert!(AI_MAX_REPLY_TOKENS == axon_ai::MAX_TOKENS);

/// Ceilings CE-6: the run tokens a mock or replayed call settles: the
/// deterministic prompt estimate plus the reply's (~4 bytes/token, +1). A
/// live call settles the provider's real input + output count instead.
fn settled_reply_tokens(ctx: &AiCallCtx, reply: &str) -> i64 {
    ctx.est_tokens + (reply.len() as i64) / 4 + 1
}

impl<'p> Interp<'p> {
    // ── Builtins ───────────────────────────────────────────────────────────────

    /// The pre-dispatch prologue every model call shares (`ai_complete` and the
    /// five `ai_extract_*` targets, AF-4): the call's context for its
    /// `ai_call` record, after the gates that may refuse it.
    ///
    /// The gates — the R3c `@[ai(policy(budget: N))]` call count and the
    /// `AXON_BUDGET_TOKENS` run-cap reservation (every model call, extracts
    /// included, since Ceilings CE-4 / CE-6), the once-per-fn W1310 warning —
    /// and the R28 hashed-prompt ledger row. W1310 and the ledger row apply to
    /// `ai_complete` only here: an extract's ledger row is written by
    /// `pre_effect_gate` (which skips `ai_complete`).
    fn ai_call_prologue(
        &self,
        name: &str,
        prompt: &str,
        tier: crate::ai_routing::Tier,
    ) -> Result<AiCallCtx, Flow> {
        let caller = self
            .current_fn
            .get()
            .map_or("", |f| f.name.as_str())
            .to_string();
        let who = || {
            if caller.is_empty() {
                "<main>".to_string()
            } else {
                caller.clone()
            }
        };
        // Phase-7 cost_meter / F4: estimate the call's tokens
        // deterministically from the prompt length (~4 chars/token, a
        // standard rule of thumb, +1 so an empty prompt still costs a
        // token). Deterministic ⇒ mock/offline runs meter the same as
        // live. The meter is only CHARGED by `ai_call_record`, after the
        // gates below (an over-budget call dispatches nothing, so it must
        // not charge cost).
        let est_tokens = (prompt.len() as i64) / 4 + 1;
        // R3c as amended by CE-4 (NH-C4 A): meter this call — `ai_complete`
        // or an extract — against EVERY live budgeted activation
        // (`ai_budget_stack`), so a budget covers the calls its callees make.
        // The first exhausted frame, innermost first, halts the call with
        // E1301 naming that fn, BEFORE any model dispatch (mock/live/fallback)
        // and before the W1310 warning — an over-budget call is a hard
        // failure, not a stray response. Otherwise the call counts in every
        // frame. `current_ai_budget` still runs for its W1311 warning on a
        // malformed budget.
        let _ = self.current_ai_budget();
        {
            let mut stack = self.ai_budget_stack.borrow_mut();
            if let Some(fr) = stack.iter().rev().find(|fr| fr.used >= fr.budget) {
                return ai_policy_err(format!(
                    "[{}] `{}` exceeded its AI budget of {} call(s) — \
                     raise the budget or reduce ai_complete calls",
                    crate::error::E1301,
                    fr.fn_name,
                    fr.budget,
                ));
            }
            for fr in stack.iter_mut() {
                fr.used += 1;
            }
        }
        // The ambient RUN-level token cap (`AXON_BUDGET_TOKENS`, lowered by a
        // ceiling's `ai_tokens`), checked in the same pre-dispatch window and
        // for the same reason as the R3c gate above: a call that could take
        // the run past the cap must not reach a model, so nothing is charged
        // and no response can arrive.
        //
        // The two gates are complementary, not redundant. R3c is a per-fn
        // CALL count the program's own author declares; this is a run-wide
        // TOKEN cap an operator imposes from outside, and a program cannot
        // lower or raise it. `axon-guest-init` sets the var from the VM's
        // MMDS policy.
        //
        // Ceilings CE-6 (NH-C6 A): reserve, then settle. The unit is provider
        // tokens, input + output. Before dispatch the call must fit its
        // worst case: the prompt's bytes (a byte-level tokenizer makes at
        // most one input token per byte) + 16 for the request framing + the
        // `max_tokens` reply cap every request carries. Nothing is charged
        // here; [`Interp::settle_run_tokens`] charges what the call used
        // after it answers (`ai_complete` and every extract alike), so a run
        // cannot exceed its cap and a long reply is no longer free.
        if let Some(cap) = self.token_budget {
            let used = self.run.tokens();
            let reserve = (prompt.len() as i64)
                .saturating_add(AI_REQUEST_FRAMING_TOKENS)
                .saturating_add(AI_MAX_REPLY_TOKENS);
            if used.saturating_add(reserve) > cap {
                return ai_policy_err(format!(
                    "[{}] `{}` exceeded the run's token budget of {cap} \
                     (used {used}, this call reserves {reserve}: prompt + \
                     {AI_REQUEST_FRAMING_TOKENS} + a {AI_MAX_REPLY_TOKENS}-token reply) — \
                     raise AXON_BUDGET_TOKENS or reduce AI work",
                    crate::error::E1303,
                    who(),
                ));
            }
        }
        // Ceilings CE-6 (`ai_calls`): the operator ceiling's run-wide CALL
        // cap, in the same pre-dispatch window. A call that would be one too
        // many stops with E1303 before it reaches a model; a call that passes
        // every gate counts, whichever path (replay, mock, live) answers it.
        if let Some(cap) = self.ai_calls_cap {
            if !self.run.take_ai_call(cap) {
                return ai_policy_err(format!(
                    "[{}] `{}` exceeded the run's AI call budget of {cap} call(s) \
                     (the ceiling's `ai_calls`) — raise it or reduce AI work",
                    crate::error::E1303,
                    who(),
                ));
            }
        }
        if name == "ai_complete" {
            // W1310: a fn making an AI call with no @[ai(policy)] is allowed,
            // but its cost is unmetered and the call un-pinned — warn once so
            // the audit gap is visible (only meaningful for live/mock calls).
            // Once per FN: it used to fire once per CALL, so a goal search
            // over an un-policied @[adaptive] fn emitted one identical line
            // per evaluation. The message names only the fn.
            if !self.current_fn_has_ai_policy() {
                let who = who();
                if self.w1310_warned.borrow_mut().insert(who.clone()) {
                    eprintln!(
                        "warning: [{}] AI call in `{who}` has no @[ai(policy)] — cost is unmetered and the call is harder to audit",
                        crate::error::W1310
                    );
                }
            }
        }
        // F3 (Phase 9): principal name for audit attribution.
        let principal = self.current_principal_name();
        // R28: append an AI-call entry to the capability audit ledger when
        // AXON_AUDIT_LEDGER is set. Before all dispatch paths (mock/replay/
        // live/fallback) so every ai_complete is captured exactly once.
        if name == "ai_complete" && std::env::var_os("AXON_AUDIT_LEDGER").is_some() {
            let _ = axon_audit::append_ai_call(&principal, prompt.as_bytes());
        }
        Ok(AiCallCtx {
            caller,
            tier,
            est_tokens,
            // F3: the goal being optimized when this call fired (causal link).
            goal: self.current_goal_name().unwrap_or_default(),
            principal,
        })
    }

    /// A model call that dispatched (`mode` replay, mock or live) and used
    /// `tokens`: charge its per-token cost at the call's tier to the meter
    /// (`ai_cost_spent`) and append its `ai_call` provenance record.
    fn ai_call_record(&self, ctx: &AiCallCtx, prompt: &str, params: &str, mode: &str, tokens: i64) {
        self.ai_call_record_reason(ctx, prompt, params, mode, "", tokens);
    }

    /// [`Self::ai_call_record`] with the record's `reason`: why a call the
    /// provider billed still answered the program with `Err` (O-AF-09).
    fn ai_call_record_reason(
        &self,
        ctx: &AiCallCtx,
        prompt: &str,
        params: &str,
        mode: &str,
        reason: &str,
        tokens: i64,
    ) {
        let micro = ctx.tier.cost_micro(tokens);
        self.ai_cost_micro.set(self.ai_cost_micro.get() + micro);
        // Same ceiling as every other durable write — see the agent_action
        // guard in `pre_effect_gate`.
        if self.provenance_write_permitted() {
            let (model_id, model_ver) = ctx.tier.model();
            append_ai_call_jsonl(
                &ctx.caller,
                prompt,
                ctx.tier.as_str(),
                model_id,
                model_ver,
                params,
                mode,
                reason,
                micro as f64 / 1_000_000.0,
                &ctx.goal,
                "AI",
                &ctx.principal,
            );
        }
    }

    /// Ceilings CE-6: charge `tokens` a call used to the run token cap
    /// (`AXON_BUDGET_TOKENS`) after it answered; the prologue only reserved.
    /// The charge is run-wide (ICE-2: [`super::RunMeters`]) and taken only
    /// under a cap.
    fn settle_run_tokens(&self, tokens: i64) {
        if self.token_budget.is_some() {
            self.run.charge_tokens(tokens);
        }
    }

    /// O-AF-09: a live call the provider billed (`e.tokens > 0`) whose reply
    /// could not be used is recorded, costed and charged to the run cap like
    /// any answered call, then reaches the program as `Err`.
    #[cfg(feature = "asi-runtime")]
    fn ai_live_failure(
        &self,
        ctx: &AiCallCtx,
        prompt: &str,
        params: &str,
        e: axon_ai::AiCallError,
    ) -> Value {
        if e.tokens > 0 {
            self.ai_call_record_reason(ctx, prompt, params, "live", "unusable reply", e.tokens);
            self.settle_run_tokens(e.tokens);
        }
        Value::Err(VBox::new(Value::Str(Rc::new(e.message))))
    }

    /// The five `ai_extract::<T>` runtime targets (`name`, one of
    /// `builtins::ai_extract_target`'s values): replay, then mock, then live
    /// under `asi-runtime`, else E1300. Each path that answers charges and
    /// records one `ai_call` at `ai_routing::decision_tier()`, the tier of
    /// the model `axon_ai::decision_model()` sends (AF-4).
    fn ai_extract(&self, name: &str, prompt: &str) -> Result<Value, Flow> {
        // The structured request `axon_ai::complete_structured_inner` sends.
        const PARAMS: &str = "max_tokens=1024;tool=answer";
        let ctx = self.ai_call_prologue(name, prompt, crate::ai_routing::decision_tier())?;
        // AXON_AI_REPLAY: the cache is keyed by sha256(model \0 prompt), and
        // passing the BUILTIN NAME as the model keeps an extract's entry
        // distinct from an `ai_complete` for the same prompt. Checked BEFORE
        // mock/live, as `ai_complete` does (asi-replay RP-3): under
        // AXON_AI_MOCK plus a cache the recording wins, and a mock answer is
        // recorded so a later no-mock replay reproduces the run.
        if let Some((cached, tokens)) = ai_replay_lookup(prompt, name) {
            // An entry recorded before AF-4 stored 0 tokens for every extract;
            // the call it recorded did reach a model, so it is costed at the
            // pre-dispatch estimate rather than as free.
            let tokens = if tokens > 0 { tokens } else { ctx.est_tokens };
            self.ai_call_record(&ctx, prompt, PARAMS, "replay", tokens);
            self.settle_run_tokens(settled_reply_tokens(&ctx, &cached));
            return Ok(replay_extract(&cached, name));
        }
        if ai_mock_enabled() {
            // Byte parity with the native stub (`axon_ai`
            // `complete_structured_inner`: 1, 1.0, true, confidence 0.9).
            let (value, confidence) = match name {
                "ai_extract_i64" => (Value::Int(1), None),
                "ai_extract_f64" => (Value::Float(1.0), None),
                "ai_extract_bool" => (Value::Bool(true), None),
                "ai_extract_uncertain_i64" => (Value::Int(1), Some(0.9)),
                _ => (Value::Float(1.0), Some(0.9)),
            };
            let (v, entry) = extract_answer(value, confidence);
            self.ai_call_record(&ctx, prompt, PARAMS, "mock", ctx.est_tokens);
            self.settle_run_tokens(settled_reply_tokens(&ctx, &entry));
            ai_replay_store(prompt, name, &entry, ctx.est_tokens);
            return Ok(Value::Ok(VBox::new(v)));
        }
        #[cfg(feature = "asi-runtime")]
        {
            // The response's `usage` total is charged and stored, so a replay
            // reproduces the cost (it used to store 0).
            let live = match name {
                "ai_extract_i64" => {
                    axon_ai::complete_typed_i64(prompt).map(|(v, t)| (Value::Int(v), None, t))
                }
                "ai_extract_f64" => {
                    axon_ai::complete_typed_f64(prompt).map(|(v, t)| (Value::Float(v), None, t))
                }
                "ai_extract_bool" => {
                    axon_ai::complete_typed_bool(prompt).map(|(v, t)| (Value::Bool(v), None, t))
                }
                "ai_extract_uncertain_i64" => axon_ai::complete_typed_uncertain_i64(prompt)
                    .map(|(v, c, t)| (Value::Int(v), Some(c), t)),
                _ => axon_ai::complete_typed_uncertain_f64(prompt)
                    .map(|(v, c, t)| (Value::Float(v), Some(c), t)),
            };
            Ok(match live {
                Ok((value, confidence, tokens)) => {
                    let (v, entry) = extract_answer(value, confidence);
                    self.ai_call_record(&ctx, prompt, PARAMS, "live", tokens);
                    self.settle_run_tokens(tokens);
                    ai_replay_store(prompt, name, &entry, tokens);
                    Value::Ok(VBox::new(v))
                }
                Err(e) => self.ai_live_failure(&ctx, prompt, PARAMS, e),
            })
        }
        // No model compiled in, no mock, no recording: a refusal (E1300, exit
        // 5) like `ai_complete`'s, not a crash. An extract has no fallback:
        // `fallback:` is a `str` and cannot stand in for the extracted T.
        #[cfg(not(feature = "asi-runtime"))]
        ai_policy_err(format!(
            "[{}] `{name}` cannot run: no model reachable — an extract has no \
             @[ai(policy(fallback: …))] path (a fallback is a `str`, not the extracted \
             type); set AXON_AI_MOCK=1, replay a recording with AXON_AI_REPLAY, or \
             build --features asi-runtime",
            crate::error::E1300,
        ))
    }

    /// Phase 7 (R12 Slice 2/3): run every currently-READY scheduler fiber to
    /// completion in the seed-deterministic order, catching per-fiber panics
    /// (recorded as failed, not fatal). Returns the count that completed
    /// successfully. Shared by the `scheduler_run` builtin and the live
    /// `supervisor_run` loop. A whole-program `exit`/`Halt` from a fiber still
    /// propagates, and so does a POLICY stop (`VerifyFailed` exit 3 /
    /// `RefineViolation` exit 6) — only a per-fiber `Panic` is caught.
    pub(super) fn builtin_scheduler_run_once(&self) -> Result<i64, Flow> {
        nest_guard!(self, BUILTIN_SCHEDULER_RUN_ONCE);
        let order = self.k().scheduler.borrow().ready_order();
        let mut completed: i64 = 0;
        for id in order {
            let Some((fn_name, arg)) = self.k().scheduler.borrow().fiber_call(id) else {
                continue;
            };
            let outcome = match self.fns.get(fn_name.as_str()).copied() {
                Some(f) => {
                    let fiber_args = if f.params.is_empty() {
                        vec![]
                    } else {
                        vec![Value::Int(arg)]
                    };
                    // A fiber that ran sealed code (its root among it: a root
                    // that fails at the call edge, on its declared parameter
                    // type, has entered a sealed frame too) and then FAILED
                    // skipped whatever the operator's part of it would have
                    // stored after that point, and a supervisor re-runs it:
                    // both are exits chosen by the candidate. Inside the
                    // fiber, `catchable` makes the call edge raise the sticky
                    // taint after every crossing (amendment 117, loop
                    // findings 15 and 45; veto builtins.rs:468-482).
                    let entries = self.taint.entries.get();
                    let c = &self.taint.catchable;
                    c.set(c.get() + 1);
                    let out = self.call_fn(f, fiber_args);
                    c.set(c.get() - 1);
                    if out.is_err() && self.taint.entries.get() != entries {
                        let st = &self.taint.sticky;
                        st.set(st.get() | taint::VAL);
                    }
                    out
                }
                None => Err(Flow::Panic(format!("fiber fn `{fn_name}` vanished").into())),
            };
            // Which fibers complete, and so what the pass returns and every
            // later fiber runs under, is control-dependent on what the earlier
            // ones returned (amendment 117, loop findings 15 and 45).
            self.t_loop_pc();
            match outcome {
                Ok(v) => {
                    let r = numeric_score(&v).map(|s| s as i64).unwrap_or(0);
                    self.k().scheduler.borrow_mut().complete(id, r);
                    completed += 1;
                }
                // ONLY a panic is a per-fiber failure. A supervisor exists to
                // restart crashes, which is why this catch is here at all.
                //
                // A POLICY STOP is not a crash. `@[verify]` promises exit 3 and
                // a refinement violation promises exit 6; catching them here
                // recorded `failed=true` and let the process exit 0. Because
                // `scheduler_spawn` takes a function NAME AS A STRING, any
                // function in the program could be laundered through a fiber to
                // erase its contract, with no type-level trace of the bypass —
                // the same shape as the transitive laundering holes closed
                // elsewhere. Reproduced before this change: `@[verify(value <=
                // 10)] fn risky(x) { 999 }` exits 3 called directly and exited
                // 0 via `scheduler_spawn("risky", 1)`.
                //
                // Logged as MEDIUM in governance/reviews/2026-07-31-deep-review.md
                // §333; propagating is that review's recommendation.
                Err(Flow::Panic(m)) => {
                    self.k().scheduler.borrow_mut().fail(id, m.into());
                }
                Err(other) => return Err(other),
            }
        }
        self.k().scheduler.borrow_mut().passes += 1;
        Ok(completed)
    }

    /// The single pre-effect gate every effectful operation must pass (AUDIT
    /// T45 / INTERP-H02).
    ///
    /// Three controls used to sit inline at the head of `call_builtin`: the R4
    /// `@[agent]` action log, the F5 runtime sandbox ceiling, and the R28 audit
    /// ledger. That was sound only while `call_builtin` was the sole way to
    /// reach an effect — and it was not. `eval_native_call` handles
    /// `native::M::*` directly off `Expr::Call` and returns before `eval_call`,
    /// so every native module bypassed all three. Reproduced with the `gfx`
    /// module (which declares `effects: &["IO"]`) under `sandbox_create(p, "")`
    /// — an EMPTY ceiling: window_open/surface/clear/present/frame_count all
    /// ran to completion, and `frame_count` came back 2, proving both
    /// `present()` calls executed. No violation, no ledger row, no agent-log
    /// entry.
    ///
    /// Parameters are supplied by the caller rather than derived from `op_name`
    /// so that native modules — whose effects come from `native::Module`, not
    /// from the builtin tables — go through exactly the same code.
    ///
    /// `scope_args`: `Some(args)` enables the T3 per-argument SCOPE check
    /// (a `fs: [write("./out/")]` grant means "may write ./out/", not "may
    /// write somewhere"). `None` for native calls, whose arguments are handles
    /// and scalars with no path/host to scope.
    pub(super) fn pre_effect_gate(
        &self,
        op_name: &str,
        effects: &[&str],
        cap: Option<&str>,
        ledger_kind: Option<axon_audit::EffectKind>,
        scope_args: Option<&[Value]>,
    ) -> Result<(), Flow> {
        // R4 §4.3 — mandatory `@[agent]` action log (I-13). When a capability-
        // bearing operation is performed from inside an `@[agent]` fn, inject one
        // `agent_action` audit record naming the tool and the capability it
        // exercises. Injected at the call site, so an agent cannot act on the
        // world (fs/net/exec) without the action being logged — the highest-trust
        // zone's un-opt-out-able audit trail. Pure operations (no capability) are
        // not logged; non-agent callers are unaffected.
        if let Some(cap) = cap {
            if let Some(agent_fn) = self.current_agent_fn() {
                // F3 (Phase 9): map the raw cap kind to its effect-row tag and
                // include the current principal name for audit attribution.
                let effect_row = cap_to_effect_row(cap);
                let principal = self.current_principal_name();
                // SAME CEILING AS EVERY OTHER DURABLE WRITE. This row goes to
                // the same provenance.jsonl the `@[adaptive]` writer does, with
                // a program-chosen function name, and it is emitted BEFORE the
                // ceiling is consulted — so a run refused IO still wrote one
                // row per call. MEASURED under `AXON_ALLOWED_EFFECTS=Net,AI`
                // (IO denied): an `@[agent]` fn looping 8 times over
                // `ai_complete` produced 8 `agent_action` rows plus 8
                // `ai_call` rows, 16 durable program-derived lines, in a run
                // whose `write_file` was refused.
                //
                // SCOPE OF THAT CLAIM: this governs provenance.jsonl. The
                // separate R28 audit ledger (AXON_AUDIT_LEDGER) is NOT gated
                // here and still records `denied:<op>` under a refused
                // ceiling — deliberately, since dropping denials is the
                // failure this file already fixed once. It is not a channel:
                // the operator opts in by setting the variable, the path is
                // theirs and not the program's, and the content is the
                // operation name and verdict rather than program data.
                //
                // The cost is real and is the right trade: a run denied
                // filesystem effects now leaves NO provenance audit trail,
                // because persisting one IS the capability it was denied.
                // Auditing a sandboxed run requires giving the runtime a
                // channel it is allowed to write.
                if self.provenance_write_permitted() {
                    append_agent_action_jsonl(&agent_fn, op_name, cap, effect_row, &principal);
                }
            }
        }

        // One writer for both verdicts, so a denial cannot be dropped by a
        // path that simply returns earlier than the logger. `ledger_kind` is
        // tested BEFORE the environment: most calls (every user fn, every pure
        // builtin) have no ledger class, and reading `AXON_AUDIT_LEDGER` for
        // them was a `getenv` per call that could never produce a row.
        let audit = |slf: &Self, denied: bool| {
            if let Some(kind) = ledger_kind {
                if op_name != "ai_complete" && std::env::var_os("AXON_AUDIT_LEDGER").is_some() {
                    let principal = slf.current_principal_name();
                    let op = if denied {
                        format!("denied:{op_name}")
                    } else {
                        op_name.to_string()
                    };
                    let _ = axon_audit::append_global(&principal, kind, &op);
                }
            }
        };

        // F5 (Phase 9): runtime sandbox enforcement. If there is an active
        // sandbox AND this operation has a non-empty effect row, check that every
        // effect it requires is in the sandbox's allowed set. Any effect outside
        // the ceiling is refused (SandboxViolation, exit 8) before the real call.
        // Pure operations (empty row) are always allowed — this check costs
        // nothing for the common case. sandbox_create/sandbox_run themselves are
        // exempt (they manage sandbox state; exempting them avoids infinite
        // regress).
        {
            let sb_handle = self.k().active_sandbox.get();
            if sb_handle >= 0 && op_name != "sandbox_create" && op_name != "sandbox_run" {
                // `builtin_effect_row` puts process spawning in the SAME `IO`
                // bucket as `println`/`read_file`/`env_var`, so a sandbox
                // granting `IO` for console output also granted arbitrary
                // process spawn. The fine-grained classification already exists
                // (`capability_of_builtin`, single-sourced with the @[contained]
                // checker) and the audit layer already records exec as its own
                // `Exec` kind — only enforcement was coarse. Require an explicit
                // `Exec` grant, so `IO` never implies spawn.
                let requires_exec = cap == Some("exec");
                // R28: append one capability-audit-ledger entry for this call when
                // AXON_AUDIT_LEDGER is set and the operation exercises a ledger
                // capability class. `ai_complete` is excluded: it already logs a richer
                // entry (with the prompt's SHA-256) via `append_ai_call` at its own
                // call site further below — this generic hook would otherwise
                // double-log it.
                //
                // MOVED ABOVE THE SANDBOX BLOCK. The comment here used to say "logged
                // before dispatch ... so it records the attempt even if the call itself
                // later errors", and it sat BELOW two `return Err(SandboxViolation)`
                // paths — so a DENIED call returned before ever reaching it.
                //
                // REPRODUCED with sandbox_scope_net.ax under AXON_AUDIT_LEDGER: the
                // permitted `sandbox_run` produced a row and the refused `http_get`
                // produced none. The ledger recorded what was ALLOWED and dropped what
                // was BLOCKED — the inverse of what a security review opens it for, and
                // an attacker's denied probes were the only events guaranteed absent.
                //
                // The verdict is carried in the operation field rather than a new
                // column so the on-disk format and its hash chain are unchanged; a
                // reader greps `denied:` and an existing reader is unaffected.
                let extra: &[&str] = if requires_exec { &["Exec"] } else { &[] };
                if !effects.is_empty() || requires_exec {
                    let sbs = self.k().sandboxes.borrow();
                    if let Some(sb) = sbs.get(sb_handle as usize) {
                        let all: Vec<&str> = effects
                            .iter()
                            .copied()
                            .chain(extra.iter().copied())
                            .collect();
                        if let Some(eff) = first_effect_outside_ceiling(sb, &all) {
                            audit(self, true);
                            return Err(crate::interp::Flow::SandboxViolation(
                                format!(
                                    "builtin `{op_name}` requires effect `{eff}` which is not \
                             in the active sandbox's allowed set {:?} \
                             (principal handle {})",
                                    sb.allowed, sb.principal
                                )
                                .into(),
                            ));
                        }
                        // AUDIT T3: the effect is permitted — now check its
                        // SCOPE. A grant of `fs: [write("./out/")]` must mean
                        // "may write ./out/", not "may write somewhere".
                        if let Some(args) = scope_args {
                            if let Some(v) = scope_violation(op_name, args, sb) {
                                audit(self, true);
                                return Err(crate::interp::Flow::SandboxViolation(v.into()));
                            }
                            // C-4: every ENCLOSING program sandbox's scope
                            // binds too. Without this a sandbox created
                            // inside another (`sandbox_create_scoped(q, "IO",
                            // "*", ..)`) read outside the outer grant: the
                            // creation and entry checks compare effects only.
                            for outer in self.k().scope_chain.borrow().iter() {
                                if let Some(v) = scope_violation(op_name, args, outer) {
                                    audit(self, true);
                                    return Err(crate::interp::Flow::SandboxViolation(v.into()));
                                }
                            }
                            // The AMBIENT scope (AXON_ALLOWED_FS_READ /
                            // _FS_WRITE / _NET) is a ceiling, not a default a
                            // program can replace: under a sandbox the program
                            // created, the call must ALSO be inside it. The
                            // effect half needs no second check — creating or
                            // entering a sandbox already refuses an effect set
                            // wider than the active one.
                            if sb_handle != 0 {
                                if let Some(amb) = sbs.first().filter(|a| a.ambient) {
                                    if let Some(v) = scope_violation(op_name, args, amb) {
                                        audit(self, true);
                                        return Err(crate::interp::Flow::SandboxViolation(
                                            v.into(),
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        audit(self, false);

        Ok(())
    }

    /// Dispatch a builtin call. Returns `Ok(Some(v))` if `name` is a builtin,
    /// `Ok(None)` if it is not (caller should try user functions).
    pub(super) fn call_builtin(&self, name: &str, args: &[Value]) -> Result<Option<Value>, Flow> {
        nest_guard!(self, CALL_BUILTIN);
        // Helpers --------------------------------------------------------------
        let want = |n: usize| -> Result<(), Flow> {
            if args.len() == n {
                Ok(())
            } else {
                Err(Flow::Panic(
                    format!("{name}: expected {n} args, got {}", args.len()).into(),
                ))
            }
        };
        macro_rules! ok {
            ($v:expr) => {
                return Ok(Some($v))
            };
        }

        // AUDIT T45 (INTERP-H02). The @[agent] action log, the F5 runtime
        // sandbox gate and the R28 audit ledger used to be written inline here.
        // They now live in `pre_effect_gate` because `call_builtin` is NOT the
        // only way to perform an effect: `eval_native_call` dispatches
        // `native::M::*` straight from `Expr::Call` and never reaches this
        // function, so a native module ran with NO gate, NO agent log and NO
        // ledger entry. One gate, called from every effect entry point.
        self.pre_effect_gate(
            name,
            // ceilings CE-7: the DISPATCH row (`goal_*` run-variants are `IO`;
            // their metric's model calls are gated at their own dispatch).
            crate::builtins::dispatch_effect_row(name),
            // The MULTI resolver: `capability_of_builtin` returns None for
            // `file_copy`/`file_rename`, and `pre_effect_gate` only writes the
            // @[agent] action record `if let Some(cap) = cap`. Measured — an
            // @[agent] fn that read, copied and renamed a file produced ONE
            // row (the read), while `moved.txt` existed on disk with nothing
            // in the log the R4 contract calls un-opt-out-able.
            crate::capabilities::capability_of_builtin_multi(name),
            audit_effect_kind(name),
            Some(args),
        )?;

        // Phase 6 (multi-shot resume): if we are REPLAYING a continuation to
        // service a `resume(v)`, the handled effect's op is FED the resume value
        // instead of really running — this is what makes the continuation
        // resumable without a CPS rewrite. The handler frame was split off during
        // the arm (shallow semantics), so this check must run BEFORE the
        // frame-based interception below and independently of any active frame.
        // The first hit of the replay's effect consumes the feed; a second effect
        // during the same replay is unsound to re-fire → E1314. Only effect-
        // bearing builtins can be fed (a pure builtin during replay runs
        // normally — re-running pure code is exact).
        {
            let mut replay = self.resume_replay.borrow_mut();
            if let Some(r) = replay.as_mut() {
                let row = crate::builtins::builtin_effect_row(name);
                // A sealed arm's feed never answers the operator's operation
                // (PSV-1, C9 round 3): the replay cannot re-fire it either, so
                // it is the unsound case below, not a fed hit.
                let may = self.handler_may_answer(r.sealed, r.operator_frames);
                if may && row.iter().any(|e| r.effect == **e) {
                    // The handled effect's op. The first hit consumes the feed
                    // (the resume value); a second hit can't be soundly re-fired.
                    if !r.consumed {
                        r.consumed = true;
                        let (feed, ft) = (r.feed.clone(), r.feed_t);
                        drop(replay);
                        if ft != 0 {
                            self.t_touch(ft);
                        }
                        return Ok(Some(feed));
                    }
                    return Err(crate::interp::Flow::MultiShotUnsound(
                        format!(
                            "effect `{}` (via `{name}`) is performed a second time during a \
                     handler-continuation replay; multi-shot `resume` is supported only \
                     when the handled body performs exactly one effect and is otherwise \
                     pure (a side effect cannot be re-executed on replay) [E1314]",
                            r.effect
                        )
                        .into(),
                    ));
                } else if !may && !row.is_empty() {
                    return Err(crate::interp::Flow::MultiShotUnsound(
                        format!(
                            "effect `{}` (via `{name}`) is performed by the operator's code during \
                             the replay of a sealed handler's continuation; sealed code cannot \
                             answer it and a replay cannot re-fire it [E1314]",
                            row[0]
                        )
                        .into(),
                    ));
                } else if !row.is_empty() {
                    // A DIFFERENT effect during the replay also can't be re-fired.
                    return Err(crate::interp::Flow::MultiShotUnsound(format!("effect `{}` (via `{name}`) is performed during a handler-continuation \
                     replay for a different effect; multi-shot `resume` requires the handled \
                     body to be pure after its single intercepted op [E1314]",
                    row[0]).into()));
                }
                // Pure builtin (empty row) during replay: fall through and run it
                // normally — re-running pure code is exact.
            }
        }

        // Phase 6: effect-handler interception (tail-resumptive, single-shot).
        // If this builtin carries an effect that an enclosing `with handler`
        // frame handles, the arm intercepts the operation: a `resume(v)` in the
        // arm makes `v` the builtin's result (the real operation is SKIPPED — its
        // effect is discharged); an arm that returns without resuming replaces
        // the whole `with` block. Only builtins with a non-empty effect row can
        // be intercepted, and only when a matching arm is active — so a program
        // with no handlers (or no matching effect) runs the builtin normally,
        // exactly as before. The payload bound in the arm is the builtin's args:
        // the single arg as-is, or a tuple for 0/2+ args.
        if !self.handlers.borrow().is_empty() {
            for eff in crate::builtins::builtin_effect_row(name) {
                let handled = self
                    .handlers
                    .borrow()
                    .iter()
                    .any(|f| f.arms.iter().any(|a| a.effect() == *eff));
                if !handled {
                    continue;
                }
                let payload = match args.len() {
                    1 => args[0].clone(),
                    _ => Value::tuple(args.to_vec()),
                };
                if let Some(v) = self.run_handler_arm(eff, payload)? {
                    return Ok(Some(v));
                }
            }
        }

        match name {
            // ── I/O ───────────────────────────────────────────────────────────
            "print" => {
                want(1)?;
                emit_stdout(&display(&args[0]), false);
                ok!(Value::Unit);
            }
            "println" => {
                want(1)?;
                emit_stdout(&display(&args[0]), true);
                ok!(Value::Unit);
            }
            "eprint" => {
                want(1)?;
                eprint!("{}", display(&args[0]));
                ok!(Value::Unit);
            }
            "eprintln" => {
                want(1)?;
                eprintln!("{}", display(&args[0]));
                ok!(Value::Unit);
            }
            "read_line" => {
                want(0)?;
                // Through the host seam, not `std::io::stdin()` directly — stdin
                // is an environmental effect like any other, and a bypass here
                // means a run that reads input cannot be recorded or replayed.
                // The `<read error: …>` shape is preserved verbatim.
                match crate::host::with_host(|h| h.read_line()) {
                    Ok(line) => ok!(Value::Str(Rc::new(line))),
                    Err(e) => ok!(Value::Str(Rc::new(format!("<read error: {e}>")))),
                }
            }
            "read_file" => {
                want(1)?;
                let path = as_str(&args[0])?.to_string();
                match crate::host::with_host(|h| h.read_file(&path)) {
                    Ok(s) => ok!(Value::Ok(VBox::new(Value::Str(Rc::new(s))))),
                    Err(e) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(e))))),
                }
            }
            "write_file" => {
                want(2)?;
                let path = as_str(&args[0])?.to_string();
                let data = as_str(&args[1])?.to_string();
                match crate::host::with_host(|h| h.write_file(&path, &data)) {
                    Ok(()) => ok!(Value::Ok(VBox::new(Value::Unit))),
                    Err(e) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(e))))),
                }
            }
            // Both new fs builtins go through `crate::host` rather than `std::fs`,
            // so the scoped-sandbox path checks that already govern
            // read_file/write_file govern these too. Calling std directly here
            // would have created two fs builtins outside the sandbox.
            "append_file" => {
                want(2)?;
                let path = as_str(&args[0])?.to_string();
                let data = as_str(&args[1])?.to_string();
                // Read-modify-write, because the Host trait has no append. An
                // Err from the read is treated as "not there yet" and the write
                // creates the file; if the read failed for some OTHER reason
                // (permissions), the write fails too and ITS message — the
                // actionable one — is what the caller sees.
                let existing = crate::host::with_host(|h| h.read_file(&path)).unwrap_or_default();
                let merged = existing + &data;
                match crate::host::with_host(|h| h.write_file(&path, &merged)) {
                    Ok(()) => ok!(Value::Ok(VBox::new(Value::Unit))),
                    Err(e) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(e))))),
                }
            }
            "file_size" => {
                want(1)?;
                let path = as_str(&args[0])?.to_string();
                match crate::host::with_host(|h| h.read_file(&path)) {
                    // BYTES, not chars: `s.len()` on a Rust String is its UTF-8
                    // byte length, which is what a `stat` would report.
                    Ok(s) => ok!(Value::Ok(VBox::new(Value::Int(s.len() as i64)))),
                    Err(e) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(e))))),
                }
            }
            // ── R42 Slice 5: pattern matching (Pike VM, linear time) ─────────
            "re_is_match" | "re_find" | "re_find_all" | "re_captures" | "re_split" => {
                want(2)?;
                let pat = as_str(&args[0])?.to_string();
                let subject: Vec<char> = as_str(&args[1])?.chars().collect();
                let prog = match crate::interp::regex::compile(&pat) {
                    Ok(p) => p,
                    Err(e) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(e))))),
                };
                let span = |sl: &[usize], i: usize| -> String {
                    // A group that did not participate has usize::MAX slots; it
                    // reads as empty (documented, see the builtin's doc).
                    let (a, b) = (sl[i * 2], sl[i * 2 + 1]);
                    if a == usize::MAX || b == usize::MAX || b < a {
                        String::new()
                    } else {
                        subject[a..b].iter().collect()
                    }
                };
                match name {
                    "re_is_match" => {
                        let hit = crate::interp::regex::find_from(&prog, &subject, 0).is_some();
                        ok!(Value::Ok(VBox::new(Value::Bool(hit))));
                    }
                    "re_find" => {
                        match crate::interp::regex::find_from(&prog, &subject, 0) {
                            Some(sl) => ok!(Value::Ok(VBox::new(Value::Some(VBox::new(
                                Value::Str(Rc::new(span(&sl, 0)))
                            ))))),
                            None => ok!(Value::Ok(VBox::new(Value::None))),
                        }
                    }
                    "re_captures" => {
                        match crate::interp::regex::find_from(&prog, &subject, 0) {
                            Some(sl) => {
                                let mut out = Vec::with_capacity(prog.groups + 1);
                                for g in 0..=prog.groups {
                                    out.push(Value::Str(Rc::new(span(&sl, g))));
                                }
                                ok!(Value::Ok(VBox::new(Value::Array(Rc::new(out.into())))));
                            }
                            None => ok!(Value::Ok(VBox::new(Value::Array(Rc::default())))),
                        }
                    }
                    "re_find_all" => {
                        let mut out: Vec<Value> = Vec::new();
                        let mut from = 0usize;
                        while from <= subject.len() {
                            match crate::interp::regex::find_from(&prog, &subject, from) {
                                Some(sl) => {
                                    out.push(Value::Str(Rc::new(span(&sl, 0))));
                                    // An EMPTY match must still advance, or this
                                    // loops forever on a pattern like `a*`.
                                    from = if sl[1] > sl[0] { sl[1] } else { sl[1] + 1 };
                                }
                                None => break,
                            }
                        }
                        ok!(Value::Ok(VBox::new(Value::Array(Rc::new(out.into())))));
                    }
                    _ => {
                        // re_split
                        let mut out: Vec<Value> = Vec::new();
                        let mut from = 0usize;
                        let mut last = 0usize;
                        while from <= subject.len() {
                            match crate::interp::regex::find_from(&prog, &subject, from) {
                                Some(sl) => {
                                    if sl[1] == sl[0] {
                                        // A pattern matching empty would split
                                        // between every character forever; refuse
                                        // rather than emit an unbounded array.
                                        ok!(Value::Err(VBox::new(Value::Str(Rc::new(format!(
                                            "re_split: E2203 pattern {pat:?} matches the empty \
                                             string, which has no well-defined split"
                                        ))))));
                                    }
                                    out.push(Value::Str(
                                        Rc::new(subject[last..sl[0]].iter().collect::<String>(),)
                                    ));
                                    last = sl[1];
                                    from = sl[1];
                                }
                                None => break,
                            }
                        }
                        out.push(Value::Str(Rc::new(subject[last..].iter().collect::<String>())));
                        ok!(Value::Ok(VBox::new(Value::Array(Rc::new(out.into())))));
                    }
                }
            }
            "re_replace_all" => {
                want(3)?;
                let pat = as_str(&args[0])?.to_string();
                let subject: Vec<char> = as_str(&args[1])?.chars().collect();
                let with = as_str(&args[2])?.to_string();
                let prog = match crate::interp::regex::compile(&pat) {
                    Ok(p) => p,
                    Err(e) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(e))))),
                };
                // A `$N` naming a group the PATTERN DOES NOT HAVE is an authoring
                // error, and it is refused here rather than expanded to "".
                //
                // Rust's regex crate and Perl both silently emit nothing; Python
                // raises. Silence is wrong for this language: `re_replace_all` is
                // reachable by model-authored code, and `$3` against a two-group
                // pattern would produce a plausible-looking string with a piece
                // quietly missing — the same silent-wrong-answer shape as the
                // `str_slice` UTF-8 bug and the `{2,3}` interpolation slot.
                //
                // This is NOT the same as a group that exists but did not
                // participate in the match (an unmatched `(a)?`), which correctly
                // expands to "" below — that is a runtime fact about this input,
                // not a mistake in the replacement string. Validated once, before
                // the match loop, so the error does not depend on whether the
                // subject happened to match.
                {
                    let wc: Vec<char> = with.chars().collect();
                    let mut i = 0;
                    while i < wc.len() {
                        if wc[i] == '$' && i + 1 < wc.len() {
                            if wc[i + 1] == '$' {
                                i += 2;
                                continue;
                            }
                            if let Some(d) = wc[i + 1].to_digit(10) {
                                let g = d as usize;
                                // `$N` reads exactly ONE digit, so `$12` is group 1
                                // followed by a literal `2`. That is the usual
                                // convention and is unambiguous while the pattern
                                // has at most 9 groups. With 10 or more it becomes
                                // a silent-wrong-answer of the same shape as
                                // everything else in this pass, so refuse instead
                                // of guessing which reading was meant.
                                //
                                // There is deliberately no `${12}` escape: `{`
                                // opens string interpolation in Axon, so it would
                                // have to be written `"${{12}}"` — reintroducing
                                // the brace trap this pass exists to close. A clear
                                // refusal beats an escape hatch nobody can spell.
                                if prog.groups >= 10
                                    && i + 2 < wc.len()
                                    && wc[i + 2].is_ascii_digit()
                                {
                                    ok!(Value::Err(VBox::new(Value::Str(Rc::new(format!(
                                        "re_replace_all: E2205 `${}{}` is ambiguous — a group \
                                         reference is a SINGLE digit, so this reads as group {} \
                                         followed by the literal {:?}, and pattern {pat:?} has {} \
                                         groups. References above $9 are not supported; use 9 or \
                                         fewer capture groups (make the extras non-capturing).",
                                        wc[i + 1],
                                        wc[i + 2],
                                        g,
                                        wc[i + 2],
                                        prog.groups
                                    ))))));
                                }
                                if g > prog.groups {
                                    let plural = if prog.groups == 1 { "" } else { "s" };
                                    ok!(Value::Err(VBox::new(Value::Str(Rc::new(format!(
                                        "re_replace_all: E2205 replacement references ${g} but \
                                         pattern {pat:?} has {} capture group{plural} (use $$ for \
                                         a literal dollar sign)",
                                        prog.groups
                                    ))))));
                                }
                                i += 2;
                                continue;
                            }
                        }
                        i += 1;
                    }
                }
                let mut out = String::new();
                let mut from = 0usize;
                let mut last = 0usize;
                while from <= subject.len() {
                    let sl = match crate::interp::regex::find_from(&prog, &subject, from) {
                        Some(sl) => sl,
                        None => break,
                    };
                    out.push_str(&subject[last..sl[0]].iter().collect::<String>());
                    // `$1`..`$9` are capture references, `$$` a literal `$`.
                    let wc: Vec<char> = with.chars().collect();
                    let mut i = 0;
                    while i < wc.len() {
                        if wc[i] == '$' && i + 1 < wc.len() {
                            let nxt = wc[i + 1];
                            if nxt == '$' {
                                out.push('$');
                                i += 2;
                                continue;
                            }
                            if let Some(d) = nxt.to_digit(10) {
                                let g = d as usize;
                                if g <= prog.groups {
                                    let (a, b) = (sl[g * 2], sl[g * 2 + 1]);
                                    if a != usize::MAX && b != usize::MAX && b >= a {
                                        out.push_str(&subject[a..b].iter().collect::<String>());
                                    }
                                }
                                i += 2;
                                continue;
                            }
                        }
                        out.push(wc[i]);
                        i += 1;
                    }
                    last = sl[1];
                    from = if sl[1] > sl[0] { sl[1] } else { sl[1] + 1 };
                }
                out.push_str(&subject[last.min(subject.len())..].iter().collect::<String>());
                ok!(Value::Ok(VBox::new(Value::Str(Rc::new(out)))));
            }

            // ── R42 Slice 6: encoding ────────────────────────────────────────
            //
            // Pure, no host contact. Hand-written rather than pulling a crate for
            // thirty lines; the padding cases that trip hand-rolled base64 are
            // covered explicitly by the fixture (input lengths 0/1/2 mod 3).
            "base64_encode" | "hex_encode" => {
                want(1)?;
                let bytes = as_str(&args[0])?.as_bytes().to_vec();
                if name == "hex_encode" {
                    let mut out = String::with_capacity(bytes.len() * 2);
                    for b in &bytes {
                        out.push_str(&format!("{b:02x}"));
                    }
                    ok!(Value::Str(Rc::new(out)));
                }
                const A: &[u8; 64] =
                    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
                let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
                for chunk in bytes.chunks(3) {
                    let b0 = chunk[0] as u32;
                    let b1 = *chunk.get(1).unwrap_or(&0) as u32;
                    let b2 = *chunk.get(2).unwrap_or(&0) as u32;
                    let n = (b0 << 16) | (b1 << 8) | b2;
                    out.push(A[(n >> 18) as usize & 63] as char);
                    out.push(A[(n >> 12) as usize & 63] as char);
                    // Padding is where a hand-rolled encoder goes wrong: the
                    // third and fourth characters exist only if the chunk had a
                    // second and third BYTE.
                    out.push(if chunk.len() > 1 { A[(n >> 6) as usize & 63] as char } else { '=' });
                    out.push(if chunk.len() > 2 { A[n as usize & 63] as char } else { '=' });
                }
                ok!(Value::Str(Rc::new(out)));
            }
            "base64_decode" | "hex_decode" => {
                want(1)?;
                let src = as_str(&args[0])?.to_string();
                let bytes: std::result::Result<Vec<u8>, String> = if name == "hex_decode" {
                    if src.len() % 2 != 0 {
                        Err(format!("hex_decode: E2204 odd length ({})", src.len()))
                    } else {
                        let mut out = Vec::with_capacity(src.len() / 2);
                        let cs: Vec<char> = src.chars().collect();
                        let mut e = None;
                        for pair in cs.chunks(2) {
                            let hi = pair[0].to_digit(16);
                            let lo = pair[1].to_digit(16);
                            match (hi, lo) {
                                (Some(h), Some(l)) => out.push((h * 16 + l) as u8),
                                _ => {
                                    e = Some(format!(
                                        "hex_decode: E2204 not a hex digit in {:?}",
                                        pair.iter().collect::<String>()
                                    ));
                                    break;
                                }
                            }
                        }
                        match e {
                            Some(msg) => Err(msg),
                            None => Ok(out),
                        }
                    }
                } else {
                    let inv = |c: u8| -> Option<u32> {
                        match c {
                            b'A'..=b'Z' => Some((c - b'A') as u32),
                            b'a'..=b'z' => Some((c - b'a') as u32 + 26),
                            b'0'..=b'9' => Some((c - b'0') as u32 + 52),
                            b'+' => Some(62),
                            b'/' => Some(63),
                            _ => None,
                        }
                    };
                    let raw: Vec<u8> = src.bytes().collect();
                    if !raw.len().is_multiple_of(4) {
                        Err(format!("base64_decode: E2204 length {} is not a multiple of 4", raw.len()))
                    } else {
                        let mut out: Vec<u8> = Vec::with_capacity(raw.len() / 4 * 3);
                        let mut err = None;
                        for chunk in raw.chunks(4) {
                            let pad = chunk.iter().filter(|c| **c == b'=').count();
                            if pad > 2 {
                                err = Some("base64_decode: E2204 too much padding".to_string());
                                break;
                            }
                            let mut n: u32 = 0;
                            let mut bad = false;
                            for (i, c) in chunk.iter().enumerate() {
                                let v = if *c == b'=' {
                                    0
                                } else {
                                    match inv(*c) {
                                        Some(v) => v,
                                        None => {
                                            bad = true;
                                            break;
                                        }
                                    }
                                };
                                n |= v << (18 - 6 * i);
                            }
                            if bad {
                                err = Some("base64_decode: E2204 invalid base64 character".to_string());
                                break;
                            }
                            out.push((n >> 16) as u8);
                            if pad < 2 {
                                out.push((n >> 8) as u8);
                            }
                            if pad < 1 {
                                out.push(n as u8);
                            }
                        }
                        match err {
                            Some(msg) => Err(msg),
                            None => Ok(out),
                        }
                    }
                };
                match bytes {
                    Err(msg) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(msg))))),
                    // THE limitation, made explicit: Axon has no bytes type, so
                    // binary that is not valid UTF-8 cannot be represented. Err
                    // rather than lossy replacement characters or a truncated
                    // prefix — a silently lossy decode in a primitive justified
                    // on "hand-rolling this goes wrong quietly" would be absurd.
                    Ok(b) => match String::from_utf8(b) {
                        Ok(text) => ok!(Value::Ok(VBox::new(Value::Str(Rc::new(text))))),
                        Err(_) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(format!(
                            "{name}: E2204 decoded bytes are not valid UTF-8 (Axon has no bytes \
                             type, so only text round-trips)"
                        )))))),
                    },
                }
            }

            // ── R42 Slice 4: filesystem beyond a single known path ───────────
            //
            // Every one goes through `crate::host`, never `std::fs`, so the
            // scoped-sandbox path checks that govern read_file/write_file govern
            // these too. Reaching for std here would create five fs builtins
            // OUTSIDE the sandbox.
            "file_exists" => {
                want(1)?;
                let path = as_str(&args[0])?.to_string();
                ok!(Value::Bool(crate::host::with_host(|h| h.file_exists(&path))));
            }
            "dir_create" => {
                want(1)?;
                let path = as_str(&args[0])?.to_string();
                match crate::host::with_host(|h| h.dir_create(&path)) {
                    Ok(()) => ok!(Value::Ok(VBox::new(Value::Unit))),
                    Err(e) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(e))))),
                }
            }
            "dir_list" => {
                want(1)?;
                let path = as_str(&args[0])?.to_string();
                match crate::host::with_host(|h| h.dir_list(&path)) {
                    Ok(names) => ok!(Value::Ok(VBox::new(Value::Array(
                        Rc::new(names.into_iter().map(|n| Value::Str(Rc::new(n))).collect())
                    )))),
                    Err(e) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(e))))),
                }
            }
            "file_copy" | "file_rename" => {
                want(2)?;
                let from = as_str(&args[0])?.to_string();
                let to = as_str(&args[1])?.to_string();
                let r = if name == "file_copy" {
                    crate::host::with_host(|h| h.file_copy(&from, &to))
                } else {
                    crate::host::with_host(|h| h.file_rename(&from, &to))
                };
                match r {
                    Ok(()) => ok!(Value::Ok(VBox::new(Value::Unit))),
                    Err(e) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(e))))),
                }
            }
            "exec" => {
                want(2)?;
                let cmd = as_str(&args[0])?.to_string();
                // args is `[str]`; collect into Vec<String> (a non-str element is
                // a type error the checker should have caught).
                let arg_list: Vec<String> = match &args[1] {
                    Value::Array(xs) => {
                        let mut out = Vec::with_capacity(xs.len());
                        for x in xs.vals().iter() {
                            out.push(as_str(x)?.to_string());
                        }
                        out
                    }
                    other => {
                        return panic(format!(
                            "exec: args must be [str], got {}",
                            other.type_name()
                        ))
                    }
                };
                match crate::host::with_host(|h| h.exec(&cmd, &arg_list)) {
                    Ok(s) => ok!(Value::Ok(VBox::new(Value::Str(Rc::new(s))))),
                    Err(e) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(e))))),
                }
            }
            "http_get" => {
                want(2)?;
                let url = as_str(&args[0])?.to_string();
                let headers = as_str(&args[1])?.to_string();
                match crate::host::with_host(|h| h.http_get(&url, &headers)) {
                    Ok(s) => ok!(Value::Ok(VBox::new(Value::Str(Rc::new(s))))),
                    Err(e) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(e))))),
                }
            }
            "http_post" => {
                want(3)?;
                let url = as_str(&args[0])?.to_string();
                let headers = as_str(&args[1])?.to_string();
                let body = as_str(&args[2])?.to_string();
                match crate::host::with_host(|h| h.http_post(&url, &headers, &body)) {
                    Ok(s) => ok!(Value::Ok(VBox::new(Value::Str(Rc::new(s))))),
                    Err(e) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(e))))),
                }
            }
            "http_sse" => {
                want(3)?;
                let url = as_str(&args[0])?.to_string();
                let headers = as_str(&args[1])?.to_string();
                let callback = &args[2];
                let events = match crate::host::with_host(|h| h.http_sse(&url, &headers)) {
                    Ok(v) => v,
                    Err(e) => {
                        ok!(Value::Err(VBox::new(Value::Str(Rc::new(e)))))
                    }
                };
                let count = events.len() as i64;
                for event in events {
                    self.call_closure_arg(callback, [Value::Str(Rc::new(event))])?;
                }
                ok!(Value::Ok(VBox::new(Value::Int(count))))
            }
            "http_sse_post" => {
                want(4)?;
                let url = as_str(&args[0])?.to_string();
                let headers = as_str(&args[1])?.to_string();
                let body = as_str(&args[2])?.to_string();
                let callback = &args[3];
                let events =
                    match crate::host::with_host(|h| h.http_sse_post(&url, &headers, &body)) {
                        Ok(v) => v,
                        Err(e) => {
                            ok!(Value::Err(VBox::new(Value::Str(Rc::new(e)))))
                        }
                    };
                let count = events.len() as i64;
                for event in events {
                    self.call_closure_arg(callback, [Value::Str(Rc::new(event))])?;
                }
                ok!(Value::Ok(VBox::new(Value::Int(count))))
            }

            "sql_query" => {
                // Parameterized query: each `?` in the (compile-time-literal,
                // E1210-enforced) template is filled by the next bound param,
                // single-quoted and escaped.
                //
                // AUDIT T39 (finding P5-25). The escaping was `replace('\'', "''")`
                // and NOTHING ELSE, under a comment claiming "Data is never SQL
                // structure." On MySQL/MariaDB — where NO_BACKSLASH_ESCAPES is off
                // by default, and which is the engine of this demo's own exemplar
                // CVE-2024-5314 (Dolibarr) — a backslash escapes the following
                // quote, so a param of `\` consumed the closing quote and handed
                // the rest of the query to the attacker:
                //
                //   sql_query("… a = ? AND b = ?", ["\\", " OR 1=1 -- "])
                //   → SELECT * FROM t WHERE a = '\' AND b = ' OR 1=1 -- '
                //                                  ^^ quote escaped, string runs on
                //
                // Backslash is now doubled, BEFORE quote-doubling (order matters:
                // escaping quotes first would then re-escape the backslashes the
                // quote rule introduced). See the doc note in builtins.rs for the
                // dialects this is valid for — it is NOT dialect-neutral, and the
                // real fix for a caller with a live database is driver-side
                // parameter binding, not any amount of rendering.
                want(2)?;
                let template = as_str(&args[0])?.to_string();
                let params: Vec<String> = match &args[1] {
                    Value::Array(xs) => {
                        let mut out = Vec::with_capacity(xs.len());
                        for x in xs.vals().iter() {
                            out.push(as_str(x)?.to_string());
                        }
                        out
                    }
                    other => {
                        return panic(format!(
                            "sql_query: params must be [str], got {}",
                            other.type_name()
                        ))
                    }
                };
                let mut rendered = String::new();
                let mut pi = 0usize;
                for ch in template.chars() {
                    if ch == '?' {
                        if pi < params.len() {
                            rendered.push('\'');
                            rendered.push_str(
                                &params[pi].replace('\\', "\\\\").replace('\'', "''"),
                            );
                            rendered.push('\'');
                            pi += 1;
                        } else {
                            rendered.push('?');
                        }
                    } else {
                        rendered.push(ch);
                    }
                }
                ok!(Value::Str(Rc::new(rendered)));
            }

            // ── Conversion / formatting ─────────────────────────────────────────
            "to_str" => {
                want(1)?;
                // Polymorphic over scalars (BUG_HUNT #29): dispatch on the
                // runtime value so to_str(i64|f64|bool) all work. Int/Float/Bool
                // render identically to to_str / to_str_f64 / to_str_bool
                // respectively (display() shares fmt_g + "true"/"false").
                // R19 Slice B: SizedInt also renders via display().
                ok!(match &args[0] {
                    Value::Int(_)
                    | Value::Float(_)
                    | Value::Bool(_)
                    | Value::SizedInt { .. }
                    | Value::Decimal(_) => Value::Str(Rc::new(display(&args[0]))),
                    // A `str` is ALREADY a string — return it unchanged.
                    //
                    // Measured on the tasks_hard set: `to_str(s)` where `s` is a
                    // str was the single most common first error (9 of 36
                    // attempts). It is a design wart rather than a model mistake —
                    // `to_string` is total in essentially every language, so an
                    // identity call succeeding is what a reader expects. Refusing
                    // it fails a program for a reason that is not a bug, which is
                    // the opposite of what a diagnostic should do.
                    Value::Str(_) => args[0].clone(),
                    other =>
                        return panic(format!(
                            "to_str: expected a scalar (i64/f64/bool/Decimal) or a str, got {}",
                            other.type_name()
                        )),
                });
            }
            "to_str_f64" => {
                want(1)?;
                ok!(Value::Str(Rc::new(fmt_g(as_float(&args[0])?))));
            }
            "to_str_bool" => {
                want(1)?;
                ok!(Value::Str(
                    Rc::new(if as_bool(&args[0])? { "true" } else { "false" }.to_string())
                ));
            }
            "i64_to_str" => {
                want(1)?;
                ok!(Value::Str(Rc::new(as_int(&args[0])?.to_string())));
            }
            // ── R21 — Decimal builtins ────────────────────────────────────────
            "decimal_from_str" => {
                want(1)?;
                let s = as_str(&args[0])?;
                ok!(match crate::decimal::parse_decimal(s) {
                    Ok(m) => Value::Ok(VBox::new(Value::decimal(m))),
                    Err(e) => Value::Err(VBox::new(Value::Str(Rc::new(e)))),
                });
            }
            "decimal_to_str" => {
                want(1)?;
                ok!(Value::Str(Rc::new(crate::decimal::format_decimal(as_decimal(&args[0])?))));
            }
            "decimal_round" => {
                want(3)?;
                let d = as_decimal(&args[0])?;
                let dp = as_int(&args[1])?;
                let mode_s = as_str(&args[2])?;
                let Some(mode) = crate::decimal::RoundMode::from_name(mode_s) else {
                    return panic(format!("decimal_round: unknown rounding mode {mode_s:?} (want half_even/half_up/down/up)"));
                };
                if dp < 0 {
                    return panic(format!("decimal_round: dp must be 0..=9, got {dp}"));
                }
                ok!(match crate::decimal::round_dp(d, dp as u32, mode) {
                    Ok(m) => Value::decimal(m),
                    Err(e) => return panic(e),
                });
            }
            "decimal_div" => {
                want(3)?;
                let a = as_decimal(&args[0])?;
                let b = as_decimal(&args[1])?;
                let mode_s = as_str(&args[2])?;
                let Some(mode) = crate::decimal::RoundMode::from_name(mode_s) else {
                    return panic(format!("decimal_div: unknown rounding mode {mode_s:?} (want half_even/half_up/down/up)"));
                };
                ok!(match crate::decimal::div(a, b, mode) {
                    Ok(m) => Value::decimal(m),
                    Err(e) => return panic(e),
                });
            }
            "decimal_abs" => {
                want(1)?;
                ok!(match crate::decimal::abs(as_decimal(&args[0])?) {
                    Ok(m) => Value::decimal(m),
                    Err(e) => return panic(e),
                });
            }
            "decimal_neg" => {
                want(1)?;
                ok!(match crate::decimal::neg(as_decimal(&args[0])?) {
                    Ok(m) => Value::decimal(m),
                    Err(e) => return panic(e),
                });
            }
            "format" => {
                want(1)?;
                // Interpolation is lowered at parse time; `format` is the identity
                // on an already-interpolated string.
                ok!(Value::Str(Rc::new(as_str(&args[0])?.to_string())));
            }
            "parse_int" => {
                want(1)?;
                let s = as_str(&args[0])?;
                let t = s.trim();
                ok!(match t.parse::<i64>() {
                    Ok(n) => Value::Ok(VBox::new(Value::Int(n))),
                    // Specific, actionable message (BUG_HUNT #22): echo the
                    // input and say what was expected. Radix prefixes are a
                    // common mistake — `parse_int` is base-10 only, so hint it.
                    Err(_) => {
                        let lower = t.to_ascii_lowercase();
                        let hint = if lower.starts_with("0x")
                            || lower.starts_with("0o")
                            || lower.starts_with("0b")
                        {
                            " (parse_int is base-10 only; strip the radix prefix)"
                        } else {
                            ""
                        };
                        Value::Err(VBox::new(Value::Str(Rc::new(format!(
                            "could not parse `{s}` as a base-10 integer{hint}"
                        )))))
                    }
                });
            }
            // `parse_int_radix(s, base) -> Result<i64, str>` (BUG_HUNT #22):
            // the radix-aware counterpart to `parse_int` and the input-side
            // inverse of `i64_to_str_radix`. An out-of-range base or a bad
            // digit is a recoverable `Err`, never a panic.
            "parse_int_radix" => {
                want(2)?;
                let s = as_str(&args[0])?;
                let base = as_int(&args[1])?;
                if !(2..=36).contains(&base) {
                    ok!(Value::Err(VBox::new(Value::Str(Rc::new(format!(
                        "parse_int_radix: base must be 2..=36, got {base}"
                    ))))));
                }
                let t = s.trim();
                // Accept and strip a radix prefix that matches `base`
                // (0x→16, 0o→8, 0b→2), preserving a leading sign.
                let (sign, rest) = match t.strip_prefix('-') {
                    Some(r) => ("-", r),
                    None => ("", t),
                };
                let lower = rest.to_ascii_lowercase();
                let digits = match base {
                    16 if lower.starts_with("0x") => &rest[2..],
                    8 if lower.starts_with("0o") => &rest[2..],
                    2 if lower.starts_with("0b") => &rest[2..],
                    _ => rest,
                };
                let normalized = format!("{sign}{digits}");
                ok!(match i64::from_str_radix(&normalized, base as u32) {
                    Ok(n) => Value::Ok(VBox::new(Value::Int(n))),
                    Err(_) => Value::Err(VBox::new(Value::Str(Rc::new(format!(
                        "could not parse `{s}` as a base-{base} integer"
                    ))))),
                });
            }
            "parse_float" => {
                want(1)?;
                let s = as_str(&args[0])?;
                ok!(match s.trim().parse::<f64>() {
                    Ok(f) => Value::Ok(VBox::new(Value::Float(f))),
                    Err(_) => Value::Err(VBox::new(Value::Str(Rc::new(format!(
                        "could not parse `{s}` as a float"
                    ))))),
                });
            }
            "parse_bool" => {
                want(1)?;
                let s = as_str(&args[0])?;
                ok!(match s.trim() {
                    "true" => Value::Ok(VBox::new(Value::Bool(true))),
                    "false" => Value::Ok(VBox::new(Value::Bool(false))),
                    _ => Value::Err(VBox::new(Value::Str(Rc::new(format!(
                        "could not parse `{s}` as a bool (expected `true` or `false`)"
                    ))))),
                });
            }
            // Parse-with-default variants that fold the Result-match
            // ceremony away. Useful in load-from-disk paths where
            // a missing or malformed value should fall back silently
            // rather than propagate an Err the caller has to unwrap.
            "parse_int_or" => {
                want(2)?;
                let n = as_str(&args[0])?
                    .trim()
                    .parse::<i64>()
                    .unwrap_or(as_int(&args[1])?);
                ok!(Value::Int(n));
            }
            "parse_float_or" => {
                want(2)?;
                let f = as_str(&args[0])?
                    .trim()
                    .parse::<f64>()
                    .unwrap_or(as_float(&args[1])?);
                ok!(Value::Float(f));
            }
            "parse_bool_or" => {
                want(2)?;
                let b = match as_str(&args[0])?.trim() {
                    "true" => true,
                    "false" => false,
                    _ => match &args[1] {
                        Value::Bool(b) => *b,
                        other => {
                            return panic(format!(
                                "parse_bool_or: default must be bool, got {}",
                                other.type_name()
                            ))
                        }
                    },
                };
                ok!(Value::Bool(b));
            }
            // Keep only ASCII digits; everything else is dropped. Closes
            // ROADMAP §9.5 F7 — gives string-shape demos (phone numbers,
            // codes, IDs) a one-liner alternative to pushing parsing onto
            // an LLM. Composes with parse_int: parse_int(str_digits_only(s)).
            "str_digits_only" => {
                want(1)?;
                let s = as_str(&args[0])?;
                let out: String = s.chars().filter(|c| c.is_ascii_digit()).collect();
                ok!(Value::Str(Rc::new(out)));
            }
            "len" => {
                want(1)?;
                ok!(match &args[0] {
                    Value::Str(s) => Value::Int(s.len() as i64),
                    Value::Array(a) => Value::Int(a.len() as i64),
                    // A dict has exactly one obvious length: its entry count —
                    // which `dict_len` already computes, so `len(d)` was rejecting
                    // a question the language could already answer.
                    //
                    // Found by auditing every domain restriction in this file for
                    // the `to_str(str)` shape (a rejection with ONE sensible
                    // answer). It was the only clear hit outside the `arr_*`/
                    // `dict_*`/`categorical_*`/`temporal_*` families, all of which
                    // reject correctly — there is no "array form" of a non-array,
                    // so widening those would mean INVENTING an answer, which is
                    // the parse_int("abc") mistake.
                    //
                    // It was also worse than `to_str(str)` had been: that failed
                    // statically (E0102), while this passed `axon check` clean and
                    // panicked only at runtime, so a caller got no signal until the
                    // program was already running.
                    Value::Dict(d) => Value::Int(d.borrow().len() as i64),
                    other =>
                        return panic(format!(
                            "len: expected str/array/dict, got {}",
                            other.type_name()
                        )),
                });
            }

            // ── Math ────────────────────────────────────────────────────────────
            // Wrapping (modular) arithmetic — the deliberate opt-out from the
            // checked operators. Semantics are stated on the BUILTINS rows;
            // the two non-obvious ones are pinned here too because this is the
            // REFERENCE implementation native must match:
            //   wrapping_div(MIN, -1) = MIN   (the wrap of an unrepresentable 2^63)
            //   wrapping_rem(MIN, -1) = 0     (representable; idiv traps, the answer does not)
            // A ZERO divisor still panics in both: zero has no wrapped quotient,
            // so returning anything would be inventing a result.
            "wrapping_add" => {
                want(2)?;
                ok!(Value::Int(as_int(&args[0])?.wrapping_add(as_int(&args[1])?)))
            }
            "wrapping_sub" => {
                want(2)?;
                ok!(Value::Int(as_int(&args[0])?.wrapping_sub(as_int(&args[1])?)))
            }
            "wrapping_mul" => {
                want(2)?;
                ok!(Value::Int(as_int(&args[0])?.wrapping_mul(as_int(&args[1])?)))
            }
            "wrapping_div" => {
                want(2)?;
                let (a, b) = (as_int(&args[0])?, as_int(&args[1])?);
                if b == 0 {
                    return panic("integer division by zero (wrapping_div)");
                }
                ok!(Value::Int(a.wrapping_div(b)))
            }
            "wrapping_rem" => {
                want(2)?;
                let (a, b) = (as_int(&args[0])?, as_int(&args[1])?);
                if b == 0 {
                    return panic("integer remainder by zero (wrapping_rem)");
                }
                ok!(Value::Int(a.wrapping_rem(b)))
            }
            "abs_i64" => {
                want(1)?;
                // checked — abs(i64::MIN) overflows. Match the native runtime's
                // graceful panic (`__axon_abs_i64`, same message, exit 101)
                // instead of a raw Rust `.abs()` "attempt to negate with
                // overflow" thread panic. The interpreter is the reference
                // semantics; a clean Flow::Panic is what native mirrors.
                let n = as_int(&args[0])?;
                match n.checked_abs() {
                    Some(v) => ok!(Value::Int(v)),
                    None => panic("abs_i64 overflow (i64::MIN has no positive)"),
                }
            }
            "abs_i32" => {
                want(1)?;
                // The value is held as i64 but the i32 builtin's domain is i32 —
                // mirror `__axon_abs_i32`: overflow exactly at i32::MIN.
                let n = as_int(&args[0])?;
                if n == i32::MIN as i64 {
                    return panic("abs_i32 overflow (i32::MIN has no positive)");
                }
                ok!(Value::Int((n as i32).unsigned_abs() as i64));
            }

            // ── Array helpers ─────────────────────────────────────────────────
            // Concrete-typed because the interpreter's array path holds
            // `Vec<Value>` and the inference layer wants concrete return shapes;
            // generic [T] forms wait on Phase-8 search-strategy work that also
            // teaches the optimizer about user-defined domains.

            // Half-open range `[start, end)`. Returns an empty slice when
            // `end <= start`. Produces exactly `end - start` elements, like
            // native; a size the allocator refuses is a runtime error naming
            // the count, never a silently shorter array (AX-05).
            "arr_range" => {
                want(2)?;
                let start = as_int(&args[0])?;
                let end = as_int(&args[1])?;
                let len = if end <= start {
                    0
                } else {
                    (end as i128 - start as i128) as usize
                };
                let out = Elems::range(start..end, len).map_err(|e| alloc_array_err("arr_range", len, e))?;
                ok!(Value::Array(Rc::new(out)));
            }
            // Append: returns a fresh array with `x` at the end. Copy
            // semantics — the input array is unaffected.
            "arr_push" => {
                want(2)?;
                let mut xs = match &args[0] {
                    Value::Array(v) => v.vals().into_owned(),
                    other => {
                        return panic(format!(
                            "arr_push: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                xs.push(args[1].clone());
                ok!(Value::Array(Rc::new(xs.into())));
            }
            // Sum of an i64 array. Empty → 0. Overflow panics like `+`.
            "arr_sum_i64" => {
                want(1)?;
                let xs = match &args[0] {
                    Value::Array(v) => v,
                    other => {
                        return panic(format!(
                            "arr_sum_i64: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let mut s: i64 = 0;
                for v in xs.vals().iter() {
                    let n = match v {
                        Value::Int(n) => *n,
                        other => {
                            return panic(format!(
                                "arr_sum_i64: element must be i64, got {}",
                                other.type_name()
                            ))
                        }
                    };
                    s = match s.checked_add(n) {
                        Some(t) => t,
                        None => return panic(format!("integer overflow: {s} + {n} exceeds i64")),
                    };
                }
                ok!(Value::Int(s));
            }
            // Map a closure / lambda across an array, producing a fresh
            // array of the results. The closure runs through `call_closure`
            // so it sees its captured environment, and any `Flow::Panic`
            // it raises is bubbled up — failures aren't swallowed.
            "arr_map" => {
                want(2)?;
                let xs = match &args[0] {
                    Value::Array(v) => Rc::clone(v),
                    other => {
                        return panic(format!(
                            "arr_map: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let f = &args[1];
                let mut out = Vec::with_capacity(xs.len());
                for x in xs.iter() {
                    let mapped = self.call_closure_arg(f, [x.clone()])?;
                    out.push(mapped);
                }
                ok!(Value::Array(Rc::new(out.into())));
            }
            // Reduce an array to a single value via `f(acc, x) -> acc`.
            // The most general functional combinator — arr_sum_i64, arr_max,
            // arr_min, count, product, etc. are all special cases.
            "arr_fold" => {
                want(3)?;
                let xs = match &args[0] {
                    Value::Array(v) => Rc::clone(v),
                    other => {
                        return panic(format!(
                            "arr_fold: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let mut acc = args[1].clone();
                let f = &args[2];
                let mut i = 0;
                while let Some(x) = xs.get(i) {
                    acc = self.call_closure_arg(f, [acc, x])?;
                    i += 1;
                    if i <= 2 {
                        // R50 S7: under `AXON_ENGINE=vm`, the elements
                        // after this one in registers when the closure's
                        // body is one pure tree, up to the first that
                        // declines; it and the rest take the call above
                        // (cost only). Offered after the first element and
                        // again after the second, whose call compiles a body
                        // the first ran on the tree (S9).
                        i += self.fold_leaf(f, &xs, i, &mut acc);
                    }
                }
                ok!(acc);
            }
            // Sort an array via a comparator closure `(a, b) -> i64` with
            // standard cmp semantics (neg = a<b, 0 = eq, pos = a>b).
            // Stable bottom-up merge sort: O(n log n) comparator calls. Returns
            // a fresh sorted array — input untouched.
            "arr_sort_by" => {
                want(2)?;
                let xs = match &args[0] {
                    Value::Array(v) => Rc::clone(v),
                    other => {
                        return panic(format!(
                            "arr_sort_by: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let cmp = &args[1];
                // Runs of width 1, 2, 4, … in `a` are merged into `b`, then the
                // buffers swap. The right head `r` precedes the left head `l`
                // only when cmp(r, l) < 0, so equal elements keep input order.
                // A comparator error or non-i64 result aborts via `?`/panic.
                let n = xs.len();
                let mut a: Vec<Value> = Rc::unwrap_or_clone(xs).into_vec();
                let mut b: Vec<Value> = Vec::with_capacity(n);
                let mut width = 1usize;
                while width < n {
                    b.clear();
                    let mut lo = 0usize;
                    while lo < n {
                        let mid = (lo + width).min(n);
                        let hi = (mid + width).min(n);
                        let (mut i, mut j) = (lo, mid);
                        while i < mid && j < hi {
                            let r = self.call_closure_arg(cmp, [a[j].clone(), a[i].clone()])?;
                            let r = match r {
                                Value::Int(n) => n,
                                other => {
                                    return panic(format!(
                                        "arr_sort_by: comparator must return i64, got {}",
                                        other.type_name()
                                    ))
                                }
                            };
                            if r < 0 {
                                b.push(a[j].clone());
                                j += 1;
                            } else {
                                b.push(a[i].clone());
                                i += 1;
                            }
                        }
                        b.extend_from_slice(&a[i..mid]);
                        b.extend_from_slice(&a[j..hi]);
                        lo = hi;
                    }
                    std::mem::swap(&mut a, &mut b);
                    width *= 2;
                }
                ok!(Value::Array(Rc::new(a.into())));
            }
            // Build an array by repeating `v` `n` times. Common need:
            // initialize a fresh array with a default value before mutating
            // it in place. Polymorphic via `T`. Exactly `max(n, 0)` elements,
            // like native; a size the allocator refuses is a runtime error
            // naming `n`, never a silently shorter array (AX-05).
            "arr_repeat" => {
                want(2)?;
                let n = as_int(&args[1])?.max(0) as usize;
                let out = Elems::repeat(&args[0], n).map_err(|e| alloc_array_err("arr_repeat", n, e))?;
                ok!(Value::Array(Rc::new(out)));
            }
            // Concatenate two arrays into a fresh one. Element types must
            // agree at the runtime — we don't do conversions here. The
            // result preserves order: `xs ++ ys`.
            "arr_concat" => {
                want(2)?;
                let mut out = match &args[0] {
                    Value::Array(v) => v.vals().into_owned(),
                    other => {
                        return panic(format!(
                            "arr_concat: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let ys = match &args[1] {
                    Value::Array(v) => v,
                    other => {
                        return panic(format!(
                            "arr_concat: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                out.extend(ys.iter());
                ok!(Value::Array(Rc::new(out.into())));
            }
            // Flatten `[[T]] -> [T]`. Each inner element must itself be an
            // array; mixed shapes panic. Useful after `arr_map` produces
            // nested results.
            "arr_flatten" => {
                want(1)?;
                let xss = match &args[0] {
                    Value::Array(v) => v,
                    other => {
                        return panic(format!(
                            "arr_flatten: expected array of arrays, got {}",
                            other.type_name()
                        ))
                    }
                };
                let total: usize = xss
                    .iter()
                    .map(|v| match v {
                        Value::Array(inner) => inner.len(),
                        _ => 0,
                    })
                    .sum();
                let mut out = Vec::with_capacity(total);
                for v in xss.iter() {
                    match v {
                        Value::Array(inner) => {
                            for x in inner.iter() {
                                out.push(x.clone());
                            }
                        }
                        other => {
                            return panic(format!(
                                "arr_flatten: inner element must be array, got {}",
                                other.type_name()
                            ))
                        }
                    }
                }
                ok!(Value::Array(Rc::new(out.into())));
            }

            // Numeric `as`-style casts. Concrete builtins that work on
            // either i64 or f64 input — let the value's runtime type drive.
            // Pairs with the existing `i64_to_f64` / `f64_to_i64` but is
            // polymorphic on the source so ASI demos don't need to know
            // the source type at the call site.
            "as_f64" => {
                want(1)?;
                let f = match &args[0] {
                    Value::Int(n) => *n as f64,
                    // SizedInt's raw `val` is already the correctly-masked/
                    // sign-extended i64 bit pattern for its width (R19 Slice
                    // B invariant) — same widening `as` an Int takes. U64 is
                    // the one width whose i64 bit pattern can be negative
                    // while representing a value > i64::MAX unsigned, so it
                    // needs the u64 reinterpret before widening to f64.
                    Value::SizedInt {
                        val,
                        ty: IntWidth::U64,
                    } => (*val as u64) as f64,
                    Value::SizedInt { val, .. } => *val as f64,
                    Value::Float(v) => *v,
                    Value::Bool(b) => {
                        if *b {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    other => {
                        return panic(format!(
                            "as_f64: expected i64/f64/bool/fixed-width int, got {}",
                            other.type_name()
                        ))
                    }
                };
                ok!(Value::Float(f));
            }
            "as_i64" => {
                want(1)?;
                let n = match &args[0] {
                    Value::Int(n) => *n,
                    Value::SizedInt { val, .. } => *val,
                    Value::Float(v) => *v as i64,
                    Value::Bool(b) => {
                        if *b {
                            1
                        } else {
                            0
                        }
                    }
                    other => {
                        return panic(format!(
                            "as_i64: expected i64/f64/bool/fixed-width int, got {}",
                            other.type_name()
                        ))
                    }
                };
                ok!(Value::Int(n));
            }

            // R19 follow-up: fixed-width `as` casts — the missing callees the
            // `x as u16`-style operator already desugars to (parser.rs). Same
            // "polymorphic on source" shape as as_i64/as_f64 above, plus
            // SizedInt (any other fixed-width int) as a source, re-masked to
            // the new target width. Truncating/masking, never panics (matches
            // Rust's `as`) — unlike the checked-literal-binding E1900 path.
            "as_u8" | "as_u16" | "as_u32" | "as_u64" | "as_i8" | "as_i16" | "as_i32" => {
                want(1)?;
                let raw = match &args[0] {
                    Value::Int(n) => *n,
                    Value::SizedInt { val, .. } => *val,
                    Value::Float(v) => *v as i64,
                    Value::Bool(b) => {
                        if *b {
                            1
                        } else {
                            0
                        }
                    }
                    other => {
                        return panic(format!(
                            "{name}: expected i64/f64/bool/fixed-width int, got {}",
                            other.type_name()
                        ))
                    }
                };
                let ty = match name {
                    "as_u8" => IntWidth::U8,
                    "as_u16" => IntWidth::U16,
                    "as_u32" => IntWidth::U32,
                    "as_u64" => IntWidth::U64,
                    "as_i8" => IntWidth::I8,
                    "as_i16" => IntWidth::I16,
                    _ => IntWidth::I32,
                };
                let masked = match ty {
                    IntWidth::U8 => (raw as u8) as i64,
                    IntWidth::U16 => (raw as u16) as i64,
                    IntWidth::U32 => (raw as u32) as i64,
                    IntWidth::U64 => raw, // same 64-bit pattern; unsigned display handles it
                    IntWidth::I8 => (raw as i8) as i64,
                    IntWidth::I16 => (raw as i16) as i64,
                    IntWidth::I32 => raw as i32 as i64,
                };
                ok!(Value::SizedInt { val: masked, ty });
            }

            // ── Polymorphic slicing / reordering ──────────────────────────
            "arr_reverse" => {
                want(1)?;
                let mut xs = match &args[0] {
                    Value::Array(v) => v.vals().into_owned(),
                    other => {
                        return panic(format!(
                            "arr_reverse: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                xs.reverse();
                ok!(Value::Array(Rc::new(xs.into())));
            }
            "arr_take" => {
                want(2)?;
                let xs = match &args[0] {
                    Value::Array(v) => v,
                    other => {
                        return panic(format!(
                            "arr_take: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let n = as_int(&args[1])?.max(0) as usize;
                let take = n.min(xs.len());
                ok!(Value::Array(Rc::new(xs.iter().take(take).collect())));
            }
            "arr_drop" => {
                want(2)?;
                let xs = match &args[0] {
                    Value::Array(v) => v,
                    other => {
                        return panic(format!(
                            "arr_drop: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let n = as_int(&args[1])?.max(0) as usize;
                let skip = n.min(xs.len());
                ok!(Value::Array(Rc::new(xs.iter().skip(skip).collect())));
            }

            // ── f64 array reductions (mirrors arr_*_i64) ──────────────────
            "arr_sum_f64" => {
                want(1)?;
                let xs = match &args[0] {
                    Value::Array(v) => v.vals(),
                    other => {
                        return panic(format!(
                            "arr_sum_f64: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let mut s = 0.0_f64;
                for v in xs.iter() {
                    let f = match v {
                        Value::Float(f) => *f,
                        Value::Int(n) => *n as f64,
                        other => {
                            return panic(format!(
                                "arr_sum_f64: element must be numeric, got {}",
                                other.type_name()
                            ))
                        }
                    };
                    s += f;
                }
                ok!(Value::Float(s));
            }
            // Mean of an i64 array → f64 (almost never an integer). Empty
            // → 0.0 rather than NaN/panic; caller should guard if zero is
            // meaningful for them.
            "arr_mean_i64" => {
                want(1)?;
                let xs = match &args[0] {
                    Value::Array(v) => v.vals(),
                    other => {
                        return panic(format!(
                            "arr_mean_i64: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                if xs.is_empty() {
                    ok!(Value::Float(0.0));
                }
                // The i128 sum cannot overflow (2^64 elements of |n| <= 2^63),
                // so the mean is exact up to the one f64 rounding of the sum.
                let mut s: i128 = 0;
                for v in xs.iter() {
                    let n = match v {
                        Value::Int(n) => *n,
                        other => {
                            return panic(format!(
                                "arr_mean_i64: element must be i64, got {}",
                                other.type_name()
                            ))
                        }
                    };
                    s += n as i128;
                }
                ok!(Value::Float(s as f64 / xs.len() as f64));
            }
            // Mean of an f64 (or i64-coerced) array.
            "arr_mean_f64" => {
                want(1)?;
                let xs = match &args[0] {
                    Value::Array(v) => v.vals(),
                    other => {
                        return panic(format!(
                            "arr_mean_f64: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                if xs.is_empty() {
                    ok!(Value::Float(0.0));
                }
                let mut s = 0.0_f64;
                for v in xs.iter() {
                    let f = match v {
                        Value::Float(f) => *f,
                        Value::Int(n) => *n as f64,
                        other => {
                            return panic(format!(
                                "arr_mean_f64: element must be numeric, got {}",
                                other.type_name()
                            ))
                        }
                    };
                    s += f;
                }
                ok!(Value::Float(s / xs.len() as f64));
            }
            // Sample standard deviation: sqrt of (sum of squared deviations
            // / (n - 1)). `n < 2` panics — std on a single sample is
            // undefined; caller should guard.
            "arr_std_f64" => {
                want(1)?;
                let xs = match &args[0] {
                    Value::Array(v) => v.vals(),
                    other => {
                        return panic(format!(
                            "arr_std_f64: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                // BUG_HUNT #21: an array of fewer than 2 elements has no spread,
                // so its standard deviation is 0 — return it rather than PANIC.
                // A single sample (or empty) is a legitimate input (a stats loop
                // can collapse to one point); aborting the program is wrong.
                if xs.len() < 2 {
                    ok!(Value::Float(0.0));
                }
                let mut sum = 0.0_f64;
                let mut fs: Vec<f64> = Vec::with_capacity(xs.len());
                for v in xs.iter() {
                    let f = match v {
                        Value::Float(f) => *f,
                        Value::Int(n) => *n as f64,
                        other => {
                            return panic(format!(
                                "arr_std_f64: element must be numeric, got {}",
                                other.type_name()
                            ))
                        }
                    };
                    sum += f;
                    fs.push(f);
                }
                let mean = sum / fs.len() as f64;
                let mut var_acc = 0.0_f64;
                for f in &fs {
                    let d = *f - mean;
                    var_acc += d * d;
                }
                let variance = var_acc / (fs.len() - 1) as f64;
                ok!(Value::Float(variance.sqrt()));
            }
            // Index of the largest / smallest element. Empty array panics
            // (no sensible default). Ties broken by lowest index.
            "arr_argmax_i64" | "arr_argmin_i64" | "arr_argmax_f64" | "arr_argmin_f64" => {
                want(1)?;
                let xs = match &args[0] {
                    Value::Array(v) => v.vals(),
                    other => {
                        return panic(format!("{name}: expected array, got {}", other.type_name()))
                    }
                };
                if xs.is_empty() {
                    return panic(format!("{name}: array is empty"));
                }
                let pick_max = name == "arr_argmax_i64" || name == "arr_argmax_f64";
                let as_f = |v: &Value| -> Result<f64, Flow> {
                    match v {
                        Value::Int(n) => Ok(*n as f64),
                        Value::Float(f) => Ok(*f),
                        other => Err(Flow::Panic(format!("{name}: element must be numeric, got {}",
                        other.type_name()).into())),
                    }
                };
                let mut best_idx = 0;
                let mut best_val = as_f(&xs[0])?;
                for (i, v) in xs.iter().enumerate().skip(1) {
                    let f = as_f(v)?;
                    if (pick_max && f > best_val) || (!pick_max && f < best_val) {
                        best_val = f;
                        best_idx = i;
                    }
                }
                ok!(Value::Int(best_idx as i64));
            }
            "arr_max_f64" | "arr_min_f64" => {
                want(1)?;
                let xs = match &args[0] {
                    Value::Array(v) => v.vals(),
                    other => {
                        return panic(format!("{name}: expected array, got {}", other.type_name()))
                    }
                };
                if xs.is_empty() {
                    return panic(format!("{name}: array is empty"));
                }
                let pick_max = name == "arr_max_f64";
                let as_f = |v: &Value| -> Result<f64, Flow> {
                    match v {
                        Value::Float(f) => Ok(*f),
                        Value::Int(n) => Ok(*n as f64),
                        other => Err(Flow::Panic(format!("{name}: element must be numeric, got {}",
                        other.type_name()).into())),
                    }
                };
                let mut best = as_f(&xs[0])?;
                for v in &xs[1..] {
                    let f = as_f(v)?;
                    if (pick_max && f > best) || (!pick_max && f < best) {
                        best = f;
                    }
                }
                ok!(Value::Float(best));
            }

            // ── String split / join ───────────────────────────────────────
            // str_split("a,b,c", ",") → ["a", "b", "c"]. Empty separator
            // returns the input as a single-element slice (matches Rust's
            // is-not-allowed semantics by sidestepping the panic).
            "str_split" => {
                want(2)?;
                let s = as_str(&args[0])?;
                let sep = as_str(&args[1])?;
                let parts: Vec<Value> = if sep.is_empty() {
                    vec![Value::Str(Rc::new(s.to_string()))]
                } else {
                    s.split(sep).map(|p| Value::Str(Rc::new(p.to_string()))).collect()
                };
                ok!(Value::Array(Rc::new(parts.into())));
            }
            // str_join(["a","b","c"], "-") → "a-b-c". Non-string elements
            // panic — caller should arr_map(to_str(x)) first if needed.
            "str_join" => {
                want(2)?;
                let xs = match &args[0] {
                    Value::Array(v) => v.vals(),
                    other => {
                        return panic(format!(
                            "str_join: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let sep = as_str(&args[1])?.to_string();
                let mut parts = Vec::with_capacity(xs.len());
                for v in xs.iter() {
                    match v {
                        Value::Str(s) => parts.push(s.as_str()),
                        other => {
                            return panic(format!(
                                "str_join: element must be str, got {}",
                                other.type_name()
                            ))
                        }
                    }
                }
                ok!(Value::Str(Rc::new(parts.join(&sep))));
            }

            // Pair two arrays element-wise into a `[(a, b)]` slice; truncates
            // to the shorter input. Composes with arr_map / arr_filter for
            // dataset zipping (features + labels, etc.).
            "arr_zip" => {
                want(2)?;
                let xs = match &args[0] {
                    Value::Array(v) => v.vals(),
                    other => {
                        return panic(format!(
                            "arr_zip: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let ys = match &args[1] {
                    Value::Array(v) => v.vals(),
                    other => {
                        return panic(format!(
                            "arr_zip: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let n = xs.len().min(ys.len());
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    out.push(Value::tuple(vec![xs[i].clone(), ys[i].clone()]));
                }
                ok!(Value::Array(Rc::new(out.into())));
            }
            // Split an array into consecutive chunks of size `n`. The last
            // chunk may be shorter if `len(xs)` isn't a multiple of `n`.
            // `n <= 0` panics — caller should guard with their own min.
            "arr_chunk" => {
                want(2)?;
                let xs = match &args[0] {
                    Value::Array(v) => v.vals(),
                    other => {
                        return panic(format!(
                            "arr_chunk: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let n = as_int(&args[1])?;
                if n <= 0 {
                    return panic(format!("arr_chunk: chunk size must be positive, got {n}"));
                }
                let n = n as usize;
                let mut out: Vec<Value> = Vec::with_capacity(xs.len().div_ceil(n));
                let mut start = 0;
                while start < xs.len() {
                    let end = (start + n).min(xs.len());
                    out.push(Value::Array(Rc::new(xs[start..end].to_vec().into())));
                    start = end;
                }
                ok!(Value::Array(Rc::new(out.into())));
            }
            // Dedupe an array, preserving first occurrence and order. Uses
            // structural equality so deeply-nested values dedupe correctly.
            // O(n²) — fine for ASI-scale arrays; a hash-based version waits
            // on a HashMap/HashSet primitive.
            "arr_unique" => {
                want(1)?;
                let xs = match &args[0] {
                    Value::Array(v) => v.vals(),
                    other => {
                        return panic(format!(
                            "arr_unique: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let mut out: Vec<Value> = Vec::new();
                for v in xs.iter() {
                    if !out.iter().any(|seen| values_equal(seen, v)) {
                        out.push(v.clone());
                    }
                }
                ok!(Value::Array(Rc::new(out.into())));
            }
            // First index where the element structurally equals `v`. Returns
            // `Some(i)` if found, `None` otherwise. Pairs with arr_contains
            // for "where's the match" follow-ups.
            "arr_index_of" => {
                want(2)?;
                let xs = match &args[0] {
                    Value::Array(v) => v.vals(),
                    other => {
                        return panic(format!(
                            "arr_index_of: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let needle = &args[1];
                let mut found: Option<i64> = None;
                for (i, v) in xs.iter().enumerate() {
                    if values_equal(v, needle) {
                        found = Some(i as i64);
                        break;
                    }
                }
                ok!(match found {
                    Some(i) => Value::Some(VBox::new(Value::Int(i))),
                    None => Value::None,
                });
            }
            // `arr_any(xs, pred)` — does at least one element satisfy the
            // predicate? Short-circuits on the first true. The bool dual
            // of arr_find: arr_find returns the element, arr_any returns
            // whether one exists.
            "arr_any" => {
                want(2)?;
                let xs = match &args[0] {
                    Value::Array(v) => v.clone(),
                    other => {
                        return panic(format!(
                            "arr_any: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let pred = &args[1];
                let mut hit = false;
                for x in xs.iter() {
                    let r = self.call_closure_arg(pred, [x])?;
                    match r {
                        Value::Bool(true) => {
                            hit = true;
                            break;
                        }
                        Value::Bool(false) => {}
                        other => {
                            return panic(format!(
                                "arr_any: predicate must return bool, got {}",
                                other.type_name()
                            ))
                        }
                    }
                }
                ok!(Value::Bool(hit));
            }
            // `arr_all(xs, pred)` — do ALL elements satisfy the predicate?
            // Short-circuits on the first false. Empty array → true
            // (vacuous truth, matches mathematical convention).
            "arr_all" => {
                want(2)?;
                let xs = match &args[0] {
                    Value::Array(v) => v.clone(),
                    other => {
                        return panic(format!(
                            "arr_all: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let pred = &args[1];
                let mut all = true;
                for x in xs.iter() {
                    let r = self.call_closure_arg(pred, [x])?;
                    match r {
                        Value::Bool(true) => {}
                        Value::Bool(false) => {
                            all = false;
                            break;
                        }
                        other => {
                            return panic(format!(
                                "arr_all: predicate must return bool, got {}",
                                other.type_name()
                            ))
                        }
                    }
                }
                ok!(Value::Bool(all));
            }
            // `arr_sum_by(xs, key_fn)` — sum a projected numeric field.
            // Equivalent to `arr_sum_i64(&arr_map(xs, key_fn))` without
            // materializing the mapped array. The model reaches for this shape
            // constantly ("total the amount over the north rows") and, absent a
            // name for it, writes `arr_sum_i64(&arr_filter(..), |r| r.amount)`
            // -- a two-arg call to a one-arg builtin -- which is a parse error
            // at a high column. Four of five parse errors in one RLM sweep were
            // this one intent, written four different invented ways; that is
            // what a missing name looks like from the outside.
            "arr_sum_by" | "arr_sum_by_f64" => {
                want(2)?;
                let xs = match &args[0] {
                    Value::Array(v) => v.clone(),
                    other => {
                        return panic(format!(
                            "{name}: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let key_fn = &args[1];
                let want_f64 = name == "arr_sum_by_f64";
                let mut acc_i: i64 = 0;
                let mut acc_f: f64 = 0.0;
                for x in xs.iter() {
                    let r = self.call_closure_arg(key_fn, [x])?;
                    match r {
                        // Accept an Int for the f64 form: a projection like
                        // `|r| r.amount` over an i64 field is the overwhelmingly
                        // likely intent, and refusing it would trade one
                        // confusing error for another.
                        Value::Int(i) if want_f64 => acc_f += i as f64,
                        // Overflow panics like `+`, as `arr_sum_i64` does: the
                        // same reduction with a projection in front
                        // (checker-soundness-2 CS2-2).
                        Value::Int(i) => {
                            acc_i = match acc_i.checked_add(i) {
                                Some(t) => t,
                                None => {
                                    return panic(format!(
                                        "integer overflow: {acc_i} + {i} exceeds i64"
                                    ))
                                }
                            }
                        }
                        Value::Float(f) if want_f64 => acc_f += f,
                        Value::Float(_) => {
                            return panic(
                                "arr_sum_by: key fn returned f64 — use `arr_sum_by_f64`"
                                    .to_string(),
                            )
                        }
                        other => {
                            return panic(format!(
                                "{name}: key fn must return a number, got {}",
                                other.type_name()
                            ))
                        }
                    }
                }
                if want_f64 {
                    ok!(Value::Float(acc_f));
                }
                ok!(Value::Int(acc_i));
            }
            // `arr_count_if(xs, pred)` — count elements where the
            // predicate returns true. Equivalent to `len(arr_filter(xs,
            // pred))` but doesn't materialize the filtered array.
            "arr_count_if" => {
                want(2)?;
                let xs = match &args[0] {
                    Value::Array(v) => v.clone(),
                    other => {
                        return panic(format!(
                            "arr_count_if: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let pred = &args[1];
                let mut n: i64 = 0;
                for x in xs.iter() {
                    let r = self.call_closure_arg(pred, [x])?;
                    match r {
                        Value::Bool(true) => {
                            n += 1;
                        }
                        Value::Bool(false) => {}
                        other => {
                            return panic(format!(
                                "arr_count_if: predicate must return bool, got {}",
                                other.type_name()
                            ))
                        }
                    }
                }
                ok!(Value::Int(n));
            }
            // `arr_zip_with(xs, ys, f)` — pair element-wise then map via
            // a 2-arg closure: `f(x, y) -> z`. Truncates to the shorter
            // input. More efficient than `arr_zip` + `arr_map` (no
            // intermediate tuple slice) and lets the closure see both
            // values without destructuring.
            "arr_zip_with" => {
                want(3)?;
                let xs = match &args[0] {
                    Value::Array(v) => v.vals(),
                    other => {
                        return panic(format!(
                            "arr_zip_with: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let ys = match &args[1] {
                    Value::Array(v) => v.vals(),
                    other => {
                        return panic(format!(
                            "arr_zip_with: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let f = &args[2];
                let n = xs.len().min(ys.len());
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let z = self.call_closure_arg(f, [xs[i].clone(), ys[i].clone()])?;
                    out.push(z);
                }
                ok!(Value::Array(Rc::new(out.into())));
            }
            // First element matching the predicate closure. Returns
            // `Some(v)` when one is found, `None` otherwise — the
            // closure shape mirrors arr_filter, but the result is a
            // single element so callers can early-exit.
            "arr_find" => {
                want(2)?;
                let xs = match &args[0] {
                    Value::Array(v) => v.clone(),
                    other => {
                        return panic(format!(
                            "arr_find: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let pred = &args[1];
                let mut hit: Option<Value> = None;
                for x in xs.iter() {
                    let keep = self.call_closure_arg(pred, [x.clone()])?;
                    match keep {
                        Value::Bool(true) => {
                            hit = Some(x);
                            break;
                        }
                        Value::Bool(false) => {}
                        other => {
                            return panic(format!(
                                "arr_find: predicate must return bool, got {}",
                                other.type_name()
                            ))
                        }
                    }
                }
                ok!(match hit {
                    Some(v) => Value::Some(VBox::new(v)),
                    None => Value::None,
                });
            }
            // Linear scan: does `xs` contain a value equal to `v`?
            // Structural equality via the existing `values_equal` helper —
            // works for primitives, strings, tuples, nested arrays.
            "arr_contains" => {
                want(2)?;
                let xs = match &args[0] {
                    Value::Array(v) => v.vals(),
                    other => {
                        return panic(format!(
                            "arr_contains: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let needle = &args[1];
                let mut found = false;
                for v in xs.iter() {
                    if values_equal(v, needle) {
                        found = true;
                        break;
                    }
                }
                ok!(Value::Bool(found));
            }
            // Filter an array by a predicate closure (`i64 -> bool`). Keeps
            // elements where the closure returns `true`. Closures that
            // don't return bool panic, surfacing a typing mistake.
            "arr_filter" => {
                want(2)?;
                let xs = match &args[0] {
                    Value::Array(v) => v.clone(),
                    other => {
                        return panic(format!(
                            "arr_filter: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let f = &args[1];
                let mut out = Vec::with_capacity(xs.len());
                for x in xs.iter() {
                    let keep = self.call_closure_arg(f, [x.clone()])?;
                    match keep {
                        Value::Bool(true) => out.push(x),
                        Value::Bool(false) => {}
                        other => {
                            return panic(format!(
                                "arr_filter: predicate must return bool, got {}",
                                other.type_name()
                            ))
                        }
                    }
                }
                ok!(Value::Array(Rc::new(out.into())));
            }
            // Max / min of an i64 array. Empty → panic (no sensible default
            // for an unbounded domain; caller should `if len(xs) > 0` first).
            "arr_max_i64" | "arr_min_i64" => {
                want(1)?;
                let xs = match &args[0] {
                    Value::Array(v) => v.vals(),
                    other => {
                        return panic(format!("{name}: expected array, got {}", other.type_name()))
                    }
                };
                if xs.is_empty() {
                    return panic(format!("{name}: array is empty"));
                }
                let pick_max = name == "arr_max_i64";
                let mut best: i64 = match &xs[0] {
                    Value::Int(n) => *n,
                    other => {
                        return panic(format!(
                            "{name}: element must be i64, got {}",
                            other.type_name()
                        ))
                    }
                };
                for v in &xs[1..] {
                    let n = match v {
                        Value::Int(n) => *n,
                        other => {
                            return panic(format!(
                                "{name}: element must be i64, got {}",
                                other.type_name()
                            ))
                        }
                    };
                    if (pick_max && n > best) || (!pick_max && n < best) {
                        best = n;
                    }
                }
                ok!(Value::Int(best));
            }
            "abs_f64" => {
                want(1)?;
                ok!(Value::Float(as_float(&args[0])?.abs()));
            }
            // `_i32` forms truncate each argument to its low 32 bits, like
            // `abs_i32` and native's i32-typed runtime (native-parity NP-6).
            "min_i32" => {
                want(2)?;
                ok!(Value::Int((as_int(&args[0])? as i32).min(as_int(&args[1])? as i32) as i64));
            }
            "max_i32" => {
                want(2)?;
                ok!(Value::Int((as_int(&args[0])? as i32).max(as_int(&args[1])? as i32) as i64));
            }
            "min_i64" => {
                want(2)?;
                ok!(Value::Int(as_int(&args[0])?.min(as_int(&args[1])?)));
            }
            "max_i64" => {
                want(2)?;
                ok!(Value::Int(as_int(&args[0])?.max(as_int(&args[1])?)));
            }
            "sqrt" => {
                want(1)?;
                ok!(Value::Float(as_float(&args[0])?.sqrt()));
            }
            "pow" => {
                want(2)?;
                ok!(Value::Float(as_float(&args[0])?.powf(as_float(&args[1])?)));
            }
            "exp" => {
                want(1)?;
                ok!(Value::Float(as_float(&args[0])?.exp()));
            }
            // Natural log. `x <= 0` returns NaN (matches Rust's f64::ln);
            // callers should guard if zero is plausible — UCB-style
            // algorithms compute ln(t) where t starts at 1, so this is
            // fine in practice.
            "ln" => {
                want(1)?;
                ok!(Value::Float(as_float(&args[0])?.ln()));
            }
            // Base-10 log, for human-readable scales (orders of magnitude).
            "log10" => {
                want(1)?;
                ok!(Value::Float(as_float(&args[0])?.log10()));
            }
            "floor" => {
                want(1)?;
                ok!(Value::Float(as_float(&args[0])?.floor()));
            }
            "ceil" => {
                want(1)?;
                ok!(Value::Float(as_float(&args[0])?.ceil()));
            }
            "min_f64" => {
                want(2)?;
                ok!(Value::Float(as_float(&args[0])?.min(as_float(&args[1])?)));
            }
            "max_f64" => {
                want(2)?;
                ok!(Value::Float(as_float(&args[0])?.max(as_float(&args[1])?)));
            }
            "clamp_i64" => {
                want(3)?;
                let (n, lo, hi) = (as_int(&args[0])?, as_int(&args[1])?, as_int(&args[2])?);
                ok!(Value::Int(n.max(lo).min(hi)));
            }
            "clamp_f64" => {
                want(3)?;
                let (n, lo, hi) = (
                    as_float(&args[0])?,
                    as_float(&args[1])?,
                    as_float(&args[2])?,
                );
                ok!(Value::Float(n.max(lo).min(hi)));
            }
            "sign_i64" => {
                want(1)?;
                ok!(Value::Int(as_int(&args[0])?.signum()));
            }
            "pow_i64" => {
                want(2)?;
                let (base, exp) = (as_int(&args[0])?, as_int(&args[1])?);
                if exp < 0 {
                    return panic("pow_i64: negative exponent");
                }
                // An exponent above u32::MAX has an in-range power only for
                // bases 0, 1 and -1; it is never truncated (CS2-2).
                let r = match u32::try_from(exp) {
                    Ok(e) => base.checked_pow(e),
                    Err(_) => match base {
                        0 => Some(0),
                        1 => Some(1),
                        -1 => Some(if exp % 2 == 0 { 1 } else { -1 }),
                        _ => None,
                    },
                };
                match r {
                    Some(v) => ok!(Value::Int(v)),
                    None => panic(format!(
                        "integer overflow: pow_i64({base}, {exp}) exceeds i64"
                    )),
                }
            }
            "sqrt_f64" => {
                want(1)?;
                ok!(Value::Float(as_float(&args[0])?.sqrt()));
            }
            "floor_f64" => {
                want(1)?;
                ok!(Value::Float(as_float(&args[0])?.floor()));
            }
            "ceil_f64" => {
                want(1)?;
                ok!(Value::Float(as_float(&args[0])?.ceil()));
            }
            "round_f64" => {
                want(1)?;
                ok!(Value::Float(as_float(&args[0])?.round()));
            }
            "srand" => {
                // Seed the RNG for reproducible runs (BUG_HUNT #11 / I-10).
                // Same seed → identical random_*/goal_run_random sequence.
                // (The AXON_SEED env var does the same without code changes.)
                want(1)?;
                // Reseeds only the running frame's kernel stream: a sealed
                // srand cannot choose the operator's inputs (PSV-1).
                self.rng_reseed(as_int(&args[0])?)?;
                ok!(Value::Unit);
            }
            "random_f64" => {
                want(0)?;
                // 53-bit mantissa → uniform [0.0, 1.0)
                ok!(Value::Float(
                    (self.rng_next()? >> 11) as f64 / 9_007_199_254_740_992.0
                ));
            }
            "random_i64" => {
                want(2)?;
                let (lo, hi) = (as_int(&args[0])?, as_int(&args[1])?);
                // Inverted bounds are a caller error: fail loudly instead of
                // silently returning `lo`, which masquerades as success
                // (BUG_HUNT #27 / I-9 — no silent success on degenerate input).
                if hi < lo {
                    return panic(format!(
                        "random_i64: inverted bounds — lo ({lo}) must be <= hi ({hi}); \
                         the range is [lo, hi). Did you swap the arguments?"
                    ));
                }
                // hi == lo is the empty half-open range [lo, lo); `lo` is the
                // only sensible return and is not an error (a collapsed loop
                // bound can legitimately produce it).
                if hi == lo {
                    ok!(Value::Int(lo));
                }
                // In range by construction: lo + (r mod (hi - lo)) < hi. The
                // sum is formed in i128 so a range wider than i64::MAX does
                // not overflow on the way.
                let range = (hi as i128 - lo as i128) as u128;
                let off = (self.rng_next()? as u128 % range) as i128;
                ok!(Value::Int((lo as i128 + off) as i64));
            }
            "str_pad_start" => {
                want(3)?;
                let s = as_str(&args[0])?;
                let width = as_int(&args[1])?.max(0) as usize;
                let fill = as_str(&args[2])?.chars().next().unwrap_or(' ');
                ok!(Value::Str(Rc::new(if s.len() >= width {
                    s.to_string()
                } else {
                    format!("{}{}", fill.to_string().repeat(width - s.len()), s)
                })));
            }
            "str_pad_end" => {
                want(3)?;
                let s = as_str(&args[0])?;
                let width = as_int(&args[1])?.max(0) as usize;
                let fill = as_str(&args[2])?.chars().next().unwrap_or(' ');
                ok!(Value::Str(Rc::new(if s.len() >= width {
                    s.to_string()
                } else {
                    format!("{}{}", s, fill.to_string().repeat(width - s.len()))
                })));
            }
            "i64_to_str_radix" => {
                want(2)?;
                let n = as_int(&args[0])?;
                let base = as_int(&args[1])?;
                if !(2..=36).contains(&base) {
                    return panic(format!(
                        "i64_to_str_radix: radix must be 2..=36, got {base}"
                    ));
                }
                ok!(Value::Str(Rc::new(i64_to_radix(n, base as u32))));
            }
            "uncertain_new_f64" => {
                want(2)?;
                ok!(make_uncertain(
                    Value::Float(as_float(&args[0])?),
                    as_float(&args[1])?
                ));
            }

            // ── Bit ops ───────────────────────────────────────────────────────
            "bit_and" => {
                want(2)?;
                ok!(Value::Int(as_int(&args[0])? & as_int(&args[1])?));
            }
            "bit_or" => {
                want(2)?;
                ok!(Value::Int(as_int(&args[0])? | as_int(&args[1])?));
            }
            "bit_xor" => {
                want(2)?;
                ok!(Value::Int(as_int(&args[0])? ^ as_int(&args[1])?));
            }
            "bit_not" => {
                want(1)?;
                ok!(Value::Int(!as_int(&args[0])?));
            }
            "shl" => {
                want(2)?;
                ok!(Value::Int(
                    as_int(&args[0])?.wrapping_shl(as_int(&args[1])? as u32)
                ));
            }
            "shr" => {
                want(2)?;
                ok!(Value::Int(
                    as_int(&args[0])?.wrapping_shr(as_int(&args[1])? as u32)
                ));
            }

            // ── String ops ──────────────────────────────────────────────────────
            "str_len" => {
                want(1)?;
                ok!(Value::Int(as_str(&args[0])?.len() as i64));
            }
            "str_concat" | "axon_concat" => {
                want(2)?;
                ok!(Value::Str(Rc::new(format!(
                    "{}{}",
                    as_str(&args[0])?,
                    as_str(&args[1])?
                ))));
            }
            "str_eq" => {
                want(2)?;
                ok!(Value::Bool(as_str(&args[0])? == as_str(&args[1])?));
            }
            "str_cmp" => {
                want(2)?;
                let a = as_str(&args[0])?;
                let b = as_str(&args[1])?;
                // Byte order, matching Rust's `str: Ord`, so the native extern
                // can be a one-liner over the same comparison.
                ok!(Value::Int(match a.cmp(b) {
                    std::cmp::Ordering::Less => -1,
                    std::cmp::Ordering::Equal => 0,
                    std::cmp::Ordering::Greater => 1,
                }));
            }
            "str_contains" => {
                want(2)?;
                ok!(Value::Bool(as_str(&args[0])?.contains(as_str(&args[1])?)));
            }
            "str_starts_with" => {
                want(2)?;
                ok!(Value::Bool(
                    as_str(&args[0])?.starts_with(as_str(&args[1])?)
                ));
            }
            "str_ends_with" => {
                want(2)?;
                ok!(Value::Bool(as_str(&args[0])?.ends_with(as_str(&args[1])?)));
            }
            "str_to_upper" => {
                want(1)?;
                ok!(Value::Str(Rc::new(as_str(&args[0])?.to_uppercase())));
            }
            // R15 resume runtime (v0): suspend, yield `req` to the host, resume
            // with the reply. The worker thread blocks on the reply channel
            // (that IS the suspension); a bare `axon run` (no host) errors.
            "host_await" => {
                want(1)?;
                let req = crate::interp::SendValue::Str(as_str(&args[0])?.to_string());
                match crate::interp::host_await_yield(req) {
                    // EOF (`Ok(None)`) collapses to "" for the simple str form. A
                    // non-str reply (a Value-host returning structured data to the str
                    // form) collapses to its display string — the str form's contract.
                    Ok(reply) => ok!(Value::Str(Rc::new(send_reply_to_string(reply)))),
                    Err(()) => Err(Flow::Panic(
                        "host_await: called outside a suspendable run (no host driver)".into(),
                    )),
                }
            }
            // R15: EOF-aware form — `None` at end-of-input lets a read loop stop
            // instead of spinning on an endless empty reply.
            "host_await_opt" => {
                want(1)?;
                let req = crate::interp::SendValue::Str(as_str(&args[0])?.to_string());
                match crate::interp::host_await_yield(req) {
                    Ok(Some(reply)) => ok!(Value::Some(VBox::new(Value::Str(
                        Rc::new(send_reply_to_string(Some(reply)))
                    )))),
                    Ok(None) => ok!(Value::None),
                    Err(()) => Err(Flow::Panic(
                        "host_await_opt: called outside a suspendable run (no host driver)".into(),
                    )),
                }
            }
            // R15 Slice 2: arbitrary-`Value` payload forms. Deep-clone the request
            // `Value` into an owned `Send` form (`SendValue`) so a dict/struct/enum/
            // tuple/array/closure payload can cross the worker-thread substrate; a
            // `Chan` (identity-shared) payload is refused with a clear error rather
            // than silently losing its sharing. The reply `SendValue` is
            // reconstructed back into a `Value`.
            "host_await_val" => {
                want(1)?;
                let req = crate::interp::SendValue::request(&args[0]).map_err(|e| {
                    Flow::Panic(format!("host_await_val: payload cannot cross a suspend — it contains a channel (Chan) at {}, which is identity-shared mutable state (R15 Slice 2 refuses Chan payloads)",
                    e.path).into())
                })?;
                match req.map_or(Err(()), crate::interp::host_await_yield) {
                    Ok(Some(reply)) => ok!(reply.into_value()),
                    // EOF on the plain (non-opt) form collapses to Unit — there is no
                    // meaningful "any-typed default"; programs that care use `_opt`.
                    Ok(None) => ok!(Value::Unit),
                    Err(()) => Err(Flow::Panic(
                        "host_await_val: called outside a suspendable run (no host driver)".into(),
                    )),
                }
            }
            "host_await_val_opt" => {
                want(1)?;
                let req = crate::interp::SendValue::request(&args[0]).map_err(|e| {
                    Flow::Panic(format!("host_await_val_opt: payload cannot cross a suspend — it contains a channel (Chan) at {}, which is identity-shared mutable state (R15 Slice 2 refuses Chan payloads)",
                    e.path).into())
                })?;
                match req.map_or(Err(()), crate::interp::host_await_yield) {
                    Ok(Some(reply)) => ok!(Value::Some(VBox::new(reply.into_value()))),
                    Ok(None) => ok!(Value::None),
                    Err(()) => Err(Flow::Panic(
                        "host_await_val_opt: called outside a suspendable run (no host driver)"
                            .into(),
                    )),
                }
            }
            "str_to_lower" => {
                want(1)?;
                ok!(Value::Str(Rc::new(as_str(&args[0])?.to_lowercase())));
            }
            "str_trim" => {
                want(1)?;
                ok!(Value::Str(Rc::new(as_str(&args[0])?.trim().to_string())));
            }
            "str_trim_start" => {
                want(1)?;
                ok!(Value::Str(Rc::new(as_str(&args[0])?.trim_start().to_string())));
            }
            "str_trim_end" => {
                want(1)?;
                ok!(Value::Str(Rc::new(as_str(&args[0])?.trim_end().to_string())));
            }
            "str_reverse" => {
                want(1)?;
                ok!(Value::Str(Rc::new(as_str(&args[0])?.chars().rev().collect::<String>())));
            }
            "str_repeat" => {
                want(2)?;
                let s = as_str(&args[0])?;
                let n = as_int(&args[1])?.max(0) as usize;
                // Size the result before allocating: an oversized repeat is an
                // Axon panic, never a Rust `capacity overflow` abort.
                let mut out = String::new();
                let total = s.len().checked_mul(n).filter(|&t| t <= isize::MAX as usize);
                match total {
                    Some(t) if out.try_reserve_exact(t).is_ok() => {}
                    _ => {
                        return panic(format!(
                            "str_repeat: result too large ({n} copies of a {}-byte string)",
                            s.len()
                        ))
                    }
                }
                if !s.is_empty() {
                    for _ in 0..n {
                        out.push_str(s);
                    }
                }
                ok!(Value::Str(Rc::new(out)));
            }
            "str_replace" => {
                want(3)?;
                ok!(Value::Str(
                    Rc::new(as_str(&args[0])?.replace(as_str(&args[1])?, as_str(&args[2])?))
                ));
            }
            "str_index_of" => {
                want(2)?;
                let hay = as_str(&args[0])?;
                let needle = as_str(&args[1])?;
                ok!(Value::Int(hay.find(needle).map(|i| i as i64).unwrap_or(-1)));
            }
            "str_count" => {
                want(2)?;
                ok!(Value::Int(
                    as_str(&args[0])?.matches(as_str(&args[1])?).count() as i64
                ));
            }
            "str_slice" => {
                want(3)?;
                let s = as_str(&args[0])?;
                let start = as_int(&args[1])?.max(0) as usize;
                let end = (as_int(&args[2])?.max(0) as usize).min(s.len());
                let start = start.min(end);
                // R42 §2 / E2200. `s.get(a..b)` is None for a range that splits
                // a character, and this used to `unwrap_or("")` it — turning the
                // card's own taught idiom
                // `str_eq(str_slice(s, i, i + 1), " ")` into `str_eq("", " ")`
                // on any non-ASCII input. A silent wrong answer, refused now.
                // Out-of-RANGE indices are still clamped (that is not an error);
                // only a non-boundary index is.
                if !s.is_char_boundary(start) || !s.is_char_boundary(end) {
                    return panic(format!(
                        "str_slice: E2200 byte range {start}..{end} splits a UTF-8 character \
                         (slice on character boundaries, or use str_char_slice)"
                    ));
                }
                ok!(Value::Str(Rc::new(s[start..end].to_string())));
            }
            "char_at" => {
                want(2)?;
                let s = as_str(&args[0])?;
                let i = as_int(&args[1])?.max(0) as usize;
                ok!(Value::Int(
                    s.as_bytes().get(i).map(|b| *b as i64).unwrap_or(-1)
                ));
            }

            // ── R42 Slice 2: character-indexed access ────────────────────────
            //
            // Every one of these walks `chars()`. That is O(n) rather than O(1)
            // indexing, which is inherent to UTF-8 and not a shortcut: there is
            // no constant-time character index into a variable-width encoding.
            // `str_chars` exists so a caller pays that walk ONCE and then works
            // over an array, instead of paying it per index in a loop.
            "str_chars" => {
                want(1)?;
                let s = as_str(&args[0])?;
                ok!(Value::Array(
                    Rc::new(s.chars().map(|c| Value::Str(Rc::new(c.to_string()))).collect())
                ));
            }
            "str_len_chars" => {
                want(1)?;
                ok!(Value::Int(as_str(&args[0])?.chars().count() as i64));
            }
            "str_char_at" => {
                want(2)?;
                let s = as_str(&args[0])?;
                let i = as_int(&args[1])?;
                if i < 0 {
                    ok!(Value::Str(Rc::new(String::new())));
                }
                ok!(Value::Str(
                    Rc::new(s.chars().nth(i as usize).map(|c| c.to_string()).unwrap_or_default())
                ));
            }
            "str_char_slice" => {
                want(3)?;
                let s = as_str(&args[0])?;
                let n = s.chars().count();
                let lo = (as_int(&args[1])?.max(0) as usize).min(n);
                let hi = (as_int(&args[2])?.max(0) as usize).min(n);
                let hi = hi.max(lo);
                // Character-indexed, so this CANNOT split a character and never
                // raises E2200 — the whole reason it exists beside `str_slice`.
                ok!(Value::Str(Rc::new(s.chars().skip(lo).take(hi - lo).collect::<String>())));
            }
            "char_code" => {
                want(1)?;
                let s = as_str(&args[0])?;
                let mut it = s.chars();
                match (it.next(), it.next()) {
                    (Some(c), None) => ok!(Value::Ok(VBox::new(Value::Int(c as i64)))),
                    (None, _) => ok!(Value::Err(VBox::new(Value::Str(
                        Rc::new("char_code: empty string has no code point".to_string())
                    )))),
                    (Some(_), Some(_)) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(format!(
                        "char_code: expected exactly one character, got {}",
                        s.chars().count()
                    )))))),
                }
            }
            "char_is_digit" | "char_is_alpha" | "char_is_space" => {
                want(1)?;
                let s = as_str(&args[0])?;
                let mut it = s.chars();
                // Exactly one character, or false. An "is this a digit" question
                // about a two-character string has no true answer, and returning
                // true for the first character would be a silent wrong answer.
                let single = match (it.next(), it.next()) {
                    (Some(c), None) => Some(c),
                    _ => None,
                };
                let b = match single {
                    Some(c) => match name {
                        "char_is_digit" => c.is_ascii_digit(),
                        "char_is_alpha" => c.is_alphabetic(),
                        _ => c.is_whitespace(),
                    },
                    None => false,
                };
                ok!(Value::Bool(b));
            }

            "chr" => {
                want(1)?;
                let n = as_int(&args[0])?;
                match u32::try_from(n).ok().and_then(char::from_u32) {
                    Some(c) => ok!(Value::Str(Rc::new(c.to_string()))),
                    None => panic(format!("chr: {n} is not a valid Unicode code point")),
                }
            }

            // ── JSON builtins ────────────────────────────────────────────────────
            "json_parse" => {
                want(1)?;
                let s = as_str(&args[0])?.to_string();
                match serde_json::from_str::<serde_json::Value>(&s) {
                    Ok(_) => ok!(Value::Ok(VBox::new(Value::Str(Rc::new(s))))),
                    Err(e) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(e.to_string()))))),
                }
            }
            "json_stringify" => {
                want(1)?;
                let s = as_str(&args[0])?;
                let mut out = String::with_capacity(s.len() + 2);
                out.push('"');
                for c in s.chars() {
                    match c {
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
                        '\n' => out.push_str("\\n"),
                        '\r' => out.push_str("\\r"),
                        '\t' => out.push_str("\\t"),
                        c if (c as u32) < 0x20 => {
                            out.push_str(&format!("\\u{:04x}", c as u32));
                        }
                        c => out.push(c),
                    }
                }
                out.push('"');
                ok!(Value::Str(Rc::new(out)))
            }
            "json_get_str" => {
                want(2)?;
                let json = as_str(&args[0])?;
                let key = as_str(&args[1])?;
                match serde_json::from_str::<serde_json::Value>(json) {
                    Ok(serde_json::Value::Object(map)) => match map.get(key) {
                        Some(serde_json::Value::String(v)) => {
                            ok!(Value::Ok(VBox::new(Value::Str(Rc::new(v.clone())))))
                        }
                        Some(other) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(format!(
                            "key {key:?} is not a string (found {})",
                            if other.is_null() {
                                "null"
                            } else {
                                "other type"
                            }
                        )))))),
                        None => ok!(Value::Err(VBox::new(Value::Str(Rc::new(format!(
                            "key {key:?} not found"
                        )))))),
                    },
                    Ok(_) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(
                        "json_get_str: input is not a JSON object".to_string()
                    ))))),
                    Err(e) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(e.to_string()))))),
                }
            }
            "json_get_i64" => {
                want(2)?;
                let json = as_str(&args[0])?;
                let key = as_str(&args[1])?;
                match serde_json::from_str::<serde_json::Value>(json) {
                    Ok(serde_json::Value::Object(map)) => match map.get(key) {
                        Some(serde_json::Value::Number(n)) => match n.as_i64() {
                            Some(v) => ok!(Value::Ok(VBox::new(Value::Int(v)))),
                            // "does not fit an i64" and "is not a whole number"
                            // are different problems with different recourse
                            // (there is none for the first; `json_path_f64` is
                            // the answer to the second), so they do not share a
                            // message. The test is on MAGNITUDE, not on
                            // `f < i64::MIN as f64 || f > i64::MAX as f64`:
                            // BOTH bounds are exactly 2^63 in f64, so
                            // 9223372036854775808 and -9223372036854775809 each
                            // compare as in-range and get mislabelled "not an
                            // integer".
                            None => {
                                let out_of_range = n.as_f64().is_some_and(|f| {
                                    f.fract() == 0.0 && f.abs() >= 9_223_372_036_854_775_808.0
                                });
                                ok!(Value::Err(VBox::new(Value::Str(Rc::new(if out_of_range {
                                    format!("key {key:?} is an integer outside the i64 range")
                                } else {
                                    format!("key {key:?} is a number but not an integer")
                                })))))
                            }
                        },
                        Some(_) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(format!(
                            "key {key:?} is not a number"
                        )))))),
                        None => ok!(Value::Err(VBox::new(Value::Str(Rc::new(format!(
                            "key {key:?} not found"
                        )))))),
                    },
                    Ok(_) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(
                        "json_get_i64: input is not a JSON object".to_string()
                    ))))),
                    Err(e) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(e.to_string()))))),
                }
            }
            // ── R42 Slice 3.1: WRITE a JSON document ─────────────────────────
            "json_from_pairs" => {
                want(1)?;
                let pairs = match &args[0] {
                    Value::Array(items) => items.clone(),
                    _ => ok!(Value::Str(Rc::new("{}".to_string()))),
                };
                let mut parts: Vec<String> = Vec::with_capacity(pairs.len());
                for p in pairs.vals().iter() {
                    if let Value::Tuple(kv) = p {
                        let kv = kv.vals();
                        if kv.len() == 2 {
                            let k = match &kv[0] {
                                Value::Str(k) => String::clone(k),
                                other => value_type_tag(other).to_string(),
                            };
                            let v = match &kv[1] {
                                Value::Str(v) => String::clone(v),
                                other => value_type_tag(other).to_string(),
                            };
                            // The KEY is escaped (serde_json does it correctly,
                            // including quotes and control characters); the VALUE
                            // is inserted verbatim because it is documented as
                            // pre-encoded JSON.
                            let ke = serde_json::Value::String(k).to_string();
                            parts.push(format!("{ke}:{v}"));
                        }
                    }
                }
                ok!(Value::Str(Rc::new(format!("{{{}}}", parts.join(",")))));
            }
            "dict_to_json" => {
                want(1)?;
                let d = match &args[0] {
                    Value::Dict(d) => d.clone(),
                    _ => ok!(Value::Err(VBox::new(Value::Str(
                        Rc::new("dict_to_json: not a dict".to_string())
                    )))),
                };
                let map = d.borrow();
                let mut parts: Vec<String> = Vec::with_capacity(map.len());
                for (k, v) in map.iter() {
                    // Only values with a JSON form; anything else is an Err
                    // rather than a silently dropped key.
                    let encoded = match v {
                        Value::Int(n) => n.to_string(),
                        Value::SizedInt { val, .. } => val.to_string(),
                        Value::Float(f) if f.is_finite() => f.to_string(),
                        Value::Float(_) => "null".to_string(),
                        Value::Bool(b) => b.to_string(),
                        Value::Str(sv) => serde_json::Value::String(String::clone(sv)).to_string(),
                        other => ok!(Value::Err(VBox::new(Value::Str(Rc::new(format!(
                            "dict_to_json: value at key {k:?} has no JSON form ({})",
                            value_type_tag(other)
                        )))))),
                    };
                    let ke = serde_json::Value::String(k.clone()).to_string();
                    parts.push(format!("{ke}:{encoded}"));
                }
                ok!(Value::Ok(VBox::new(Value::Str(Rc::new(format!(
                    "{{{}}}",
                    parts.join(",")
                ))))));
            }
            "json_arr_from_i64" | "json_arr_from_f64" | "json_arr_from_str" => {
                want(1)?;
                let items = match &args[0] {
                    Value::Array(items) => items.clone(),
                    _ => ok!(Value::Str(Rc::new("[]".to_string()))),
                };
                let mut parts: Vec<String> = Vec::with_capacity(items.len());
                for it in items.vals().iter() {
                    parts.push(match it {
                        Value::Int(n) => n.to_string(),
                        Value::SizedInt { val, .. } => val.to_string(),
                        // NaN/infinity have no JSON representation; `null` is
                        // what every mainstream encoder emits.
                        Value::Float(f) if f.is_finite() => f.to_string(),
                        Value::Float(_) => "null".to_string(),
                        Value::Bool(b) => b.to_string(),
                        Value::Str(sv) => serde_json::Value::String(String::clone(sv)).to_string(),
                        // A tag, never a Debug rendering: see `value_type_tag`.
                        other => serde_json::Value::String(value_type_tag(other).to_string())
                            .to_string(),
                    });
                }
                ok!(Value::Str(Rc::new(format!("[{}]", parts.join(",")))));
            }

            // ── R42 Slice 3: reach INTO a JSON document ──────────────────────
            //
            // Sub-documents are returned as JSON STRINGS, so these compose with
            // the five json_* functions that already existed instead of needing
            // a new `Json` value type (which would want checker, infer, codegen
            // and `value_as_literal` arms for a surface that is already
            // string-shaped).
            "json_len" => {
                want(1)?;
                let src = as_str(&args[0])?.to_string();
                let root = match json_root(&src, "json_len") {
                    Ok(v) => v,
                    Err(e) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(e))))),
                };
                match &root {
                    serde_json::Value::Array(a) => ok!(Value::Ok(VBox::new(Value::Int(a.len() as i64)))),
                    serde_json::Value::Object(m) => ok!(Value::Ok(VBox::new(Value::Int(m.len() as i64)))),
                    _ => ok!(Value::Err(VBox::new(Value::Str(
                        Rc::new("json_len: E2202 not an array or object".to_string())
                    )))),
                }
            }
            "json_at" => {
                want(2)?;
                let src = as_str(&args[0])?.to_string();
                let i = as_int(&args[1])?;
                let root = match json_root(&src, "json_at") {
                    Ok(v) => v,
                    Err(e) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(e))))),
                };
                match &root {
                    serde_json::Value::Array(a) => {
                        if i < 0 || i as usize >= a.len() {
                            ok!(Value::Err(VBox::new(Value::Str(Rc::new(format!(
                                "json_at: index {i} out of bounds (len {})",
                                a.len()
                            ))))))
                        }
                        ok!(Value::Ok(VBox::new(Value::Str(Rc::new(a[i as usize].to_string())))))
                    }
                    _ => ok!(Value::Err(VBox::new(Value::Str(
                        Rc::new("json_at: E2202 not an array".to_string())
                    )))),
                }
            }
            "json_keys" => {
                want(1)?;
                let src = as_str(&args[0])?.to_string();
                let root = match json_root(&src, "json_keys") {
                    Ok(v) => v,
                    Err(e) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(e))))),
                };
                match &root {
                    serde_json::Value::Object(m) => ok!(Value::Ok(VBox::new(Value::Array(
                        Rc::new(m.keys().map(|k| Value::Str(Rc::new(k.clone()))).collect())
                    )))),
                    _ => ok!(Value::Err(VBox::new(Value::Str(
                        Rc::new("json_keys: E2202 not an object".to_string())
                    )))),
                }
            }
            "json_get_json" | "json_path_json" => {
                want(2)?;
                let src = as_str(&args[0])?.to_string();
                let sel = as_str(&args[1])?.to_string();
                let root = match json_root(&src, name) {
                    Ok(v) => v,
                    Err(e) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(e))))),
                };
                // `json_get_json` takes a single top-level KEY, so a key
                // containing a dot must not be split; `json_path_json` takes a
                // dot PATH. Same lookup otherwise.
                let found = if name == "json_get_json" {
                    match &root {
                        serde_json::Value::Object(m) => m
                            .get(&sel)
                            .ok_or_else(|| format!("json_get_json: key {sel:?} not found")),
                        _ => Err("json_get_json: E2202 not an object".to_string()),
                    }
                } else {
                    json_walk(&root, &sel, "json_path_json")
                };
                match found {
                    Ok(v) => ok!(Value::Ok(VBox::new(Value::Str(Rc::new(v.to_string()))))),
                    Err(e) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(e))))),
                }
            }
            "json_path_i64" | "json_path_f64" => {
                want(2)?;
                let src = as_str(&args[0])?.to_string();
                let path = as_str(&args[1])?.to_string();
                let root = match json_root(&src, name) {
                    Ok(v) => v,
                    Err(e) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(e))))),
                };
                let leaf = match json_walk(&root, &path, name) {
                    Ok(v) => v,
                    Err(e) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(e))))),
                };
                if name == "json_path_i64" {
                    match leaf.as_i64() {
                        Some(n) => ok!(Value::Ok(VBox::new(Value::Int(n)))),
                        // THREE different failures used to share one message —
                        // a string leaf, a fractional number, and an integer too
                        // big for an i64 all read "is not an integer", which is
                        // false for the third and unhelpful for the first. They
                        // have different recourse (fix the document / use
                        // `json_path_f64` / none), so they say different things.
                        //
                        // The out-of-range test is on MAGNITUDE. The obvious
                        // `f > i64::MAX as f64` catches nothing: i64::MAX rounds
                        // UP to exactly 2^63 in f64, so 9223372036854775808
                        // compares as in-range and gets mislabelled.
                        None => {
                            let why = match leaf.as_f64() {
                                Some(f) if f.fract() == 0.0
                                    && f.abs() >= 9_223_372_036_854_775_808.0 =>
                                {
                                    "is an integer outside the i64 range"
                                }
                                Some(_) => "is a number but not an integer",
                                None => "is not a number",
                            };
                            ok!(Value::Err(VBox::new(Value::Str(Rc::new(format!(
                                "json_path_i64: E2202 leaf at {path:?} {why}"
                            ))))))
                        }
                    }
                } else {
                    // JSON does not distinguish 4 from 4.0, so an integer leaf
                    // widens rather than erroring.
                    match leaf.as_f64() {
                        Some(f) => ok!(Value::Ok(VBox::new(Value::Float(f)))),
                        None => ok!(Value::Err(VBox::new(Value::Str(Rc::new(format!(
                            "json_path_f64: E2202 leaf at {path:?} is not a number"
                        )))))),
                    }
                }
            }
            "json_arr_i64" | "json_arr_f64" | "json_arr_str" => {
                want(1)?;
                let src = as_str(&args[0])?.to_string();
                let root = match json_root(&src, name) {
                    Ok(v) => v,
                    Err(e) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(e))))),
                };
                let arr = match &root {
                    serde_json::Value::Array(a) => a,
                    _ => ok!(Value::Err(VBox::new(Value::Str(Rc::new(format!(
                        "{name}: E2202 not an array"
                    )))))),
                };
                // Parses the document ONCE — the whole point of these versus
                // `json_at` in a loop, which re-parses per element (O(n^2)).
                let mut out = Vec::with_capacity(arr.len());
                for (i, el) in arr.iter().enumerate() {
                    let v = match name {
                        "json_arr_i64" => el.as_i64().map(Value::Int),
                        "json_arr_f64" => el.as_f64().map(Value::Float),
                        _ => el.as_str().map(|s| Value::Str(Rc::new(s.to_string()))),
                    };
                    match v {
                        Some(v) => out.push(v),
                        // Fail the whole call rather than skipping or defaulting
                        // the bad element: a silently shorter array is the class
                        // of wrong answer R42 exists to remove.
                        None => ok!(Value::Err(VBox::new(Value::Str(Rc::new(format!(
                            "{name}: E2202 element {i} has the wrong type"
                        )))))),
                    }
                }
                ok!(Value::Ok(VBox::new(Value::Array(Rc::new(out.into())))));
            }

            "json_path_str" => {
                want(2)?;
                let json_str = as_str(&args[0])?.to_string();
                let path = as_str(&args[1])?.to_string();
                let root = match serde_json::from_str::<serde_json::Value>(&json_str) {
                    Ok(v) => v,
                    Err(e) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(e.to_string()))))),
                };
                match json_walk(&root, &path, "json_path_str") {
                    Err(e) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(e))))),
                    Ok(serde_json::Value::String(sv)) => {
                        ok!(Value::Ok(VBox::new(Value::Str(Rc::new(sv.clone())))))
                    }
                    Ok(other) => ok!(Value::Err(VBox::new(Value::Str(Rc::new(format!(
                        "json_path_str: leaf is not a string (found {})",
                        if other.is_null() { "null" } else { "other type" }
                    )))))),
                }
            }

            // ── Assertions ──────────────────────────────────────────────────────
            "assert" => {
                want(1)?;
                if !as_bool(&args[0])? {
                    return Err(Flow::Panic("assertion failed".into()));
                }
                ok!(Value::Unit);
            }
            "assert_eq" => {
                want(2)?;
                let (a, b) = (as_int(&args[0])?, as_int(&args[1])?);
                if a != b {
                    return Err(Flow::Panic(format!("assertion failed: {a} != {b}").into()));
                }
                ok!(Value::Unit);
            }
            "assert_eq_str" => {
                want(2)?;
                let (a, b) = (as_str(&args[0])?, as_str(&args[1])?);
                if a != b {
                    return Err(Flow::Panic(format!("assertion failed: {a:?} != {b:?}").into()));
                }
                ok!(Value::Unit);
            }
            "assert_eq_f64" => {
                want(2)?;
                let (a, b) = (as_float(&args[0])?, as_float(&args[1])?);
                // Exact IEEE equality, as natively (OEQ) and as documented
                // (checker-soundness-2 CS2-2): NaN never equals, `inf == inf`.
                // A tolerance hidden inside an "eq" assertion was a different
                // contract from native's; write `assert(abs_f64(a - b) <= eps)`.
                if !(a == b) {
                    return Err(Flow::Panic(format!("assertion failed: {a} != {b}").into()));
                }
                ok!(Value::Unit);
            }
            "assert_err" => {
                want(1)?;
                if as_bool(&args[0])? {
                    return Err(Flow::Panic("assert_err: expected Err, got Ok".into()));
                }
                ok!(Value::Unit);
            }

            // ── Environment / time / process ──────────────────────────────────
            "env_var" => {
                want(1)?;
                let key = as_str(&args[0])?.to_string();
                ok!(match crate::host::with_host(|h| h.env_var(&key)) {
                    Some(v) => Value::Ok(VBox::new(Value::Str(Rc::new(v)))),
                    None => Value::Err(VBox::new(Value::Str(Rc::new("not set".to_string())))),
                });
            }
            "now_ms" => {
                want(0)?;
                ok!(Value::Int(program_now_ms()));
            }
            "now_ns" => {
                want(0)?;
                ok!(Value::Int(program_now_ns()));
            }
            "sleep_ms" => {
                want(1)?;
                let ms = as_int(&args[0])?.max(0) as u64;
                // Under a virtual clock, advance the timeline instead of really
                // sleeping: the program still observes `ms` elapsed, and a replay
                // of a run that slept for ten seconds is instant.
                if crate::clock::advance(ms as i64) {
                    ok!(Value::Unit);
                }
                crate::host::with_host(|h| h.sleep_ms(ms));
                ok!(Value::Unit);
            }
            "exit" => {
                want(1)?;
                Err(Flow::Exit(as_int(&args[0])? as i32))
            }

            // ── R24 TEE: confidential-computing boundary ────────────────────
            // The compile-time guarantee (a Secret may only be unsealed in an
            // `@[enclave]` fn) is the E1810 checker rule. These runtime arms make
            // the workload EXECUTABLE so the gramine-direct simulation can run it.
            // `tee_seal`/`tee_unseal` are the identity on the payload (the value
            // story is the Secret lattice + the enclave type rule, not encryption);
            // `tee_in_enclave` reads the AXON_TEE_ENCLAVE=1 signal the manifest
            // sets; `tee_attest_measurement` returns the SIMULATED launch
            // measurement (a real hardware quote is produced only remotely).
            "tee_seal" => {
                want(2)?;
                // Seal is unrestricted; payload passes through (level is the
                // lattice tag, carried by the Secret value type in userland).
                ok!(Value::Int(as_int(&args[0])?));
            }
            "tee_unseal" => {
                want(2)?;
                // Declassify: only reachable from an `@[enclave]` fn (E1810 guards
                // every other call site at check time), so by the time we get here
                // we are in-enclave. Return the cleartext payload.
                ok!(Value::Int(as_int(&args[0])?));
            }
            "tee_in_enclave" => {
                want(0)?;
                let inside = crate::host::with_host(|h| h.env_var("AXON_TEE_ENCLAVE"))
                    .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                    .unwrap_or(false);
                ok!(Value::Bool(inside));
            }
            "tee_attest_measurement" => {
                want(0)?;
                let m = crate::host::with_host(|h| h.env_var("AXON_TEE_MEASUREMENT"))
                    .unwrap_or_else(|| {
                        // SIMULATED measurement — clearly marked as not a real,
                        // hardware-rooted quote. A genuine quote comes from tee.yml
                        // on confidential hardware.
                        "SIMULATED-MEASUREMENT-no-tee-hardware".to_string()
                    });
                ok!(Value::Str(Rc::new(m)));
            }

            // ── ASI: numeric conversions ────────────────────────────────────
            "f64_to_i64" => {
                want(1)?;
                ok!(Value::Int(as_float(&args[0])? as i64));
            }
            "i64_to_f64" => {
                want(1)?;
                ok!(Value::Float(as_int(&args[0])? as f64));
            }

            // ── ASI: Uncertain<T> construction ──────────────────────────────
            // Represented as a struct `Uncertain { value, confidence }`, so
            // `.value` / `.confidence` field access works directly.
            "uncertain_new" => {
                want(2)?;
                ok!(make_uncertain(
                    Value::Int(as_int(&args[0])?),
                    as_float(&args[1])?
                ));
            }
            // The `dyn` constructors differ from `uncertain_new`/`uncertain_new_f64`
            // ONLY in provenance: codegen stamps `source_tag = 2` (Runtime), and
            // `source_tag` is a readable field, so the interpreter must stamp 2 too.
            "uncertain_dyn_i64" => {
                want(2)?;
                ok!(make_uncertain_tagged(
                    Value::Int(as_int(&args[0])?),
                    as_float(&args[1])?,
                    SRC_TAG_RUNTIME
                ));
            }
            "uncertain_dyn_f64" => {
                want(2)?;
                ok!(make_uncertain_tagged(
                    Value::Float(as_float(&args[0])?),
                    as_float(&args[1])?,
                    SRC_TAG_RUNTIME
                ));
            }
            "uncertain_deterministic" => {
                want(1)?;
                ok!(make_uncertain(Value::Int(as_int(&args[0])?), 1.0));
            }

            // ── Wave F8: RSI Control-Plane Builtins ─────────────────────────────────
            "rsi_route_uncertain" => {
                want(4)?;
                let confidence = as_float(&args[0])?;
                let ece = as_float(&args[1])?;
                let min_conf = as_float(&args[2])?;
                let max_ece = as_float(&args[3])?;
                let route = if confidence.is_finite() && ece.is_finite() && min_conf.is_finite() && max_ece.is_finite() {
                    if confidence >= min_conf && ece <= max_ece { "local" } else { "escalate" }
                } else {
                    "escalate"
                };
                ok!(Value::Str(Rc::new(route.to_string())));
            }
            "adaptive_checkpoint_save" => {
                want(2)?;
                let tag = as_str(&args[0])?.to_string();
                let state = as_str(&args[1])?.to_string();
                self.adaptive_checkpoints.borrow_mut().insert(tag.clone(), state);
                ok!(Value::Str(Rc::new(tag)));
            }
            "adaptive_checkpoint_restore" => {
                want(1)?;
                let tag = as_str(&args[0])?;
                let result = self.adaptive_checkpoints.borrow().get(tag).cloned();
                ok!(match result {
                    Some(s) => Value::Some(VBox::new(Value::Str(Rc::new(s)))),
                    None => Value::None,
                });
            }
            "metal_verify_source" => {
                want(1)?;
                let src = as_str(&args[0])?;
                #[cfg(feature = "metal-jit")]
                {
                    match axon_metal::parse::parse_metal_source("axon_builtin", src) {
                        Ok(module) => {
                            let report = axon_metal::verify::verify_module(&module, None, false);
                            let json = serde_json::to_string(&report)
                                .unwrap_or_else(|_| {
                                    String::from("{\"ok\":false,\"error\":\"serialize_failed\"}")
                                });
                            ok!(Value::Str(Rc::new(json)));
                        }
                        Err(e) => {
                            let err_json = serde_json::json!({"ok": false, "error": e.to_string()}).to_string();
                            ok!(Value::Str(Rc::new(err_json)));
                        }
                    }
                }
                #[cfg(not(feature = "metal-jit"))]
                {
                    let _ = src;
                    ok!(Value::Str(Rc::new(
                        String::from("{\"ok\":false,\"error\":\"metal-jit feature not enabled\"}")
                    )));
                }
            }
            "metal_smt_equiv" => {
                want(2)?;
                let ref_src = as_str(&args[0])?;
                let cand_src = as_str(&args[1])?;
                #[cfg(feature = "metal-jit")]
                {
                    let equiv = match (
                        axon_metal::parse::parse_metal_source("ref", ref_src),
                        axon_metal::parse::parse_metal_source("cand", cand_src)
                    ) {
                        (Ok(m_ref), Ok(m_cand)) if !m_ref.kernels.is_empty() && !m_cand.kernels.is_empty() => {
                            axon_metal::smt::prove_bv64_equivalence_pure(&m_ref.kernels[0], &m_cand.kernels[0]).unwrap_or(false)
                        }
                        _ => false,
                    };
                    ok!(Value::Bool(equiv));
                }
                #[cfg(not(feature = "metal-jit"))]
                {
                    let _ = (ref_src, cand_src);
                    ok!(Value::Bool(false));
                }
            }
            "tensor_dot_f64" => {
                want(2)?;
                let a = match &args[0] {
                    Value::Array(arr) => arr.vals(),
                    other => {
                        return panic(format!(
                            "tensor_dot_f64: arg 0 must be array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let b = match &args[1] {
                    Value::Array(arr) => arr.vals(),
                    other => {
                        return panic(format!(
                            "tensor_dot_f64: arg 1 must be array, got {}",
                            other.type_name()
                        ))
                    }
                };
                if a.len() != b.len() {
                    return panic(format!(
                        "tensor_dot_f64: length mismatch ({} != {})",
                        a.len(),
                        b.len()
                    ));
                }
                let to_f64 = |v: &Value| -> Result<f64, Flow> {
                    match v {
                        Value::Float(f) => Ok(*f),
                        Value::Int(i) => Ok(*i as f64),
                        other => Err(Flow::Panic(
                            format!(
                                "tensor_dot_f64: element must be numeric, got {}",
                                other.type_name()
                            )
                            .into(),
                        )),
                    }
                };
                let n = a.len();
                let mut s0 = 0.0_f64;
                let mut s1 = 0.0_f64;
                let mut s2 = 0.0_f64;
                let mut s3 = 0.0_f64;
                let mut i = 0usize;
                while i + 4 <= n {
                    s0 += to_f64(&a[i])? * to_f64(&b[i])?;
                    s1 += to_f64(&a[i + 1])? * to_f64(&b[i + 1])?;
                    s2 += to_f64(&a[i + 2])? * to_f64(&b[i + 2])?;
                    s3 += to_f64(&a[i + 3])? * to_f64(&b[i + 3])?;
                    i += 4;
                }
                let mut sum = (s0 + s1) + (s2 + s3);
                while i < n {
                    sum += to_f64(&a[i])? * to_f64(&b[i])?;
                    i += 1;
                }
                ok!(Value::Float(sum));
            }
            "os_axond_rpc" => {
                want(3)?;
                let sock_path = as_str(&args[0])?;
                let method = as_str(&args[1])?;
                let params_raw = as_str(&args[2])?.trim();
                let params_raw = if params_raw.is_empty() { "{}" } else { params_raw };
                let escape_json = |s: &str| -> String {
                    let mut out = String::with_capacity(s.len());
                    for c in s.chars() {
                        match c {
                            '"' => out.push_str("\\\""),
                            '\\' => out.push_str("\\\\"),
                            '\n' => out.push_str("\\n"),
                            '\r' => out.push_str("\\r"),
                            '\t' => out.push_str("\\t"),
                            c if (c as u32) < 0x20 => {
                                out.push_str(&format!("\\u{:04x}", c as u32));
                            }
                            c => out.push(c),
                        }
                    }
                    out
                };
                if !(params_raw.starts_with('{') && params_raw.ends_with('}')) {
                    ok!(Value::Str(Rc::new(String::from(
                        "{\"ok\":false,\"error\":\"params_json must be a JSON object\"}"
                    ))));
                } else {
                    #[cfg(unix)]
                    {
                        use std::io::{Read, Write};
                        use std::os::unix::net::UnixStream;
                        use std::time::Duration;
                        const MAX_RPC_FRAME: usize = 4 * 1024 * 1024;
                        let payload = format!(
                            "{{\"schema\":\"axon.os.rpc/1\",\"id\":1,\"method\":\"{}\",\"params\":{}}}",
                            escape_json(method),
                            params_raw
                        );
                        let res: Result<String, String> = (|| {
                            let mut stream = UnixStream::connect(sock_path)
                                .map_err(|e| format!("connect failed: {e}"))?;
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                            let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                            let bytes = payload.as_bytes();
                            let len_u32: u32 = bytes
                                .len()
                                .try_into()
                                .map_err(|_| String::from("request too large"))?;
                            stream
                                .write_all(&len_u32.to_be_bytes())
                                .and_then(|_| stream.write_all(bytes))
                                .map_err(|e| format!("write failed: {e}"))?;
                            let mut len_buf = [0u8; 4];
                            stream
                                .read_exact(&mut len_buf)
                                .map_err(|e| format!("read header failed: {e}"))?;
                            let rlen = u32::from_be_bytes(len_buf) as usize;
                            if rlen > MAX_RPC_FRAME {
                                return Err(format!("response frame {rlen} exceeds cap"));
                            }
                            let mut buf = vec![0u8; rlen];
                            stream
                                .read_exact(&mut buf)
                                .map_err(|e| format!("read body failed: {e}"))?;
                            String::from_utf8(buf)
                                .map_err(|e| format!("invalid utf-8 response: {e}"))
                        })();
                        match res {
                            Ok(s) => ok!(Value::Str(Rc::new(s))),
                            Err(e) => ok!(Value::Str(Rc::new(format!(
                                "{{\"ok\":false,\"error\":\"{}\"}}",
                                escape_json(&e)
                            )))),
                        }
                    }
                    #[cfg(not(unix))]
                    {
                        let _ = (sock_path, method, params_raw, escape_json);
                        ok!(Value::Str(Rc::new(String::from(
                            "{\"ok\":false,\"error\":\"os_axond_rpc requires unix\"}"
                        ))));
                    }
                }
            }
            "uncertain_confidence" => {
                // Compile-time confidence hint; no runtime effect.
                ok!(Value::Unit);
            }

            // ── ASI: Temporal<T> ────────────────────────────────────────────
            // Represented as `Temporal { value, horizon_ms, decay, created_ms }`.
            "temporal_now" => {
                want(0)?;
                ok!(Value::Int(program_now_ms()));
            }
            "temporal_new" => {
                want(3)?;
                ok!(make_temporal(
                    Value::Int(as_int(&args[0])?),
                    1.0, // confidence starts full at creation; decays via temporal_at
                    as_int(&args[1])?,
                    as_float(&args[2])?,
                    program_now_ms(),
                ));
            }
            "temporal_at" => {
                want(2)?;
                match &args[0] {
                    Value::Struct(s) => {
                        let fields = &s.fields;
                        let value = fields.named("value").cloned().unwrap_or(Value::Int(0));
                        let confidence = fields
                            .named("confidence")
                            .and_then(as_float_opt)
                            .unwrap_or(1.0);
                        let horizon = fields.named("horizon_ms").and_then(as_int_opt).unwrap_or(0);
                        let decay = fields.named("decay").and_then(as_float_opt).unwrap_or(0.0);
                        let created = fields.named("created_ms").and_then(as_int_opt).unwrap_or(0);
                        let offset = as_int(&args[1])?;
                        // PRD §"Temporal": project forward by `offset` ms, DECAYING
                        // confidence as `c * (1 - decay)^(offset_ms / 86_400_000)`
                        // (decay is per-day; a negative/zero offset leaves it
                        // unchanged). This is the time-awareness the type exists
                        // to make explicit — knowledge degrades as time passes.
                        let days = offset as f64 / 86_400_000.0;
                        let new_conf = if days > 0.0 {
                            confidence * (1.0 - decay).max(0.0).powf(days)
                        } else {
                            confidence
                        };
                        ok!(make_temporal(
                            value,
                            new_conf,
                            horizon,
                            decay,
                            created + offset
                        ));
                    }
                    _ => panic("temporal_at: expected a Temporal value"),
                }
            }
            // Read the present confidence of a Temporal value (PRD `rev.confidence`).
            "temporal_confidence" => {
                want(1)?;
                match &args[0] {
                    Value::Struct(s) => {
                        ok!(Value::Float(
                            s.fields
                                .named("confidence")
                                .and_then(as_float_opt)
                                .unwrap_or(1.0)
                        ));
                    }
                    _ => panic("temporal_confidence: expected a Temporal value"),
                }
            }
            "temporal_is_valid" => {
                want(1)?;
                match &args[0] {
                    Value::Struct(s) => {
                        let horizon = s.fields.named("horizon_ms").and_then(as_int_opt).unwrap_or(0);
                        let created = s.fields.named("created_ms").and_then(as_int_opt).unwrap_or(0);
                        ok!(Value::Bool(program_now_ms() <= created + horizon));
                    }
                    _ => panic("temporal_is_valid: expected a Temporal value"),
                }
            }

            // ── ASI: goal-directed optimization ─────────────────────────────
            // Live hill-climb over an `@[adaptive] fn(i64) -> i64`, else a
            // retrospective best-observed lookup (mirrors axon-rt's goal.rs).
            "goal_run" => {
                want(3)?;
                let name = as_str(&args[0])?.to_string();
                let target = as_float(&args[1])?;
                let max_evals = as_int(&args[2])?;
                ok!(Value::Float(self.run_goal(&name, target, max_evals)?));
            }

            // Constrained search (pillar 3, `subject_to`): hill-climb the
            // @[adaptive] `metric` toward `target`, but only over candidates the
            // boolean `constraint` fn ACCEPTS. The constraint shares the metric's
            // parameter list; an infeasible candidate is scored maximally-distant
            // so the optimizer rejects it (a hard gate, not a soft penalty baked
            // into the metric). The constraint runs as a plain call, so it never
            // pollutes the score trajectory. If every candidate is infeasible the
            // result is the INFEASIBLE_SCORE sentinel.
            "goal_run_constrained" => {
                want(4)?;
                let name = as_str(&args[0])?.to_string();
                let constraint = as_str(&args[1])?.to_string();
                let target = as_float(&args[2])?;
                let max_evals = as_int(&args[3])?;
                // Fail loudly if the constraint names no defined fn — silently
                // ignoring it would defeat the whole point (the caller believes
                // the search is constrained when it is not).
                // A sealed caller sees only its own fns (veto builtins.rs:3983).
                let visible = match self.fns.get(constraint.as_str()) {
                    Some(f) => {
                        !(self.seal.active && self.frame_sealed.get()) || self.fn_is_sealed(f)
                    }
                    None => false,
                };
                if !visible {
                    return self.no_such_fn(
                        &constraint,
                        format!("goal_run_constrained: constraint fn `{constraint}` is not defined"),
                    );
                }
                *self.k().goal_constraint.borrow_mut() = Some(constraint);
                let result = self.run_goal(&name, target, max_evals);
                // Clear BEFORE propagating so a metric error can't leave a stale
                // constraint armed for the next goal_run.
                *self.k().goal_constraint.borrow_mut() = None;
                ok!(Value::Float(result?));
            }

            // Categorical search: the @[adaptive] metric's single i64 arg is a
            // CHOICE INDEX in [0, n_choices). No ordinal assumption (unlike the
            // hill-climbers) — exhaustive when the budget covers the set, else a
            // random sample. For unordered options (prompt templates, models).
            "goal_run_categorical" => {
                want(4)?;
                let name = as_str(&args[0])?.to_string();
                let n_choices = as_int(&args[1])?;
                let target = as_float(&args[2])?;
                let max_evals = as_int(&args[3])?;
                ok!(Value::Float(self.run_goal_categorical(
                    &name, n_choices, target, max_evals
                )?));
            }

            // Random-search strategy. Baseline against the hill-climb
            // path; useful for multi-modal objectives where the
            // gradient gets stuck in a local optimum.
            "goal_run_random" => {
                want(5)?;
                let name = as_str(&args[0])?.to_string();
                let target = as_float(&args[1])?;
                let n_samples = as_int(&args[2])?;
                let lo = as_int(&args[3])?;
                let hi = as_int(&args[4])?;
                ok!(Value::Float(
                    self.run_goal_random(&name, target, n_samples, lo, hi)?
                ));
            }

            // Multi-start hill climb. Random restarts + local refinement —
            // the standard recipe for escaping local optima while keeping
            // gradient-style convergence once a basin is found.
            "goal_run_multistart" => {
                want(6)?;
                let name = as_str(&args[0])?.to_string();
                let target = as_float(&args[1])?;
                let n_starts = as_int(&args[2])?;
                let evals_per_start = as_int(&args[3])?;
                let lo = as_int(&args[4])?;
                let hi = as_int(&args[5])?;
                ok!(Value::Float(self.run_goal_multistart(
                    &name,
                    target,
                    n_starts,
                    evals_per_start,
                    lo,
                    hi
                )?));
            }

            // Warm-start variant: seeds the optimizer at the best prior
            // probe from in-memory provenance, rather than starting at the
            // origin. Pair with a previous goal_run / goal_clear pattern
            // to do iterative refinement: each call resumes where the last
            // left off. Falls through to a fresh run when the fn has no
            // prior provenance entry, so it's safe to call cold.
            "goal_continue" => {
                want(3)?;
                let name = as_str(&args[0])?.to_string();
                let target = as_float(&args[1])?;
                let max_evals = as_int(&args[2])?;
                ok!(Value::Float(self.run_goal_warm(&name, target, max_evals)?));
            }

            // Read back the best-scoring leading-i64 input observed for an
            // `@[adaptive]` fn. Pairs with `goal_run` — the optimizer logs
            // (input, score) on every call, so a follow-up call can
            // introspect "what probe got us closest to target?". For
            // multi-arg fns this returns the FIRST dim; use
            // `goal_best_inputs` to read the full tuple. Returns 0 when
            // the fn was never called or has no i64 leading param.
            "goal_best_input" => {
                want(2)?;
                let name = as_str(&args[0])?.to_string();
                let target = as_float(&args[1])?;
                ok!(Value::Int(self.best_input(&name, target)));
            }

            // All i64 input dims that produced the best score, as a slice.
            // The multi-arg companion to `goal_best_input`: for an
            // `@[adaptive] fn(x: i64, y: i64) -> i64` it returns `[x*, y*]`.
            // Empty slice when the fn was never called.
            "goal_best_inputs" => {
                want(2)?;
                let name = as_str(&args[0])?.to_string();
                let target = as_float(&args[1])?;
                ok!(self.best_inputs(&name, target));
            }

            // f64-flavored counterpart: returns the f64-prefix input tuple
            // of the best-scoring entry. Pairs with the f64 hill climb for
            // continuous-domain `@[adaptive] fn(f64, …) -> f64` searches.
            "goal_best_inputs_f64" => {
                want(2)?;
                let name = as_str(&args[0])?.to_string();
                let target = as_float(&args[1])?;
                ok!(self.best_inputs_f64(&name, target));
            }

            // Read the best observed score WITHOUT running another
            // optimization. Equivalent to `goal_run(name, target, 0)`
            // but doesn't mutate provenance — purely a query against
            // what's already been recorded. The right primitive for
            // "how am I doing?" checkpoints between rounds.
            "goal_best_score" => {
                want(2)?;
                let name = as_str(&args[0])?.to_string();
                let target = as_float(&args[1])?;
                ok!(Value::Float(self.best_observed(&name, target, 0)));
            }

            // Number of provenance entries recorded for an @[adaptive] fn.
            // Equivalent to `len(goal_history(name))` but O(1) — avoids
            // materializing the trace just to count it. Useful for budget
            // gates: `if goal_count("score") > 1000 { stop }`.
            "goal_count" => {
                want(1)?;
                let name = as_str(&args[0])?.to_string();
                let n = self
                    .k().provenance
                    .borrow()
                    .get(&name)
                    .map(|v| v.len())
                    .unwrap_or(0);
                ok!(Value::Int(n as i64));
            }

            // `ai_cost_spent() -> i64` — Phase-7 cost_meter / F4: the cumulative
            // AI spend so far this run, in integer micro-dollars (µ$). Every
            // dispatched `ai_complete` (mock or live) adds its per-token cost
            // (`tier.cost_micro(est_tokens)`); a fallback (no model reached)
            // adds nothing. This is the kernel cost meter that the userland
            // `llm_gateway.ax` modeled — a program can read its real spend and
            // gate on a cost budget, distinct from R3c's per-call-count budget.
            "ai_cost_spent" => {
                want(0)?;
                ok!(Value::Int(self.ai_cost_micro.get()));
            }

            // ── Phase 7 (R12 Slice 1): principal_authority kernel registry ──────
            // The KERNEL enforces R11 attenuation: a child can never hold a cap
            // the parent lacks, and budget is carved from the parent, not
            // conjured. Handles are plain i64 indices into the live registry.
            // Observable semantics are byte-identical to the userland oracle
            // (`examples/stdlib/principal_mint.ax`) — I-2.

            // `principal_root(name, net, fs_write, exec, budget) -> i64` —
            // register a ROOT authority; returns its handle.
            "principal_root" => {
                want(5)?;
                let name = as_str(&args[0])?.to_string();
                let net = as_bool(&args[1])?;
                let fs_write = as_bool(&args[2])?;
                let exec = as_bool(&args[3])?;
                let budget = as_int(&args[4])?;
                let h = self
                    .k().principals
                    .borrow_mut()
                    .root(name, net, fs_write, exec, budget);
                ok!(Value::Int(h));
            }

            // `principal_mint(parent, name, net, fs_write, exec, grant) -> i64` —
            // mint an attenuated child; returns its handle, or panics E1601 if the
            // parent handle is unknown (a defense-in-depth guard — the registry
            // makes escalation structurally impossible, so a valid parent always
            // yields a clamped child).
            "principal_mint" => {
                want(6)?;
                let parent = as_int(&args[0])?;
                let name = as_str(&args[1])?.to_string();
                let net = as_bool(&args[2])?;
                let fs_write = as_bool(&args[3])?;
                let exec = as_bool(&args[4])?;
                let grant = as_int(&args[5])?;
                // T42: no `parent < 0` pre-check. A handle is now an unguessable
                // token drawn from the full i64 range, so a NEGATIVE value is a
                // perfectly ordinary valid handle. Validity is decided by one
                // thing only — whether the registry issued this exact token —
                // which is also what makes a forged handle inert.
                match self.k().principals.borrow_mut().mint(
                    parent,
                    name,
                    net,
                    fs_write,
                    exec,
                    grant,
                ) {
                    Some(h) => ok!(Value::Int(h)),
                    None => panic(format!(
                        "[E1601] principal_mint: unknown parent handle {parent} \
                         (no such principal in the kernel registry)"
                    )),
                }
            }

            // `principal_holds(handle, cap) -> bool` — does the principal hold the
            // named capability ("net"/"fs_write"/"exec")? Unknown name/handle → false.
            "principal_holds" => {
                want(2)?;
                let h = as_int(&args[0])?;
                let cap = as_str(&args[1])?.to_string();
                let held = self
                    .k().principals
                    .borrow()
                    .get(h)
                    .map(|p| p.holds(&cap))
                    .unwrap_or(false);
                ok!(Value::Bool(held));
            }

            // `principal_budget_remaining(handle) -> i64` — the principal's
            // remaining budget (0 if unknown / exhausted).
            "principal_budget_remaining" => {
                want(1)?;
                let h = as_int(&args[0])?;
                let rem = self.k().principals.borrow().budget_remaining(h);
                ok!(Value::Int(rem));
            }

            // `principal_spend(handle, amount) -> i64` — debit the principal's own
            // budget; returns the new remaining. Caps untouched.
            "principal_spend" => {
                want(2)?;
                let h = as_int(&args[0])?;
                let amount = as_int(&args[1])?;
                let rem = self.k().principals.borrow_mut().spend(h, amount);
                ok!(Value::Int(rem));
            }

            // `principal_authorize(handle, needs_net, needs_fs_write, needs_exec)
            // -> bool` — action gate: holds every needed cap AND not exhausted.
            "principal_authorize" => {
                want(4)?;
                let h = as_int(&args[0])?;
                let n = as_bool(&args[1])?;
                let f = as_bool(&args[2])?;
                let e = as_bool(&args[3])?;
                let ok = self.k().principals.borrow().authorize(h, n, f, e);
                ok!(Value::Bool(ok));
            }

            // `principal_can_mint(handle, want_net, want_fs_write, want_exec,
            // grant) -> bool` — would a mint grant anything (holds the caps + has
            // budget)? The explicit gate; mint is total + safe without it.
            "principal_can_mint" => {
                want(5)?;
                let h = as_int(&args[0])?;
                let n = as_bool(&args[1])?;
                let f = as_bool(&args[2])?;
                let e = as_bool(&args[3])?;
                let g = as_int(&args[4])?;
                let ok = self.k().principals.borrow().can_mint(h, n, f, e, g);
                ok!(Value::Bool(ok));
            }

            // F5 (Phase 9): `sandbox_create(principal, allowed_effects) -> i64`
            // Register a runtime sandbox that allows only the comma-separated
            // effects in `allowed_effects` (e.g. "AI,Net", "IO", or "" = pure).
            // The sandbox is bound to `principal` for audit attribution. Returns
            // the sandbox handle (an index into `self.k().sandboxes`). Interp-only.
            "sandbox_create" => {
                want(2)?;
                let principal = as_int(&args[0])?;
                let raw = as_str(&args[1])?.to_string();
                let allowed: std::collections::HashSet<String> = raw
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                // A sandbox minted from *inside* another sandbox may never be
                // wider than the one enclosing it — otherwise a contained job
                // re-grants itself any effect simply by creating a fresh
                // sandbox and running inside it. Refuse loudly rather than
                // silently intersecting: a silent narrowing would let the
                // escape attempt succeed-ish and hide the bug.
                {
                    let active = self.k().active_sandbox.get();
                    if active >= 0 {
                        let sbs = self.k().sandboxes.borrow();
                        if let Some(outer) = sbs.get(active as usize) {
                            let mut escalated: Vec<&str> = allowed
                                .iter()
                                .filter(|e| !outer.allows(e))
                                .map(|e| e.as_str())
                                .collect();
                            if !escalated.is_empty() {
                                escalated.sort_unstable();
                                return Err(crate::interp::Flow::SandboxViolation(format!("sandbox_create: cannot grant effect(s) {escalated:?} not \
                                 held by the enclosing sandbox (allowed set {:?}, principal \
                                 handle {}) — a nested sandbox may only narrow, never widen",
                                outer.allowed, outer.principal).into()));
                            }
                        }
                    }
                }
                let mut sbs = self.k().sandboxes.borrow_mut();
                let handle = sbs.len() as i64;
                sbs.push(SandboxEntry {
                    principal,
                    allowed,
                    scope: Default::default(),
                    all_effects: false,
                    ambient: false,
                });
                ok!(Value::Int(handle));
            }

            // AUDIT T3: `sandbox_create_scoped(principal, effects, fs_read,
            // fs_write, net) -> i64`. As `sandbox_create`, but the fs/net
            // effects are restricted to the given comma-separated path prefixes
            // and host globs.
            //
            // `""` DENIES EVERYTHING in that dimension; `"*"` is unrestricted.
            //
            // The empty string used to mean "unscoped", which read as
            // permissive to the code and as deny-all to everyone else — and it
            // is the OPPOSITE of the sibling convention, where
            // `AXON_ALLOWED_EFFECTS=` empty means "deny every effect, and is
            // not the same as unset". Same spelling, two mechanisms, inverted
            // meanings. Measured before the change: a scope of `""` let a call
            // to an arbitrary host through EVEN when the principal did not
            // grant net, because the host list was the only thing enforcing it.
            //
            // The permissive default that made that convention attractive has
            // not been removed — it has been MOVED to where it can be read.
            // `axon-os` now emits `"*"` explicitly for a capability it grants
            // broadly (see `runtime.rs`), so "easy by default" is a profile
            // decision stated in the policy, not a meaning smuggled into an
            // empty string. Tightening a profile later cannot silently change
            // what a primitive means.
            //
            // This is what makes `@[contained(fs: [write("./out/")])]` mean
            // "may write ./out/" at RUNTIME rather than "may write somewhere".
            // Path matching reuses the SAME helpers as the static @[contained]
            // checker (`capabilities::path_has_prefix` / `host_matches_glob`),
            // including its refusal of any `..` component — so the two layers
            // cannot drift apart. Interp-only.
            "sandbox_create_scoped" => {
                want(5)?;
                let principal = as_int(&args[0])?;
                let raw = as_str(&args[1])?.to_string();
                let allowed: std::collections::HashSet<String> = raw
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                // `None` = unrestricted, `Some(list)` = must match an entry,
                // `Some([])` = nothing matches, i.e. deny-all. Only the explicit
                // `"*"` wildcard produces `None` (`parse_scope_list`, shared
                // with the AXON_ALLOWED_FS_* / AXON_ALLOWED_NET variables).
                let list = |v: &Value| -> Result<Option<Vec<String>>, Flow> {
                    Ok(crate::interp::parse_scope_list(as_str(v)?))
                };
                // C-1: `new` pins each fs grant's resolved root here, at
                // creation, so the program cannot re-point it later.
                let scope = crate::interp::SandboxScope::new(
                    list(&args[2])?,
                    list(&args[3])?,
                    list(&args[4])?,
                );
                {
                    let active = self.k().active_sandbox.get();
                    if active >= 0 {
                        let sbs = self.k().sandboxes.borrow();
                        if let Some(outer) = sbs.get(active as usize) {
                            let mut escalated: Vec<&str> = allowed
                                .iter()
                                .filter(|e| !outer.allows(e))
                                .map(|e| e.as_str())
                                .collect();
                            if !escalated.is_empty() {
                                escalated.sort_unstable();
                                return Err(crate::interp::Flow::SandboxViolation(format!("sandbox_create_scoped: cannot grant effect(s) {escalated:?} \
                                 not held by the enclosing sandbox (allowed set {:?}, \
                                 principal handle {}) — a nested sandbox may only narrow, \
                                 never widen",
                                outer.allowed, outer.principal).into()));
                            }
                        }
                    }
                }
                let mut sbs = self.k().sandboxes.borrow_mut();
                let handle = sbs.len() as i64;
                sbs.push(SandboxEntry {
                    principal,
                    allowed,
                    scope,
                    all_effects: false,
                    ambient: false,
                });
                ok!(Value::Int(handle));
            }

            // F5 (Phase 9): `sandbox_run(sandbox, fn_name, arg) -> i64`
            // Call the named user function with `arg` inside the sandbox. Any
            // builtin that attempts an effect outside the sandbox's ceiling raises
            // SandboxViolation (exit 8) and the call is refused. The active sandbox
            // is restored to its previous value after the call (nesting-safe). The
            // function's return value (coerced to i64; () → 0) is returned. Interp-only.
            "sandbox_run" => {
                want(3)?;
                let sb_handle = as_int(&args[0])?;
                let fn_name = as_str(&args[1])?.to_string();
                let arg = as_int(&args[2])?;
                // Validate sandbox handle.
                {
                    let sbs = self.k().sandboxes.borrow();
                    if sb_handle < 0 || sb_handle as usize >= sbs.len() {
                        return panic(format!("sandbox_run: unknown sandbox handle {sb_handle}"));
                    }
                }
                // Validate the function exists.
                let visible = self.fns.get(&fn_name).copied().filter(|f| {
                    !(self.seal.active && self.frame_sealed.get()) || self.fn_is_sealed(f)
                });
                let Some(f) = visible else {
                    return self.no_such_fn(&fn_name, format!("sandbox_run: no function `{fn_name}`"));
                };
                // Entering a sandbox may only ever *narrow* the active ceiling.
                // Without this, a job contained by sandbox A escapes by running
                // inside a wider sandbox B that was minted before A was entered
                // (so the sandbox_create guard above never saw it). The ceiling
                // is the intersection of every enclosing sandbox, so entering a
                // sandbox that is not a subset of the current one is refused.
                {
                    let active = self.k().active_sandbox.get();
                    if active >= 0 && active != sb_handle {
                        let sbs = self.k().sandboxes.borrow();
                        if let (Some(outer), Some(inner)) =
                            (sbs.get(active as usize), sbs.get(sb_handle as usize))
                        {
                            // The ambient entry built from scope variables
                            // alone allows EVERY effect (`all_effects`) and
                            // lists none, so iterating its `allowed` set would
                            // find nothing to refuse and `sandbox_run(0, …)`
                            // would climb back out to every effect. Measured
                            // before this: an `IO`-only sandbox ran `exec`
                            // through it, exit 0.
                            let mut escalated: Vec<&str> = if inner.all_effects {
                                crate::builtins::GRANTABLE_EFFECTS
                                    .iter()
                                    .copied()
                                    .filter(|e| !outer.allows(e))
                                    .collect()
                            } else {
                                inner
                                    .allowed
                                    .iter()
                                    .filter(|e| !outer.allows(e))
                                    .map(|e| e.as_str())
                                    .collect()
                            };
                            if !escalated.is_empty() {
                                escalated.sort_unstable();
                                return Err(crate::interp::Flow::SandboxViolation(format!("sandbox_run: sandbox {sb_handle} grants effect(s) \
                                 {escalated:?} not held by the enclosing sandbox (allowed \
                                 set {:?}, principal handle {}) — entering a sandbox may \
                                 only narrow the active ceiling, never widen it",
                                outer.allowed, outer.principal).into()));
                            }
                        }
                    }
                }
                // C-4: the outgoing program sandbox still binds the call's
                // scope (`pre_effect_gate` checks every `scope_chain` entry).
                // The ambient entry is checked on its own already.
                let chain_len = self.k().scope_chain.borrow().len();
                {
                    let active = self.k().active_sandbox.get();
                    if active >= 0 && active != sb_handle {
                        let outgoing = self
                            .k()
                            .sandboxes
                            .borrow()
                            .get(active as usize)
                            .filter(|e| !e.ambient)
                            .cloned();
                        if let Some(e) = outgoing {
                            self.k().scope_chain.borrow_mut().push(e);
                        }
                    }
                }
                // Set the active sandbox, save the previous value for restore.
                let prev_sandbox = self.k().active_sandbox.replace(sb_handle);
                // The ceiling is a property of the CALL, not of one kernel
                // (amendment 117, loop findings 37, 41): a sealed fn runs in a
                // frame whose kernel is the candidate's own, whose
                // `active_sandbox` the operator's `sandbox_run` never set, so the
                // candidate ran outside the sandbox that contained the operator's
                // own code. The entry is copied into the sealed kernel for the
                // life of the call (it is a subset of the ambient ceiling by the
                // narrowing check above) and removed after.
                let sealed_ceiling = if self.seal.active && !self.frame_sealed.get() {
                    let entry = self.kernels[0]
                        .sandboxes
                        .borrow()
                        .get(sb_handle as usize)
                        .cloned();
                    entry.map(|e| {
                        let mut sb1 = self.kernels[1].sandboxes.borrow_mut();
                        let idx = sb1.len();
                        sb1.push(e);
                        // C-4: the enclosing chain travels with the entry.
                        let chain = self.kernels[0].scope_chain.borrow().clone();
                        let prev_chain = self.kernels[1].scope_chain.replace(chain);
                        (
                            idx,
                            self.kernels[1].active_sandbox.replace(idx as i64),
                            prev_chain,
                        )
                    })
                } else {
                    None
                };
                let result = self.call_fn(f, vec![Value::Int(arg)]);
                // genviab-b3 B3-3: an `exit` inside the sandboxed call stops
                // the program short of `main`'s end: its record class is
                // `inner-exit` (`Interp::exit_inner`).
                if matches!(result, Err(Flow::Exit(_))) {
                    self.exit_inner.set(true);
                }
                if let Some((idx, prev, prev_chain)) = sealed_ceiling {
                    self.kernels[1].active_sandbox.set(prev);
                    self.kernels[1].sandboxes.borrow_mut().truncate(idx);
                    self.kernels[1].scope_chain.replace(prev_chain);
                }
                self.k().scope_chain.borrow_mut().truncate(chain_len);
                self.k().active_sandbox.set(prev_sandbox);
                match result {
                    Ok(Value::Int(n)) => ok!(Value::Int(n)),
                    Ok(Value::Tuple(ref v)) if v.is_empty() => ok!(Value::Int(0)),
                    // The builtin DECLARES `-> i64`. A candidate fn's declared
                    // return is only its own (`-> u8` is satisfied by `4 as u8`),
                    // so a sealed callee's value that is not an `i64` would reach
                    // the operator at a type nothing on the operator side chose
                    // (veto builtins.rs:4488-4500). The documented `() -> 0`,
                    // for a candidate callee too (veto builtins.rs:4498-4502).
                    Ok(Value::Unit)
                        if self.seal.active && !self.frame_sealed.get() && self.fn_is_sealed(f) =>
                    {
                        ok!(Value::Int(0))
                    }
                    Ok(v) if self.seal.active && !self.frame_sealed.get() && self.fn_is_sealed(f) => {
                        panic(format!(
                            "sandbox_run: the candidate's `{fn_name}` returned {} where the \
                             operator's `sandbox_run` is declared `-> i64` - a runtime type \
                             confusion at the seal crossing",
                            v.type_name()
                        ))
                    }
                    Ok(v) => ok!(v),
                    Err(e) => Err(e),
                }
            }

            // F3 (Phase 9): `principal_activate(handle) -> ()` — set the named
            // principal as the current audit context so capability audit records
            // (ai_call, agent_action) carry its name rather than the opaque "root"
            // default. A negative or unknown handle resets to "root". Interp-only.
            "principal_activate" => {
                want(1)?;
                let h = as_int(&args[0])?;
                // T42 (P7-SEC-03): an UNKNOWN handle used to fall back to the
                // name "root" — so a bogus handle did not fail, it re-attributed
                // the whole audit trail to the most privileged principal in the
                // registry. That is the same fail-open direction already refused
                // one builtin over for `kernel_goal_create`. Refuse it here too:
                // an audit record that names the wrong principal is worse than no
                // record, because it is believed.
                let name = match self.k().principals.borrow().get(h) {
                    Some(p) => p.name.clone(),
                    None => {
                        return panic(format!(
                            "[E1601] principal_activate: unknown principal handle {h} \
                             (a handle comes from principal_root/principal_mint; audit \
                             attribution must not silently fall back to root)"
                        ))
                    }
                };
                *self.k().current_principal.borrow_mut() = name;
                ok!(Value::tuple(vec![]));
            }

            // F3 (Phase 9): `principal_current_name() -> str` — return the name of
            // the principal currently active in the audit context. "root" when none
            // has been set via principal_activate. Useful for audit queries.
            "principal_current_name" => {
                want(0)?;
                ok!(Value::Str(Rc::new(self.current_principal_name())));
            }

            // ── Phase 7 (R12 Slice 2): cooperative scheduler ────────────────────
            // A fiber run-queue over the eager-spawn model. Fibers are (named fn,
            // i64 arg); `scheduler_run` runs the ready ones in a seed-deterministic
            // round-robin, catching a panicking fiber (recorded failed, not a
            // process abort). Interp-only (codegen E0910-refuses), like goal_run.

            // `scheduler_spawn(fn_name, arg) -> i64` — queue a fiber; returns its id.
            "scheduler_spawn" => {
                want(2)?;
                let fn_name = as_str(&args[0])?.to_string();
                let arg = as_int(&args[1])?;
                // Resolved (and seal-checked) NOW: a fiber runs later, maybe in
                // the operator's frame, so a sealed spawner may queue only its
                // own functions.
                if self.fn_by_name(&fn_name)?.is_none() {
                    return self.no_such_fn(
                        &fn_name,
                        format!("[E1602] scheduler_spawn: no function `{fn_name}` to run as a fiber"),
                    );
                }
                let id = self.k().scheduler.borrow_mut().spawn(fn_name, arg);
                ok!(Value::Int(id as i64));
            }

            // `scheduler_run() -> i64` — run all READY fibers to completion in the
            // seed-deterministic order; returns the count that completed
            // successfully. A fiber that panics/halts is caught and marked failed
            // (observable via `scheduler_failed`), NOT a process abort — this is
            // what lets the Slice-3 supervisor restart it. Re-runnable: a fiber
            // restarted by the supervisor becomes Ready and runs on the next call.
            "scheduler_run" => {
                want(0)?;
                let completed = self.builtin_scheduler_run_once()?;
                ok!(Value::Int(completed));
            }

            // `scheduler_result(id) -> i64` — a completed fiber's result (0 if not
            // done / unknown id).
            "scheduler_result" => {
                want(1)?;
                let id = as_int(&args[0])?;
                let r = if id >= 0 {
                    self.k().scheduler.borrow().result(id as usize)
                } else {
                    0
                };
                ok!(Value::Int(r));
            }

            // `scheduler_failed(id) -> bool` — did the fiber fail (panic/halt)?
            "scheduler_failed" => {
                want(1)?;
                let id = as_int(&args[0])?;
                let f = id >= 0 && self.k().scheduler.borrow().failed(id as usize);
                ok!(Value::Bool(f));
            }

            // `scheduler_restart(id) -> i64` — re-queue a fiber as Ready (the
            // Slice-3 supervisor hook); returns the id. No-op on unknown id.
            "scheduler_restart" => {
                want(1)?;
                let id = as_int(&args[0])?;
                if id >= 0 {
                    self.k().scheduler.borrow_mut().restart(id as usize);
                }
                ok!(Value::Int(id));
            }

            // `scheduler_done_count() -> i64` / `scheduler_failed_count() -> i64`
            // — the run tally (completed, failed) for a fan-out/collect summary.
            "scheduler_done_count" => {
                want(0)?;
                ok!(Value::Int(self.k().scheduler.borrow().tally().0 as i64));
            }
            "scheduler_failed_count" => {
                want(0)?;
                ok!(Value::Int(self.k().scheduler.borrow().tally().1 as i64));
            }

            // ── Phase 7 (R12 Slice 3): live supervisor_root ─────────────────────
            // The pure OTP restart logic of supervisor_tree.ax, made LIVE over the
            // Slice-2 scheduler: a supervised fiber that fails is ACTUALLY
            // restarted per its strategy, with the max-restart-intensity latch
            // tripping a real halt (Flow::Halted, exit 4) on a crash loop.

            // `supervisor_new(strategy, max_restarts) -> i64` — create a live
            // supervisor (strategy 0=one_for_one, 1=one_for_all, 2=rest_for_one);
            // returns its handle.
            "supervisor_new" => {
                want(2)?;
                let strategy = as_int(&args[0])?;
                let max_restarts = as_int(&args[1])?;
                let mut sups = self.k().supervisors.borrow_mut();
                sups.push(crate::kernel::Supervisor::new(strategy, max_restarts));
                ok!(Value::Int((sups.len() - 1) as i64));
            }

            // `supervisor_supervise(sup, fiber_id) -> i64` — register a scheduler
            // fiber as a supervised child (in start order); returns its child index.
            "supervisor_supervise" => {
                want(2)?;
                let sup = as_int(&args[0])?;
                let fiber = as_int(&args[1])?;
                if sup < 0 || fiber < 0 {
                    return panic("[E1602] supervisor_supervise: negative handle".to_string());
                }
                let mut sups = self.k().supervisors.borrow_mut();
                let Some(s) = sups.get_mut(sup as usize) else {
                    return panic(format!(
                        "[E1602] supervisor_supervise: unknown supervisor {sup}"
                    ));
                };
                let idx = s.supervise(fiber as usize);
                ok!(Value::Int(idx as i64));
            }

            // `supervisor_run(sup) -> i64` — run the supervised fibers via the
            // scheduler; on each failure apply the OTP restart set (re-queue those
            // fibers) and re-run, until all children succeed OR the
            // max-restart-intensity latch trips → HALT this subtree (Flow::Halted,
            // exit 4). Returns the number of restart rounds performed. A bounded
            // loop (the latch guarantees termination) so a crash loop can't spin
            // forever.
            "supervisor_run" => {
                want(1)?;
                let sup = as_int(&args[0])?;
                if sup < 0 {
                    return panic("[E1602] supervisor_run: negative supervisor handle".to_string());
                }
                // Hard bound on rounds: max_restarts + 2 (the latch trips at
                // max_restarts+1; +1 slack). Defends against any logic slip.
                let max_rounds = {
                    let sups = self.k().supervisors.borrow();
                    match sups.get(sup as usize) {
                        Some(s) => s.max_restarts.max(0) + 2,
                        None => {
                            return panic(format!(
                                "[E1602] supervisor_run: unknown supervisor {sup}"
                            ))
                        }
                    }
                };
                let mut rounds: i64 = 0;
                loop {
                    // Run all currently-ready fibers (Slice-2 catches per-fiber
                    // panics). Propagate a whole-program exit/Halt.
                    self.builtin_scheduler_run_once()?;
                    // Find the first supervised child that FAILED, in child order.
                    let failed_child: Option<i64> = {
                        let sups = self.k().supervisors.borrow();
                        let sched = self.k().scheduler.borrow();
                        sups.get(sup as usize).and_then(|s| {
                            s.children.iter().enumerate().find_map(|(ci, &fid)| {
                                if sched.failed(fid) {
                                    Some(ci as i64)
                                } else {
                                    None
                                }
                            })
                        })
                    };
                    let Some(child_idx) = failed_child else {
                        // No supervised child is in a failed state → done.
                        break;
                    };
                    // Apply the OTP restart set; latch-halt on crash loop.
                    let to_restart = {
                        let mut sups = self.k().supervisors.borrow_mut();
                        sups[sup as usize].on_failure(child_idx)
                    };
                    let halted = {
                        let sups = self.k().supervisors.borrow();
                        sups[sup as usize].halted
                    };
                    if halted {
                        let restarts = self.k().supervisors.borrow()[sup as usize].restarts;
                        return Err(Flow::Halted(format!("[E1602] supervisor halted its subtree after {restarts} restarts \
                         (max-restart intensity exceeded — crash loop abandoned)").into()));
                    }
                    // Re-queue the strategy's restart set for the next round.
                    {
                        let mut sched = self.k().scheduler.borrow_mut();
                        for fid in to_restart {
                            sched.restart(fid);
                        }
                    }
                    rounds += 1;
                    if rounds > max_rounds {
                        // Defense-in-depth: the latch should have tripped already.
                        return Err(Flow::Halted(format!("[E1602] supervisor exceeded {max_rounds} restart rounds without \
                         latching — abandoned (defensive)").into()));
                    }
                }
                ok!(Value::Int(rounds));
            }

            // `supervisor_alive(sup) -> bool` — is the supervisor still running
            // (not halted by a crash loop)?
            "supervisor_alive" => {
                want(1)?;
                let sup = as_int(&args[0])?;
                let alive = sup >= 0
                    && self
                        .k().supervisors
                        .borrow()
                        .get(sup as usize)
                        .map(|s| s.alive())
                        .unwrap_or(false);
                ok!(Value::Bool(alive));
            }

            // `supervisor_restarts(sup) -> i64` — cumulative restart events observed.
            "supervisor_restarts" => {
                want(1)?;
                let sup = as_int(&args[0])?;
                let n = if sup >= 0 {
                    self.k().supervisors
                        .borrow()
                        .get(sup as usize)
                        .map(|s| s.restarts)
                        .unwrap_or(0)
                } else {
                    0
                };
                ok!(Value::Int(n));
            }

            // ── Phase 7 (R12 Slice 4): durable Store<T,C> ───────────────────────
            // A persistent store keyed by name: its applied ops are appended to an
            // NDJSON log, replayed on open, so the value survives a fresh process
            // and a retried op_id dedups cross-process under linearizable.

            // `dstore_open(key, consistency) -> i64` — open (and replay) the durable
            // store `key` (0=at_least_once, 1=linearizable); returns its handle.
            "dstore_open" => {
                if let Some(e) = dstore_journal_guard(name) {
                    return panic(e);
                }
                want(2)?;
                let key = as_str(&args[0])?.to_string();
                let consistency = as_int(&args[1])?;
                let path = store_log_path(&key);
                let mut store = crate::kernel::Store::new(consistency);
                // Replay the log to rebuild state (cross-process durability). Each
                // line is `op_id delta`; apply through the same consistency logic,
                // so a linearizable store reconstructs its `seen` set and dedups.
                if let Some(p) = &path {
                    if let Ok(contents) = std::fs::read_to_string(p) {
                        for line in contents.lines() {
                            let mut it = line.split_whitespace();
                            if let (Some(o), Some(d)) = (it.next(), it.next()) {
                                if let (Ok(op_id), Ok(delta)) = (o.parse::<i64>(), d.parse::<i64>())
                                {
                                    store.apply(op_id, delta);
                                }
                            }
                        }
                    }
                }
                let path = match path {
                    Some(p) => p,
                    None => {
                        return panic(
                            "[E1603] dstore_open: no cache dir for the durable store log"
                                .to_string(),
                        )
                    }
                };
                let mut stores = self.k().stores.borrow_mut();
                stores.push((store, path));
                ok!(Value::Int((stores.len() - 1) as i64));
            }

            // `dstore_apply(handle, op_id, delta) -> i64` — apply an op; returns the
            // new value. Under linearizable a retried op_id is deduped (no-op) and
            // NOT re-logged; under at_least_once it re-applies. An actually-applied
            // op is appended to the durable log so it survives a process restart.
            "dstore_apply" => {
                if let Some(e) = dstore_journal_guard(name) {
                    return panic(e);
                }
                want(3)?;
                let h = as_int(&args[0])?;
                let op_id = as_int(&args[1])?;
                let delta = as_int(&args[2])?;
                if h < 0 {
                    return panic("[E1603] dstore_apply: negative store handle".to_string());
                }
                let (applied, new_value, path) = {
                    let mut stores = self.k().stores.borrow_mut();
                    let Some((store, path)) = stores.get_mut(h as usize) else {
                        return panic(format!("[E1603] dstore_apply: unknown store handle {h}"));
                    };
                    let applied = store.apply(op_id, delta);
                    (applied, store.value, path.clone())
                };
                // Persist only an op that actually took effect (a deduped retry is
                // not re-logged — replay would dedup it again, but not re-logging
                // keeps the log = the applied total order).
                if applied {
                    if let Some(dir) = path.parent() {
                        let _ = std::fs::create_dir_all(dir);
                    }
                    use std::io::Write as _;
                    if let Ok(mut f) = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&path)
                    {
                        let _ = writeln!(f, "{op_id} {delta}");
                    }
                }
                ok!(Value::Int(new_value));
            }

            // `dstore_value(handle) -> i64` — the store's current accumulated value.
            "dstore_value" => {
                want(1)?;
                let h = as_int(&args[0])?;
                let v = if h >= 0 {
                    self.k().stores
                        .borrow()
                        .get(h as usize)
                        .map(|(s, _)| s.value)
                        .unwrap_or(0)
                } else {
                    0
                };
                ok!(Value::Int(v));
            }

            // `dstore_version(handle) -> i64` — the monotonic total-order stamp
            // (linearizable only; at_least_once stays 0).
            "dstore_version" => {
                want(1)?;
                let h = as_int(&args[0])?;
                let v = if h >= 0 {
                    self.k().stores
                        .borrow()
                        .get(h as usize)
                        .map(|(s, _)| s.version)
                        .unwrap_or(0)
                } else {
                    0
                };
                ok!(Value::Int(v));
            }

            // `dstore_clear(key) -> i64` — delete a durable store's log (reset
            // persistence). Returns 1 if a log existed and was removed, else 0.
            // Lets a test start from a clean slate; not part of the consistency
            // model itself.
            "dstore_clear" => {
                if let Some(e) = dstore_journal_guard(name) {
                    return panic(e);
                }
                want(1)?;
                let key = as_str(&args[0])?.to_string();
                let removed = store_log_path(&key)
                    .map(|p| std::fs::remove_file(p).is_ok())
                    .unwrap_or(false);
                ok!(Value::Int(if removed { 1 } else { 0 }));
            }

            // ── Phase 7 (R12 Slice 5): kernel LLM<Caps> + Goal<M> ───────────────
            // A principal-scoped LLM gateway: per-token cost metering debited from
            // a Slice-1 principal's budget — authority and spend are ONE model.
            // Overrun → graceful fallback + latch (degrade, not crash). Mirrors
            // llm_gateway.ax (I-2), but the budget IS the principal's.

            // `llm_open(model, rate_micro, principal, fallback) -> i64` — open a
            // gateway bound to a principal; rate_micro is µ$ per 1000 tokens.
            "llm_open" => {
                want(4)?;
                let model = as_str(&args[0])?.to_string();
                let rate = as_int(&args[1])?;
                let principal = as_int(&args[2])?;
                let fallback = as_str(&args[3])?.to_string();
                if self.k().principals.borrow().get(principal).is_none() {
                    return panic(format!(
                        "[E1604] llm_open: unknown principal handle {principal} \
                         (an LLM gateway must be scoped to a minted principal)"
                    ));
                }
                let mut gws = self.k().llm_gateways.borrow_mut();
                gws.push(crate::kernel::LlmGateway::new(
                    model,
                    rate,
                    principal,
                    fallback,
                ));
                ok!(Value::Int((gws.len() - 1) as i64));
            }

            // `llm_complete(gw, prompt, tokens) -> i64` — mediate one AI call.
            // Charges the REAL token cost against the principal's budget when it
            // fits (returns the µ$ cost charged); on overrun spends nothing,
            // returns -1, and LATCHES the gateway (every later call also falls
            // back). The "mediates every call" contract: there is no un-metered
            // path. (`prompt` shapes the mock response in a live binding; here the
            // metering is the observable contract.)
            "llm_complete" => {
                want(3)?;
                let gw = as_int(&args[0])?;
                let _prompt = as_str(&args[1])?;
                let tokens = as_int(&args[2])?;
                if gw < 0 {
                    return panic("[E1604] llm_complete: negative gateway handle".to_string());
                }
                // Read gateway state (cost, principal, halted).
                let (cost, principal, halted) = {
                    let gws = self.k().llm_gateways.borrow();
                    let Some(g) = gws.get(gw as usize) else {
                        return panic(format!("[E1604] llm_complete: unknown gateway {gw}"));
                    };
                    (g.call_cost(tokens), g.principal, g.halted)
                };
                let remaining = self.k().principals.borrow().budget_remaining(principal);
                if halted || cost > remaining {
                    // Overrun / already-latched: latch, no spend, signal fallback.
                    if let Some(g) = self.k().llm_gateways.borrow_mut().get_mut(gw as usize) {
                        g.halted = true;
                    }
                    ok!(Value::Int(-1));
                } else {
                    // Affordable: debit the PRINCIPAL's budget by the real cost.
                    self.k().principals.borrow_mut().spend(principal, cost);
                    if let Some(g) = self.k().llm_gateways.borrow_mut().get_mut(gw as usize) {
                        g.spent_micro += cost;
                    }
                    ok!(Value::Int(cost));
                }
            }

            // `llm_alive(gw) -> bool` — has the gateway NOT yet latched on an overrun?
            "llm_alive" => {
                want(1)?;
                let gw = as_int(&args[0])?;
                let alive = gw >= 0
                    && self
                        .k().llm_gateways
                        .borrow()
                        .get(gw as usize)
                        .map(|g| !g.halted)
                        .unwrap_or(false);
                ok!(Value::Bool(alive));
            }

            // `llm_spent(gw) -> i64` — µ$ spent through this gateway so far.
            "llm_spent" => {
                want(1)?;
                let gw = as_int(&args[0])?;
                let spent = if gw >= 0 {
                    self.k().llm_gateways
                        .borrow()
                        .get(gw as usize)
                        .map(|g| g.spent_micro)
                        .unwrap_or(0)
                } else {
                    0
                };
                ok!(Value::Int(spent));
            }

            // ── R12b: kernel Goal — principal-scoped, budgeted objective runner ──
            // `kernel_goal_create(principal, name, target) -> i64` — register a
            // goal optimizing the @[adaptive] `name` toward `target`, scoped to
            // `principal` (its Slice-1 budget bounds total spend). Typo-guards
            // `name` like goal_run. Returns an opaque goal handle.
            "kernel_goal_create" => {
                want(3)?;
                let principal = as_int(&args[0])?;
                let name = as_str(&args[1])?.to_string();
                let target = as_float(&args[2])?;
                // Typo guard: `name` must be a defined fn or already-recorded goal.
                if self.fn_by_name(&name)?.is_none() && !self.k().provenance.borrow().contains_key(&name) {
                    return self.no_such_fn(
                        &name,
                        format!(
                            "kernel_goal_create: `{name}` is neither a defined function nor a recorded goal"
                        ),
                    );
                }
                // AUDIT T20 (finding F006): this was `principal.max(0) as usize`,
                // which silently coerces ANY invalid handle — negative, or past
                // the end of the registry — to 0, i.e. ROOT. So
                // `kernel_goal_create(-1, ...)` produced a goal scoped to the
                // root principal and debited ROOT's budget. An unknown
                // capability handle resolving to the most-privileged principal
                // is the wrong direction to fail; refuse it instead.
                {
                    let ps = self.k().principals.borrow();
                    if ps.get(principal).is_none() {
                        return panic(format!(
                            "kernel_goal_create: unknown principal handle {principal} \
                             (a goal must be scoped to a principal that exists — an \
                             invalid handle is NOT silently treated as root)"
                        ));
                    }
                }
                let mut goals = self.k().goals.borrow_mut();
                let handle = goals.len();
                goals.push(crate::kernel::KernelGoal::new(
                    principal,
                    name,
                    target,
                ));
                ok!(Value::Int(handle as i64));
            }
            // `kernel_goal_run(goal, max_evals) -> f64` — run ≤ max_evals optimizer
            // evaluations, but no more than the principal's remaining budget; debit
            // that budget by the evals used; update best. If the budget bounds the
            // run below max_evals, STOP and raise GoalBudgetExhausted (exit 7) — the
            // partial best stays queryable.
            "kernel_goal_run" => {
                want(2)?;
                let g = as_int(&args[0])?;
                let max_evals = as_int(&args[1])?;
                let (principal, name, target) = {
                    let goals = self.k().goals.borrow();
                    match goals.get(g.max(0) as usize) {
                        Some(k) => (k.principal, k.name.clone(), k.target),
                        None => return panic(format!("kernel_goal_run: invalid goal handle {g}")),
                    }
                };
                let avail = self.k().principals.borrow().budget_remaining(principal).max(0);
                let evals = max_evals.max(0).min(avail);
                // Run the existing optimizer for `evals` steps (warm-starts from
                // accumulated provenance, like goal_continue).
                let best = self.run_goal(&name, target, evals)?;
                if evals > 0 {
                    self.k().principals.borrow_mut().spend(principal, evals);
                }
                {
                    let mut goals = self.k().goals.borrow_mut();
                    if let Some(k) = goals.get_mut(g.max(0) as usize) {
                        k.evals_spent += evals;
                        k.best_score = best;
                    }
                }
                if evals < max_evals.max(0) {
                    // Budget bounded the run short of the request → exhausted.
                    return Err(Flow::GoalBudgetExhausted(format!("goal `{name}` (principal {principal}) ran {evals} of {} requested evaluations before its budget was exhausted",
                    max_evals.max(0)).into()));
                }
                ok!(Value::Float(best));
            }
            // `kernel_goal_best_score(goal) -> f64` — best observed score (no spend).
            "kernel_goal_best_score" => {
                want(1)?;
                let g = as_int(&args[0])?;
                let best = self
                    .k().goals
                    .borrow()
                    .get(g.max(0) as usize)
                    .map(|k| k.best_score)
                    .unwrap_or(0.0);
                ok!(Value::Float(best));
            }
            // `kernel_goal_spent(goal) -> i64` — evaluations charged to the principal.
            "kernel_goal_spent" => {
                want(1)?;
                let g = as_int(&args[0])?;
                let spent = self
                    .k().goals
                    .borrow()
                    .get(g.max(0) as usize)
                    .map(|k| k.evals_spent)
                    .unwrap_or(0);
                ok!(Value::Int(spent));
            }
            // `kernel_goal_budget_left(goal) -> i64` — the principal's remaining budget.
            "kernel_goal_budget_left" => {
                want(1)?;
                let g = as_int(&args[0])?;
                let p = self
                    .k().goals
                    .borrow()
                    .get(g.max(0) as usize)
                    .map(|k| k.principal);
                let left = match p {
                    Some(principal) => self.k().principals.borrow().budget_remaining(principal).max(0),
                    None => 0,
                };
                ok!(Value::Int(left));
            }

            // `goal_eval(name, input) -> f64` — HELD-OUT evaluation (R5).
            "goal_eval" => {
                want(2)?;
                let name = as_str(&args[0])?.to_string();
                let input = as_int(&args[1])?;
                let score = self.goal_eval_holdout(&name, input)?;
                ok!(Value::Float(score));
            }

            // Full optimization trace as a slice of `(input, score)` tuples,
            // in call order. The companion to goal_run / goal_best_input.
            "goal_history" => {
                want(1)?;
                let name = as_str(&args[0])?.to_string();
                ok!(self.history(&name));
            }

            // ── Agent metacognition (PRD "Agent Metacognition") ──────────────
            // Read-only inspection of the agent's own score trace so it can
            // catch its own failures (a stalled loop, low confidence). All three
            // read the same in-memory provenance `goal_history` exposes; pure
            // functions of the recorded trace, deterministic.
            "agent_detect_loop" => {
                want(1)?;
                let name = as_str(&args[0])?.to_string();
                let store = self.k().provenance.borrow();
                let stalled = match store.get(&name) {
                    // Need at least 3 points to call it a loop. The last 3 are a
                    // loop when their spread is within epsilon of the score scale.
                    Some(scores) if scores.len() >= 3 => {
                        let tail = &scores[scores.len() - 3..];
                        let lo = tail.iter().cloned().fold(f64::INFINITY, f64::min);
                        let hi = tail.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                        let scale = hi.abs().max(lo.abs()).max(1.0);
                        (hi - lo) <= scale * 1e-9
                    }
                    _ => false,
                };
                ok!(Value::Bool(stalled));
            }
            "agent_uncertainty" => {
                want(1)?;
                let name = as_str(&args[0])?.to_string();
                let store = self.k().provenance.borrow();
                let u = match store.get(&name) {
                    Some(scores) if scores.len() >= 2 => {
                        let n = scores.len() as f64;
                        let mean = scores.iter().sum::<f64>() / n;
                        let var = scores.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / n;
                        let stdev = var.sqrt();
                        // Normalize by the score scale → a unitless [0,1]-ish
                        // dispersion; clamp to [0,1] (high spread ⇒ uncertain).
                        let scale = scores
                            .iter()
                            .cloned()
                            .fold(0.0_f64, |a, s| a.max(s.abs()))
                            .max(1.0);
                        (stdev / scale).clamp(0.0, 1.0)
                    }
                    // Not enough trace to judge ⇒ maximally uncertain.
                    _ => 1.0,
                };
                ok!(Value::Float(u));
            }
            "agent_trace_len" => {
                want(1)?;
                let name = as_str(&args[0])?.to_string();
                let store = self.k().provenance.borrow();
                let len = store.get(&name).map(|s| s.len()).unwrap_or(0);
                ok!(Value::Int(len as i64));
            }

            // Reset the @[adaptive] provenance for `name` so the next
            // goal_run starts fresh. Returns the count of evicted records
            // (so a caller can sanity-check there was anything to clear).
            "goal_clear" => {
                want(1)?;
                let name = as_str(&args[0])?.to_string();
                ok!(Value::Int(self.clear(&name)));
            }

            // R9 corrigibility kill-switch. `corrigible_halt()` trips a one-way
            // latch; from then on every `@[corrigible]` fn call is refused (see
            // `call_fn`). `corrigible_halted()` reports the latch state so a
            // program / supervisor can branch on it. There is deliberately no
            // un-halt builtin: a reversible kill-switch is not a kill-switch.
            "corrigible_halt" => {
                want(0)?;
                self.k().corrigible_halted.set(true);
                ok!(Value::Unit);
            }
            "corrigible_halted" => {
                want(0)?;
                ok!(Value::Bool(self.k().corrigible_halted.get()));
            }

            // ── Dict (string-keyed map) ──────────────────────────────────────
            // Reference-shared like Chan: mutating builtins update the same
            // underlying state every handle sees. The workhorse for caches,
            // frequency tables, named state.
            "dict_new" => {
                want(0)?;
                ok!(Value::Dict(Rc::new(RefCell::new(
                    std::collections::BTreeMap::new().into()
                ))));
            }
            "dict_get" => {
                want(2)?;
                let d = match &args[0] {
                    Value::Dict(d) => d.clone(),
                    other => {
                        return panic(format!(
                            "dict_get: expected dict, got {}",
                            other.type_name()
                        ))
                    }
                };
                let k = as_str(&args[1])?.to_string();
                ok!(match d.borrow().get(&k) {
                    Some(v) => Value::Some(VBox::new(v.clone())),
                    None => Value::None,
                });
            }
            "dict_set" => {
                want(3)?;
                let d = match &args[0] {
                    Value::Dict(d) => d.clone(),
                    other => {
                        return panic(format!(
                            "dict_set: expected dict, got {}",
                            other.type_name()
                        ))
                    }
                };
                let k = as_str(&args[1])?.to_string();
                self.dict_mutated(&d);
                d.borrow_mut().insert(k, args[2].clone());
                ok!(Value::Unit);
            }
            "dict_has" => {
                want(2)?;
                let d = match &args[0] {
                    Value::Dict(d) => d.clone(),
                    other => {
                        return panic(format!(
                            "dict_has: expected dict, got {}",
                            other.type_name()
                        ))
                    }
                };
                let k = as_str(&args[1])?.to_string();
                ok!(Value::Bool(d.borrow().contains_key(&k)));
            }
            // `dict_remove(d, k)` — remove entry, return the prior value as
            // `Option<T>`. Mirrors the Map API of every reasonable language.
            "dict_remove" => {
                want(2)?;
                let d = match &args[0] {
                    Value::Dict(d) => d.clone(),
                    other => {
                        return panic(format!(
                            "dict_remove: expected dict, got {}",
                            other.type_name()
                        ))
                    }
                };
                let k = as_str(&args[1])?.to_string();
                self.dict_mutated(&d);
                ok!(match d.borrow_mut().remove(&k) {
                    Some(v) => Value::Some(VBox::new(v)),
                    None => Value::None,
                });
            }
            "dict_len" => {
                want(1)?;
                let d = match &args[0] {
                    Value::Dict(d) => d.clone(),
                    other => {
                        return panic(format!(
                            "dict_len: expected dict, got {}",
                            other.type_name()
                        ))
                    }
                };
                ok!(Value::Int(d.borrow().len() as i64));
            }
            // `dict_keys(d) -> [str]` — sorted by BTreeMap ordering, so
            // iteration is deterministic.
            "dict_keys" => {
                want(1)?;
                let d = match &args[0] {
                    Value::Dict(d) => d.clone(),
                    other => {
                        return panic(format!(
                            "dict_keys: expected dict, got {}",
                            other.type_name()
                        ))
                    }
                };
                let keys: Vec<Value> = d.borrow().keys().map(|k| Value::Str(Rc::new(k.clone()))).collect();
                ok!(Value::Array(Rc::new(keys.into())));
            }
            // `dict_map_values(d, f) -> Dict` — transform every value via
            // a closure, keys preserved. Returns a FRESH dict; the input
            // is not mutated. The dict analogue of arr_map.
            "dict_map_values" => {
                want(2)?;
                let d = match &args[0] {
                    Value::Dict(d) => d.clone(),
                    other => {
                        return panic(format!(
                            "dict_map_values: expected dict, got {}",
                            other.type_name()
                        ))
                    }
                };
                let f = &args[1];
                let mut out = std::collections::BTreeMap::new();
                let pairs: Vec<(String, Value)> = d
                    .borrow()
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                for (k, v) in pairs {
                    let nv = self.call_closure_arg(f, [v])?;
                    out.insert(k, nv);
                }
                ok!(Value::Dict(Rc::new(RefCell::new(out.into()))));
            }
            // `arr_enumerate(xs)` — turn `[a, b, c]` into `[(0, a), (1, b),
            // (2, c)]`. The "iterate with index" pattern's primitive
            // form. Pairs with `arr_map` so closures can see both index
            // and value without a `let i = 0` + manual increment.
            "arr_enumerate" => {
                want(1)?;
                let xs = match &args[0] {
                    Value::Array(v) => v,
                    other => {
                        return panic(format!(
                            "arr_enumerate: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let mut out = Vec::with_capacity(xs.len());
                for (i, v) in xs.iter().enumerate() {
                    out.push(Value::tuple(vec![Value::Int(i as i64), v.clone()]));
                }
                ok!(Value::Array(Rc::new(out.into())));
            }
            // `arr_partition(xs, pred)` — split into `(yes, no)` tuple
            // where `yes` is the elements satisfying `pred` and `no` is
            // the rest. One pass over the input; the natural complement
            // to `arr_filter` (which only keeps the yes side).
            "arr_partition" => {
                want(2)?;
                let xs = match &args[0] {
                    Value::Array(v) => v.clone(),
                    other => {
                        return panic(format!(
                            "arr_partition: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let pred = &args[1];
                let mut yes = Vec::new();
                let mut no = Vec::new();
                for x in xs.iter() {
                    let r = self.call_closure_arg(pred, [x.clone()])?;
                    match r {
                        Value::Bool(true) => yes.push(x),
                        Value::Bool(false) => no.push(x),
                        other => {
                            return panic(format!(
                                "arr_partition: predicate must return bool, got {}",
                                other.type_name()
                            ))
                        }
                    }
                }
                ok!(Value::tuple(vec![Value::Array(Rc::new(yes.into())), Value::Array(Rc::new(no.into()))]));
            }
            // `dict_get_or(d, k, default)` — get the value at `k`, or
            // return `default` if absent. Compresses the ubiquitous
            // `match dict_get(d, k) { Some(v) => v  None => default }`
            // pattern into one call. The `default` can be any Value.
            "dict_get_or" => {
                want(3)?;
                let d = match &args[0] {
                    Value::Dict(d) => d.clone(),
                    other => {
                        return panic(format!(
                            "dict_get_or: expected dict, got {}",
                            other.type_name()
                        ))
                    }
                };
                let k = as_str(&args[1])?.to_string();
                let default = args[2].clone();
                let v = d.borrow().get(&k).cloned().unwrap_or(default);
                ok!(v);
            }
            // `dict_inc(d, k)` — atomically bump an i64 counter at `k`.
            // Initializes to 1 if absent. Returns the new value. The
            // standard "increment-a-counter" idiom — replaces the
            // four-line get-default-add-set dance with one call.
            "dict_inc" => {
                want(2)?;
                let d = match &args[0] {
                    Value::Dict(d) => d.clone(),
                    other => {
                        return panic(format!(
                            "dict_inc: expected dict, got {}",
                            other.type_name()
                        ))
                    }
                };
                let k = as_str(&args[1])?.to_string();
                self.dict_mutated(&d);
                let mut m = d.borrow_mut();
                let cur = m.get(&k).cloned().unwrap_or(Value::Int(0));
                let n = match cur {
                    Value::Int(n) => match n.checked_add(1) {
                        Some(t) => t,
                        None => return panic(format!("integer overflow: {n} + 1 exceeds i64")),
                    },
                    other => {
                        return panic(format!(
                            "dict_inc: existing value at '{k}' is {}, not i64",
                            other.type_name()
                        ))
                    }
                };
                m.insert(k, Value::Int(n));
                ok!(Value::Int(n));
            }
            // `dict_filter(d, pred)` — keep entries where the predicate
            // `fn(str, V) -> bool` holds. Returns a fresh dict. The dict
            // analogue of arr_filter, with the closure seeing (key, value).
            "dict_filter" => {
                want(2)?;
                let d = match &args[0] {
                    Value::Dict(d) => d.clone(),
                    other => {
                        return panic(format!(
                            "dict_filter: expected dict, got {}",
                            other.type_name()
                        ))
                    }
                };
                let pred = &args[1];
                let pairs: Vec<(String, Value)> = d
                    .borrow()
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                let mut out: std::collections::BTreeMap<String, Value> =
                    std::collections::BTreeMap::new();
                for (k, v) in pairs {
                    let keep =
                        self.call_closure_arg(pred, [Value::Str(Rc::new(k.clone())), v.clone()])?;
                    match keep {
                        Value::Bool(true) => {
                            out.insert(k, v);
                        }
                        Value::Bool(false) => {}
                        other => {
                            return panic(format!(
                                "dict_filter: predicate must return bool, got {}",
                                other.type_name()
                            ))
                        }
                    }
                }
                ok!(Value::Dict(Rc::new(RefCell::new(out.into()))));
            }
            // `dict_to_pairs(d) -> [(str, V)]` — entries as a slice of
            // tuples in BTreeMap key order. The natural primitive for
            // "sort a dict by value": dict_to_pairs → arr_sort_by →
            // arr_take. Empty dict → empty slice.
            "dict_to_pairs" => {
                want(1)?;
                let d = match &args[0] {
                    Value::Dict(d) => d.clone(),
                    other => {
                        return panic(format!(
                            "dict_to_pairs: expected dict, got {}",
                            other.type_name()
                        ))
                    }
                };
                let pairs: Vec<Value> = d
                    .borrow()
                    .iter()
                    .map(|(k, v)| Value::tuple(vec![Value::Str(Rc::new(k.clone())), v.clone()]))
                    .collect();
                ok!(Value::Array(Rc::new(pairs.into())));
            }
            // `dict_from_pairs(xs) -> Dict` — inverse: build a Dict from
            // a slice of `(str, V)` tuples. Duplicate keys: the LAST
            // pair wins (matches the conventional construction order).
            "dict_from_pairs" => {
                want(1)?;
                let xs = match &args[0] {
                    Value::Array(v) => v,
                    other => {
                        return panic(format!(
                            "dict_from_pairs: expected array of (str, V) tuples, got {}",
                            other.type_name()
                        ))
                    }
                };
                let mut out: std::collections::BTreeMap<String, Value> =
                    std::collections::BTreeMap::new();
                for v in xs.vals().iter() {
                    let pair = match v {
                        Value::Tuple(t) if t.len() == 2 => t.vals(),
                        other => {
                            return panic(format!(
                                "dict_from_pairs: each element must be a 2-tuple (str, V), got {}",
                                other.type_name()
                            ))
                        }
                    };
                    let k = match &pair[0] {
                        Value::Str(s) => String::clone(s),
                        other => {
                            return panic(format!(
                                "dict_from_pairs: tuple's first element must be str, got {}",
                                other.type_name()
                            ))
                        }
                    };
                    out.insert(k, pair[1].clone());
                }
                ok!(Value::Dict(Rc::new(RefCell::new(out.into()))));
            }

            // `dict_to_str(d) -> str` — serialize a `Dict<str, str>` to a
            // stable line-oriented text format: `key1=value1\nkey2=value2…`.
            // Each entry on its own line; BTreeMap key order so the output
            // is deterministic (round-trippable + diff-friendly). Non-string
            // values are converted via `display`; keys containing `=` or
            // `\n` are rejected to keep the format unambiguous.
            "dict_to_str" => {
                want(1)?;
                let d = match &args[0] {
                    Value::Dict(d) => d.clone(),
                    other => {
                        return panic(format!(
                            "dict_to_str: expected dict, got {}",
                            other.type_name()
                        ))
                    }
                };
                let mut out = String::new();
                for (k, v) in d.borrow().iter() {
                    // Un-representable key/value is a recoverable condition, not
                    // a host crash: return `Err(msg)` so the caller can react
                    // (BUG_HUNT #20). `no exceptions — Result everywhere`.
                    if k.contains('=') || k.contains('\n') {
                        ok!(Value::Err(VBox::new(Value::Str(Rc::new(format!(
                            "dict_to_str: key '{k}' contains an unrepresentable char (= or newline)"
                        ))))));
                    }
                    let vs = display(v);
                    if vs.contains('\n') {
                        ok!(Value::Err(VBox::new(Value::Str(Rc::new(format!(
                            "dict_to_str: value for key '{k}' contains a newline (unsupported)"
                        ))))));
                    }
                    out.push_str(k);
                    out.push('=');
                    out.push_str(&vs);
                    out.push('\n');
                }
                ok!(Value::Ok(VBox::new(Value::Str(Rc::new(out)))));
            }
            // `dict_from_str(s) -> Dict` — inverse of `dict_to_str`.
            // Splits `s` into lines, each line at the FIRST `=` into
            // (key, value). All values are stored as `str` — caller
            // converts via `parse_int` / `parse_float` if needed.
            // Trailing newline is allowed; empty AND malformed lines are
            // skipped (lenient, #31). Use `dict_try_from_str` for strict
            // Result-returning parsing.
            "dict_from_str" => {
                // BUG_HUNT #31: a malformed line no longer PANICS (aborting the
                // whole program on untrusted input). `dict_from_str` is lenient —
                // it SKIPS malformed lines (like it already skips empty lines) —
                // and `dict_try_from_str` is the strict, Result-returning sibling
                // for callers that want to reject malformed input recoverably.
                want(1)?;
                let s = as_str(&args[0])?;
                let mut out = std::collections::BTreeMap::new();
                for line in s.lines() {
                    if line.is_empty() {
                        continue;
                    }
                    if let Some((k, v)) = line.split_once('=') {
                        out.insert(k.to_string(), Value::Str(Rc::new(v.to_string())));
                    }
                    // malformed (no '=') → skipped (lenient).
                }
                ok!(Value::Dict(Rc::new(RefCell::new(out.into()))));
            }
            // BUG_HUNT #31: strict variant — a malformed line is a recoverable
            // `Err(message)`, not a panic. The language's "Result, not
            // exceptions" parse-on-untrusted-input form.
            "dict_try_from_str" => {
                want(1)?;
                let s = as_str(&args[0])?;
                let mut out = std::collections::BTreeMap::new();
                for line in s.lines() {
                    if line.is_empty() {
                        continue;
                    }
                    match line.split_once('=') {
                        Some((k, v)) => {
                            out.insert(k.to_string(), Value::Str(Rc::new(v.to_string())));
                        }
                        None => {
                            ok!(Value::Err(VBox::new(Value::Str(Rc::new(format!(
                                "dict_try_from_str: malformed line '{line}' (expected key=value)"
                            ))))));
                        }
                    }
                }
                ok!(Value::Ok(VBox::new(Value::Dict(Rc::new(RefCell::new(out.into()))))));
            }

            // `dict_merge(d1, d2) -> Dict` — union of two dicts. Right-
            // biased on collision (values in `d2` win when both have the
            // same key). Returns a fresh dict; the inputs are unchanged.
            "dict_merge" => {
                want(2)?;
                let d1 = match &args[0] {
                    Value::Dict(d) => d.clone(),
                    other => {
                        return panic(format!(
                            "dict_merge: expected dict, got {}",
                            other.type_name()
                        ))
                    }
                };
                let d2 = match &args[1] {
                    Value::Dict(d) => d.clone(),
                    other => {
                        return panic(format!(
                            "dict_merge: expected dict, got {}",
                            other.type_name()
                        ))
                    }
                };
                let mut out: std::collections::BTreeMap<String, Value> = (**d1.borrow()).clone();
                for (k, v) in d2.borrow().iter() {
                    out.insert(k.clone(), v.clone());
                }
                ok!(Value::Dict(Rc::new(RefCell::new(out.into()))));
            }

            // `arr_max_by(xs, key_fn)` / `arr_min_by(xs, key_fn)` —
            // pick the element that maximizes / minimizes the closure's
            // numeric output. Folds three calls (arr_map + arr_argmax +
            // index) into one. Panics on an empty array (no sensible
            // default for an unbounded ordering).
            "arr_max_by" | "arr_min_by" => {
                want(2)?;
                let xs = match &args[0] {
                    Value::Array(v) => v.clone(),
                    other => {
                        return panic(format!("{name}: expected array, got {}", other.type_name()))
                    }
                };
                let Some(first) = xs.first() else {
                    return panic(format!("{name}: array is empty"));
                };
                let key_fn = &args[1];
                let pick_max = name == "arr_max_by";
                let to_f = |v: Value| -> Result<f64, Flow> {
                    match v {
                        Value::Int(n) => Ok(n as f64),
                        Value::Float(f) => Ok(f),
                        other => Err(Flow::Panic(format!("{name}: key fn must return numeric, got {}",
                        other.type_name()).into())),
                    }
                };
                let mut best_key = to_f(self.call_closure_arg(key_fn, [first.clone()])?)?;
                let mut best = first;
                for x in xs.iter().skip(1) {
                    let k = to_f(self.call_closure_arg(key_fn, [x.clone()])?)?;
                    if (pick_max && k > best_key) || (!pick_max && k < best_key) {
                        best_key = k;
                        best = x;
                    }
                }
                ok!(best);
            }
            // `arr_take_while(xs, pred)` — prefix that satisfies pred,
            // up to (not including) the first failing element. The
            // streaming-prefix dual of arr_filter.
            "arr_take_while" => {
                want(2)?;
                let xs = match &args[0] {
                    Value::Array(v) => v.clone(),
                    other => {
                        return panic(format!(
                            "arr_take_while: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let pred = &args[1];
                let mut out = Vec::new();
                for x in xs.iter() {
                    let r = self.call_closure_arg(pred, [x.clone()])?;
                    match r {
                        Value::Bool(true) => out.push(x),
                        Value::Bool(false) => break,
                        other => {
                            return panic(format!(
                                "arr_take_while: predicate must return bool, got {}",
                                other.type_name()
                            ))
                        }
                    }
                }
                ok!(Value::Array(Rc::new(out.into())));
            }
            // `arr_drop_while(xs, pred)` — skip leading elements that
            // satisfy pred, keep the rest. Complement of arr_take_while.
            "arr_drop_while" => {
                want(2)?;
                let xs = match &args[0] {
                    Value::Array(v) => v.clone(),
                    other => {
                        return panic(format!(
                            "arr_drop_while: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let pred = &args[1];
                let mut still_dropping = true;
                let mut out = Vec::new();
                for x in xs.iter() {
                    if still_dropping {
                        let r = self.call_closure_arg(pred, [x.clone()])?;
                        match r {
                            Value::Bool(true) => continue,
                            Value::Bool(false) => still_dropping = false,
                            other => {
                                return panic(format!(
                                    "arr_drop_while: predicate must return bool, got {}",
                                    other.type_name()
                                ))
                            }
                        }
                    }
                    out.push(x);
                }
                ok!(Value::Array(Rc::new(out.into())));
            }
            // `dict_each(d, f)` — iterate (k, v) pairs via a closure
            // for side effects. Closure takes (str, V); return is
            // ignored. Useful for "print every entry" or "write each
            // to disk" patterns where you don't want to materialize
            // a new dict via dict_map_values.
            "dict_each" => {
                want(2)?;
                let d = match &args[0] {
                    Value::Dict(d) => d.clone(),
                    other => {
                        return panic(format!(
                            "dict_each: expected dict, got {}",
                            other.type_name()
                        ))
                    }
                };
                let f = &args[1];
                let pairs: Vec<(String, Value)> = d
                    .borrow()
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                for (k, v) in pairs {
                    let _ = self.call_closure_arg(f, [Value::Str(Rc::new(k)), v])?;
                }
                ok!(Value::Unit);
            }

            // `arr_group_by(xs, key_fn) -> Dict[str, [T]]` — bucket the
            // array by a closure that maps each element to a string key.
            // Stable: elements appear in their input order within each
            // bucket. The natural "frequency table" / "by-category"
            // reduction.
            "arr_group_by" => {
                want(2)?;
                let xs = match &args[0] {
                    Value::Array(v) => v.clone(),
                    other => {
                        return panic(format!(
                            "arr_group_by: expected array, got {}",
                            other.type_name()
                        ))
                    }
                };
                let key_fn = &args[1];
                let mut out: std::collections::BTreeMap<String, Vec<Value>> =
                    std::collections::BTreeMap::new();
                for x in xs.iter() {
                    let k = self.call_closure_arg(key_fn, [x.clone()])?;
                    let key = match k {
                        Value::Str(s) => Rc::unwrap_or_clone(s),
                        other => {
                            return panic(format!(
                                "arr_group_by: key fn must return str, got {}",
                                other.type_name()
                            ))
                        }
                    };
                    out.entry(key).or_default().push(x);
                }
                let map: std::collections::BTreeMap<String, Value> = out.into_iter().map(|(k, v)| (k, Value::Array(Rc::new(v.into())))).collect();
                ok!(Value::Dict(Rc::new(RefCell::new(map.into()))));
            }
            // `dict_values(d) -> [V]` — values in key-sorted order.
            "dict_values" => {
                want(1)?;
                let d = match &args[0] {
                    Value::Dict(d) => d.clone(),
                    other => {
                        return panic(format!(
                            "dict_values: expected dict, got {}",
                            other.type_name()
                        ))
                    }
                };
                let vals: Vec<Value> = d.borrow().values().cloned().collect();
                ok!(Value::Array(Rc::new(vals.into())));
            }

            // ── ASI: live LLM calls (require `--features asi-runtime`) ───────
            "ai_complete" => {
                want(1)?;
                let prompt = as_str(&args[0])?.to_string();
                let params = "max_tokens=default;temperature=default";
                // R3 §4.2: resolve the tier from the enclosing @[ai(policy(tier))]
                // (default balanced); an unknown tier name is E1302. The resolved
                // tier picks the concrete (model, version) from the host table, so
                // the provenance record names the REAL routed model, not a
                // hardcoded placeholder. (Per-call `tier:` args are deferred until
                // named-arg call syntax — this covers policy + default.)
                let tier = self.current_ai_tier()?;
                // The pre-dispatch gates (R3c budget, run token cap), W1310, the
                // goal and principal, and the R28 ledger row: the prologue every
                // model call shares (AF-4).
                let ctx = self.ai_call_prologue(name, &prompt, tier)?;
                // F2 (ROADMAP §9.5): deterministic REPLAY. With AXON_AI_REPLAY set,
                // a previously-recorded (prompt, model) response is replayed
                // verbatim — no mock, no live call, no API key — so an AI run is
                // exactly reproducible (the auditability backbone). Checked BEFORE
                // mock/live; the recorded token-count drives the (deterministic)
                // cost so the metered cost reproduces too. A miss falls through and
                // the mock/live branches RECORD their response below.
                let replay_model = tier.api_model();
                if let Some((cached, cached_tokens)) = ai_replay_lookup(&prompt, &replay_model) {
                    self.ai_call_record(&ctx, &prompt, params, "replay", cached_tokens);
                    self.settle_run_tokens(settled_reply_tokens(&ctx, &cached));
                    ok!(Value::Ok(VBox::new(Value::Str(Rc::new(cached)))));
                }
                if ai_mock_enabled() {
                    // Deterministic stub — but a fully-stamped provenance record
                    // (mode:"mock") with the REAL per-token cost charged to the
                    // meter, so the audit trail and the cost budget are honest
                    // about what a call costs even under mock. The tier/model are
                    // the RESOLVED routing (the routing is real; only the
                    // response is stubbed), so the cost is the routing's cost.
                    let stub = "Mock summary: the single most important fact, stated concisely."
                        .to_string();
                    self.ai_call_record(&ctx, &prompt, params, "mock", ctx.est_tokens);
                    self.settle_run_tokens(settled_reply_tokens(&ctx, &stub));
                    // Record so a re-run replays this exact response (under mock the
                    // recorded tokens are the deterministic estimate).
                    ai_replay_store(&prompt, &replay_model, &stub, ctx.est_tokens);
                    ok!(Value::Ok(VBox::new(Value::Str(Rc::new(stub)))));
                }
                #[cfg(feature = "asi-runtime")]
                {
                    // Live call: route to the RESOLVED tier's model (R3 — the
                    // live request now actually honors the tier; `strong` reaches
                    // the strong model, not the hardcoded sonnet). The model is
                    // env-overridable per tier for a proxy/gateway deployment.
                    // R3: charge the model's REAL token count (input+output from
                    // `usage`), not the pre-dispatch prompt-length estimate — so
                    // the metered cost matches what the provider actually billed,
                    // and settle the same count against the run token cap (CE-6;
                    // the prologue reserved the worst case before dispatch).
                    ok!(
                        match axon_ai::complete_with_model_usage(&prompt, &replay_model) {
                            Ok((s, real_tokens)) => {
                                self.ai_call_record(&ctx, &prompt, params, "live", real_tokens);
                                self.settle_run_tokens(real_tokens);
                                // Record the live (response, real token-count) so a
                                // re-run with the same AXON_AI_REPLAY file reproduces
                                // this exact response AND cost — the F2 replay engine.
                                ai_replay_store(&prompt, &replay_model, &s, real_tokens);
                                Value::Ok(VBox::new(Value::Str(Rc::new(s))))
                            }
                            Err(e) => self.ai_live_failure(&ctx, &prompt, params, e),
                        }
                    );
                }
                #[cfg(not(feature = "asi-runtime"))]
                {
                    // Offline (no live model compiled in, mock not set). R3 §3.3:
                    // a declared `@[ai(policy(fallback: …))]` keeps the program
                    // total — return Ok(fallback) stamped mode:"fallback" so the
                    // audit trail never mistakes it for a model answer. With no
                    // fallback in scope this is E1300, not a generic panic: a
                    // program that wants to run offline MUST declare a fallback.
                    if let Some(fallback) = self.current_ai_fallback() {
                        // Fallback: NO model was reached, so NO cost is charged
                        // (the record is 0). The cost meter only reflects calls
                        // that actually dispatched to a (mock or live) model.
                        // Same ceiling as every other durable write — see the
                        // agent_action guard above.
                        if self.provenance_write_permitted() {
                            append_ai_call_jsonl(
                                &ctx.caller,
                                &prompt,
                                tier.as_str(),
                                "none",
                                "offline",
                                params,
                                "fallback",
                                "offline: no model reachable",
                                0.0,
                                &ctx.goal,
                                "AI",
                                &ctx.principal,
                            );
                        }
                        ok!(Value::Ok(VBox::new(Value::Str(Rc::new(fallback)))));
                    }
                    ai_policy_err(format!(
                        "[{}] `ai_complete` cannot run: no model reachable and no \
                         @[ai(policy(fallback: …))] in scope — declare a fallback to run \
                         offline (or set AXON_AI_MOCK=1 / build --features asi-runtime)",
                        crate::error::E1300,
                    ))
                }
            }
            // The five `ai_extract::<T>` runtime targets (`builtins::ai_extract_target`).
            // `ai_extract_{i64,f64,bool}` have no `BUILTINS` row: only the
            // turbofish dispatch reaches them (`eval_ai_extract`).
            "ai_extract_i64"
            | "ai_extract_f64"
            | "ai_extract_bool"
            | "ai_extract_uncertain_i64"
            | "ai_extract_uncertain_f64" => {
                want(1)?;
                ok!(self.ai_extract(name, as_str(&args[0])?)?);
            }

            // ── Phase 13: Probabilistic distribution builtins ───────────────────
            // Pure helpers (CDF/PDF/moments) — no RNG, no side effects.
            // Impure sampling variants share the same section but carry the
            // "Random" effect row (enforced in builtins.rs is_impure_builtin).
            "gaussian_pdf" => {
                want(3)?;
                let mu = as_float(&args[0])?;
                let sigma = as_float(&args[1])?;
                let x = as_float(&args[2])?;
                if sigma <= 0.0 {
                    return panic(format!("gaussian_pdf: sigma must be > 0 (got {sigma})"));
                }
                let z = (x - mu) / sigma;
                let pdf = (-0.5 * z * z).exp() / (sigma * (2.0 * std::f64::consts::PI).sqrt());
                ok!(Value::Float(pdf));
            }

            "gaussian_cdf" => {
                want(3)?;
                let mu = as_float(&args[0])?;
                let sigma = as_float(&args[1])?;
                let x = as_float(&args[2])?;
                if sigma <= 0.0 {
                    return panic(format!("gaussian_cdf: sigma must be > 0 (got {sigma})"));
                }
                let z = (x - mu) / (sigma * std::f64::consts::SQRT_2);
                ok!(Value::Float(0.5 * (1.0 + erf_approx(z))));
            }

            "gaussian_sample" => {
                want(2)?;
                let mu = as_float(&args[0])?;
                let sigma = as_float(&args[1])?;
                if sigma <= 0.0 {
                    return panic(format!("gaussian_sample: sigma must be > 0 (got {sigma})"));
                }
                ok!(Value::Float(mu + sigma * std_normal_sample(&|| self.rng_next())?));
            }

            "beta_mean" => {
                want(2)?;
                let alpha = as_float(&args[0])?;
                let beta_b = as_float(&args[1])?;
                if alpha <= 0.0 || beta_b <= 0.0 {
                    return panic(format!(
                        "beta_mean: alpha and beta_b must be > 0 (got {alpha}, {beta_b})"
                    ));
                }
                ok!(Value::Float(alpha / (alpha + beta_b)));
            }

            "beta_variance" => {
                want(2)?;
                let alpha = as_float(&args[0])?;
                let beta_b = as_float(&args[1])?;
                if alpha <= 0.0 || beta_b <= 0.0 {
                    return panic(format!(
                        "beta_variance: alpha and beta_b must be > 0 (got {alpha}, {beta_b})"
                    ));
                }
                let s = alpha + beta_b;
                ok!(Value::Float((alpha * beta_b) / (s * s * (s + 1.0))));
            }

            "beta_cdf" => {
                want(3)?;
                let alpha = as_float(&args[0])?;
                let beta_b = as_float(&args[1])?;
                let x = as_float(&args[2])?;
                if alpha <= 0.0 || beta_b <= 0.0 {
                    return panic(format!(
                        "beta_cdf: alpha and beta_b must be > 0 (got {alpha}, {beta_b})"
                    ));
                }
                ok!(Value::Float(reg_inc_beta(alpha, beta_b, x)));
            }

            "beta_sample" => {
                want(2)?;
                let alpha = as_float(&args[0])?;
                let beta_b = as_float(&args[1])?;
                if alpha <= 0.0 || beta_b <= 0.0 {
                    return panic(format!(
                        "beta_sample: alpha and beta_b must be > 0 (got {alpha}, {beta_b})"
                    ));
                }
                // Beta(alpha, beta_b) = Gamma(alpha) / (Gamma(alpha) + Gamma(beta_b))
                let ga = gamma_sample(alpha, &|| self.rng_next())?;
                let gb = gamma_sample(beta_b, &|| self.rng_next())?;
                let s = ga + gb;
                ok!(Value::Float(if s > 0.0 {
                    ga / s
                } else {
                    alpha / (alpha + beta_b)
                }));
            }

            "categorical_mean" => {
                want(1)?;
                let probs = match &args[0] {
                    Value::Array(v) => v.clone(),
                    other => {
                        return panic(format!(
                            "categorical_mean: expected [f64], got {}",
                            other.type_name()
                        ))
                    }
                };
                if probs.is_empty() {
                    return panic("categorical_mean: probs must be non-empty".to_string());
                }
                let mean: f64 = probs
                    .vals()
                    .iter()
                    .enumerate()
                    .map(|(i, v)| {
                        i as f64
                            * match v {
                                Value::Float(f) => *f,
                                Value::Int(n) => *n as f64,
                                _ => 0.0,
                            }
                    })
                    .sum();
                ok!(Value::Float(mean));
            }

            "categorical_variance" => {
                want(1)?;
                let probs = match &args[0] {
                    Value::Array(v) => v.clone(),
                    other => {
                        return panic(format!(
                            "categorical_variance: expected [f64], got {}",
                            other.type_name()
                        ))
                    }
                };
                if probs.is_empty() {
                    return panic("categorical_variance: probs must be non-empty".to_string());
                }
                let mean: f64 = probs
                    .vals()
                    .iter()
                    .enumerate()
                    .map(|(i, v)| {
                        i as f64
                            * match v {
                                Value::Float(f) => *f,
                                Value::Int(n) => *n as f64,
                                _ => 0.0,
                            }
                    })
                    .sum();
                let e_x2: f64 = probs
                    .vals()
                    .iter()
                    .enumerate()
                    .map(|(i, v)| {
                        (i as f64)
                            * (i as f64)
                            * match v {
                                Value::Float(f) => *f,
                                Value::Int(n) => *n as f64,
                                _ => 0.0,
                            }
                    })
                    .sum();
                ok!(Value::Float(e_x2 - mean * mean));
            }

            "categorical_cdf" => {
                want(2)?;
                let probs = match &args[0] {
                    Value::Array(v) => v.clone(),
                    other => {
                        return panic(format!(
                            "categorical_cdf: expected [f64], got {}",
                            other.type_name()
                        ))
                    }
                };
                let k = as_int(&args[1])?;
                if probs.is_empty() {
                    return panic("categorical_cdf: probs must be non-empty".to_string());
                }
                if k < 0 {
                    ok!(Value::Float(0.0));
                }
                let k_usize = k as usize;
                let cdf: f64 = probs
                    .vals()
                    .iter()
                    .take(k_usize + 1)
                    .map(|v| match v {
                        Value::Float(f) => *f,
                        Value::Int(n) => *n as f64,
                        _ => 0.0,
                    })
                    .sum::<f64>()
                    .min(1.0);
                ok!(Value::Float(cdf));
            }

            "categorical_sample" => {
                want(1)?;
                let probs = match &args[0] {
                    Value::Array(v) => v.clone(),
                    other => {
                        return panic(format!(
                            "categorical_sample: expected [f64], got {}",
                            other.type_name()
                        ))
                    }
                };
                if probs.is_empty() {
                    return panic("categorical_sample: probs must be non-empty".to_string());
                }
                let u = (self.rng_next()? >> 11) as f64 / 9_007_199_254_740_992.0;
                let mut cum = 0.0;
                let mut result = probs.len() as i64 - 1;
                for (i, v) in probs.vals().iter().enumerate() {
                    let p = match v {
                        Value::Float(f) => *f,
                        Value::Int(n) => *n as f64,
                        _ => 0.0,
                    };
                    cum += p;
                    if u < cum {
                        result = i as i64;
                        break;
                    }
                }
                ok!(Value::Int(result));
            }

            // ── R17 HAL builtins — interp stubs (codegen-only) ──────────────────
            // Raw hardware access cannot be emulated in the tree-walking interpreter;
            // these builtins only run in a compiled freestanding binary.  An honest
            // E0910 abort is safer than a silent wrong result.
            "ptr_from_addr" | "volatile_load_u8" | "volatile_load_u16" | "volatile_load_u32"
            | "volatile_load_u64" | "volatile_store_u8" | "volatile_store_u16"
            | "volatile_store_u32" | "volatile_store_u64" | "hlt" | "cli" | "sti"
            | "port_out_u8" | "port_in_u8"
            // R25: Zephyr console hook — no Zephyr host device under `axon run`.
            | "zephyr_console_putc"
            // R17 Slice 2: SMP atomics — no shared-memory hardware under `axon run`.
            | "atomic_load_i64" | "atomic_store_i64"
            | "atomic_fetch_add_i64" | "atomic_cas_i64" => {
                Err(crate::interp::Flow::Panic(format!("[E0910] `{name}` is a HAL builtin — it requires native codegen \
                 (`axon build --freestanding`) and cannot run in the interpreter. \
                 Use `axon check` to type-check the kernel source without running it.").into()))
            }

            // R23 eBPF helpers — there is no kernel under the tree-walking
            // interpreter, so these only run inside a compiled .bpf.o. Refuse
            // cleanly (E0910), exactly like the R17 HAL leaves.
            "bpf_map_lookup_elem" | "bpf_map_value_add" | "bpf_ktime_get_ns"
            | "bpf_get_smp_processor_id" => {
                Err(crate::interp::Flow::Panic(format!("[E0910] `{name}` is a BPF helper — it requires `axon build --target bpf` \
                 (there is no kernel under `axon run`). Use `axon check` to type-check the \
                 eBPF program source without running it.").into()))
            }

            _ => Ok(None),
        }
    }
}

// ── Phase 13 math helpers ─────────────────────────────────────────────────────

/// erf(x) approximation — Abramowitz & Stegun 7.1.26, max error ≤ 1.5e-7.
fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

/// Standard normal sample via Box-Muller transform. Draws come from `rng`,
/// the running frame's kernel stream (`Interp::rng_next`).
fn std_normal_sample(rng: &dyn Fn() -> Result<u64, Flow>) -> Result<f64, Flow> {
    let u1 = ((rng()? >> 11) as f64 / 9_007_199_254_740_992.0).max(1e-300);
    let u2 = (rng()? >> 11) as f64 / 9_007_199_254_740_992.0;
    Ok((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos())
}

/// Gamma(k) sample via Marsaglia-Tsang "squeeze" method.
/// Works for any k > 0 (uses k < 1 reduction: Gamma(k) = Gamma(k+1) * U^(1/k)).
fn gamma_sample(k: f64, rng: &dyn Fn() -> Result<u64, Flow>) -> Result<f64, Flow> {
    if !k.is_finite() || k <= 0.0 {
        return Err(Flow::Panic(format!("gamma_sample: shape k must be > 0 and finite (got {k})").into()));
    }
    if k < 1.0 {
        let u = ((rng()? >> 11) as f64 / 9_007_199_254_740_992.0).max(1e-300);
        return Ok(gamma_sample(k + 1.0, rng)? * u.powf(1.0 / k));
    }
    let d = k - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = std_normal_sample(rng)?;
        let v_inner = 1.0 + c * x;
        if v_inner <= 0.0 {
            continue;
        }
        let v = v_inner * v_inner * v_inner;
        let u = ((rng()? >> 11) as f64 / 9_007_199_254_740_992.0).max(1e-300);
        let x2 = x * x;
        if u < 1.0 - 0.0331 * x2 * x2 {
            return Ok(d * v);
        }
        if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
            return Ok(d * v);
        }
    }
}

/// Regularized incomplete beta I_x(a, b) via Lentz continued fraction.
/// Returns P(X ≤ x) for X ~ Beta(a, b). Clamped to [0, 1].
fn reg_inc_beta(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    // Use symmetry for numerical stability when x > (a+1)/(a+b+2)
    let sym = (a + 1.0) / (a + b + 2.0);
    if x > sym {
        return 1.0 - reg_inc_beta(b, a, 1.0 - x);
    }
    // log of Beta(a, b) via Stirling-accurate log-gamma approximation
    let lbeta_val = log_gamma(a) + log_gamma(b) - log_gamma(a + b);
    let front = (a * x.ln() + b * (1.0 - x).ln() - lbeta_val).exp() / a;
    front * beta_cf(a, b, x)
}

/// Log-gamma via Lanczos approximation (g=7, n=9 coefficients, ~15 digits).
fn log_gamma(z: f64) -> f64 {
    const G: f64 = 7.0;
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_312_2e-7,
    ];
    if z < 0.5 {
        // Reflection: Γ(z)Γ(1-z) = π/sin(πz)
        std::f64::consts::PI.ln() - (std::f64::consts::PI * z).sin().ln() - log_gamma(1.0 - z)
    } else {
        let z = z - 1.0;
        let x = C[0]
            + C[1..]
                .iter()
                .enumerate()
                .map(|(i, &c)| c / (z + i as f64 + 1.0))
                .sum::<f64>();
        let t = z + G + 0.5;
        (2.0 * std::f64::consts::PI).sqrt().ln() + x.ln() + (z + 0.5) * t.ln() - t
    }
}

/// Lentz's continued fraction for the incomplete beta function.
/// Evaluates the CF expansion convergent to beta_cf(a, b, x).
fn beta_cf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_ITER: usize = 200;
    const EPS: f64 = 3.0e-7;
    const TINY: f64 = 1.0e-30;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0_f64;
    let mut d = (1.0 - qab * x / qap).abs().max(TINY);
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=MAX_ITER {
        let m = m as f64;
        let m2 = 2.0 * m;
        // Even step
        let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = (1.0 + aa * d).abs().max(TINY);
        c = (1.0 + aa / c).abs().max(TINY);
        d = 1.0 / d;
        h *= d * c;
        // Odd step
        let aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = (1.0 + aa * d).abs().max(TINY);
        c = (1.0 + aa / c).abs().max(TINY);
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() < EPS {
            break;
        }
    }
    h
}
