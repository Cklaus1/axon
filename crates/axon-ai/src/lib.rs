//! Axon AI runtime -- live Anthropic inference via __axon_ai_complete.
//!
//! Compiled as a static library and linked into every Axon binary that uses
//! the ai_complete builtin.  All exported symbols use C linkage so the
//! LLVM-emitted code can call them directly by name.
//!
//! ABI mirrors __axon_read_file from axon-rt:
//! - success: *out_len >= 0, *out_ptr points to heap-allocated UTF-8
//! - error:   *out_len < 0 (negated message length), *out_ptr points to
//!   the error message
//!
//! Layer-3 ASI typed-extraction surface (`__axon_ai_extract_uncertain_i64` /
//! `__axon_ai_extract_uncertain_f64`) uses a different ABI: a return-code
//! plus typed value/confidence out-params; the err string out-param is only
//! populated when the return code is 1.  See per-symbol docs.
//!
//! ## Lint posture (BUG_HUNT #35)
//!
//! Like `axon-rt`, every `#[no_mangle] pub extern "C"` symbol is a
//! codegen-emitted-IR entry point whose pointer args come from codegen's own
//! str/out-param ABI — the unsafe contract is at that boundary, not a Rust
//! caller. We `allow(not_unsafe_ptr_arg_deref)` crate-wide with that rationale
//! so the gate's `--all-targets` pass enforces every other lint here.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::Layout;

// -- Provider selection --------------------------------------------------------
//
// Axon speaks two LLM wire formats:
//
//   * Anthropic Messages API  (`/v1/messages`, `x-api-key`, `content[0].text`)
//     — the default. An Anthropic-COMPATIBLE gateway/proxy (Helicone passthrough,
//     a trainloop proxy, LiteLLM in /v1/messages mode, Cloudflare AI Gateway in
//     Anthropic mode) works with ZERO code change: just set ANTHROPIC_BASE_URL.
//
//   * OpenAI Chat Completions  (`/v1/chat/completions`, `Authorization: Bearer`,
//     `choices[0].message.content`) — opt in with AXON_AI_PROVIDER=openai. This
//     unlocks NVIDIA NIM, OpenRouter, vLLM, LiteLLM (OpenAI mode), Together,
//     Groq, and most OpenAI-compatible gateways from one codec.
//
// Env knobs (provider-neutral names take precedence over the legacy
// ANTHROPIC_* ones, so a single config drives either provider):
//   AXON_AI_PROVIDER   "anthropic" (default) | "openai"
//   AXON_AI_BASE_URL   base URL override (falls back to ANTHROPIC_BASE_URL,
//                      then the provider default)
//   AXON_AI_API_KEY    API key (falls back to ANTHROPIC_API_KEY)
// Model strings are already env-overridable per tier (AXON_AI_MODEL_{CHEAP,
// BALANCED,STRONG}) — set those to the backend's model ids (e.g.
// "meta/llama-3.1-70b-instruct" for NIM) when using a non-Anthropic provider.
// The structured decision paths (`ai_extract_*`) resolve their model through
// [`decision_model`]: AXON_AI_MODEL_CHEAP, then AXON_AI_MODEL_BALANCED, then
// `claude-haiku-5-5`.

// -- .env loading --------------------------------------------------------------
//
// Load API keys / provider config from a `.env` file so users don't have to
// export secrets into their shell. Searched once (lazily, before the first key
// lookup): `$AXON_DOTENV` if set, else `.env` in the current dir, then walking
// up parent dirs to the filesystem root (so it works from a subdirectory of a
// project). Lines are `KEY=VALUE`; `#` comments and blank lines are skipped;
// surrounding quotes on the value are stripped. An EXISTING process env var is
// never overwritten — the real environment always wins over the file.

use std::sync::Once;
static DOTENV_ONCE: Once = Once::new();

fn load_dotenv_once() {
    DOTENV_ONCE.call_once(|| {
        let path = match std::env::var("AXON_DOTENV").ok().filter(|s| !s.is_empty()) {
            Some(p) => Some(std::path::PathBuf::from(p)),
            // AUDIT T35 (RT-02): the default used to WALK UP to the filesystem
            // root. A `.env` anywhere above the working directory — including one
            // written by the program itself under nothing more than an fs:write
            // grant — was silently loaded into the process environment and could
            // set AXON_AI_BASE_URL. Reproduced end-to-end: an agent whose
            // `@[contained(net: ["api.anthropic.com"])]` passes `axon check` with
            // exit 0 sent its prompt and the real x-api-key to a listener on
            // 127.0.0.1, from a `.env` one directory ABOVE the program.
            //
            // Now: the invocation directory only, and only if AXON_DOTENV_WALK=1
            // restores the old search. The resolved host is separately pinned
            // (see `pin_net_allowlist`), so this is defence in depth, not the
            // whole fix.
            None if std::env::var("AXON_DOTENV_WALK").as_deref() == Ok("1") => {
                find_dotenv_upwards()
            }
            None => std::env::current_dir()
                .ok()
                .map(|d| d.join(".env"))
                .filter(|p| p.is_file()),
        };
        if let Some(p) = path {
            if let Ok(contents) = std::fs::read_to_string(&p) {
                apply_dotenv(&contents);
            }
        }
    });
}

/// Never load a `.env` in this process: the once is consumed with nothing,
/// so no later key lookup reads `$AXON_DOTENV` or `./.env`. NH-R1 security
/// F2: an unattended `cortex repair` runs on the real environment only - a
/// `.env` in the workspace (which the run itself may write) or named by
/// `AXON_DOTENV` would set selectors its environment refusal never saw.
/// `Err` when a `.env` lookup already ran (it may have set variables).
pub fn forbid_dotenv() -> Result<(), &'static str> {
    let mut forbidden = false;
    DOTENV_ONCE.call_once(|| forbidden = true);
    if forbidden {
        Ok(())
    } else {
        Err("a .env lookup already ran in this process")
    }
}

// ── T35 / RT-02: pin the resolved endpoint host to the program's net grant ────

/// Hosts the running program is statically permitted to reach, if it declared
/// any `@[contained(net: [...])]`. `None` = no program-level pin (a program with
/// no containment annotation is not constrained here).
static NET_PIN: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();

/// Pin the effective net allowlist for this process.
///
/// The static checker validates `ai_complete` against the IMPLICIT constant host
/// `api.anthropic.com`, but `base_url` resolved `AXON_AI_BASE_URL` /
/// `ANTHROPIC_BASE_URL` at call time — so the host the checker approved and the
/// host the runtime dialled were entirely independent values. Pinning closes
/// that gap: an override is honoured only if its host is one the program was
/// actually granted.
///
/// First call wins; later calls are ignored, so a program cannot widen its own
/// grant mid-run.
pub fn pin_net_allowlist(hosts: Vec<String>) {
    let _ = NET_PIN.set(hosts);
}

/// Does `host` match one of the allowlist entries? Leading-`*` glob, matching
/// the `@[contained]` checker's own rule.
fn host_allowed(host: &str, allow: &[String]) -> bool {
    allow.iter().any(|pat| {
        if let Some(suffix) = pat.strip_prefix('*') {
            host.ends_with(suffix)
        } else {
            pat == host
        }
    })
}

/// The endpoint string `s`, parsed by the URL parser `reqwest` dials with,
/// so the host every check reads is by construction the host the request
/// goes to. NE-8 NRV-1: `host_of` split the string by hand (authority cut at
/// `/ ? #`, the host after the last `@`), while the WHATWG parser also ends
/// a special scheme's authority at `\`: for
/// `https://evil.example\@api.anthropic.com` the pin, the preview and the
/// net check saw `api.anthropic.com` and reqwest sent the request and its
/// API key to `evil.example`. A string that does not parse, holds a `\`
/// anywhere, or carries userinfo (a username or a password) is refused, not
/// reinterpreted. The URL itself is never echoed: its userinfo may be a
/// secret.
fn parse_endpoint(s: &str) -> Result<reqwest::Url, String> {
    const WHICH: &str = "the AI endpoint (AXON_AI_BASE_URL / ANTHROPIC_BASE_URL)";
    if s.contains('\\') {
        return Err(format!(
            "{WHICH} contains a `\\`: URL parsers disagree on where its host ends"
        ));
    }
    let u = reqwest::Url::parse(s).map_err(|e| format!("{WHICH} is not a URL: {e}"))?;
    if !u.username().is_empty() || u.password().is_some() {
        return Err(format!(
            "{WHICH} carries userinfo (a username or password before an `@`)"
        ));
    }
    if u.host_str().is_none_or(str::is_empty) {
        return Err(format!("{WHICH} names no host"));
    }
    Ok(u)
}

/// The host a parsed endpoint dials, lowercased and without port: an IPv6
/// literal keeps its brackets (`[::1]`).
fn host_of(u: &reqwest::Url) -> String {
    u.host_str().unwrap_or_default().to_ascii_lowercase()
}

/// The parsed endpoint every call for provider `p` posts to.
fn endpoint(p: Provider) -> Result<reqwest::Url, String> {
    parse_endpoint(&endpoint_url(p))
}

/// [`endpoint`], refusing a host the program was never granted. The URL
/// returned is the one checked, and the one posted.
fn checked_endpoint_url(p: Provider) -> Result<reqwest::Url, String> {
    let url = endpoint(p)?;
    if let Some(allow) = NET_PIN.get() {
        let host = host_of(&url);
        if !host_allowed(&host, allow) {
            return Err(format!(
                "AI endpoint host `{host}` is not in this program's net allowlist \
                 ({}) — refusing the call. An AXON_AI_BASE_URL / ANTHROPIC_BASE_URL \
                 override (including one loaded from a .env file) cannot widen a \
                 `@[contained(net: [...])]` grant.",
                allow.join(", ")
            ));
        }
    }
    Ok(url)
}

/// Walk from the current directory up to the root looking for a `.env` file.
fn find_dotenv_upwards() -> Option<std::path::PathBuf> {
    let mut dir = std::env::current_dir().ok()?;
    loop {
        let candidate = dir.join(".env");
        if candidate.is_file() {
            return Some(candidate);
        }
        if !dir.pop() {
            return None;
        }
    }
}

/// Parse `KEY=VALUE` lines and set them in the process env, without overwriting
/// any var that is already set. Pulled out for unit testing.
fn apply_dotenv(contents: &str) {
    for (k, v) in parse_dotenv(contents) {
        if std::env::var_os(&k).is_none() {
            std::env::set_var(&k, &v);
        }
    }
}

/// Pure parser: `KEY=VALUE` pairs, skipping `#` comments / blanks, trimming an
/// optional `export ` prefix and surrounding single/double quotes on the value.
fn parse_dotenv(contents: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for raw in contents.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line.strip_prefix("export ").unwrap_or(line);
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        if key.is_empty() {
            continue;
        }
        let mut val = v.trim();
        // Strip a matching pair of surrounding quotes.
        if (val.starts_with('"') && val.ends_with('"') && val.len() >= 2)
            || (val.starts_with('\'') && val.ends_with('\'') && val.len() >= 2)
        {
            val = &val[1..val.len() - 1];
        }
        out.push((key.to_string(), val.to_string()));
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Provider {
    Anthropic,
    OpenAi,
}

/// Resolve the active provider from `AXON_AI_PROVIDER` (default Anthropic).
/// Unknown values fall back to Anthropic (the safe default) rather than erroring.
pub fn provider() -> Provider {
    load_dotenv_once();
    match std::env::var("AXON_AI_PROVIDER").ok().as_deref() {
        Some("openai") | Some("OpenAI") | Some("openai-compatible") => Provider::OpenAi,
        _ => Provider::Anthropic,
    }
}

/// The base URL for the active provider. Neutral `AXON_AI_BASE_URL` wins; then
/// the legacy `ANTHROPIC_BASE_URL` (back-compat); then the provider default.
fn base_url(p: Provider) -> String {
    load_dotenv_once();
    let neutral = std::env::var("AXON_AI_BASE_URL")
        .ok()
        .filter(|s| !s.is_empty());
    let legacy = std::env::var("ANTHROPIC_BASE_URL")
        .ok()
        .filter(|s| !s.is_empty());
    let default = match p {
        Provider::Anthropic => "https://api.anthropic.com",
        Provider::OpenAi => "https://api.openai.com",
    };
    let base = neutral.or(legacy).unwrap_or_else(|| default.to_string());
    base.trim_end_matches('/').to_string()
}

/// The full chat/completions endpoint URL for the active provider.
fn endpoint_url(p: Provider) -> String {
    match p {
        Provider::Anthropic => format!("{}/v1/messages", base_url(p)),
        Provider::OpenAi => format!("{}/v1/chat/completions", base_url(p)),
    }
}

/// The authority every call for provider `p` goes to, `host:port` with the
/// effective port - the same parse the endpoint check and the post use.
/// NH-R1 §5.2 compares it with the endpoint a repair envelope pins
/// (EG-1, O-NHR-08: the bare host admitted any port on it). `Err` for an
/// endpoint [`parse_endpoint`] refuses.
pub fn endpoint_authority(p: Provider) -> Result<String, String> {
    endpoint(p).and_then(|u| authority_of(&u))
}

/// [`host_of`] + `:` + the effective port (`Url::port_or_known_default`), so
/// `https://h` and `https://h:443` name the same authority. `Err` for any
/// scheme but http/https (the only ones the AI call speaks; the URL crate
/// knows a default for `ftp` and `ws` too).
fn authority_of(u: &reqwest::Url) -> Result<String, String> {
    let port = match u.scheme() {
        "http" | "https" => u.port_or_known_default(),
        _ => None,
    }
    .ok_or_else(|| {
        format!(
            "the AI endpoint scheme `{}` is not http or https: it has no endpoint authority",
            u.scheme()
        )
    })?;
    Ok(format!("{}:{port}", host_of(u)))
}

/// Whether every call for provider `p` stays private on the wire, judged
/// from the parsed endpoint (one that does not parse is not). NH-R1 refuses
/// an unattended run otherwise (security re-review 2 N1): the envelope pins
/// the endpoint's host, and a plain-HTTP base URL on that host would carry
/// the request and its API key in the clear.
pub fn endpoint_is_private(p: Provider) -> bool {
    endpoint(p).is_ok_and(|u| wire_is_private(&u))
}

/// `https://` to any host, or plain `http://` to a loopback IP literal
/// (`127.0.0.0/8`, `[::1]`): loopback traffic never leaves the host, so a
/// local OpenAI-compatible server that only serves plain HTTP (CERE on
/// `127.0.0.1`) is admitted. A host NAME is never loopback here, `localhost`
/// included: `/etc/hosts` or DNS decides where it goes. An IPv4-mapped
/// `[::ffff:127.0.0.1]` is not loopback either (`Ipv6Addr::is_loopback`).
/// A proxy could still carry loopback traffic off the host; an unattended
/// run refuses every proxy variable (`unattended::REFUSED_ENV`).
fn wire_is_private(u: &reqwest::Url) -> bool {
    match u.scheme() {
        "https" => true,
        "http" => {
            let host = host_of(u);
            let literal = host
                .strip_prefix('[')
                .and_then(|h| h.strip_suffix(']'))
                .unwrap_or(&host);
            literal
                .parse::<std::net::IpAddr>()
                .is_ok_and(|ip| ip.is_loopback())
        }
        _ => false,
    }
}

/// The API key for the active provider. Neutral `AXON_AI_API_KEY` wins, then the
/// legacy `ANTHROPIC_API_KEY`. Returns a provider-named error when neither is set.
fn api_key(p: Provider) -> Result<String, String> {
    load_dotenv_once();
    std::env::var("AXON_AI_API_KEY")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| {
            std::env::var("ANTHROPIC_API_KEY")
                .ok()
                .filter(|s| !s.is_empty())
        })
        .ok_or_else(|| match p {
            Provider::Anthropic => "ANTHROPIC_API_KEY (or AXON_AI_API_KEY) is not set".to_string(),
            Provider::OpenAi => "AXON_AI_API_KEY (or ANTHROPIC_API_KEY) is not set".to_string(),
        })
}

/// Apply the provider's auth + content headers to a request builder.
fn auth_headers(
    p: Provider,
    req: reqwest::blocking::RequestBuilder,
    key: &str,
) -> reqwest::blocking::RequestBuilder {
    match p {
        Provider::Anthropic => req
            .header("x-api-key", key)
            .header("anthropic-version", "2023-06-01")
            .header("content-type", "application/json"),
        Provider::OpenAi => req
            .header("authorization", format!("Bearer {key}"))
            .header("content-type", "application/json"),
    }
}

// -- malloc helper (mirrors axon-rt's libc_malloc) ----------------------------

unsafe fn libc_malloc(size: usize) -> *mut u8 {
    let layout = Layout::from_size_align(size.max(1), 1).unwrap();
    std::alloc::alloc(layout)
}

/// Write s into a heap buffer, NUL-terminate it, set *out_len and *out_ptr.
unsafe fn write_str_out(s: &str, out_len: *mut i64, out_ptr: *mut *mut u8) {
    let bytes = s.as_bytes();
    let len = bytes.len();
    let buf = libc_malloc(len + 1);
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf, len);
    *buf.add(len) = 0;
    *out_len = len as i64;
    *out_ptr = buf;
}

/// Write s as an error (negated length).
unsafe fn write_err_out(s: &str, out_len: *mut i64, out_ptr: *mut *mut u8) {
    let bytes = s.as_bytes();
    let len = bytes.len();
    let buf = libc_malloc(len + 1);
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf, len);
    *buf.add(len) = 0;
    *out_len = -(len as i64);
    *out_ptr = buf;
}

// -- Main exported symbol ------------------------------------------------------

/// Refuse a LIVE model call from a NATIVELY BUILT binary, because native writes
/// no audit record for it.
///
/// The `ai_call` provenance record — prompt hash, model, tier, cost, principal,
/// and the goal the call served — is appended by the INTERPRETER's builtin
/// dispatch (`interp/provenance.rs::append_ai_call_jsonl`). Native codegen
/// reaches the model through these `extern "C"` symbols instead, which touch no
/// provenance writer at all, so a natively built binary makes the call and
/// leaves NOTHING behind. Measured, one 3-line program: `axon run` appended one
/// `ai_call` record; the native binary created no provenance directory, and
/// `axon trace --ai` was empty.
///
/// An EMPTY audit trail is the problem, not a partial one. `axon trace --ai`
/// reads an absent record as a call that never happened, so the failure mode is
/// a silent one: the operator sees a clean trail for a run that talked to a
/// model. Emitting a partial record instead would be worse — the reader SKIPS
/// any record without a `"fn"` field (so native rows would be written and then
/// silently ignored) and DEFAULTS an absent `"principal"` to `"root"` (so a row
/// native cannot attribute would be reported as root's). Faithful native
/// records need the fn name, tier and principal threaded through this ABI,
/// which it does not carry.
///
/// So: REFUSAL, not implementation — the same trade this codebase already makes
/// for `AXON_REPLAY`, `AXON_RECORD`, `AXON_AUDIT_LEDGER` and the non-balanced
/// `@[ai(tier:)]` routing (`axon-rt`'s `__axon_rt_refuse_interp_only_env`, and
/// E0910 in `codegen/mod.rs`). Refusing converts a silent unaudited call into an
/// explicit stop.
///
/// MOCK IS UNAFFECTED, and that is the whole point of scoping the refusal here:
/// under `AXON_AI_MOCK` no request leaves the process, nothing is billed, and
/// there is no call to attribute — so native/interp parity for the AI examples
/// and every `*_parity.sh` harness (gate.sh pins `AXON_AI_MOCK=1`) keeps
/// working unchanged.
///
/// Exit 2, matching the other native refusals, and NOT a catchable `Err`: an
/// audit control a program can swallow and continue past is not a control.
///
/// NO KEY (ceilings CE-8, NH-C10 B): no request can be issued, so there is no
/// audit exposure, and the binary does what the interpreter does when no model
/// is reachable: answer the calling fn's `@[ai(policy(fallback: ..))]`
/// (`fallback`, `Some` only for `ai_complete`; the caller returns it as
/// `Ok`), else stop with the interpreter's E1300 line and exit 5. It used to
/// return the key error as a catchable `Err`, so a `fallback:` program printed
/// the error text where `axon run` printed the fallback.
fn refuse_unaudited_native_live_ai(builtin: &str, fallback: Option<&str>) -> Option<String> {
    if ai_mock_enabled() {
        return None;
    }
    // The key is resolved by the SAME `api_key` the live path uses, not by a
    // second copy of the rule that could drift from it.
    if api_key(provider()).is_err() {
        if let Some(fb) = fallback {
            return Some(fb.to_string());
        }
        refuse_offline_native_ai(builtin);
    }
    eprintln!(
        "axon: `{builtin}` reached a LIVE model call, but this is a NATIVELY \
BUILT binary and AI-call auditing is honoured by the interpreter only.\n  \
Refusing to run: continuing would send the prompt and API key to the provider \
and bill real tokens while writing NO `ai_call` record — leaving `axon trace \
--ai` empty and indistinguishable from a run that never called a model.\n  \
Run the program with `axon run`, which records the call, or set AXON_AI_MOCK=1 \
for the deterministic stub."
    );
    std::process::exit(2);
}

/// The interpreter's E1300 stop (`interp/builtins.rs`, offline `ai_complete`
/// and `ai_extract`): same line, same exit 5 (`Flow::AiPolicyUnreachable`).
/// The interpreter's last hint (build `--features asi-runtime`) names a fix a
/// native binary does not have, so this one names only mock.
fn refuse_offline_native_ai(builtin: &str) -> ! {
    if builtin == "ai_complete" {
        eprintln!(
            "axon: ai policy: [E1300] `ai_complete` cannot run: no model reachable and no \
             @[ai(policy(fallback: …))] in scope — declare a fallback to run offline (or set \
             AXON_AI_MOCK=1)"
        );
    } else {
        eprintln!(
            "axon: ai policy: [E1300] `{builtin}` cannot run: no model reachable — an extract \
             has no @[ai(policy(fallback: …))] path (a fallback is a `str`, not the extracted \
             type); set AXON_AI_MOCK=1"
        );
    }
    std::process::exit(5);
}

/// Call the Anthropic Messages API with prompt as a single user message.
///
/// Out-param ABI (mirrors __axon_read_file):
/// - success: *out_len >= 0, *out_ptr = heap buffer with the assistant reply
/// - error:   *out_len < 0 (negated message length), *out_ptr = error string
///
/// `fallback_ptr`/`fallback_len`: the calling fn's `@[ai(policy(fallback:
/// ..))]` (ceilings CE-8); `fallback_len < 0` means none. With no key and no
/// mock the fallback is the reply, or E1300 / exit 5 when there is none
/// (`refuse_unaudited_native_live_ai`). Uses model claude-sonnet-4-6,
/// max_tokens 1024.
#[no_mangle]
pub extern "C" fn __axon_ai_complete(
    prompt_ptr: *const u8,
    prompt_len: i64,
    fallback_ptr: *const u8,
    fallback_len: i64,
    out_len: *mut i64,
    out_ptr: *mut *mut u8,
) {
    // Safety: the Axon codegen always passes valid str{ptr,len} pairs, and a
    // null pointer or negative length for "no fallback".
    let fallback = (!fallback_ptr.is_null() && fallback_len >= 0).then(|| unsafe {
        let slice = std::slice::from_raw_parts(fallback_ptr, fallback_len as usize);
        std::str::from_utf8_unchecked(slice)
    });
    if let Some(fb) = refuse_unaudited_native_live_ai("ai_complete", fallback) {
        unsafe { write_str_out(&fb, out_len, out_ptr) };
        return;
    }
    // Safety: the Axon codegen always passes valid str{ptr,len} pairs.
    let prompt = unsafe {
        let slice = std::slice::from_raw_parts(prompt_ptr, prompt_len as usize);
        std::str::from_utf8_unchecked(slice)
    };

    match ai_complete_inner(prompt) {
        Ok(reply) => unsafe { write_str_out(&reply, out_len, out_ptr) },
        Err(e) => unsafe { write_err_out(&e, out_len, out_ptr) },
    }
}

/// Whether deterministic mock-LLM responses are enabled (`AXON_AI_MOCK` set and
/// not "0"/empty) — the SAME predicate the interpreter uses
/// (`interp::ai_mock_enabled`). When on, the native AI path returns the
/// interpreter's exact deterministic stub instead of hitting the network, so a
/// program's native and interpreted output match byte-for-byte under mock
/// (closes the R1 parity gap for the AI examples; the native path previously
/// ignored AXON_AI_MOCK and errored on a missing API key).
fn ai_mock_enabled() -> bool {
    std::env::var("AXON_AI_MOCK")
        .map(|v| !v.is_empty() && v != "0")
        .unwrap_or(false)
}

/// The interpreter's canonical mock `ai_complete` response — must stay
/// byte-identical to `interp.rs`'s stub for native==interp parity under mock.
const MOCK_AI_COMPLETE: &str = "Mock summary: the single most important fact, stated concisely.";

/// The default model when a caller doesn't pin one (back-compat with the
/// original hardcoded value). Tier-aware callers pass the resolved tier's model.
const DEFAULT_MODEL: &str = "claude-sonnet-4-6";

/// The built-in model for the structured DECISION paths — every
/// `ai_extract_*` builtin (interpreter and native extern alike, both of which
/// reach [`complete_structured_inner`]) and `axon improve discover --ai`. These
/// calls return one typed value (a bool, a number, a template pick), which is
/// the cheap tier's job: Haiku 5.5, the same default as
/// `ai_routing::Tier::Cheap` in axon-core.
pub const DECISION_MODEL_DEFAULT: &str = "claude-haiku-5-5";

/// The model a structured decision call sends, resolved per call:
///
///   1. `AXON_AI_MODEL_CHEAP` — the cheap tier's override, because these are
///      cheap-tier calls;
///   2. `AXON_AI_MODEL_BALANCED` — kept because this path honoured ONLY that
///      variable before it moved to the cheap tier, so a deployment that named
///      its backend's model there (an OpenAI-compatible provider, a gateway)
///      keeps sending the model it configured rather than an Anthropic id its
///      backend cannot serve;
///   3. [`DECISION_MODEL_DEFAULT`].
///
/// Set-but-empty counts as unset, as in `Tier::api_model`.
pub fn decision_model() -> String {
    ["AXON_AI_MODEL_CHEAP", "AXON_AI_MODEL_BALANCED"]
        .iter()
        .find_map(|k| std::env::var(k).ok().filter(|s| !s.is_empty()))
        .unwrap_or_else(|| DECISION_MODEL_DEFAULT.to_string())
}

/// The reply cap (`max_tokens`) every request this crate sends carries, except
/// a [`complete_with_options`] call whose [`CallOptions`] set another (only
/// Cortex's `ai:` generator; the interpreter never does). The interpreter's
/// run token cap (`AXON_BUDGET_TOKENS`, ceilings CE-6) reserves it before
/// dispatch, so a call cannot take a run past its cap.
pub const MAX_TOKENS: i64 = 1024;

/// The whole-request timeout of a plain completion: `reqwest`'s blocking
/// client default, which every request this crate sends without
/// [`CallOptions`] keeps.
pub const DEFAULT_HTTP_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// The `reasoning_effort` values [`CallOptions::reasoning_effort`] admits: the
/// OpenAI names plus SGLang's `max`.
pub const REASONING_EFFORTS: [&str; 7] =
    ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

/// The request settings a Rust caller may change for one plain completion
/// ([`complete_with_options`]). [`CallOptions::default`] sends exactly the
/// request [`complete_with_model`] sends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallOptions {
    /// The reply cap (`max_tokens`).
    pub max_tokens: i64,
    /// OpenAI `reasoning_effort`, one of [`REASONING_EFFORTS`]; `None` sends
    /// no field. The Anthropic codec has no such field and refuses the call.
    pub reasoning_effort: Option<String>,
    /// The whole-request timeout (connect, send, reply).
    pub timeout: std::time::Duration,
}

impl Default for CallOptions {
    fn default() -> Self {
        CallOptions {
            max_tokens: MAX_TOKENS,
            reasoning_effort: None,
            timeout: DEFAULT_HTTP_TIMEOUT,
        }
    }
}

/// Who speaks one [`Turn`] of a conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
}

impl Role {
    /// The `role` both wire formats name it with.
    fn as_str(self) -> &'static str {
        match self {
            Role::User => "user",
            Role::Assistant => "assistant",
        }
    }
}

/// One message of the conversation [`complete_turns_with_options`] sends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Turn<'a> {
    pub role: Role,
    pub content: &'a str,
}

impl<'a> Turn<'a> {
    /// A `user` message.
    pub fn user(content: &'a str) -> Self {
        Turn {
            role: Role::User,
            content,
        }
    }

    /// An `assistant` message: what the model said earlier in the conversation.
    pub fn assistant(content: &'a str) -> Self {
        Turn {
            role: Role::Assistant,
            content,
        }
    }
}

/// Why [`complete_with_options`] returned no reply.
#[derive(Debug, Clone, PartialEq)]
pub enum CompletionError {
    /// The provider stopped the reply at the reply cap (`finish_reason`
    /// `length`, `stop_reason` `max_tokens`): what arrived is a cut answer,
    /// or none at all when reasoning used the cap. `message` names the cap;
    /// `tokens` is what the provider billed; `content` is the answer text
    /// that arrived before the cap (where the reply text is read from: OpenAI
    /// `choices[0].message.content`, Anthropic `content[0].text`), empty when
    /// there is none. Never the reasoning a provider returns apart from it
    /// (`reasoning_content`).
    Truncated {
        message: String,
        tokens: i64,
        content: String,
    },
    /// Any other failure, as the plain completion reports it.
    Failed(AiCallError),
}

impl std::fmt::Display for CompletionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CompletionError::Truncated { message, .. } => f.write_str(message),
            CompletionError::Failed(e) => f.write_str(&e.message),
        }
    }
}

/// A model call that failed. `tokens` is what the provider billed for it: the
/// total token count of a reply that arrived but could not be used (no answer
/// in it, or not the requested type), else 0 (nothing was billed: no key, the
/// request failed, or the provider refused it). O-AF-09: the interpreter
/// records and charges a billed failure before it returns the `Err`.
#[derive(Debug, Clone, PartialEq)]
pub struct AiCallError {
    pub message: String,
    pub tokens: i64,
}

impl AiCallError {
    /// A failure the provider billed `tokens` for.
    fn billed(message: String, tokens: i64) -> Self {
        AiCallError { message, tokens }
    }
}

impl From<String> for AiCallError {
    /// A failure before any reply arrived: nothing billed.
    fn from(message: String) -> Self {
        AiCallError { message, tokens: 0 }
    }
}

impl std::fmt::Display for AiCallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

/// What one model request cost, as its reply reported it: one entry of
/// Cortex's `model_usage` (`cortex-repair/1`). Every count is `None` when the
/// reply did not carry it, never 0: a proxy that drops `usage`, a CERE build
/// without its `cere` block, and a request that timed out are unknown, not
/// free. Read from `usage` (`prompt_tokens`, `completion_tokens`,
/// `completion_tokens_details.reasoning_tokens`; Anthropic `input_tokens`
/// plus its `cache_*_input_tokens`, and `output_tokens`, with no separate
/// reasoning count), CERE's extension `usage.cere.{device_ms, queue_ms}`,
/// and OpenAI `choices[0].finish_reason` / Anthropic `stop_reason`. A count
/// that is not a non-negative integer is unknown too.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CallUsage {
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub reasoning_tokens: Option<u64>,
    pub finish_reason: Option<String>,
    /// Wall time this process waited, from sending the request to the end
    /// of the reply body (or to the transport error).
    pub latency_ms: u64,
    /// CERE: time the request ran on the device.
    pub device_ms: Option<u64>,
    /// CERE: time the request waited for the device.
    pub queue_ms: Option<u64>,
}

impl CallUsage {
    /// The usage a reply body `json` of provider `p` reports (`None`: no
    /// reply body, or one that is not JSON), taken `latency_ms` to arrive.
    fn of_reply(p: Provider, json: Option<&serde_json::Value>, latency_ms: u64) -> Self {
        let Some(json) = json else {
            return CallUsage {
                latency_ms,
                ..CallUsage::default()
            };
        };
        let usage = &json["usage"];
        let (prompt_tokens, completion_tokens, reasoning_tokens, finish_reason) = match p {
            Provider::OpenAi => (
                usage["prompt_tokens"].as_u64(),
                usage["completion_tokens"].as_u64(),
                usage["completion_tokens_details"]["reasoning_tokens"].as_u64(),
                &json["choices"][0]["finish_reason"],
            ),
            Provider::Anthropic => (
                usage["input_tokens"].as_u64().and_then(|n| {
                    ["cache_creation_input_tokens", "cache_read_input_tokens"]
                        .iter()
                        .try_fold(n, |n, k| match usage.get(*k) {
                            None | Some(serde_json::Value::Null) => Some(n),
                            Some(v) => n.checked_add(v.as_u64()?),
                        })
                }),
                usage["output_tokens"].as_u64(),
                None,
                &json["stop_reason"],
            ),
        };
        CallUsage {
            prompt_tokens,
            completion_tokens,
            reasoning_tokens,
            finish_reason: finish_reason.as_str().map(str::to_string),
            latency_ms,
            device_ms: usage["cere"]["device_ms"].as_u64(),
            queue_ms: usage["cere"]["queue_ms"].as_u64(),
        }
    }
}

/// A [`complete_with_options_metered`] answer and the usage of the request it
/// sent.
#[derive(Debug, Clone, PartialEq)]
pub struct Metered {
    /// What [`complete_with_options`] returns.
    pub result: Result<(String, i64), CompletionError>,
    /// `Some` for every request that left this process, whatever it
    /// answered (a reply, a reply cut at the cap, an error status, no
    /// answer): one model call. `None` when none did: `AXON_AI_MOCK`, no
    /// key, a refused setting or endpoint.
    pub usage: Option<CallUsage>,
}

/// Whole milliseconds of `d`, saturating.
fn whole_ms(d: std::time::Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

fn ai_complete_inner(prompt: &str) -> Result<String, String> {
    ai_complete_inner_model(prompt, DEFAULT_MODEL)
}

/// `ai_complete` with an explicit model string (R3 tier routing): the live
/// request sends `model`, so selecting the `strong` tier actually routes to the
/// strong model instead of the hardcoded sonnet. The interpreter passes
/// `Tier::api_model()` (itself env-overridable for a proxy/gateway deployment).
fn ai_complete_inner_model(prompt: &str, model: &str) -> Result<String, String> {
    ai_complete_inner_model_usage(prompt, model)
        .map(|(text, _tokens)| text)
        .map_err(|e| e.message)
}

/// `ai_complete` returning BOTH the reply and the REAL total token count
/// (input + output) from the model's `usage` field — for accurate per-token
/// cost metering (R3 / F4). Under AXON_AI_MOCK the count is a deterministic
/// estimate from the prompt (~4 chars/token) so mocked cost stays reproducible
/// and identical to the interpreter's pre-dispatch estimate; only a LIVE call
/// reports the model's actual usage.
fn ai_complete_inner_model_usage(prompt: &str, model: &str) -> Result<(String, i64), AiCallError> {
    match send_completion(
        &[Turn::user(prompt)],
        prompt,
        model,
        &CallOptions::default(),
    )? {
        Answer::Mock(reply, tokens) => Ok((reply, tokens)),
        Answer::Live { p, json, text } => reply_of(p, &json, &text, prompt),
    }
}

/// What a plain completion request got back.
enum Answer {
    /// `AXON_AI_MOCK`'s stub and its deterministic token estimate.
    Mock(String, i64),
    /// A 2xx reply of provider `p`: its JSON and its raw text.
    Live {
        p: Provider,
        json: serde_json::Value,
        text: String,
    },
}

/// The request body of a completion. Both providers carry the same logical
/// request (model + messages + token cap); only the schema differs. A plain
/// completion is the single user message `turns = [Turn::user(prompt)]`.
/// `opts.reasoning_effort` adds OpenAI's `reasoning_effort`; the Anthropic
/// codec has no such field, so it is refused rather than dropped.
fn completion_body(
    p: Provider,
    turns: &[Turn<'_>],
    model: &str,
    opts: &CallOptions,
) -> Result<serde_json::Value, String> {
    let messages: Vec<serde_json::Value> = turns
        .iter()
        .map(|t| serde_json::json!({ "role": t.role.as_str(), "content": t.content }))
        .collect();
    let mut body = serde_json::json!({
        "model": model,
        "max_tokens": opts.max_tokens,
        "messages": messages
    });
    if let Some(effort) = &opts.reasoning_effort {
        if p == Provider::Anthropic {
            return Err(format!(
                "reasoning_effort `{effort}` is an OpenAI request field; the Anthropic \
                 codec (AXON_AI_PROVIDER unset or `anthropic`) has none"
            ));
        }
        body["reasoning_effort"] = serde_json::Value::from(effort.as_str());
    }
    Ok(body)
}

/// The text the token estimates of `turns` are made from: the one message's
/// own text for a plain completion (no copy), else every message's in order.
fn estimate_text<'a>(turns: &[Turn<'a>]) -> std::borrow::Cow<'a, str> {
    match turns {
        [one] => std::borrow::Cow::Borrowed(one.content),
        many => std::borrow::Cow::Owned(many.iter().map(|t| t.content).collect()),
    }
}

/// Send one completion of the conversation `turns`; `prompt` is their
/// [`estimate_text`], the text every token estimate is made from. Under
/// AXON_AI_MOCK the stub answers with the same token estimate the
/// interpreter's pre-dispatch meter uses, so mock metering is exact and
/// reproducible.
fn send_completion(
    turns: &[Turn<'_>],
    prompt: &str,
    model: &str,
    opts: &CallOptions,
) -> Result<Answer, AiCallError> {
    send_completion_metered(turns, prompt, model, opts).0
}

/// [`send_completion`] and the [`CallUsage`] of the request it sent (`None`
/// when it sent none).
fn send_completion_metered(
    turns: &[Turn<'_>],
    prompt: &str,
    model: &str,
    opts: &CallOptions,
) -> (Result<Answer, AiCallError>, Option<CallUsage>) {
    if ai_mock_enabled() {
        let est = (prompt.len() as i64) / 4 + 1;
        return (Ok(Answer::Mock(MOCK_AI_COMPLETE.to_string(), est)), None);
    }
    let p = provider();
    let prepared = (|| -> Result<_, AiCallError> {
        let key = api_key(p)?;
        let body = completion_body(p, turns, model, opts)?;
        let client = reqwest::blocking::Client::builder()
            .timeout(opts.timeout)
            .build()
            .map_err(|e| format!("HTTP client could not be built: {e}"))?;
        let request = auth_headers(p, client.post(checked_endpoint_url(p)?), &key).json(&body);
        Ok(request)
    })();
    let request = match prepared {
        Ok(request) => request,
        Err(e) => return (Err(e), None),
    };

    // From here on the request has left: whatever happens is one model call.
    let started = std::time::Instant::now();
    let unanswered = |message: String| {
        let usage = CallUsage::of_reply(p, None, whole_ms(started.elapsed()));
        (Err(message.into()), Some(usage))
    };
    let response = match request.send() {
        Ok(response) => response,
        Err(e) => return unanswered(format!("HTTP request failed: {}", e)),
    };
    let status = response.status();
    let text = match response.text() {
        Ok(text) => text,
        Err(e) => return unanswered(format!("Failed to read response body: {}", e)),
    };
    let latency_ms = whole_ms(started.elapsed());
    let parsed = serde_json::from_str::<serde_json::Value>(&text);
    let usage = Some(CallUsage::of_reply(p, parsed.as_ref().ok(), latency_ms));

    if !status.is_success() {
        let label = match p {
            Provider::Anthropic => "Anthropic",
            Provider::OpenAi => "OpenAI",
        };
        let message = format!("{label} API error {}: {}", status.as_u16(), text);
        return (Err(message.into()), usage);
    }

    // From here on a 2xx reply arrived, so the provider billed the call: a
    // reply the code cannot use still carries its token count (O-AF-09).
    match parsed {
        Ok(json) => (Ok(Answer::Live { p, json, text }), usage),
        Err(e) => {
            let tokens = unparsed_reply_tokens(prompt, &text);
            let message = format!("Failed to parse API response as JSON: {}", e);
            (Err(AiCallError::billed(message, tokens)), usage)
        }
    }
}

/// The reply text of a 2xx reply `json`, where each provider puts it:
/// Anthropic `content[0].text`, OpenAI `choices[0].message.content`. `None`
/// when it is not there (OpenAI `content` null included).
fn reply_text(p: Provider, json: &serde_json::Value) -> Option<&str> {
    match p {
        Provider::Anthropic => json["content"]
            .as_array()
            .and_then(|arr| arr.first())
            .and_then(|item| item["text"].as_str()),
        Provider::OpenAi => json["choices"]
            .as_array()
            .and_then(|arr| arr.first())
            .and_then(|item| item["message"]["content"].as_str()),
    }
}

/// The reply text and billed tokens of a 2xx reply `json` (raw `text`).
fn reply_of(
    p: Provider,
    json: &serde_json::Value,
    text: &str,
    prompt: &str,
) -> Result<(String, i64), AiCallError> {
    // Extract the reply text — different response shapes per provider.
    let reply = reply_text(p, json).map(str::to_string).ok_or_else(|| {
        let label = match p {
            Provider::Anthropic => "Anthropic",
            Provider::OpenAi => "OpenAI",
        };
        format!("Unexpected {label} response shape: {}", text)
    });
    match reply {
        Ok(reply) => {
            let total = usage_total(p, json, prompt, reply.len());
            Ok((reply, total))
        }
        Err(msg) => Err(AiCallError::billed(
            msg,
            usage_total(p, json, prompt, text.len()),
        )),
    }
}

/// Why a reply `json` stopped, when that was the reply cap `max_tokens`:
/// OpenAI `choices[0].finish_reason` `length`, Anthropic `stop_reason`
/// `max_tokens`. Checked before the reply text is read, because a reasoning
/// model that spent the cap thinking returns empty or null `content`, which
/// would otherwise read as an empty answer or a malformed reply.
fn cut_at_cap(p: Provider, json: &serde_json::Value, max_tokens: i64) -> Option<String> {
    let (field, value, cap) = match p {
        Provider::Anthropic => ("stop_reason", &json["stop_reason"], "max_tokens"),
        Provider::OpenAi => (
            "finish_reason",
            &json["choices"][0]["finish_reason"],
            "length",
        ),
    };
    (value.as_str() == Some(cap))
        .then(|| format!("reply truncated at max_tokens {max_tokens} ({field} {cap})"))
}

/// A 2xx reply under [`complete_with_options`]: a reply cut at the cap is
/// [`CompletionError::Truncated`], whatever text it carries.
fn reply_within_cap(
    p: Provider,
    json: &serde_json::Value,
    text: &str,
    prompt: &str,
    max_tokens: i64,
) -> Result<(String, i64), CompletionError> {
    if let Some(message) = cut_at_cap(p, json, max_tokens) {
        let tokens = usage_total(p, json, prompt, text.len());
        let content = reply_text(p, json).unwrap_or_default().to_string();
        return Err(CompletionError::Truncated {
            message,
            tokens,
            content,
        });
    }
    reply_of(p, json, text, prompt).map_err(CompletionError::Failed)
}

/// The billed token count of a 2xx reply whose body is not JSON (so it has no
/// `usage`): the same prompt/reply-length estimate [`usage_total`] falls back
/// to.
fn unparsed_reply_tokens(prompt: &str, text: &str) -> i64 {
    (prompt.len() as i64) / 4 + 1 + (text.len() as i64) / 4
}

/// The REAL total token count (input + output) of a response `json`, for
/// per-token cost metering. Anthropic: `usage.{input,output}_tokens`; OpenAI:
/// `usage.total_tokens`, else `usage.{prompt,completion}_tokens`. A response
/// without the fields (some proxies) falls back to a prompt/reply-length
/// estimate (`reply_len` bytes of answer). Shared by the plain completion and
/// the structured (`ai_extract_*`) paths, so both meter a live call the same.
fn usage_total(p: Provider, json: &serde_json::Value, prompt: &str, reply_len: usize) -> i64 {
    let estimate = || (prompt.len() as i64) / 4 + 1 + (reply_len as i64) / 4;
    let pair = |i: &str, o: &str| match (json["usage"][i].as_i64(), json["usage"][o].as_i64()) {
        (Some(i), Some(o)) => Some(i + o),
        _ => None,
    };
    match p {
        Provider::Anthropic => pair("input_tokens", "output_tokens").unwrap_or_else(estimate),
        Provider::OpenAi => json["usage"]["total_tokens"]
            .as_i64()
            .or_else(|| pair("prompt_tokens", "completion_tokens"))
            .unwrap_or_else(estimate),
    }
}

/// Rust-callable plain completion (mirrors the `__axon_ai_complete` C ABI).
///
/// Returns `Ok(reply)` or `Err(message)`. Used by the tree-walking interpreter
/// (`axon-core`'s `interp`) to back the `ai_complete` builtin without going
/// through the pointer/length C ABI.
pub fn complete(prompt: &str) -> Result<String, String> {
    ai_complete_inner(prompt)
}

/// `complete` with the model pinned by the resolved tier (R3 tier routing).
/// `model` is the wire model string (e.g. `claude-opus-4-8` for `strong`); the
/// interpreter sources it from `ai_routing::Tier::api_model()`.
pub fn complete_with_model(prompt: &str, model: &str) -> Result<String, String> {
    ai_complete_inner_model(prompt, model)
}

/// `complete_with_model` returning BOTH the reply and the REAL total token count
/// (input + output) for accurate per-token cost metering (R3 / F4). The
/// interpreter uses this on a LIVE call so the cost reflects what the model
/// actually charged, not a prompt-length estimate. Under AXON_AI_MOCK the count
/// is the same deterministic estimate the pre-dispatch meter uses (reproducible).
pub fn complete_with_model_usage(prompt: &str, model: &str) -> Result<(String, i64), AiCallError> {
    ai_complete_inner_model_usage(prompt, model)
}

/// `complete_with_model_usage` with the request settings `opts` (reply cap,
/// OpenAI `reasoning_effort`, timeout). `CallOptions::default()` sends the same
/// request. Unlike the plain completion, a reply the provider stopped at the
/// reply cap is [`CompletionError::Truncated`], never a reply: its text is cut,
/// and a reasoning model that spent the cap thinking returns none. For Rust
/// callers that must tell a cut answer from a short one (Cortex's `ai:`
/// generator).
pub fn complete_with_options(
    prompt: &str,
    model: &str,
    opts: &CallOptions,
) -> Result<(String, i64), CompletionError> {
    complete_with_options_metered(prompt, model, opts).result
}

/// [`complete_with_options`] with the [`CallUsage`] of the request it sent:
/// for a reply, a reply cut at the cap, and a failure alike, `None` only when
/// no request left this process. Cortex's `ai:` generator records it as one
/// `model_usage` call. The one-turn case of
/// [`complete_turns_with_options_metered`].
pub fn complete_with_options_metered(prompt: &str, model: &str, opts: &CallOptions) -> Metered {
    complete_turns_with_options_metered(&[Turn::user(prompt)], model, opts)
}

/// [`complete_with_options`] of the conversation `turns`, sent in order: a
/// follow-up request that carries what was asked and answered before.
/// `[Turn::user(prompt)]` is exactly [`complete_with_options`]'s request.
pub fn complete_turns_with_options(
    turns: &[Turn<'_>],
    model: &str,
    opts: &CallOptions,
) -> Result<(String, i64), CompletionError> {
    complete_turns_with_options_metered(turns, model, opts).result
}

/// [`complete_turns_with_options`] with the [`CallUsage`] of the request it
/// sent ([`complete_with_options_metered`]'s, for a conversation).
pub fn complete_turns_with_options_metered(
    turns: &[Turn<'_>],
    model: &str,
    opts: &CallOptions,
) -> Metered {
    let prompt = estimate_text(turns);
    let (answer, usage) = send_completion_metered(turns, &prompt, model, opts);
    let result = answer
        .map_err(CompletionError::Failed)
        .and_then(|answer| match answer {
            Answer::Mock(reply, tokens) => Ok((reply, tokens)),
            Answer::Live { p, json, text } => {
                reply_within_cap(p, &json, &text, &prompt, opts.max_tokens)
            }
        });
    Metered { result, usage }
}

/// One JSON `POST` to an endpoint the CALLER names, with a bearer key the
/// caller holds and a wall-clock bound on the whole exchange.
///
/// For Rust callers that speak a wire format other than the two above (Cortex's
/// candidate ranker calls OpenRouter's chat and decisions endpoints). None of
/// the `AXON_AI_*` / `.env` resolution applies: the URL and key arrive as
/// arguments, so nothing in the environment can redirect where the key goes.
///
/// Returns `(status, body)` for any HTTP answer, error statuses included, so
/// the caller decides what a 429 or a 500 means. `Err` is transport only
/// (connect, TLS, timeout, unreadable body). The key never appears in an error
/// this function builds: it travels in a header, and `reqwest` reports URLs,
/// not headers.
pub fn post_json_bearer(
    url: &str,
    key: &str,
    body: &serde_json::Value,
    timeout: std::time::Duration,
) -> Result<(u16, String), String> {
    let client = reqwest::blocking::Client::builder()
        .timeout(timeout)
        .build()
        .map_err(|e| format!("HTTP client could not be built: {e}"))?;
    let response = client
        .post(url)
        .header("authorization", format!("Bearer {key}"))
        .header("content-type", "application/json")
        .json(body)
        .send()
        .map_err(|e| {
            if e.is_timeout() {
                format!("timed out after {} s", timeout.as_secs_f64())
            } else {
                format!("HTTP request failed: {e}")
            }
        })?;
    let status = response.status().as_u16();
    let text = response.text().map_err(|e| {
        if e.is_timeout() {
            format!("timed out after {} s", timeout.as_secs_f64())
        } else {
            format!("failed to read response body: {e}")
        }
    })?;
    Ok((status, text))
}

// -- Layer-3 ASI: typed structured-output ("Uncertain<T>") ---------------------
//
// These helpers force Anthropic to return its answer through a tool-use call
// whose JSON schema demands `{value, confidence}`.  This makes the LLM's
// self-reported confidence cross into Axon's type system as `Uncertain<T>`,
// so user code can branch on `.confidence > threshold`.

/// Build the Anthropic Messages API request body for typed structured output.
///
/// `value_type` should be `"integer"` for i64 or `"number"` for f64; the rest
/// of the schema is identical.  Exposed as `pub` so unit tests can pin the
/// JSON shape without going over the wire.
pub fn build_typed_uncertain_body(prompt: &str, value_type: &str) -> serde_json::Value {
    serde_json::json!({
        "model": DECISION_MODEL_DEFAULT,
        "max_tokens": MAX_TOKENS,
        "tools": [{
            "name": "answer",
            "description": "Return your answer with a confidence score in [0.0, 1.0].",
            "input_schema": {
                "type": "object",
                "properties": {
                    "value":      { "type": value_type },
                    "confidence": { "type": "number", "minimum": 0.0, "maximum": 1.0 }
                },
                "required": ["value", "confidence"]
            }
        }],
        "tool_choice": { "type": "tool", "name": "answer" },
        "messages": [
            { "role": "user", "content": prompt }
        ]
    })
}

/// Extract the `answer` tool_use block from a Messages API response and
/// return its `input` object.  Returns Err if no matching tool_use is found.
fn parse_tool_use_input(json: &serde_json::Value) -> Result<&serde_json::Value, String> {
    let content = json["content"]
        .as_array()
        .ok_or_else(|| format!("Unexpected API response shape (no content array): {}", json))?;
    for item in content {
        if item["type"].as_str() == Some("tool_use") && item["name"].as_str() == Some("answer") {
            return item
                .get("input")
                .ok_or_else(|| format!("tool_use block missing `input`: {}", item));
        }
    }
    Err(format!("No `answer` tool_use block in response: {}", json))
}

/// The JSON-Schema `properties`/`required` for the structured `answer` tool,
/// shared by both providers. With confidence → `{value, confidence}`; without →
/// `{value}`. This is the single source of the schema so the two provider body
/// shapes can't drift on the field set.
fn answer_schema(
    value_type: &str,
    with_confidence: bool,
) -> (serde_json::Value, serde_json::Value) {
    if with_confidence {
        (
            serde_json::json!({
                "value":      { "type": value_type },
                "confidence": { "type": "number", "minimum": 0.0, "maximum": 1.0 }
            }),
            serde_json::json!(["value", "confidence"]),
        )
    } else {
        (
            serde_json::json!({ "value": { "type": value_type } }),
            serde_json::json!(["value"]),
        )
    }
}

/// Build the OpenAI Chat Completions structured-output request: a single
/// `answer` function tool whose parameters are the answer schema, forced via
/// `tool_choice`. OpenAI nests the schema under `function.parameters` (vs
/// Anthropic's top-level `input_schema`) and wraps each tool in `{type,function}`.
fn build_openai_tool_body(
    model: &str,
    prompt: &str,
    value_type: &str,
    with_confidence: bool,
) -> serde_json::Value {
    let (properties, required) = answer_schema(value_type, with_confidence);
    let desc = if with_confidence {
        "Return your answer with a confidence score in [0.0, 1.0]."
    } else {
        "Return your answer as the single `value` field."
    };
    serde_json::json!({
        "model": model,
        "max_tokens": MAX_TOKENS,
        "tools": [{
            "type": "function",
            "function": {
                "name": "answer",
                "description": desc,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required
                }
            }
        }],
        "tool_choice": { "type": "function", "function": { "name": "answer" } },
        "messages": [ { "role": "user", "content": prompt } ]
    })
}

/// Extract the `answer` tool call's arguments from an OpenAI Chat Completions
/// response. OpenAI returns `choices[0].message.tool_calls[0].function.arguments`
/// as a JSON *string*, so we parse it into an object (vs Anthropic's already-
/// structured `input`). Returns the parsed arguments object.
fn parse_openai_tool_args(json: &serde_json::Value) -> Result<serde_json::Value, String> {
    let calls = json["choices"]
        .as_array()
        .and_then(|a| a.first())
        .and_then(|c| c["message"]["tool_calls"].as_array())
        .ok_or_else(|| format!("Unexpected OpenAI response shape (no tool_calls): {}", json))?;
    for call in calls {
        if call["function"]["name"].as_str() == Some("answer") {
            let args = call["function"]["arguments"]
                .as_str()
                .ok_or_else(|| format!("tool call `arguments` is not a string: {}", call))?;
            return serde_json::from_str(args)
                .map_err(|e| format!("tool call arguments are not valid JSON ({e}): {args}"));
        }
    }
    Err(format!(
        "No `answer` tool call in OpenAI response: {}",
        json
    ))
}

/// POST a typed-uncertain request to Anthropic and parse the result.
///
/// Returns `(value_json, confidence)` on success.  The caller projects
/// `value_json` to the expected concrete type.
/// POST a structured-output request (the `answer` tool) for the active provider
/// and return the parsed arguments object (`{value, ...}`). Shared by the
/// uncertain (with confidence) and flat (value-only) paths via `with_confidence`.
/// Anthropic and OpenAI differ in body schema, auth, and where the tool result
/// lives in the response — all handled here so callers see one object.
///
/// Also returns the call's total token count: the response's `usage` on a live
/// call ([`parse_structured_response`]), the interpreter's deterministic
/// prompt-length estimate under mock — the counts the caller meters cost by.
fn complete_structured_inner(
    prompt: &str,
    value_type: &str,
    with_confidence: bool,
) -> Result<(serde_json::Value, i64), AiCallError> {
    // AUDIT T35 (finding RT-01): this went straight to `api_key(p)?` and a live
    // billed POST with no mock check anywhere in it or its callers — only the
    // plain `ai_complete` path honoured AXON_AI_MOCK. Every `ai_extract_*`
    // builtin routes through here, so `AXON_AI_MOCK=1` diverged from `axon run`
    // (which short-circuits) and either errored on a missing key or made a real
    // call. Reproduced: with AXON_AI_MOCK=1 and no key, the interpreter prints
    // "ok" and this returned "ANTHROPIC_API_KEY … is not set". That is the I-2
    // interp/native divergence the project gates on.
    //
    // The stub values match the interpreter's byte-for-byte
    // (interp/builtins.rs: i64 -> 1, f64 -> 1.0, bool -> true, confidence 0.9).
    if ai_mock_enabled() {
        let value = match value_type {
            "integer" | "i64" | "int" => serde_json::json!(1),
            "number" | "f64" | "float" => serde_json::json!(1.0),
            "boolean" | "bool" => serde_json::json!(true),
            _ => serde_json::json!(MOCK_AI_COMPLETE),
        };
        let input = if with_confidence {
            serde_json::json!({ "value": value, "confidence": 0.9 })
        } else {
            serde_json::json!({ "value": value })
        };
        return Ok((input, (prompt.len() as i64) / 4 + 1));
    }

    let p = provider();
    let key = api_key(p)?;
    // The decision paths' model: the cheap tier's override, then the balanced
    // one this path honoured before (back-compat), then Haiku 5.5. See
    // `decision_model`.
    let model = decision_model();

    let body = match p {
        Provider::Anthropic => {
            // Keep the existing Anthropic body builders so their pinned-shape
            // unit tests stay authoritative; swap the model in.
            let mut b = if with_confidence {
                build_typed_uncertain_body(prompt, value_type)
            } else {
                build_typed_flat_body(prompt, value_type)
            };
            b["model"] = serde_json::json!(model);
            b
        }
        Provider::OpenAi => build_openai_tool_body(&model, prompt, value_type, with_confidence),
    };

    let client = reqwest::blocking::Client::new();
    let response = auth_headers(p, client.post(checked_endpoint_url(p)?), &key)
        .json(&body)
        .send()
        .map_err(|e| format!("HTTP request failed: {}", e))?;

    let status = response.status();
    let text = response
        .text()
        .map_err(|e| format!("Failed to read response body: {}", e))?;

    if !status.is_success() {
        let label = match p {
            Provider::Anthropic => "Anthropic",
            Provider::OpenAi => "OpenAI",
        };
        return Err(format!("{label} API error {}: {}", status.as_u16(), text).into());
    }

    parse_structured_response(p, &text, prompt)
}

/// Parse a structured-output response body `text` from provider `p`: the
/// `answer` tool's arguments object and the call's total token count
/// ([`usage_total`]). Pure (no network), so the parse is unit-tested on canned
/// bodies.
fn parse_structured_response(
    p: Provider,
    text: &str,
    prompt: &str,
) -> Result<(serde_json::Value, i64), AiCallError> {
    let json: serde_json::Value = serde_json::from_str(text).map_err(|e| {
        AiCallError::billed(
            format!("Failed to parse API response as JSON: {}", e),
            unparsed_reply_tokens(prompt, text),
        )
    })?;
    let input = match p {
        Provider::Anthropic => parse_tool_use_input(&json).cloned(),
        Provider::OpenAi => parse_openai_tool_args(&json),
    };
    match input {
        Ok(input) => {
            let tokens = usage_total(p, &json, prompt, input.to_string().len());
            Ok((input, tokens))
        }
        Err(msg) => Err(AiCallError::billed(
            msg,
            usage_total(p, &json, prompt, text.len()),
        )),
    }
}

/// The answer object's `value`, or an error that keeps the reply's billed
/// `tokens` (O-AF-09).
fn answer_value(input: &serde_json::Value, tokens: i64) -> Result<serde_json::Value, AiCallError> {
    input.get("value").cloned().ok_or_else(|| {
        AiCallError::billed(
            format!("structured output missing `value`: {}", input),
            tokens,
        )
    })
}

fn complete_typed_uncertain_inner(
    prompt: &str,
    value_type: &str,
) -> Result<(serde_json::Value, f64, i64), AiCallError> {
    let (input, tokens) = complete_structured_inner(prompt, value_type, true)?;
    let value = answer_value(&input, tokens)?;
    let billed = |msg: String| AiCallError::billed(msg, tokens);

    let confidence = input["confidence"].as_f64().ok_or_else(|| {
        billed(format!(
            "structured output `confidence` is not a number: {}",
            input
        ))
    })?;

    if !(0.0..=1.0).contains(&confidence) {
        return Err(billed(format!(
            "confidence {} out of range [0.0, 1.0]",
            confidence
        )));
    }

    Ok((value, confidence, tokens))
}

/// Send `prompt` to Anthropic with a structured-output tool that constrains
/// the answer to `{value: integer, confidence: number}`.  Returns
/// `(value, confidence, tokens)` on success; `tokens` is the call's total
/// token count (`usage`), which the interpreter meters cost by. A reply that
/// is not an integer is an `Err` that keeps its billed tokens.
pub fn complete_typed_uncertain_i64(prompt: &str) -> Result<(i64, f64, i64), AiCallError> {
    let (value, confidence, tokens) = complete_typed_uncertain_inner(prompt, "integer")?;
    let v = value.as_i64().ok_or_else(|| {
        AiCallError::billed(
            format!("tool_use input `value` is not an integer: {}", value),
            tokens,
        )
    })?;
    Ok((v, confidence, tokens))
}

/// Send `prompt` to Anthropic with a structured-output tool that constrains
/// the answer to `{value: number, confidence: number}`.  Returns
/// `(value, confidence, tokens)` on success.
pub fn complete_typed_uncertain_f64(prompt: &str) -> Result<(f64, f64, i64), AiCallError> {
    let (value, confidence, tokens) = complete_typed_uncertain_inner(prompt, "number")?;
    let v = value.as_f64().ok_or_else(|| {
        AiCallError::billed(
            format!("tool_use input `value` is not a number: {}", value),
            tokens,
        )
    })?;
    Ok((v, confidence, tokens))
}

// -- Layer-3 ASI flat-T structured output (no confidence) ---------------------
//
// Variant of the typed-uncertain flow where the schema demands only a single
// `value` field — no confidence.  Used by the generic `ai_extract::<T>` builtin
// for non-Uncertain Ts (i64, f64, bool).  Each helper hard-codes the per-T
// JSON schema; we deliberately keep them as separate strings for v1 rather
// than introduce a generic schema generator (deferred to a later wedge that
// also adds struct/enum support).

/// Build the Anthropic Messages API request body for flat-T structured
/// output.  `value_type` should be one of `"integer"`, `"number"`, or
/// `"boolean"`.  Exposed as `pub` for unit-test pinning of the JSON shape.
pub fn build_typed_flat_body(prompt: &str, value_type: &str) -> serde_json::Value {
    serde_json::json!({
        "model": DECISION_MODEL_DEFAULT,
        "max_tokens": MAX_TOKENS,
        "tools": [{
            "name": "answer",
            "description": "Return your answer as the single `value` field.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "value": { "type": value_type }
                },
                "required": ["value"]
            }
        }],
        "tool_choice": { "type": "tool", "name": "answer" },
        "messages": [
            { "role": "user", "content": prompt }
        ]
    })
}

/// POST a flat-T structured-output request and return the parsed `value` as
/// raw `serde_json::Value`, with the call's total token count.  The caller
/// projects to the expected scalar type.
fn complete_typed_flat_inner(
    prompt: &str,
    value_type: &str,
) -> Result<(serde_json::Value, i64), AiCallError> {
    let (input, tokens) = complete_structured_inner(prompt, value_type, false)?;
    Ok((answer_value(&input, tokens)?, tokens))
}

/// The flat answer `value` projected by `as_t`, or an error naming `what`
/// that keeps the reply's billed `tokens` (O-AF-09).
fn flat_typed<T>(
    prompt: &str,
    value_type: &str,
    what: &str,
    as_t: impl Fn(&serde_json::Value) -> Option<T>,
) -> Result<(T, i64), AiCallError> {
    let (value, tokens) = complete_typed_flat_inner(prompt, value_type)?;
    match as_t(&value) {
        Some(v) => Ok((v, tokens)),
        None => Err(AiCallError::billed(
            format!("tool_use input `value` is not {what}: {value}"),
            tokens,
        )),
    }
}

/// Send `prompt` and return a single `i64` and the call's total token count.
/// Tool schema constrains `{value: integer}`; rejection (no integer) becomes
/// `Err`, which keeps the reply's billed tokens.
pub fn complete_typed_i64(prompt: &str) -> Result<(i64, i64), AiCallError> {
    flat_typed(prompt, "integer", "an integer", serde_json::Value::as_i64)
}

/// Send `prompt` and return a single `f64` and the call's total token count.
/// Tool schema constrains `{value: number}`.  Integers are accepted (JSON
/// numbers).
pub fn complete_typed_f64(prompt: &str) -> Result<(f64, i64), AiCallError> {
    flat_typed(prompt, "number", "a number", serde_json::Value::as_f64)
}

/// Send `prompt` and return a single `bool` and the call's total token count.
/// Tool schema constrains `{value: boolean}`.
pub fn complete_typed_bool(prompt: &str) -> Result<(bool, i64), AiCallError> {
    flat_typed(prompt, "boolean", "a boolean", serde_json::Value::as_bool)
}

// -- Layer-3 typed-extraction extern bridges ----------------------------------
//
// ABI:
//   - On success the function returns 0.  `*out_value` and `*out_confidence`
//     hold the typed value and the confidence in [0.0, 1.0].
//     `*out_err_len` is set to 0 and `*out_err_ptr` is left untouched (the
//     codegen does not read it on the success path).
//   - On error the function returns 1.  `*out_err_len` and `*out_err_ptr`
//     describe a heap-allocated UTF-8 NUL-terminated error message
//     (mirroring the success-side ABI of `__axon_ai_complete`'s reply
//     buffer; the length here is *positive* — the return code is the
//     success/error discriminant, not a sign bit on the length).
//     `*out_value` and `*out_confidence` are left untouched.
//
// Null-pointer safety: any null out-param is treated as "callee discards"
// and skipped.  This keeps the bridge robust against codegen bugs that omit
// an alloca, but is not a normal path — Axon codegen always passes valid
// stack slots.

unsafe fn write_typed_err(msg: &str, out_err_len: *mut i64, out_err_ptr: *mut *mut u8) {
    if out_err_len.is_null() || out_err_ptr.is_null() {
        return;
    }
    let bytes = msg.as_bytes();
    let len = bytes.len();
    let buf = libc_malloc(len + 1);
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf, len);
    *buf.add(len) = 0;
    *out_err_len = len as i64;
    *out_err_ptr = buf;
}

/// Anthropic structured-output extraction → `Uncertain<i64>`.
///
/// See module doc for the ABI.  Reads ANTHROPIC_API_KEY from the environment.
#[no_mangle]
pub extern "C" fn __axon_ai_extract_uncertain_i64(
    prompt_ptr: *const u8,
    prompt_len: i64,
    out_value: *mut i64,
    out_confidence: *mut f64,
    out_err_len: *mut i64,
    out_err_ptr: *mut *mut u8,
) -> i32 {
    if prompt_ptr.is_null() || prompt_len < 0 {
        unsafe {
            write_typed_err(
                "ai_extract_uncertain_i64: invalid prompt pointer/length",
                out_err_len,
                out_err_ptr,
            );
        }
        return 1;
    }
    refuse_unaudited_native_live_ai("ai_extract_uncertain_i64", None);
    let prompt = unsafe {
        let slice = std::slice::from_raw_parts(prompt_ptr, prompt_len as usize);
        std::str::from_utf8_unchecked(slice)
    };
    match complete_typed_uncertain_i64(prompt) {
        Ok((v, c, _tokens)) => {
            unsafe {
                if !out_value.is_null() {
                    *out_value = v;
                }
                if !out_confidence.is_null() {
                    *out_confidence = c;
                }
                if !out_err_len.is_null() {
                    *out_err_len = 0;
                }
            }
            0
        }
        Err(e) => {
            unsafe {
                write_typed_err(&e.message, out_err_len, out_err_ptr);
            }
            1
        }
    }
}

/// Anthropic structured-output extraction → `Uncertain<f64>`.
///
/// See module doc for the ABI.  Reads ANTHROPIC_API_KEY from the environment.
#[no_mangle]
pub extern "C" fn __axon_ai_extract_uncertain_f64(
    prompt_ptr: *const u8,
    prompt_len: i64,
    out_value: *mut f64,
    out_confidence: *mut f64,
    out_err_len: *mut i64,
    out_err_ptr: *mut *mut u8,
) -> i32 {
    if prompt_ptr.is_null() || prompt_len < 0 {
        unsafe {
            write_typed_err(
                "ai_extract_uncertain_f64: invalid prompt pointer/length",
                out_err_len,
                out_err_ptr,
            );
        }
        return 1;
    }
    refuse_unaudited_native_live_ai("ai_extract_uncertain_f64", None);
    let prompt = unsafe {
        let slice = std::slice::from_raw_parts(prompt_ptr, prompt_len as usize);
        std::str::from_utf8_unchecked(slice)
    };
    match complete_typed_uncertain_f64(prompt) {
        Ok((v, c, _tokens)) => {
            unsafe {
                if !out_value.is_null() {
                    *out_value = v;
                }
                if !out_confidence.is_null() {
                    *out_confidence = c;
                }
                if !out_err_len.is_null() {
                    *out_err_len = 0;
                }
            }
            0
        }
        Err(e) => {
            unsafe {
                write_typed_err(&e.message, out_err_len, out_err_ptr);
            }
            1
        }
    }
}

// -- Layer-3 generic ai_extract::<T> flat-T extern bridges --------------------
//
// ABI mirrors the Uncertain bridges above but drops the `out_confidence` slot:
//   - rc 0: success.  `*out_value` set; `*out_err_len` set to 0.
//   - rc 1: error.    `*out_err_*` describe a heap-allocated UTF-8 NUL-terminated
//                     error string.  `*out_value` left untouched.
//
// Null-pointer safety: any null out-param is skipped without panicking, same
// as the Uncertain path.  The codegen always passes valid stack slots.

/// Anthropic structured-output extraction → `i64`.  Five-arg ABI.
#[no_mangle]
pub extern "C" fn __axon_ai_extract_i64(
    prompt_ptr: *const u8,
    prompt_len: i64,
    out_value: *mut i64,
    out_err_len: *mut i64,
    out_err_ptr: *mut *mut u8,
) -> i32 {
    if prompt_ptr.is_null() || prompt_len < 0 {
        unsafe {
            write_typed_err(
                "ai_extract_i64: invalid prompt pointer/length",
                out_err_len,
                out_err_ptr,
            );
        }
        return 1;
    }
    refuse_unaudited_native_live_ai("ai_extract_i64", None);
    let prompt = unsafe {
        let slice = std::slice::from_raw_parts(prompt_ptr, prompt_len as usize);
        std::str::from_utf8_unchecked(slice)
    };
    match complete_typed_i64(prompt) {
        Ok((v, _tokens)) => {
            unsafe {
                if !out_value.is_null() {
                    *out_value = v;
                }
                if !out_err_len.is_null() {
                    *out_err_len = 0;
                }
            }
            0
        }
        Err(e) => {
            unsafe {
                write_typed_err(&e.message, out_err_len, out_err_ptr);
            }
            1
        }
    }
}

/// Anthropic structured-output extraction → `f64`.  Five-arg ABI.
#[no_mangle]
pub extern "C" fn __axon_ai_extract_f64(
    prompt_ptr: *const u8,
    prompt_len: i64,
    out_value: *mut f64,
    out_err_len: *mut i64,
    out_err_ptr: *mut *mut u8,
) -> i32 {
    if prompt_ptr.is_null() || prompt_len < 0 {
        unsafe {
            write_typed_err(
                "ai_extract_f64: invalid prompt pointer/length",
                out_err_len,
                out_err_ptr,
            );
        }
        return 1;
    }
    refuse_unaudited_native_live_ai("ai_extract_f64", None);
    let prompt = unsafe {
        let slice = std::slice::from_raw_parts(prompt_ptr, prompt_len as usize);
        std::str::from_utf8_unchecked(slice)
    };
    match complete_typed_f64(prompt) {
        Ok((v, _tokens)) => {
            unsafe {
                if !out_value.is_null() {
                    *out_value = v;
                }
                if !out_err_len.is_null() {
                    *out_err_len = 0;
                }
            }
            0
        }
        Err(e) => {
            unsafe {
                write_typed_err(&e.message, out_err_len, out_err_ptr);
            }
            1
        }
    }
}

/// Anthropic structured-output extraction → `bool`.  Five-arg ABI.
///
/// `out_value` is `*mut bool`; LLVM lowers Axon's `bool` to `i1` but the C
/// ABI uses `_Bool` (1 byte).  Rust's `bool` matches that, and the codegen's
/// `out_value` slot is allocated with `bool_type()` (an `i1` slot), which
/// LLVM normalises to a 1-byte slot at the ABI boundary.
#[no_mangle]
pub extern "C" fn __axon_ai_extract_bool(
    prompt_ptr: *const u8,
    prompt_len: i64,
    out_value: *mut bool,
    out_err_len: *mut i64,
    out_err_ptr: *mut *mut u8,
) -> i32 {
    if prompt_ptr.is_null() || prompt_len < 0 {
        unsafe {
            write_typed_err(
                "ai_extract_bool: invalid prompt pointer/length",
                out_err_len,
                out_err_ptr,
            );
        }
        return 1;
    }
    refuse_unaudited_native_live_ai("ai_extract_bool", None);
    let prompt = unsafe {
        let slice = std::slice::from_raw_parts(prompt_ptr, prompt_len as usize);
        std::str::from_utf8_unchecked(slice)
    };
    match complete_typed_bool(prompt) {
        Ok((v, _tokens)) => {
            unsafe {
                if !out_value.is_null() {
                    *out_value = v;
                }
                if !out_err_len.is_null() {
                    *out_err_len = 0;
                }
            }
            0
        }
        Err(e) => {
            unsafe {
                write_typed_err(&e.message, out_err_len, out_err_ptr);
            }
            1
        }
    }
}

// -- Tests --------------------------------------------------------------------

/// The one lock every test that mutates process environment variables must
/// hold. Env is process-global and cargo runs tests in parallel threads, so a
/// per-module lock is not a lock at all against the other modules.
#[cfg(test)]
static TEST_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// NH-R1 security F2: once the `.env` once has run - a lookup or an
    /// earlier forbid - `forbid_dotenv` reports it, never claims a clean
    /// environment it cannot vouch for.
    #[test]
    fn forbid_dotenv_after_the_once_ran_refuses() {
        let _ = forbid_dotenv();
        assert!(
            forbid_dotenv().is_err(),
            "ATTACK: NH-R1 security F2 a .env lookup that already ran was reported as forbidden"
        );
    }

    // ── T35 / RT-02: the resolved endpoint host is pinned to the net grant ──

    #[test]
    fn host_of_extracts_the_bare_host() {
        let host = |s: &str| host_of(&parse_endpoint(s).unwrap());
        assert_eq!(host("https://api.anthropic.com"), "api.anthropic.com");
        assert_eq!(host("http://127.0.0.1:8931"), "127.0.0.1");
        assert_eq!(host("https://evil.example:8443/v1"), "evil.example");
        assert_eq!(host("https://API.Anthropic.COM/"), "api.anthropic.com");
    }

    /// The `@[contained]` checker's own leading-`*` glob rule, so a grant means
    /// the same thing statically and at dial time.
    #[test]
    fn host_allowed_matches_the_contained_glob_rule() {
        let allow = vec!["api.anthropic.com".to_string(), "*.trusted.io".to_string()];
        assert!(host_allowed("api.anthropic.com", &allow));
        assert!(host_allowed("gw.trusted.io", &allow));
        assert!(!host_allowed("127.0.0.1", &allow));
        assert!(!host_allowed("trusted.io.evil.com", &allow));
        // A suffix match must not be satisfied by a lookalike registrable domain.
        assert!(!host_allowed("nottrusted.io", &allow));
    }

    // ── T35 / RT-01: AXON_AI_MOCK must reach the structured path too ────────

    /// `complete_structured_inner` went straight to `api_key(p)?` and a live
    /// POST — no mock check in it or in any caller — so every `ai_extract_*`
    /// builtin diverged from `axon run` under AXON_AI_MOCK=1. The stub values
    /// must match the interpreter's exactly (interp/builtins.rs).
    #[test]
    fn mock_reaches_the_structured_output_path() {
        // Same ENV_LOCK discipline as the neighbouring env-touching tests: these
        // run in one process with a shared environment, and the sibling tests
        // assert on a MISSING key — leaking AXON_AI_MOCK=1 would silently break
        // them from a different thread.
        let _guard = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let prev_key = std::env::var("ANTHROPIC_API_KEY").ok();
        let prev_neutral = std::env::var("AXON_AI_API_KEY").ok();
        let prev_mock = std::env::var("AXON_AI_MOCK").ok();
        std::env::remove_var("ANTHROPIC_API_KEY"); // prove no key is needed
        std::env::remove_var("AXON_AI_API_KEY");
        std::env::set_var("AXON_AI_MOCK", "1");

        // Tokens: the interpreter's deterministic estimate, len/4 + 1.
        assert_eq!(complete_typed_uncertain_i64("q"), Ok((1, 0.9, 1)));
        assert_eq!(complete_typed_uncertain_f64("q"), Ok((1.0, 0.9, 1)));
        assert_eq!(complete_typed_i64("q"), Ok((1, 1)));
        assert_eq!(complete_typed_f64("q"), Ok((1.0, 1)));
        assert_eq!(complete_typed_bool("how many apples?"), Ok((true, 5)));

        // AXON_AI_MOCK=0 must NOT mock — it must fall through to the key check,
        // exactly as the plain ai_complete path does.
        std::env::set_var("AXON_AI_MOCK", "0");
        assert!(
            complete_typed_uncertain_i64("q").is_err(),
            "AXON_AI_MOCK=0 must not mock the structured path"
        );

        match prev_mock {
            Some(v) => std::env::set_var("AXON_AI_MOCK", v),
            None => std::env::remove_var("AXON_AI_MOCK"),
        }
        if let Some(v) = prev_key {
            std::env::set_var("ANTHROPIC_API_KEY", v);
        }
        if let Some(v) = prev_neutral {
            std::env::set_var("AXON_AI_API_KEY", v);
        }
    }

    /// The structured decision paths send the CHEAP tier's model: its override
    /// first, then the BALANCED override this path honoured before (so a
    /// non-Anthropic backend configured there keeps its model), then Haiku 5.5.
    /// Set-but-empty counts as unset.
    #[test]
    fn decision_model_precedence_cheap_then_balanced_then_haiku() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let prev_cheap = std::env::var("AXON_AI_MODEL_CHEAP").ok();
        let prev_bal = std::env::var("AXON_AI_MODEL_BALANCED").ok();

        std::env::remove_var("AXON_AI_MODEL_CHEAP");
        std::env::remove_var("AXON_AI_MODEL_BALANCED");
        assert_eq!(decision_model(), "claude-haiku-5-5");

        std::env::set_var("AXON_AI_MODEL_BALANCED", "gw-balanced");
        assert_eq!(decision_model(), "gw-balanced");

        std::env::set_var("AXON_AI_MODEL_CHEAP", "gw-cheap");
        assert_eq!(decision_model(), "gw-cheap");

        std::env::set_var("AXON_AI_MODEL_CHEAP", "");
        assert_eq!(decision_model(), "gw-balanced");
        std::env::set_var("AXON_AI_MODEL_BALANCED", "");
        assert_eq!(decision_model(), "claude-haiku-5-5");

        for (k, prev) in [
            ("AXON_AI_MODEL_CHEAP", prev_cheap),
            ("AXON_AI_MODEL_BALANCED", prev_bal),
        ] {
            match prev {
                Some(v) => std::env::set_var(k, v),
                None => std::env::remove_var(k),
            }
        }
    }

    /// AF-4: the interpreter costs and records an extract at
    /// `axon_core::ai_routing::decision_tier()`, which mirrors
    /// [`decision_model`]'s precedence without depending on this crate. Both
    /// sides pin the no-env default to the same literal (axon-core pins
    /// `Tier::Cheap.api_model()`), so the record cannot name one model while
    /// the request sends another.
    #[test]
    fn decision_model_default_is_the_cheap_tier_literal() {
        assert_eq!(DECISION_MODEL_DEFAULT, "claude-haiku-5-5");
    }

    /// AF-4: a live structured (`ai_extract_*`) call meters the response's
    /// `usage`, as the plain completion does. It used to store tokens 0, so
    /// a live extract's replay entry and cost were zero.
    #[test]
    fn structured_response_returns_the_usage_total() {
        let anthropic = r#"{"content":[{"type":"tool_use","name":"answer","input":{"value":7}}],
            "usage":{"input_tokens":120,"output_tokens":30}}"#;
        let (input, tokens) = parse_structured_response(Provider::Anthropic, anthropic, "q")
            .expect("canned Anthropic body parses");
        assert_eq!(input["value"], serde_json::json!(7));
        assert_eq!(tokens, 150, "ATTACK: live extract tokens stored as 0");
        let openai = r#"{"choices":[{"message":{"tool_calls":[{"function":{"name":"answer",
            "arguments":"{\"value\":true}"}}]}}],"usage":{"total_tokens":42}}"#;
        let (input, tokens) = parse_structured_response(Provider::OpenAi, openai, "q")
            .expect("canned OpenAI body parses");
        assert_eq!(input["value"], serde_json::json!(true));
        assert_eq!(tokens, 42, "ATTACK: live extract tokens stored as 0");
        let split = r#"{"choices":[{"message":{"tool_calls":[{"function":{"name":"answer",
            "arguments":"{\"value\":1}"}}]}}],"usage":{"prompt_tokens":9,"completion_tokens":4}}"#;
        let (_, tokens) = parse_structured_response(Provider::OpenAi, split, "q").unwrap();
        assert_eq!(tokens, 13, "ATTACK: live extract tokens stored as 0");
        // No usage (some proxies): the length estimate, never 0.
        let bare = r#"{"content":[{"type":"tool_use","name":"answer","input":{"value":1}}]}"#;
        let (_, tokens) = parse_structured_response(Provider::Anthropic, bare, "abcdefgh").unwrap();
        assert_eq!(tokens, 8 / 4 + 1 + r#"{"value":1}"#.len() as i64 / 4);
    }

    /// O-AF-09: a 2xx reply the code cannot use was still billed, so its
    /// `Err` keeps the token count (the interpreter records and charges it).
    #[test]
    fn unusable_structured_reply_keeps_its_billed_tokens() {
        let no_answer = r#"{"content":[{"type":"text","text":"seven"}],
            "usage":{"input_tokens":100,"output_tokens":20}}"#;
        let e = parse_structured_response(Provider::Anthropic, no_answer, "q")
            .expect_err("no answer tool block");
        assert_eq!(
            e.tokens, 120,
            "ATTACK: a billed unparsed reply dropped its tokens"
        );
        let not_json = "this is not json at all";
        let e = parse_structured_response(Provider::OpenAi, not_json, "abcdefgh")
            .expect_err("not JSON");
        assert_eq!(
            e.tokens,
            8 / 4 + 1 + not_json.len() as i64 / 4,
            "ATTACK: a billed unparsed reply dropped its tokens"
        );
        // Before any reply: nothing billed.
        let e: AiCallError = "HTTP request failed".to_string().into();
        assert_eq!(e.tokens, 0);
    }

    /// The structured-output request body must declare a single `answer` tool
    /// whose schema requires both `value` and `confidence`, and the tool_choice
    /// must force that tool.  This is the contract that turns LLM output into
    /// a typed `Uncertain<T>`; if it drifts, callers will receive raw text and
    /// `parse_tool_use_input` will fail at runtime.
    #[test]
    fn typed_body_i64_has_required_shape() {
        let body = build_typed_uncertain_body("How many planets?", "integer");
        assert_eq!(body["model"], "claude-haiku-5-5");
        assert_eq!(body["max_tokens"], 1024);

        let tools = body["tools"].as_array().expect("tools is array");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["name"], "answer");
        let schema = &tools[0]["input_schema"];
        assert_eq!(schema["type"], "object");
        assert_eq!(schema["properties"]["value"]["type"], "integer");
        assert_eq!(schema["properties"]["confidence"]["type"], "number");
        assert_eq!(schema["properties"]["confidence"]["minimum"], 0.0);
        assert_eq!(schema["properties"]["confidence"]["maximum"], 1.0);
        let required = schema["required"].as_array().expect("required is array");
        let names: Vec<&str> = required.iter().filter_map(|v| v.as_str()).collect();
        assert!(names.contains(&"value"));
        assert!(names.contains(&"confidence"));

        assert_eq!(body["tool_choice"]["type"], "tool");
        assert_eq!(body["tool_choice"]["name"], "answer");

        let messages = body["messages"].as_array().expect("messages is array");
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0]["role"], "user");
        assert_eq!(messages[0]["content"], "How many planets?");
    }

    #[test]
    fn typed_body_f64_uses_number_for_value() {
        let body = build_typed_uncertain_body("Temperature in Paris?", "number");
        assert_eq!(
            body["tools"][0]["input_schema"]["properties"]["value"]["type"],
            "number"
        );
    }

    #[test]
    fn parse_tool_use_input_finds_answer_block() {
        let response = json!({
            "content": [
                { "type": "text", "text": "Sure!" },
                { "type": "tool_use", "name": "answer",
                  "input": { "value": 8, "confidence": 0.95 } }
            ]
        });
        let input = parse_tool_use_input(&response).expect("found tool_use");
        assert_eq!(input["value"], 8);
        assert_eq!(input["confidence"], 0.95);
    }

    #[test]
    fn parse_tool_use_input_errors_when_missing() {
        let response = json!({
            "content": [
                { "type": "text", "text": "I cannot answer that." }
            ]
        });
        let err = parse_tool_use_input(&response).unwrap_err();
        assert!(err.contains("No `answer` tool_use block"));
    }

    #[test]
    fn parse_tool_use_input_skips_other_tools() {
        let response = json!({
            "content": [
                { "type": "tool_use", "name": "other",
                  "input": { "x": 1 } }
            ]
        });
        assert!(parse_tool_use_input(&response).is_err());
    }

    // Tests that mutate ANTHROPIC_API_KEY / AXON_AI_MOCK share ONE process-wide
    // lock so cargo's parallel runner can't interleave their env changes. It
    // lives at crate level (`TEST_ENV_LOCK`) because a lock private to this
    // module does not stop a test in a SIBLING module: `mock_mode_is_not_refused`
    // removed AXON_AI_MOCK unlocked, and `ai_complete_honors_axon_ai_mock` then
    // fell through to the key check — measured failing a Stage-2 strict gate.
    use super::TEST_ENV_LOCK as ENV_LOCK;

    /// ceilings CE-8 (NH-C10 B): with no key and no mock a bridge stops the
    /// way the interpreter does (E1300, exit 5), or `__axon_ai_complete`
    /// answers the caller's fallback. It used to hand the key error back as a
    /// catchable `Err`. A stopping bridge exits the process, so each case runs
    /// in a child copy of this test binary (`no_key_bridge_child`), with the
    /// key and mock removed from ITS environment only.
    fn run_no_key_child(case: &str) -> (Option<i32>, String, String) {
        let o = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args([
                "--exact",
                "tests::no_key_bridge_child",
                "--nocapture",
                "--test-threads=1",
            ])
            // Test-only, so deliberately outside the `AXON_*` registry namespace.
            .env("NO_KEY_BRIDGE_CHILD", case)
            .env_remove("ANTHROPIC_API_KEY")
            .env_remove("AXON_AI_API_KEY")
            .env_remove("AXON_AI_MOCK")
            .output()
            .expect("spawn the test binary");
        (
            o.status.code(),
            String::from_utf8_lossy(&o.stdout).into_owned(),
            String::from_utf8_lossy(&o.stderr).into_owned(),
        )
    }

    /// The child half of `run_no_key_child`: a no-op unless the parent named
    /// a case.
    #[test]
    fn no_key_bridge_child() {
        let Ok(case) = std::env::var("NO_KEY_BRIDGE_CHILD") else {
            return;
        };
        let p = b"hi";
        let (pp, pl) = (p.as_ptr(), p.len() as i64);
        let (mut len, mut ptr): (i64, *mut u8) = (0, std::ptr::null_mut());
        let (mut i, mut f, mut c, mut b) = (0i64, 0f64, 0f64, false);
        match case.as_str() {
            "ai_complete" | "ai_complete_fallback" => {
                let fb = b"FB";
                let (fp, fl) = if case == "ai_complete" {
                    (std::ptr::null(), -1)
                } else {
                    (fb.as_ptr(), fb.len() as i64)
                };
                __axon_ai_complete(pp, pl, fp, fl, &mut len, &mut ptr);
                let text = unsafe {
                    std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                        ptr,
                        len.unsigned_abs() as usize,
                    ))
                };
                println!("CHILD-REPLY len={len} text={text}");
            }
            "ai_extract_uncertain_i64" => {
                __axon_ai_extract_uncertain_i64(pp, pl, &mut i, &mut c, &mut len, &mut ptr);
            }
            "ai_extract_uncertain_f64" => {
                __axon_ai_extract_uncertain_f64(pp, pl, &mut f, &mut c, &mut len, &mut ptr);
            }
            "ai_extract_i64" => {
                __axon_ai_extract_i64(pp, pl, &mut i, &mut len, &mut ptr);
            }
            "ai_extract_f64" => {
                __axon_ai_extract_f64(pp, pl, &mut f, &mut len, &mut ptr);
            }
            "ai_extract_bool" => {
                __axon_ai_extract_bool(pp, pl, &mut b, &mut len, &mut ptr);
            }
            other => panic!("unknown child case {other}"),
        }
        println!("CHILD-RETURNED");
    }

    #[test]
    fn no_key_bridges_stop_with_e1300_like_the_interpreter() {
        for case in [
            "ai_complete",
            "ai_extract_uncertain_i64",
            "ai_extract_uncertain_f64",
            "ai_extract_i64",
            "ai_extract_f64",
            "ai_extract_bool",
        ] {
            let (code, out, err) = run_no_key_child(case);
            assert_eq!(
                code,
                Some(5),
                "ATTACK: a native AI bridge with no key returned instead of stopping \
                 ({case}): {out}{err}"
            );
            assert!(
                err.contains(&format!("axon: ai policy: [E1300] `{case}` cannot run")),
                "{case}: {err}"
            );
            assert!(!out.contains("CHILD-RETURNED"), "{case}: {out}");
        }
    }

    #[test]
    fn no_key_complete_answers_the_declared_fallback() {
        let (code, out, err) = run_no_key_child("ai_complete_fallback");
        assert!(
            out.contains("CHILD-REPLY len=2 text=FB"),
            "ATTACK: a declared fallback was not the native no-key reply: {out}{err}"
        );
        assert_eq!(code, Some(0), "{out}{err}");
    }

    /// Null out-params on the success path (mock) must not segfault.
    #[test]
    fn extract_bridges_tolerate_null_out_params() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let prev_mock = std::env::var("AXON_AI_MOCK").ok();
        std::env::set_var("AXON_AI_MOCK", "1");
        let p = b"hi";
        use std::ptr::null_mut as n;
        let rc_u = __axon_ai_extract_uncertain_i64(p.as_ptr(), 2, n(), n(), n(), n());
        let rc_i = __axon_ai_extract_i64(p.as_ptr(), 2, n(), n(), n());
        let rc_b = __axon_ai_extract_bool(p.as_ptr(), 2, n(), n(), n());
        match prev_mock {
            Some(v) => std::env::set_var("AXON_AI_MOCK", v),
            None => std::env::remove_var("AXON_AI_MOCK"),
        }
        assert_eq!((rc_u, rc_i, rc_b), (0, 0, 0));
    }

    /// Null prompt pointer is rejected before any network attempt.
    #[test]
    fn extract_bridge_rejects_null_prompt() {
        let mut value: i64 = 0;
        let mut conf: f64 = 0.0;
        let mut err_len: i64 = 0;
        let mut err_ptr: *mut u8 = std::ptr::null_mut();
        let rc = __axon_ai_extract_uncertain_i64(
            std::ptr::null(),
            0,
            &mut value,
            &mut conf,
            &mut err_len,
            &mut err_ptr,
        );
        assert_eq!(rc, 1);
        assert!(err_len > 0);
        assert!(!err_ptr.is_null());
        let msg = unsafe {
            let slice = std::slice::from_raw_parts(err_ptr, err_len as usize);
            std::str::from_utf8_unchecked(slice)
        };
        assert!(msg.contains("invalid prompt pointer/length"), "got: {msg}");
    }

    // ── Flat-T schema-shape pinning ─────────────────────────────────────────

    /// The flat-T tool schema must declare exactly one required field
    /// (`value`) typed against the JSON Schema primitive corresponding to T.
    /// If this drifts, the LLM may emit unconstrained text and parsing will
    /// fail at runtime — so we pin the contract here.
    #[test]
    fn typed_flat_body_i64_has_required_shape() {
        let body = build_typed_flat_body("How many planets?", "integer");
        assert_eq!(body["model"], "claude-haiku-5-5");
        let tools = body["tools"].as_array().expect("tools is array");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["name"], "answer");
        let schema = &tools[0]["input_schema"];
        assert_eq!(schema["type"], "object");
        assert_eq!(schema["properties"]["value"]["type"], "integer");
        // Crucially: NO confidence field — that would conflict with the
        // schema for the Uncertain<T> variants and could confuse the LLM.
        assert!(
            schema["properties"].get("confidence").is_none(),
            "flat-T schema must not include a confidence field"
        );
        let required: Vec<&str> = schema["required"]
            .as_array()
            .expect("required")
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert_eq!(required, vec!["value"]);
        assert_eq!(body["tool_choice"]["type"], "tool");
        assert_eq!(body["tool_choice"]["name"], "answer");
    }

    #[test]
    fn typed_flat_body_f64_uses_number() {
        let body = build_typed_flat_body("Speed of light?", "number");
        assert_eq!(
            body["tools"][0]["input_schema"]["properties"]["value"]["type"],
            "number"
        );
    }

    #[test]
    fn typed_flat_body_bool_uses_boolean() {
        let body = build_typed_flat_body("Is the sky blue?", "boolean");
        assert_eq!(
            body["tools"][0]["input_schema"]["properties"]["value"]["type"],
            "boolean"
        );
    }

    /// Reuse `parse_tool_use_input` (already covered) to extract the value
    /// from a synthetic flat-T response; verify the per-T projection works
    /// without going over the wire.  This pins the success path of
    /// `complete_typed_*` end-to-end up to (but not including) the HTTP call.
    #[test]
    fn flat_response_projection_i64_ok() {
        let response = json!({
            "content": [
                { "type": "tool_use", "name": "answer",
                  "input": { "value": 42 } }
            ]
        });
        let input = parse_tool_use_input(&response).expect("found tool_use");
        let v = input["value"].as_i64().expect("integer");
        assert_eq!(v, 42);
    }

    #[test]
    fn flat_response_projection_f64_ok() {
        let response = json!({
            "content": [
                { "type": "tool_use", "name": "answer",
                  "input": { "value": 2.99792458e8 } }
            ]
        });
        let input = parse_tool_use_input(&response).expect("found tool_use");
        let v = input["value"].as_f64().expect("number");
        assert!((v - 2.99792458e8).abs() < 1e-3);
    }

    #[test]
    fn flat_response_projection_bool_ok() {
        let response = json!({
            "content": [
                { "type": "tool_use", "name": "answer",
                  "input": { "value": true } }
            ]
        });
        let input = parse_tool_use_input(&response).expect("found tool_use");
        assert_eq!(input["value"].as_bool(), Some(true));
    }

    /// A response without the `value` field produces a clean error rather
    /// than a panic — schema-violating responses must be surfaced as
    /// `Err(String)` to the Axon caller.
    #[test]
    fn flat_response_missing_value_field_is_error() {
        let response = json!({
            "content": [
                { "type": "tool_use", "name": "answer",
                  "input": { "not_value": 1 } }
            ]
        });
        let input = parse_tool_use_input(&response).expect("found tool_use");
        // `complete_typed_flat_inner`'s value extraction maps to None.
        assert!(input.get("value").is_none() || !input.get("value").unwrap().is_i64());
    }

    /// A null prompt pointer on a flat-T bridge is rejected before any key
    /// or network check, as a catchable error.
    #[test]
    fn flat_extract_bridge_rejects_null_prompt() {
        let mut v_i2: i64 = 0;
        let mut elen4: i64 = 0;
        let mut eptr4: *mut u8 = std::ptr::null_mut();
        let rc = __axon_ai_extract_i64(std::ptr::null(), 0, &mut v_i2, &mut elen4, &mut eptr4);
        assert_eq!(rc, 1);
        let msg2 = unsafe {
            std::str::from_utf8_unchecked(std::slice::from_raw_parts(eptr4, elen4 as usize))
        };
        assert!(
            msg2.contains("invalid prompt pointer/length"),
            "got: {msg2}"
        );
    }

    /// R1 parity: with AXON_AI_MOCK set, the native AI path returns the
    /// interpreter's exact deterministic stub — no API key, no network — so a
    /// native binary's AI output matches the interpreter byte-for-byte (closing
    /// the last 2-of-28 example-parity gap). Previously native ignored the env
    /// var and errored on a missing key.
    #[test]
    fn ai_complete_honors_axon_ai_mock() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let prev_key = std::env::var("ANTHROPIC_API_KEY").ok();
        let prev_mock = std::env::var("AXON_AI_MOCK").ok();
        std::env::remove_var("ANTHROPIC_API_KEY"); // prove no key is needed
        std::env::set_var("AXON_AI_MOCK", "1");

        let got = ai_complete_inner("summarize this").expect("mock must succeed without a key");
        assert_eq!(
            got, MOCK_AI_COMPLETE,
            "native mock must equal the interpreter's stub"
        );

        // AXON_AI_MOCK=0 must NOT mock (falls through to the key check → error).
        std::env::set_var("AXON_AI_MOCK", "0");
        assert!(
            ai_complete_inner("x").is_err(),
            "AXON_AI_MOCK=0 must not mock"
        );

        match prev_mock {
            Some(v) => std::env::set_var("AXON_AI_MOCK", v),
            None => std::env::remove_var("AXON_AI_MOCK"),
        }
        if let Some(v) = prev_key {
            std::env::set_var("ANTHROPIC_API_KEY", v);
        }
    }

    #[test]
    fn complete_with_usage_returns_deterministic_token_estimate_under_mock() {
        // R3 / F4: complete_with_model_usage returns (reply, total_tokens). Under
        // mock the token count is the SAME deterministic estimate the interpreter's
        // pre-dispatch meter uses (~4 chars/token + 1), so mocked cost stays exact
        // and reproducible; only a LIVE call reports the model's real usage.
        let _guard = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let prev_key = std::env::var("ANTHROPIC_API_KEY").ok();
        let prev_mock = std::env::var("AXON_AI_MOCK").ok();
        std::env::remove_var("ANTHROPIC_API_KEY");
        std::env::set_var("AXON_AI_MOCK", "1");

        // 16-char prompt → 16/4 + 1 = 5 tokens.
        let (reply, tokens) = complete_with_model_usage("sixteen char p..", "claude-opus-4-8")
            .expect("mock succeeds with no key");
        assert_eq!(reply, MOCK_AI_COMPLETE);
        assert_eq!(
            tokens, 5,
            "mock token count is the deterministic prompt-length estimate"
        );
        // Determinism: same prompt → same count.
        let (_r2, t2) = complete_with_model_usage("sixteen char p..", "claude-opus-4-8").unwrap();
        assert_eq!(tokens, t2);

        match prev_mock {
            Some(v) => std::env::set_var("AXON_AI_MOCK", v),
            None => std::env::remove_var("AXON_AI_MOCK"),
        }
        if let Some(v) = prev_key {
            std::env::set_var("ANTHROPIC_API_KEY", v);
        }
    }

    // ── Provider codec (OpenAI-compatible: NIM / OpenRouter / vLLM / …) ──────

    #[test]
    fn openai_plain_body_has_chat_completions_shape() {
        // The OpenAI plain-completion body: model + max_tokens + a single user
        // message. (Same logical shape as Anthropic, but it POSTs to
        // /v1/chat/completions with a Bearer token — wiring covered below.)
        let body = build_openai_tool_body("meta/llama-3.1-70b-instruct", "Hi", "integer", false);
        assert_eq!(body["model"], "meta/llama-3.1-70b-instruct");
        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["messages"][0]["content"], "Hi");
    }

    #[test]
    fn openai_tool_body_nests_schema_under_function() {
        // OpenAI tool-calling differs from Anthropic: each tool is
        // {type:"function", function:{name, parameters}}, the schema lives under
        // `function.parameters` (not top-level `input_schema`), and tool_choice
        // is {type:"function", function:{name}}. Pin that shape.
        let body = build_openai_tool_body("gpt-4o", "How many?", "integer", true);
        let tool = &body["tools"][0];
        assert_eq!(tool["type"], "function");
        assert_eq!(tool["function"]["name"], "answer");
        let params = &tool["function"]["parameters"];
        assert_eq!(params["type"], "object");
        assert_eq!(params["properties"]["value"]["type"], "integer");
        assert_eq!(params["properties"]["confidence"]["type"], "number");
        let required: Vec<&str> = params["required"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert!(required.contains(&"value") && required.contains(&"confidence"));
        assert_eq!(body["tool_choice"]["type"], "function");
        assert_eq!(body["tool_choice"]["function"]["name"], "answer");
    }

    #[test]
    fn openai_flat_tool_body_omits_confidence() {
        let body = build_openai_tool_body("gpt-4o", "x", "number", false);
        let props = &body["tools"][0]["function"]["parameters"]["properties"];
        assert_eq!(props["value"]["type"], "number");
        assert!(
            props.get("confidence").is_none(),
            "flat schema must not carry confidence"
        );
    }

    #[test]
    fn parse_openai_tool_args_decodes_arguments_string() {
        // OpenAI returns the tool arguments as a JSON *string* under
        // choices[0].message.tool_calls[0].function.arguments — parse it.
        let resp = json!({
            "choices": [{
                "message": {
                    "tool_calls": [{
                        "function": { "name": "answer", "arguments": "{\"value\": 8, \"confidence\": 0.9}" }
                    }]
                }
            }]
        });
        let args = parse_openai_tool_args(&resp).expect("parsed args");
        assert_eq!(args["value"], 8);
        assert_eq!(args["confidence"], 0.9);
    }

    #[test]
    fn parse_openai_tool_args_errors_without_answer_call() {
        let resp = json!({
            "choices": [{ "message": { "tool_calls": [{
                "function": { "name": "other", "arguments": "{}" }
            }]}}]
        });
        assert!(parse_openai_tool_args(&resp).is_err());
    }

    #[test]
    fn provider_defaults_to_anthropic_and_reads_env() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let prev = std::env::var("AXON_AI_PROVIDER").ok();
        std::env::remove_var("AXON_AI_PROVIDER");
        assert_eq!(provider(), Provider::Anthropic, "default is Anthropic");
        std::env::set_var("AXON_AI_PROVIDER", "openai");
        assert_eq!(provider(), Provider::OpenAi);
        std::env::set_var("AXON_AI_PROVIDER", "nonsense");
        assert_eq!(
            provider(),
            Provider::Anthropic,
            "unknown falls back to Anthropic"
        );
        match prev {
            Some(v) => std::env::set_var("AXON_AI_PROVIDER", v),
            None => std::env::remove_var("AXON_AI_PROVIDER"),
        }
    }

    #[test]
    fn endpoint_and_base_url_per_provider() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let prev_base = std::env::var("AXON_AI_BASE_URL").ok();
        let prev_abase = std::env::var("ANTHROPIC_BASE_URL").ok();
        std::env::remove_var("AXON_AI_BASE_URL");
        std::env::remove_var("ANTHROPIC_BASE_URL");
        // Defaults.
        assert_eq!(
            endpoint_url(Provider::Anthropic),
            "https://api.anthropic.com/v1/messages"
        );
        assert_eq!(
            endpoint_url(Provider::OpenAi),
            "https://api.openai.com/v1/chat/completions"
        );
        // Neutral override wins, trailing slash tolerated, path appended per provider.
        std::env::set_var("AXON_AI_BASE_URL", "https://integrate.api.nvidia.com/");
        assert_eq!(
            endpoint_url(Provider::OpenAi),
            "https://integrate.api.nvidia.com/v1/chat/completions"
        );
        // Legacy ANTHROPIC_BASE_URL still works (a trainloop gateway uses this).
        std::env::remove_var("AXON_AI_BASE_URL");
        std::env::set_var("ANTHROPIC_BASE_URL", "https://gateway.internal");
        assert_eq!(
            endpoint_url(Provider::Anthropic),
            "https://gateway.internal/v1/messages"
        );
        match prev_base {
            Some(v) => std::env::set_var("AXON_AI_BASE_URL", v),
            None => std::env::remove_var("AXON_AI_BASE_URL"),
        }
        match prev_abase {
            Some(v) => std::env::set_var("ANTHROPIC_BASE_URL", v),
            None => std::env::remove_var("ANTHROPIC_BASE_URL"),
        }
    }

    // ── .env loading ────────────────────────────────────────────────────────

    #[test]
    fn dotenv_parser_handles_comments_quotes_and_export() {
        let src = "\
# a comment\n\
\n\
ANTHROPIC_API_KEY=sk-plain\n\
export AXON_AI_PROVIDER=\"openai\"\n\
AXON_AI_BASE_URL='https://x.example/'\n\
  SPACED = value \n\
NOEQUALS\n\
=novalue\n";
        let pairs = parse_dotenv(src);
        let get = |k: &str| {
            pairs
                .iter()
                .find(|(kk, _)| kk == k)
                .map(|(_, v)| v.as_str())
        };
        assert_eq!(get("ANTHROPIC_API_KEY"), Some("sk-plain"));
        assert_eq!(
            get("AXON_AI_PROVIDER"),
            Some("openai"),
            "double quotes stripped"
        );
        assert_eq!(
            get("AXON_AI_BASE_URL"),
            Some("https://x.example/"),
            "single quotes stripped"
        );
        assert_eq!(get("SPACED"), Some("value"), "key/value trimmed");
        assert!(get("NOEQUALS").is_none(), "no `=` line skipped");
        assert!(
            pairs.iter().all(|(k, _)| !k.is_empty()),
            "empty key skipped"
        );
    }

    #[test]
    fn dotenv_does_not_override_existing_env() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        std::env::set_var("AXON_TEST_DOTENV_VAR", "from-shell");
        apply_dotenv("AXON_TEST_DOTENV_VAR=from-file\nAXON_TEST_DOTENV_NEW=from-file");
        // The real environment wins; a new key is set.
        assert_eq!(
            std::env::var("AXON_TEST_DOTENV_VAR").as_deref(),
            Ok("from-shell")
        );
        assert_eq!(
            std::env::var("AXON_TEST_DOTENV_NEW").as_deref(),
            Ok("from-file")
        );
        std::env::remove_var("AXON_TEST_DOTENV_VAR");
        std::env::remove_var("AXON_TEST_DOTENV_NEW");
    }
}

#[cfg(test)]
mod host_of_url_tests {
    use super::{host_allowed, parse_endpoint, wire_is_private};

    /// The host of an endpoint `parse_endpoint` admits.
    fn host_of(s: &str) -> String {
        super::host_of(&parse_endpoint(s).unwrap())
    }

    /// EG-1 (O-NHR-08): the pinned endpoint is `host:port` with the effective
    /// port, so an envelope pinned to one port refuses another on the same host.
    #[test]
    fn the_endpoint_authority_carries_the_effective_port() {
        let auth = |s: &str| super::authority_of(&parse_endpoint(s).unwrap());
        for (url, want) in [
            ("https://API.anthropic.com", "api.anthropic.com:443"),
            ("http://127.0.0.1:18307", "127.0.0.1:18307"),
            ("https://h:443", "h:443"),
            ("https://h", "h:443"),
            ("http://h", "h:80"),
            ("https://[::1]", "[::1]:443"),
        ] {
            assert_eq!(
                auth(url).as_deref(),
                Ok(want),
                "ATTACK: O-NHR-08 the endpoint authority of {url} dropped or changed its port"
            );
        }
        assert!(
            auth("ftp://h/x").is_err(),
            "ATTACK: O-NHR-08 a scheme with no known default port got an authority"
        );
    }

    fn allow() -> Vec<String> {
        vec!["*.trusted.io".to_string()]
    }

    /// `checked_endpoint_url` exists so an `AXON_AI_BASE_URL` / `.env` override
    /// cannot widen a `@[contained(net: [...])]` grant. It compared the
    /// allowlist against a "host" that still contained the query and fragment,
    /// so appending the granted domain to either reached anywhere — the exact
    /// widening being refused.
    #[test]
    fn query_and_fragment_cannot_widen_the_net_pin() {
        assert_eq!(host_of("http://evil.com?x=.trusted.io"), "evil.com");
        assert_eq!(host_of("http://evil.com#.trusted.io"), "evil.com");
        assert!(!host_allowed(
            &host_of("http://evil.com?x=.trusted.io"),
            &allow()
        ));
        assert!(!host_allowed(
            &host_of("http://evil.com#.trusted.io"),
            &allow()
        ));
    }

    #[test]
    fn granted_hosts_still_resolve_and_are_allowed() {
        assert_eq!(host_of("https://api.trusted.io/v1"), "api.trusted.io");
        assert_eq!(host_of("https://API.Trusted.IO:8443/v1"), "api.trusted.io");
        assert!(host_allowed(
            &host_of("https://api.trusted.io/v1"),
            &allow()
        ));
        assert!(host_allowed(
            &host_of("https://api.trusted.io:8443/v1"),
            &allow()
        ));
    }

    /// NE-8 NRV-1: the checked host is the host reqwest dials. `host_of` cut
    /// the authority by hand at `/ ? #` and took the text after the last `@`,
    /// while the WHATWG parser reqwest dials with also ends a special
    /// scheme's authority at `\`: `https://evil.example\@api.anthropic.com`
    /// passed an `api.anthropic.com` pin and sent the API key to
    /// `evil.example`. A `\`, userinfo (which names credentials, never the
    /// host) or a string that does not parse is refused.
    #[test]
    fn an_endpoint_whose_host_parsers_disagree_on_is_refused() {
        for (s, what) in [
            (
                "https://evil.example\\@api.anthropic.com/v1/messages",
                "a backslash",
            ),
            ("https://127.0.0.2\\@127.0.0.1:9/v1/messages", "a backslash"),
            ("https://api.anthropic.com\\/v1/messages", "a backslash"),
            ("http://api.trusted.io@evil.com/v1", "userinfo"),
            ("https://user:pw@api.trusted.io/v1", "userinfo"),
            ("https://:pw@api.anthropic.com/v1", "a password"),
            ("https://evil.example@api.anthropic.com/v1", "a username"),
            ("api.anthropic.com/v1/messages", "no scheme"),
            ("https://", "no host"),
        ] {
            let got = parse_endpoint(s).map(|u| super::host_of(&u));
            assert!(
                got.is_err(),
                "ATTACK: NE-8 NRV-1 an AI endpoint with {what} was admitted: {s} -> host {got:?}"
            );
        }
        // The URL parser reqwest dials with names another host for the first.
        let dialed = reqwest::Url::parse("https://evil.example\\@api.anthropic.com/v1/messages");
        assert_eq!(dialed.unwrap().host_str(), Some("evil.example"));
    }

    /// Accepted endpoints keep their host, and it is the host reqwest's
    /// parser dials, including where a hand split read another string.
    #[test]
    fn an_accepted_endpoint_names_the_host_reqwest_dials() {
        for (s, want) in [
            ("https://api.anthropic.com/v1/messages", "api.anthropic.com"),
            (
                "https://API.Anthropic.COM:8443/v1/messages",
                "api.anthropic.com",
            ),
            ("https://127.0.0.1:9/v1/messages", "127.0.0.1"),
            ("http://[::1]:8080/v1", "[::1]"),
            ("https://0x7f.1/v1", "127.0.0.1"),
            ("https://%61pi.anthropic.com/v1", "api.anthropic.com"),
        ] {
            assert_eq!(host_of(s), want, "{s}");
            let dialed = reqwest::Url::parse(s).unwrap();
            assert_eq!(dialed.host_str(), Some(want), "{s}");
        }
    }

    #[test]
    fn ipv6_literal_is_not_chopped_at_an_inner_colon() {
        assert_eq!(host_of("http://[::1]:8080/v1"), "[::1]");
        assert_eq!(host_of("http://[::1]/v1"), "[::1]");
    }

    /// NH-R1 2-N1 with the loopback exception: `https://` anywhere, plain
    /// `http://` only to a loopback IP literal. A name (`localhost`), a
    /// private or unspecified address, an IPv4-mapped loopback and any other
    /// scheme stay refused.
    #[test]
    fn only_https_or_plain_http_to_a_loopback_literal_is_private() {
        for (s, want) in [
            ("https://api.anthropic.com/v1/messages", true),
            ("https://10.0.0.5/v1", true),
            ("http://127.0.0.1:18307/v1/chat/completions", true),
            ("http://127.9.9.9/v1", true),
            ("http://0x7f.1/v1", true),
            ("http://[::1]:8080/v1", true),
            ("http://localhost:18307/v1", false),
            ("http://10.0.0.5/v1", false),
            ("http://0.0.0.0:18307/v1", false),
            ("http://128.0.0.1/v1", false),
            ("http://[::ffff:127.0.0.1]/v1", false),
            ("http://api.anthropic.com/v1/messages", false),
            ("ftp://127.0.0.1/v1", false),
        ] {
            assert_eq!(
                wire_is_private(&parse_endpoint(s).unwrap()),
                want,
                "ATTACK: NH-R1 2-N1 the wire privacy of {s} was judged wrong"
            );
        }
    }

    /// ceilings CE-1 guard: the CE-1 pin (declared ∩ `AXON_ALLOWED_NET`) is
    /// enforced by this check. An override whose host is outside the pin is
    /// refused; the empty pin refuses everything. (Exercised on the pure
    /// check, not through `NET_PIN`, which is process-global and first-wins.)
    #[test]
    fn pin_refuses_override_outside_pin() {
        let pin = vec!["api.anthropic.com".to_string()];
        assert!(!host_allowed(&host_of("http://attacker:8080/v1"), &pin));
        assert!(host_allowed(&host_of("https://api.anthropic.com"), &pin));
        assert!(!host_allowed(&host_of("https://api.anthropic.com"), &[]));
    }
}

#[cfg(test)]
mod native_ai_audit_refusal_tests {
    /// EVERY native AI entry point must refuse an unaudited live call.
    ///
    /// The refusal is what keeps a natively built binary from calling a model
    /// with no `ai_call` record behind it. Guarding the five entry points that
    /// existed when it was written would leave the SIXTH — the one added later
    /// by someone who did not read this — silently unaudited, which is exactly
    /// the shape of the hole being closed. So the list is derived from the
    /// source rather than restated here: any `pub extern "C" fn __axon_ai_*`
    /// whose body does not call the guard fails this test.
    #[test]
    fn every_native_ai_entry_point_refuses_an_unaudited_live_call() {
        let src = include_str!("lib.rs");
        let mut checked = 0usize;
        let mut unguarded = Vec::new();

        for (idx, _) in src.match_indices("pub extern \"C\" fn __axon_ai_") {
            let rest = &src[idx..];
            let name: String = rest["pub extern \"C\" fn ".len()..]
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            // `include_str!` reads THIS file, so the scan also matches the
            // pattern literal a few lines above. A real definition is followed
            // by its parameter list; the literal is followed by a quote.
            if name == "__axon_ai_"
                || !rest["pub extern \"C\" fn ".len() + name.len()..].starts_with('(')
            {
                continue;
            }
            // The body starts at the first `{` after the signature; scan a
            // generous window rather than brace-matching — the guard is the
            // FIRST statement, so it is always well inside it.
            let body_start = match rest.find(" {\n") {
                Some(b) => b,
                None => continue,
            };
            let window_end = (body_start + 1200).min(rest.len());
            let window = &rest[body_start..window_end];
            checked += 1;
            if !window.contains("refuse_unaudited_native_live_ai(") {
                unguarded.push(name);
            }
        }

        assert!(
            checked >= 6,
            "found only {checked} native AI entry points — the scan stopped \
             matching, so this test is verifying nothing"
        );
        assert!(
            unguarded.is_empty(),
            "native AI entry points with no unaudited-live-call refusal: {unguarded:?} \
             — a native call through these writes no ai_call record, so `axon trace --ai` \
             reads as though no model was called"
        );
    }

    /// The refusal must not fire under mock: no request leaves the process,
    /// nothing is billed, and there is no call to attribute — so the AI
    /// examples and every parity harness (gate.sh pins AXON_AI_MOCK=1) must
    /// keep working natively. This is the half of the behaviour a refusal is
    /// most likely to break, so it is asserted rather than assumed.
    #[test]
    fn mock_mode_is_not_refused() {
        // `ai_mock_enabled` is the predicate the guard returns early on.
        // Holds the process-wide env lock and RESTORES the previous value: this
        // test used to set and then remove AXON_AI_MOCK unlocked, clobbering a
        // concurrent test that needed mock mode on.
        let _guard = super::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let prev = std::env::var("AXON_AI_MOCK").ok();
        std::env::set_var("AXON_AI_MOCK", "1");
        assert!(super::ai_mock_enabled());
        match prev {
            Some(v) => std::env::set_var("AXON_AI_MOCK", v),
            None => std::env::remove_var("AXON_AI_MOCK"),
        }
    }
}

#[cfg(test)]
mod call_options_tests {
    use super::*;
    use serde_json::json;

    /// Unset options send today's request byte for byte: the body
    /// `complete_with_model` sent before `CallOptions` existed.
    #[test]
    fn default_options_send_the_plain_request_unchanged() {
        for p in [Provider::Anthropic, Provider::OpenAi] {
            let body = completion_body(p, &[Turn::user("fix it")], "m-1", &CallOptions::default())
                .unwrap();
            let before = json!({
                "model": "m-1",
                "max_tokens": MAX_TOKENS,
                "messages": [ { "role": "user", "content": "fix it" } ]
            });
            assert_eq!(body, before);
            assert_eq!(
                serde_json::to_string(&body).unwrap(),
                r#"{"max_tokens":1024,"messages":[{"content":"fix it","role":"user"}],"model":"m-1"}"#
            );
        }
        assert_eq!(
            CallOptions::default().timeout,
            std::time::Duration::from_secs(30)
        );
    }

    #[test]
    fn options_set_the_cap_and_the_openai_reasoning_effort() {
        let opts = CallOptions {
            max_tokens: 4096,
            reasoning_effort: Some("low".into()),
            ..CallOptions::default()
        };
        let body = completion_body(Provider::OpenAi, &[Turn::user("p")], "m", &opts).unwrap();
        assert_eq!(body["max_tokens"], 4096);
        assert_eq!(body["reasoning_effort"], "low");
        let why = completion_body(Provider::Anthropic, &[Turn::user("p")], "m", &opts).unwrap_err();
        assert!(
            why.contains("reasoning_effort `low` is an OpenAI request field"),
            "{why}"
        );
        let no_effort = CallOptions {
            reasoning_effort: None,
            ..opts
        };
        let body =
            completion_body(Provider::Anthropic, &[Turn::user("p")], "m", &no_effort).unwrap();
        assert_eq!(body["max_tokens"], 4096);
        assert!(body.get("reasoning_effort").is_none());
    }

    /// A conversation goes on the wire as its messages, in order, each with
    /// its role; the rest of the request is the plain one's.
    #[test]
    fn a_conversation_sends_its_turns_in_order() {
        let turns = [
            Turn::user("fix it"),
            Turn::assistant("    let s"),
            Turn::user("only the body"),
        ];
        for p in [Provider::Anthropic, Provider::OpenAi] {
            let body = completion_body(p, &turns, "m-1", &CallOptions::default()).unwrap();
            assert_eq!(
                serde_json::to_string(&body).unwrap(),
                r#"{"max_tokens":1024,"messages":[{"content":"fix it","role":"user"},{"content":"    let s","role":"assistant"},{"content":"only the body","role":"user"}],"model":"m-1"}"#
            );
        }
        assert_eq!(estimate_text(&turns), "fix it    let sonly the body");
        assert!(matches!(
            estimate_text(&[Turn::user("p")]),
            std::borrow::Cow::Borrowed("p")
        ));
    }

    /// A reasoning model on an OpenAI-compatible server (CERE, SGLang) that
    /// spends the cap thinking: `content` null, the thoughts in
    /// `reasoning_content`, `finish_reason` `length`.
    const OPENAI_CUT_NULL: &str = r#"{"id":"chatcmpl-1","object":"chat.completion","created":1764400000,"model":"Inkling-2-Mini","choices":[{"index":0,"message":{"role":"assistant","content":null,"reasoning_content":"The check wants shift to wrap at 26, so"},"finish_reason":"length"}],"usage":{"prompt_tokens":812,"completion_tokens":1024,"total_tokens":1836}}"#;
    /// The same with `content` an empty string.
    const OPENAI_CUT_EMPTY: &str = r#"{"id":"chatcmpl-2","object":"chat.completion","model":"Inkling-2-Mini","choices":[{"index":0,"message":{"role":"assistant","content":"","reasoning_content":"Let me think"},"finish_reason":"length"}],"usage":{"prompt_tokens":812,"completion_tokens":1024,"total_tokens":1836}}"#;
    const OPENAI_DONE: &str = r#"{"id":"chatcmpl-3","object":"chat.completion","model":"Inkling-2-Mini","choices":[{"index":0,"message":{"role":"assistant","content":"    (c + n) % 26","reasoning_content":"wrap"},"finish_reason":"stop"}],"usage":{"prompt_tokens":812,"completion_tokens":40,"total_tokens":852}}"#;
    /// Cut after the reasoning, partway through the answer.
    const OPENAI_CUT_PARTIAL: &str = r#"{"id":"chatcmpl-4","object":"chat.completion","model":"Inkling-2-Mini","choices":[{"index":0,"message":{"role":"assistant","content":"    let shifted = (c +","reasoning_content":"wrap at 26"},"finish_reason":"length"}],"usage":{"prompt_tokens":812,"completion_tokens":1024,"total_tokens":1836}}"#;
    /// Anthropic Messages: a body cut mid-line at the cap.
    const ANTHROPIC_CUT: &str = r#"{"id":"msg_01","type":"message","role":"assistant","model":"claude-haiku-5-5","content":[{"type":"text","text":"    let shifted = (c +"}],"stop_reason":"max_tokens","stop_sequence":null,"usage":{"input_tokens":700,"output_tokens":1024}}"#;
    const ANTHROPIC_DONE: &str = r#"{"id":"msg_02","type":"message","role":"assistant","model":"claude-haiku-5-5","content":[{"type":"text","text":"    (c + n) % 26"}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":700,"output_tokens":12}}"#;

    fn within_cap(p: Provider, text: &str, cap: i64) -> Result<(String, i64), CompletionError> {
        let json: serde_json::Value = serde_json::from_str(text).unwrap();
        reply_within_cap(p, &json, text, "prompt", cap)
    }

    #[test]
    fn an_openai_reply_cut_at_the_cap_is_truncated_not_empty() {
        for body in [OPENAI_CUT_NULL, OPENAI_CUT_EMPTY] {
            assert_eq!(
                within_cap(Provider::OpenAi, body, 1024),
                Err(CompletionError::Truncated {
                    message: "reply truncated at max_tokens 1024 (finish_reason length)".into(),
                    tokens: 1836,
                    // The thoughts in `reasoning_content` are not the answer.
                    content: String::new(),
                })
            );
        }
        assert_eq!(
            within_cap(Provider::OpenAi, OPENAI_CUT_PARTIAL, 1024),
            Err(CompletionError::Truncated {
                message: "reply truncated at max_tokens 1024 (finish_reason length)".into(),
                tokens: 1836,
                content: "    let shifted = (c +".into(),
            })
        );
        assert_eq!(
            within_cap(Provider::OpenAi, OPENAI_DONE, 1024),
            Ok(("    (c + n) % 26".to_string(), 852))
        );
    }

    #[test]
    fn an_anthropic_reply_cut_at_the_cap_is_truncated_not_a_short_body() {
        assert_eq!(
            within_cap(Provider::Anthropic, ANTHROPIC_CUT, 4096),
            Err(CompletionError::Truncated {
                message: "reply truncated at max_tokens 4096 (stop_reason max_tokens)".into(),
                tokens: 1724,
                content: "    let shifted = (c +".into(),
            })
        );
        assert_eq!(
            within_cap(Provider::Anthropic, ANTHROPIC_DONE, 1024),
            Ok(("    (c + n) % 26".to_string(), 712))
        );
    }

    /// The plain completion (the interpreter's `ai_complete`) reads the same
    /// replies as before: the cut text is still its reply.
    #[test]
    fn the_plain_completion_still_reads_a_cut_reply_as_before() {
        let json: serde_json::Value = serde_json::from_str(ANTHROPIC_CUT).unwrap();
        assert_eq!(
            reply_of(Provider::Anthropic, &json, ANTHROPIC_CUT, "prompt"),
            Ok(("    let shifted = (c +".to_string(), 1724))
        );
        let json: serde_json::Value = serde_json::from_str(OPENAI_CUT_EMPTY).unwrap();
        assert_eq!(
            reply_of(Provider::OpenAi, &json, OPENAI_CUT_EMPTY, "prompt"),
            Ok((String::new(), 1836))
        );
        let json: serde_json::Value = serde_json::from_str(OPENAI_CUT_NULL).unwrap();
        let e = reply_of(Provider::OpenAi, &json, OPENAI_CUT_NULL, "prompt").unwrap_err();
        assert!(
            e.message.starts_with("Unexpected OpenAI response shape"),
            "{e}"
        );
        assert_eq!(e.tokens, 1836);
    }

    /// Answer one HTTP request on 127.0.0.1 with `reply` (200, JSON); the
    /// join handle yields the request body as sent.
    fn serve_once(reply: &'static str) -> (String, std::thread::JoinHandle<String>) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let handle = std::thread::spawn(move || {
            // Bounded: a request that never comes fails the test, never hangs it.
            listener.set_nonblocking(true).unwrap();
            let until = std::time::Instant::now() + std::time::Duration::from_secs(20);
            let mut conn = loop {
                match listener.accept() {
                    Ok((c, _)) => break c,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        assert!(std::time::Instant::now() < until, "no request arrived");
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Err(e) => panic!("accept: {e}"),
                }
            };
            conn.set_nonblocking(false).unwrap();
            conn.set_read_timeout(Some(std::time::Duration::from_secs(20)))
                .unwrap();
            let mut got = Vec::new();
            let mut buf = [0u8; 4096];
            let head_end = loop {
                let n = conn.read(&mut buf).unwrap();
                assert!(n > 0, "connection closed before the request head");
                got.extend_from_slice(&buf[..n]);
                if let Some(i) = got.windows(4).position(|w| w == b"\r\n\r\n") {
                    break i + 4;
                }
            };
            let head = String::from_utf8_lossy(&got[..head_end]).to_ascii_lowercase();
            let len: usize = head
                .lines()
                .find_map(|l| l.strip_prefix("content-length:"))
                .map(|v| v.trim().parse().unwrap())
                .unwrap();
            while got.len() < head_end + len {
                let n = conn.read(&mut buf).unwrap();
                assert!(n > 0, "connection closed before the request body");
                got.extend_from_slice(&buf[..n]);
            }
            write!(
                conn,
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{reply}",
                reply.len()
            )
            .unwrap();
            String::from_utf8(got[head_end..head_end + len].to_vec()).unwrap()
        });
        (base, handle)
    }

    /// End to end over HTTP to a local stub: default options put today's
    /// request on the wire, set ones add the cap and the effort, and a CERE
    /// reply that spent the cap reasoning comes back `Truncated` where the
    /// plain completion calls it a malformed reply.
    #[test]
    fn the_wire_carries_the_options_and_a_cut_reply_is_truncated() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // The proxy variables too: `reqwest` would send the request to a proxy
        // instead of the stub.
        let keys = [
            "AXON_AI_PROVIDER",
            "AXON_AI_BASE_URL",
            "AXON_AI_API_KEY",
            "AXON_AI_MOCK",
            "HTTP_PROXY",
            "http_proxy",
            "ALL_PROXY",
            "all_proxy",
        ];
        let saved: Vec<_> = keys.iter().map(|k| (*k, std::env::var_os(k))).collect();
        for k in keys {
            std::env::remove_var(k);
        }
        std::env::set_var("AXON_AI_PROVIDER", "openai");
        std::env::set_var("AXON_AI_API_KEY", "test-key");

        let (base, sent) = serve_once(OPENAI_CUT_NULL);
        std::env::set_var("AXON_AI_BASE_URL", &base);
        let got = complete_with_options("fix it", "Inkling-2-Mini", &CallOptions::default());
        let body_default = sent.join().unwrap();

        let (base, sent) = serve_once(OPENAI_CUT_NULL);
        std::env::set_var("AXON_AI_BASE_URL", &base);
        let plain = complete_with_model_usage("fix it", "Inkling-2-Mini");
        let body_plain = sent.join().unwrap();

        let (base, sent) = serve_once(OPENAI_DONE);
        std::env::set_var("AXON_AI_BASE_URL", &base);
        let opts = CallOptions {
            max_tokens: 8192,
            reasoning_effort: Some("low".into()),
            timeout: std::time::Duration::from_secs(5),
        };
        let done = complete_with_options("fix it", "Inkling-2-Mini", &opts);
        let body_set = sent.join().unwrap();

        let (base, sent) = serve_once(OPENAI_DONE);
        std::env::set_var("AXON_AI_BASE_URL", &base);
        let followed = complete_turns_with_options(
            &[
                Turn::user("fix it"),
                Turn::assistant("    let s"),
                Turn::user("only the body"),
            ],
            "Inkling-2-Mini",
            &opts,
        );
        let body_turns = sent.join().unwrap();

        for (k, v) in saved {
            match v {
                Some(v) => std::env::set_var(k, v),
                None => std::env::remove_var(k),
            }
        }

        let today = r#"{"max_tokens":1024,"messages":[{"content":"fix it","role":"user"}],"model":"Inkling-2-Mini"}"#;
        assert_eq!(body_default, today);
        assert_eq!(body_plain, today);
        assert_eq!(
            got,
            Err(CompletionError::Truncated {
                message: "reply truncated at max_tokens 1024 (finish_reason length)".into(),
                tokens: 1836,
                content: String::new(),
            })
        );
        let e = plain.unwrap_err();
        assert!(
            e.message.starts_with("Unexpected OpenAI response shape"),
            "{e}"
        );
        assert_eq!(
            body_set,
            r#"{"max_tokens":8192,"messages":[{"content":"fix it","role":"user"}],"model":"Inkling-2-Mini","reasoning_effort":"low"}"#
        );
        assert_eq!(done, Ok(("    (c + n) % 26".to_string(), 852)));
        assert_eq!(
            body_turns,
            r#"{"max_tokens":8192,"messages":[{"content":"fix it","role":"user"},{"content":"    let s","role":"assistant"},{"content":"only the body","role":"user"}],"model":"Inkling-2-Mini","reasoning_effort":"low"}"#
        );
        assert_eq!(followed, Ok(("    (c + n) % 26".to_string(), 852)));
    }
}

#[cfg(test)]
mod usage_tests {
    use super::*;

    fn usage_of(p: Provider, body: &str) -> CallUsage {
        let json: serde_json::Value = serde_json::from_str(body).unwrap();
        CallUsage::of_reply(p, Some(&json), 7)
    }

    /// CERE on GPU0: OpenAI usage, the reasoning count and the `cere` block.
    const CERE_DONE: &str = r#"{"choices":[{"index":0,"message":{"role":"assistant","content":"    (c + n) % 26","reasoning_content":"wrap"},"finish_reason":"stop"}],"usage":{"prompt_tokens":812,"completion_tokens":40,"total_tokens":852,"completion_tokens_details":{"reasoning_tokens":31},"cere":{"device_ms":412,"queue_ms":3}}}"#;
    /// A CERE reply cut at the cap: the whole cap spent, most of it reasoning.
    const CERE_CUT: &str = r#"{"choices":[{"index":0,"message":{"role":"assistant","content":null,"reasoning_content":"Let me think"},"finish_reason":"length"}],"usage":{"prompt_tokens":812,"completion_tokens":1024,"total_tokens":1836,"completion_tokens_details":{"reasoning_tokens":1024},"cere":{"device_ms":9100,"queue_ms":0}}}"#;
    /// A plain OpenAI-compatible server: usage, no reasoning count, no `cere`.
    const PLAIN_DONE: &str = r#"{"choices":[{"index":0,"message":{"role":"assistant","content":"    n * 2"},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":9,"total_tokens":109}}"#;
    /// A proxy that drops `usage` altogether.
    const NO_USAGE: &str = r#"{"choices":[{"index":0,"message":{"role":"assistant","content":"    n * 2"},"finish_reason":"stop"}]}"#;
    /// A 2xx reply with no answer in it: billed, and a failure.
    const BILLED_EMPTY: &str = r#"{"choices":[{"index":0,"message":{"role":"assistant","content":null},"finish_reason":"stop"}],"usage":{"prompt_tokens":812,"completion_tokens":5,"total_tokens":817}}"#;

    #[test]
    fn openai_usage_reads_the_counts_the_reasoning_and_the_cere_block() {
        assert_eq!(
            usage_of(Provider::OpenAi, CERE_DONE),
            CallUsage {
                prompt_tokens: Some(812),
                completion_tokens: Some(40),
                reasoning_tokens: Some(31),
                finish_reason: Some("stop".into()),
                latency_ms: 7,
                device_ms: Some(412),
                queue_ms: Some(3),
            }
        );
        assert_eq!(
            usage_of(Provider::OpenAi, PLAIN_DONE),
            CallUsage {
                prompt_tokens: Some(100),
                completion_tokens: Some(9),
                finish_reason: Some("stop".into()),
                latency_ms: 7,
                ..CallUsage::default()
            }
        );
    }

    /// Absent is unknown, never 0; so is a value that is not a count.
    #[test]
    fn an_absent_or_malformed_count_is_unknown_not_zero() {
        assert_eq!(
            usage_of(Provider::OpenAi, NO_USAGE),
            CallUsage {
                finish_reason: Some("stop".into()),
                latency_ms: 7,
                ..CallUsage::default()
            }
        );
        let odd = r#"{"usage":{"prompt_tokens":-1,"completion_tokens":2.5,"completion_tokens_details":{"reasoning_tokens":"3"},"cere":{"device_ms":null}}}"#;
        assert_eq!(
            usage_of(Provider::OpenAi, odd),
            CallUsage {
                latency_ms: 7,
                ..CallUsage::default()
            }
        );
        // A zero that WAS reported stays a zero.
        let zero = r#"{"usage":{"prompt_tokens":0,"completion_tokens":0,"cere":{"device_ms":0,"queue_ms":0}}}"#;
        let u = usage_of(Provider::OpenAi, zero);
        assert_eq!(
            (
                u.prompt_tokens,
                u.completion_tokens,
                u.device_ms,
                u.queue_ms
            ),
            (Some(0), Some(0), Some(0), Some(0))
        );
        assert_eq!(u.reasoning_tokens, None);
        assert_eq!(
            CallUsage::of_reply(Provider::OpenAi, None, 9),
            CallUsage {
                latency_ms: 9,
                ..CallUsage::default()
            }
        );
    }

    /// Anthropic: prompt tokens are the uncached and cached input together,
    /// `stop_reason` is the finish reason, and no reasoning count exists.
    #[test]
    fn anthropic_usage_sums_the_input_and_has_no_reasoning_count() {
        let cut = r#"{"content":[{"type":"text","text":"    let s"}],"stop_reason":"max_tokens","usage":{"input_tokens":700,"cache_creation_input_tokens":20,"cache_read_input_tokens":null,"output_tokens":1024}}"#;
        assert_eq!(
            usage_of(Provider::Anthropic, cut),
            CallUsage {
                prompt_tokens: Some(720),
                completion_tokens: Some(1024),
                finish_reason: Some("max_tokens".into()),
                latency_ms: 7,
                ..CallUsage::default()
            }
        );
        let bad_cache =
            r#"{"usage":{"input_tokens":700,"cache_read_input_tokens":"x","output_tokens":3}}"#;
        assert_eq!(usage_of(Provider::Anthropic, bad_cache).prompt_tokens, None);
    }

    /// Answer one HTTP request on 127.0.0.1 with `status` and `reply` after
    /// `delay`.
    fn serve_once(
        status: u16,
        reply: &'static str,
        delay: std::time::Duration,
    ) -> (String, std::thread::JoinHandle<()>) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let handle = std::thread::spawn(move || {
            listener.set_nonblocking(true).unwrap();
            let until = std::time::Instant::now() + std::time::Duration::from_secs(20);
            let mut conn = loop {
                match listener.accept() {
                    Ok((c, _)) => break c,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        assert!(std::time::Instant::now() < until, "no request arrived");
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Err(e) => panic!("accept: {e}"),
                }
            };
            conn.set_nonblocking(false).unwrap();
            conn.set_read_timeout(Some(std::time::Duration::from_secs(20)))
                .unwrap();
            let mut got = Vec::new();
            let mut buf = [0u8; 4096];
            let head_end = loop {
                let n = conn.read(&mut buf).unwrap();
                assert!(n > 0, "connection closed before the request head");
                got.extend_from_slice(&buf[..n]);
                if let Some(i) = got.windows(4).position(|w| w == b"\r\n\r\n") {
                    break i + 4;
                }
            };
            let head = String::from_utf8_lossy(&got[..head_end]).to_ascii_lowercase();
            let len: usize = head
                .lines()
                .find_map(|l| l.strip_prefix("content-length:"))
                .map(|v| v.trim().parse().unwrap())
                .unwrap();
            while got.len() < head_end + len {
                let n = conn.read(&mut buf).unwrap();
                assert!(n > 0, "connection closed before the request body");
                got.extend_from_slice(&buf[..n]);
            }
            std::thread::sleep(delay);
            let _ = write!(
                conn,
                "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{reply}",
                reply.len()
            );
        });
        (base, handle)
    }

    /// `f` with the OpenAI codec, a key, no mock and no proxy; the variables
    /// are put back afterwards.
    fn with_openai_env<T>(f: impl FnOnce() -> T) -> T {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let keys = [
            "AXON_AI_PROVIDER",
            "AXON_AI_BASE_URL",
            "AXON_AI_API_KEY",
            "ANTHROPIC_API_KEY",
            "AXON_AI_MOCK",
            "HTTP_PROXY",
            "http_proxy",
            "ALL_PROXY",
            "all_proxy",
        ];
        let saved: Vec<_> = keys.iter().map(|k| (*k, std::env::var_os(k))).collect();
        for k in keys {
            std::env::remove_var(k);
        }
        std::env::set_var("AXON_AI_PROVIDER", "openai");
        std::env::set_var("AXON_AI_API_KEY", "test-key");
        let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        for (k, v) in saved {
            match v {
                Some(v) => std::env::set_var(k, v),
                None => std::env::remove_var(k),
            }
        }
        out.unwrap_or_else(|e| std::panic::resume_unwind(e))
    }

    /// One metered request answered by a stub with `status` and `reply`
    /// after `delay`.
    fn metered(status: u16, reply: &'static str, delay: std::time::Duration) -> Metered {
        let (base, served) = serve_once(status, reply, delay);
        std::env::set_var("AXON_AI_BASE_URL", &base);
        let got =
            complete_with_options_metered("fix it", "Inkling-2-Mini", &CallOptions::default());
        served.join().unwrap();
        got
    }

    /// Over HTTP: a reply, a reply cut at the cap and a billed failure each
    /// come back with the usage the reply carried and the latency measured
    /// here; the result is what `complete_with_options` returns.
    #[test]
    fn every_request_sent_is_metered_with_its_reply_and_latency() {
        let delay = std::time::Duration::from_millis(60);
        let (done, cut, billed, plain) = with_openai_env(|| {
            (
                metered(200, CERE_DONE, delay),
                metered(200, CERE_CUT, std::time::Duration::ZERO),
                metered(200, BILLED_EMPTY, std::time::Duration::ZERO),
                metered(200, PLAIN_DONE, std::time::Duration::ZERO),
            )
        });

        assert_eq!(done.result, Ok(("    (c + n) % 26".to_string(), 852)));
        let u = done.usage.unwrap();
        assert!(
            u.latency_ms >= 60,
            "the stub's delay is in the latency: {u:?}"
        );
        assert_eq!(
            u,
            CallUsage {
                latency_ms: u.latency_ms,
                ..usage_of(Provider::OpenAi, CERE_DONE)
            }
        );

        assert_eq!(
            cut.result,
            Err(CompletionError::Truncated {
                message: "reply truncated at max_tokens 1024 (finish_reason length)".into(),
                tokens: 1836,
                content: String::new(),
            })
        );
        let u = cut.usage.unwrap();
        assert_eq!(
            (
                u.completion_tokens,
                u.reasoning_tokens,
                u.device_ms,
                u.queue_ms
            ),
            (Some(1024), Some(1024), Some(9100), Some(0))
        );
        assert_eq!(u.finish_reason.as_deref(), Some("length"));

        let Err(CompletionError::Failed(e)) = billed.result else {
            panic!("{:?}", billed.result)
        };
        assert_eq!(e.tokens, 817);
        let u = billed.usage.unwrap();
        assert_eq!((u.prompt_tokens, u.completion_tokens), (Some(812), Some(5)));

        let u = plain.usage.unwrap();
        assert_eq!(
            (u.reasoning_tokens, u.device_ms, u.queue_ms),
            (None, None, None)
        );
        assert_eq!(u.completion_tokens, Some(9));
    }

    /// A request that got an error status or no usable reply is still one
    /// call, every count unknown; no request at all is no call.
    #[test]
    fn a_failed_request_is_metered_and_an_unsent_one_is_not() {
        let (status, garbled, timed_out, no_key, mock) = with_openai_env(|| {
            let status = metered(503, r#"{"error":"busy"}"#, std::time::Duration::ZERO);
            let garbled = metered(200, "not json", std::time::Duration::ZERO);
            let (base, served) = serve_once(200, CERE_DONE, std::time::Duration::from_millis(1500));
            std::env::set_var("AXON_AI_BASE_URL", &base);
            let opts = CallOptions {
                timeout: std::time::Duration::from_millis(300),
                ..CallOptions::default()
            };
            let timed_out = complete_with_options_metered("fix it", "m", &opts);
            served.join().unwrap();
            std::env::remove_var("AXON_AI_API_KEY");
            let no_key = complete_with_options_metered("fix it", "m", &CallOptions::default());
            std::env::set_var("AXON_AI_MOCK", "1");
            let mock = complete_with_options_metered("fix it", "m", &CallOptions::default());
            (status, garbled, timed_out, no_key, mock)
        });

        let unknown = |u: &CallUsage| CallUsage {
            latency_ms: u.latency_ms,
            ..CallUsage::default()
        };
        assert!(
            matches!(&status.result, Err(CompletionError::Failed(e)) if e.message.starts_with("OpenAI API error 503")),
            "{:?}",
            status.result
        );
        let u = status.usage.unwrap();
        assert_eq!(u, unknown(&u));
        assert!(
            matches!(&garbled.result, Err(CompletionError::Failed(e)) if e.tokens > 0),
            "{:?}",
            garbled.result
        );
        let u = garbled.usage.unwrap();
        assert_eq!(u, unknown(&u));
        assert!(
            matches!(&timed_out.result, Err(CompletionError::Failed(e)) if e.message.starts_with("HTTP request failed")),
            "{:?}",
            timed_out.result
        );
        let u = timed_out.usage.unwrap();
        assert_eq!(u, unknown(&u));
        assert!(
            (300..1400).contains(&u.latency_ms),
            "latency is the wait to the timeout: {u:?}"
        );
        assert!(no_key.result.is_err());
        assert_eq!(no_key.usage, None);
        assert!(mock.result.is_ok());
        assert_eq!(mock.usage, None);
    }
}
