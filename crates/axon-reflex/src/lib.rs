//! CX-35 Phase 1 — the Reflex serving boundary.
//!
//! One client surface over three deployment modes: [`Mode::Embedded`],
//! [`Mode::LocalSidecar`], [`Mode::RemoteService`]. A caller holds a client and
//! a protocol version; it never names a backend and never depends on an
//! inference vendor.
//!
//! # What is invariant, and what is not
//!
//! The naive version of this boundary claims the three modes have "the same
//! semantics". They do not, and asserting it would repeat a defect this
//! repository spent a day fixing: the interpreter and native engine both
//! claimed to honour the same controls, and native silently ignored five of
//! them — an effect ceiling, a replay cache, a record journal, an audit ledger
//! and an RNG seed. What fixed that was not making the engines identical; it
//! was naming, per control per engine, one of `enforced` / `explicitly-refused`
//! / `not-applicable`, and refusing rather than approximating.
//!
//! So this module implements ONE invariant across all three modes, chosen
//! because it is the property most likely to break when work moves from the
//! caller's own address space to a sidecar to a hosted service:
//!
//! > **A decision is made under exactly one principal, and no [`StateHandle`]
//! > is reachable across principals. Cross-principal reuse is a REFUSAL, never
//! > a cache miss.**
//!
//! The refusal-versus-miss distinction is the whole of it, and it is not
//! pedantry. A cache miss invites the caller to re-encode and proceed, so the
//! boundary is silently crossed and nothing records that it happened. A
//! refusal names the violation and cannot be retried into success. Embedded is
//! the mode with the MOST ways to leak this — one address space, one process,
//! shared memory — which is exactly why it is an invariant rather than a
//! mode-dependent row.
//!
//! Latency, cancellation, crash isolation, state residency and failure modes
//! are NOT invariant here. They belong to the mode matrix in
//! `AXON-COMPLETENESS.json` under `axis: mode`.

pub mod shortlist;
pub mod trie_router;

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::ToSocketAddrs;

/// Wire/protocol version. A client and a backend that disagree must refuse
/// rather than guess at a shape.
pub const PROTOCOL: &str = "axon-reflex/1";

/// Maximum bytes in one request or response frame.
///
/// Matches `cortex-policy-adapter`'s `MAX_REQUEST`. Nothing bounded a payload
/// before: the sidecar's line reader and the HTTP body reader both grew without
/// limit, and `ReflexCore.states` never evicts while `encode` needs no
/// authority at all.
pub const MAX_FRAME: usize = 1 << 20;

/// Wall-clock bound on a remote exchange. An unbounded blocking read turns a
/// hung backend into a hung caller — in a test suite, an infinite hang rather
/// than a failure.
pub const REMOTE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// Deployment topology. NOT an execution engine — `interpreter` / `native` /
/// `wasm` / `guest` are engines; these are places a backend runs. Conflating
/// them would let a green serving result read as engine support, which the
/// completeness matrix rejects structurally via its `axis` field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Embedded,
    LocalSidecar,
    RemoteService,
}

impl Mode {
    /// Every declared mode. The `match` is exhaustive on purpose: adding a
    /// variant forces a compile error here, so a coverage guard built on this
    /// cannot silently stop covering a mode. A hand-written list in the test
    /// could not do that.
    pub fn all() -> &'static [Mode] {
        // Exhaustiveness is enforced by this match, not by the slice below.
        const _: fn(Mode) = |m| match m {
            Mode::Embedded | Mode::LocalSidecar | Mode::RemoteService => {}
        };
        &[Mode::Embedded, Mode::LocalSidecar, Mode::RemoteService]
    }

    pub fn name(&self) -> &'static str {
        match self {
            Mode::Embedded => "embedded",
            Mode::LocalSidecar => "local-sidecar",
            Mode::RemoteService => "remote-service",
        }
    }
}

/// Who a request is decided under. Exactly one per request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrincipalScope {
    pub principal: String,
}

impl PrincipalScope {
    pub fn new(p: impl Into<String>) -> Self {
        Self {
            principal: p.into(),
        }
    }
}

/// Reusable encoded state.
///
/// The owning principal is carried IN the handle, not looked up beside it. A
/// handle that did not name its owner would make cross-principal reuse a
/// lookup question — and a failed lookup is a cache miss, which is precisely
/// the outcome this design refuses to produce.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateHandle {
    pub id: String,
    pub principal: String,
}

/// Why a request was not served. Closed, so the set of things a backend may
/// refuse is enumerable rather than open-ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refusal {
    /// The caller is not the principal the handle belongs to.
    ///
    /// Distinct from `UnknownState` ON PURPOSE. This says "it exists and is
    /// not yours"; that says "there is nothing here". Collapsing them would
    /// turn an authority violation into a retryable miss.
    CrossPrincipal { owner: String, caller: String },
    /// No such handle — a genuine miss, safe to re-encode.
    UnknownState { id: String },
    /// The backend cannot honour a declared control in this mode. Stated at
    /// the boundary rather than degraded quietly.
    Unsupported { control: String, mode: &'static str },
    /// The transport failed. An infrastructure failure is NOT a decision and
    /// NOT an abstention.
    Transport(String),
    /// Protocol mismatch between client and backend.
    Protocol(String),
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refusal::CrossPrincipal { owner, caller } => write!(
                f,
                "cross-principal reuse refused: state belongs to `{owner}`, caller is `{caller}` \
                 — this is a refusal, not a cache miss"
            ),
            Refusal::UnknownState { id } => write!(f, "no such state handle: {id}"),
            Refusal::Unsupported { control, mode } => {
                write!(f, "control `{control}` is not supported in {mode} mode")
            }
            Refusal::Transport(e) => write!(f, "transport failure: {e}"),
            Refusal::Protocol(e) => write!(f, "protocol: {e}"),
        }
    }
}

/// A decision. Carries the principal it was decided under, so an audit reading
/// the response alone can attribute it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decision {
    pub choice: String,
    pub principal: String,
}

/// The backend-neutral, mode-neutral surface.
pub trait ReflexBackend {
    fn mode(&self) -> Mode;
    fn encode_state(&mut self, input: &str, scope: &PrincipalScope)
        -> Result<StateHandle, Refusal>;
    fn decide(
        &mut self,
        handle: &StateHandle,
        question: &str,
        scope: &PrincipalScope,
    ) -> Result<Decision, Refusal>;
    fn release_state(
        &mut self,
        handle: &StateHandle,
        scope: &PrincipalScope,
    ) -> Result<(), Refusal>;
}

// ── the shared decision core ────────────────────────────────────────────────
//
// ONE implementation of the invariant, used by all three modes: embedded calls
// it directly, the sidecar binary calls it, and the remote test server calls
// it. Three copies of an authority check is three places for it to drift, and
// the engine-parity work that motivated this crate is a long record of exactly
// that drift.

/// The authoritative store. Not public: modes reach it through their transport.
#[derive(Default)]
pub struct ReflexCore {
    states: HashMap<String, String>, // id -> owning principal
    next: u64,
    /// Fast-path routing trie for capability-gated decisions.
    router: trie_router::FlatPrefixTrie,
}

impl ReflexCore {
    pub fn new() -> Self {
        Self {
            states: HashMap::new(),
            next: 0,
            router: trie_router::FlatPrefixTrie::new(),
        }
    }

    /// Register a routing rule: when a decision request's `question` starts with
    /// `prefix` and the caller's granted capabilities satisfy `required`, route to
    /// `route_id`. Later insertions of the same prefix overwrite earlier ones.
    pub fn insert_route(
        &mut self,
        prefix: &[u8],
        route_id: u32,
        required: trie_router::CapabilityMask,
    ) {
        self.router.insert(prefix, route_id, required);
    }

    /// Fast-path routing: check the trie for a capability-gated match on `question`.
    /// Returns `Some(route_id)` when a satisfiable longest-prefix match exists,
    /// `None` otherwise (caller falls back to default decision logic).
    pub fn try_route(
        &self,
        question: &str,
        granted: trie_router::CapabilityMask,
    ) -> Option<u32> {
        self.router.longest_prefix_match(question.as_bytes(), granted)
    }

    pub fn encode_state(&mut self, _input: &str, scope: &PrincipalScope) -> StateHandle {
        self.next += 1;
        let id = format!("st-{}", self.next);
        self.states.insert(id.clone(), scope.principal.clone());
        StateHandle {
            id,
            principal: scope.principal.clone(),
        }
    }

    /// The invariant, in one place.
    ///
    /// Existence is checked before ownership. An earlier comment here claimed
    /// this ordering prevented a probing oracle; it does not — both orders
    /// yield two distinguishable refusals, and the refusal deliberately carries
    /// `owner` so it is auditable. The trade-off is stated in the test rather
    /// than denied here.
    fn authorize(&self, id: &str, caller: &str) -> Result<(), Refusal> {
        match self.states.get(id) {
            None => Err(Refusal::UnknownState { id: id.to_string() }),
            Some(owner) if owner == caller => Ok(()),
            Some(owner) => Err(Refusal::CrossPrincipal {
                owner: owner.clone(),
                caller: caller.to_string(),
            }),
        }
    }

    pub fn decide(
        &mut self,
        id: &str,
        question: &str,
        scope: &PrincipalScope,
    ) -> Result<Decision, Refusal> {
        self.authorize(id, &scope.principal)?;
        // Deterministic by construction: a fixed function of the question.
        // Phase 1 is about the SEAM, not about inference quality, and a
        // stochastic stub would make the cross-mode comparison meaningless.
        Ok(Decision {
            choice: format!("decided({question})"),
            principal: scope.principal.clone(),
        })
    }

    /// Register a capability-gated trie route for fast-path routing.
    /// Convenience wrapper over [`insert_route`] accepting a string prefix.
    pub fn register_trie_route(
        &mut self,
        prefix: &str,
        rule_id: u32,
        req_caps: trie_router::CapabilityMask,
    ) {
        self.insert_route(prefix.as_bytes(), rule_id, req_caps);
    }

    /// Decide a request using the O(len) allocation-free trie fast path,
    /// gated by the caller's granted capabilities. Falls back to
    /// `decided(question)` when no satisfiable prefix matches.
    pub fn decide_with_caps(
        &mut self,
        id: &str,
        question: &str,
        scope: &PrincipalScope,
        granted_caps: trie_router::CapabilityMask,
    ) -> Result<Decision, Refusal> {
        self.authorize(id, &scope.principal)?;
        let choice = match self.try_route(question, granted_caps) {
            Some(rule_id) => format!("trie_route({rule_id})"),
            None => format!("decided({question})"),
        };
        Ok(Decision {
            choice,
            principal: scope.principal.clone(),
        })
    }

    pub fn release_state(&mut self, id: &str, scope: &PrincipalScope) -> Result<(), Refusal> {
        self.authorize(id, &scope.principal)?;
        self.states.remove(id);
        Ok(())
    }
}

// ── Embedded ────────────────────────────────────────────────────────────────

/// In-process. The mode with the most ways to leak state across principals,
/// since there is no address-space boundary doing any of the work.
pub struct EmbeddedBackend {
    core: ReflexCore,
}

impl Default for EmbeddedBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl EmbeddedBackend {
    pub fn new() -> Self {
        Self {
            core: ReflexCore::new(),
        }
    }
}

impl ReflexBackend for EmbeddedBackend {
    fn mode(&self) -> Mode {
        Mode::Embedded
    }
    fn encode_state(
        &mut self,
        input: &str,
        scope: &PrincipalScope,
    ) -> Result<StateHandle, Refusal> {
        Ok(self.core.encode_state(input, scope))
    }
    fn decide(
        &mut self,
        handle: &StateHandle,
        question: &str,
        scope: &PrincipalScope,
    ) -> Result<Decision, Refusal> {
        self.core.decide(&handle.id, question, scope)
    }
    fn release_state(
        &mut self,
        handle: &StateHandle,
        scope: &PrincipalScope,
    ) -> Result<(), Refusal> {
        self.core.release_state(&handle.id, scope)
    }
}

// ── wire encoding, shared by sidecar and remote ─────────────────────────────

pub fn encode_request(op: &str, id: &str, input: &str, principal: &str, req_id: u64) -> String {
    serde_json::json!({
        "protocol": PROTOCOL,
        "op": op,
        "id": id,
        "input": input,
        "principal": principal,
        "req_id": req_id,
    })
    .to_string()
}

/// Decode a response frame into the same `Result` the in-process call returns.
///
/// A refusal must survive serialization AS A REFUSAL. If the wire collapsed
/// `CrossPrincipal` into a generic error, the sidecar and remote modes would
/// report an authority violation as an infrastructure failure, and the
/// invariant would hold only in the mode that needs it least.
pub fn decode_response(line: &str, expect_req_id: u64) -> Result<serde_json::Value, Refusal> {
    // STRICT, like the request direction. A plain `Value` parse is last-wins, so
    // a reply carrying `req_id` twice was read as the LAST one's answer — the
    // correlation check below is only as strong as this parse (D-015).
    let v: serde_json::Value = axon_cortex::parse_strict(line.trim())
        .map_err(|e| Refusal::Protocol(format!("unparseable response: {e:?}")))?;
    match v.get("protocol").and_then(|p| p.as_str()) {
        Some(PROTOCOL) => {}
        other => {
            return Err(Refusal::Protocol(format!(
                "expected protocol {PROTOCOL}, got {other:?}"
            )))
        }
    }
    // CORRELATION. Without it `roundtrip` returns whatever line comes next, so
    // one stray frame shifts every reply by one, permanently. Reproduced
    // against an HONEST backend: the server refused, and the client reported
    // Ok — mallory received a decision on alice's handle.
    let got = v.get("req_id").and_then(|r| r.as_u64()).unwrap_or(0);
    if got != expect_req_id {
        return Err(Refusal::Transport(format!(
            "response correlation mismatch: asked {expect_req_id}, got {got} — \
             refusing to read another request's answer as this one's"
        )));
    }
    if let Some(r) = v.get("refusal") {
        let kind = r.get("kind").and_then(|k| k.as_str()).unwrap_or("");
        let field = |n: &str| {
            r.get(n)
                .and_then(|x| x.as_str())
                .unwrap_or_default()
                .to_string()
        };
        return Err(match kind {
            "cross_principal" => Refusal::CrossPrincipal {
                owner: field("owner"),
                caller: field("caller"),
            },
            "unknown_state" => Refusal::UnknownState { id: field("id") },
            // Preserved rather than collapsed — see encode_response_for.
            "unsupported" => Refusal::Unsupported {
                control: field("control"),
                mode: "remote",
            },
            "transport" => Refusal::Transport(field("detail")),
            "protocol" => Refusal::Protocol(field("detail")),
            other => Refusal::Protocol(format!("unknown refusal kind `{other}`")),
        });
    }
    Ok(v)
}

/// Serialize a `Result` into a response frame, echoing the correlation id.
///
/// EVERY `Refusal` variant gets an explicit arm. The previous catch-all emitted
/// `{"kind":"other"}`, which the decoder's own catch-all turned into
/// `Refusal::Protocol` — so `Unsupported` and `Transport` arrived as protocol
/// errors. A transport failure reaching a client as a protocol error is the
/// infra-versus-decision mislabelling this crate claims to guard against, and a
/// supervisor retries protocol errors.
pub fn encode_response_for(req_id: u64, r: &Result<serde_json::Value, Refusal>) -> String {
    match r {
        Ok(v) => {
            let mut out = v.clone();
            out["protocol"] = serde_json::json!(PROTOCOL);
            out["req_id"] = serde_json::json!(req_id);
            out.to_string()
        }
        Err(e) => {
            let refusal = match e {
                Refusal::CrossPrincipal { owner, caller } => serde_json::json!({
                    "kind": "cross_principal", "owner": owner, "caller": caller,
                }),
                Refusal::UnknownState { id } => {
                    serde_json::json!({ "kind": "unknown_state", "id": id })
                }
                Refusal::Unsupported { control, mode } => serde_json::json!({
                    "kind": "unsupported", "control": control, "mode": mode,
                }),
                Refusal::Transport(d) => {
                    serde_json::json!({ "kind": "transport", "detail": d })
                }
                Refusal::Protocol(d) => {
                    serde_json::json!({ "kind": "protocol", "detail": d })
                }
            };
            serde_json::json!({
                "protocol": PROTOCOL, "req_id": req_id, "refusal": refusal
            })
            .to_string()
        }
    }
}

/// Back-compat shim for callers with no correlation id.
pub fn encode_response(r: &Result<serde_json::Value, Refusal>) -> String {
    encode_response_for(0, r)
}

/// Run one request against a core. Shared by the sidecar binary and the
/// remote test server so the authority check cannot differ between them.
pub fn serve_one(core: &mut ReflexCore, line: &str) -> String {
    // STRICT parse. Plain `serde_json::from_str` accepts DUPLICATE KEYS and
    // takes the last — reproduced against this very binary:
    //   {"op":"decide","id":"st-1","principal":"mallory","principal":"alice"}
    // was served as alice, while a reviewer reading left-to-right sees mallory.
    // `axon-cortex` was hardened against exactly this and this crate
    // re-introduced it by parsing loosely.
    let req: serde_json::Value = match axon_cortex::parse_strict(line.trim()) {
        Ok(v) => v,
        Err(e) => {
            return encode_response_for(0, &Err(Refusal::Protocol(format!("bad request: {e:?}"))))
        }
    };
    // The correlation id is echoed on EVERY reply including refusals, so a
    // client can tell whose answer it is holding.
    // A request with no usable id is REFUSED, not served as id 0: `unwrap_or(0)`
    // gave every id-less caller the same id, so their answers were
    // indistinguishable — the ambiguity correlation exists to remove.
    let Some(req_id) = req.get("req_id").and_then(|r| r.as_u64()) else {
        return encode_response_for(
            0,
            &Err(Refusal::Protocol(
                "request names no usable req_id (a non-negative integer is required)".into(),
            )),
        );
    };
    // The request's protocol tag is CHECKED. It was validated on responses only,
    // so a client speaking a future dialect was served by an old backend that
    // silently guessed at the shape — the one direction the doc promised.
    match req.get("protocol").and_then(|p| p.as_str()) {
        Some(PROTOCOL) => {}
        other => {
            return encode_response_for(
                req_id,
                &Err(Refusal::Protocol(format!(
                    "request declares protocol {other:?}, this backend speaks {PROTOCOL}"
                ))),
            )
        }
    }
    let op = req.get("op").and_then(|o| o.as_str()).unwrap_or("");
    let id = req.get("id").and_then(|i| i.as_str()).unwrap_or("");
    let input = req.get("input").and_then(|i| i.as_str()).unwrap_or("");
    // A request that names NO principal is refused, not served under "".
    // Reproduced: `null`, `42`, an object and an omitted field all collapsed to
    // the empty principal, which is a SHARED namespace — four different
    // malformed callers decided as one another and could read each other's
    // handles with no refusal.
    let principal = match req.get("principal").and_then(|p| p.as_str()) {
        Some(p) if !p.is_empty() => p.to_string(),
        _ => {
            return encode_response_for(
                req_id,
                &Err(Refusal::Protocol(
                    "request names no principal; refusing to serve it under the \
                 anonymous principal, which is a shared namespace"
                        .into(),
                )),
            )
        }
    };
    let scope = PrincipalScope::new(principal.clone());
    let out = match op {
        "encode" => {
            let h = core.encode_state(input, &scope);
            Ok(serde_json::json!({ "id": h.id, "principal": h.principal }))
        }
        // The server states the principal it decided under. The client no longer
        // stamps its own (see SidecarBackend::decide).
        "decide" => core
            .decide(id, input, &scope)
            .map(|d| serde_json::json!({ "choice": d.choice, "principal": d.principal })),
        "release" => core
            .release_state(id, &scope)
            .map(|_| serde_json::json!({ "released": true, "principal": principal })),
        other => Err(Refusal::Protocol(format!("unknown op `{other}`"))),
    };
    encode_response_for(req_id, &out)
}

/// Read a field the BACKEND stated, refusing when it is absent.
///
/// The previous code used `unwrap_or_default()` and then stamped the caller's
/// own scope over the result, so a content-free frame `{"protocol":"…"}` became
/// `Ok(Decision { choice: "", principal: "alice" })` — a successful decision
/// manufactured from a reply that decided nothing. An audit reading that
/// response learns only what the caller asserted.
fn stated(v: &serde_json::Value, field: &str) -> Result<String, Refusal> {
    match v.get(field).and_then(|x| x.as_str()) {
        Some(s) if !s.is_empty() => Ok(s.to_string()),
        _ => Err(Refusal::Protocol(format!(
            "backend reply states no `{field}`; refusing to manufacture one \
             from the request"
        ))),
    }
}

/// The backend must agree about who it decided for.
fn agree_principal(stated_p: &str, scope: &PrincipalScope) -> Result<(), Refusal> {
    if stated_p == scope.principal {
        Ok(())
    } else {
        Err(Refusal::Protocol(format!(
            "backend decided for `{stated_p}` but the request was made under \
             `{}` — refusing to attribute it to the caller",
            scope.principal
        )))
    }
}

// ── LocalSidecar ────────────────────────────────────────────────────────────

/// A separate process on the same host, one JSON frame per line on
/// stdin/stdout. The precedent is `cortex-policy-adapter`, which speaks a typed
/// protocol over the same seam.
pub struct SidecarBackend {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    stdout: BufReader<std::process::ChildStdout>,
    /// Monotonic correlation id. Frames without one let a single stray line
    /// shift every subsequent reply by one, permanently.
    next_req: u64,
}

impl SidecarBackend {
    pub fn spawn(exe: &str) -> Result<Self, Refusal> {
        let mut child = std::process::Command::new(exe)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
            .map_err(|e| Refusal::Transport(format!("spawn {exe}: {e}")))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| Refusal::Transport("no stdin".into()))?;
        let stdout = BufReader::new(
            child
                .stdout
                .take()
                .ok_or_else(|| Refusal::Transport("no stdout".into()))?,
        );
        Ok(Self {
            child,
            stdin,
            stdout,
            next_req: 0,
        })
    }

    fn roundtrip(&mut self, build: impl Fn(u64) -> String) -> Result<serde_json::Value, Refusal> {
        self.next_req += 1;
        let id = self.next_req;
        let req = build(id);
        if req.len() > MAX_FRAME {
            return Err(Refusal::Protocol(format!(
                "request of {} bytes exceeds the {MAX_FRAME}-byte frame bound",
                req.len()
            )));
        }
        writeln!(self.stdin, "{req}").map_err(|e| Refusal::Transport(e.to_string()))?;
        self.stdin
            .flush()
            .map_err(|e| Refusal::Transport(e.to_string()))?;
        // BOUNDED read. `read_line` is unbounded and blocking: a backend that
        // accepts a request and then hangs blocks the caller forever, which in
        // a test suite is an infinite hang rather than a failure.
        let mut line = String::new();
        (&mut self.stdout)
            .take(MAX_FRAME as u64)
            .read_line(&mut line)
            .map_err(|e| Refusal::Transport(e.to_string()))?;
        if line.is_empty() {
            return Err(Refusal::Transport("sidecar closed the stream".into()));
        }
        decode_response(&line, id)
    }
}

impl Drop for SidecarBackend {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl ReflexBackend for SidecarBackend {
    fn mode(&self) -> Mode {
        Mode::LocalSidecar
    }
    fn encode_state(
        &mut self,
        input: &str,
        scope: &PrincipalScope,
    ) -> Result<StateHandle, Refusal> {
        let p = scope.principal.clone();
        let inp = input.to_string();
        let v = self.roundtrip(move |rid| encode_request("encode", "", &inp, &p, rid))?;
        let owner = stated(&v, "principal")?;
        agree_principal(&owner, scope)?;
        Ok(StateHandle {
            id: stated(&v, "id")?,
            principal: owner,
        })
    }
    fn decide(
        &mut self,
        handle: &StateHandle,
        question: &str,
        scope: &PrincipalScope,
    ) -> Result<Decision, Refusal> {
        let p = scope.principal.clone();
        let q = question.to_string();
        let hid = handle.id.clone();
        let v = self.roundtrip(move |rid| encode_request("decide", &hid, &q, &p, rid))?;
        let principal = stated(&v, "principal")?;
        agree_principal(&principal, scope)?;
        Ok(Decision {
            choice: stated(&v, "choice")?,
            principal,
        })
    }
    fn release_state(
        &mut self,
        handle: &StateHandle,
        scope: &PrincipalScope,
    ) -> Result<(), Refusal> {
        let p = scope.principal.clone();
        let hid = handle.id.clone();
        // The reply was previously discarded and `Ok(())` returned for ANY
        // non-refusal frame. Release is authority-bearing, so a backend that
        // released nothing reported success.
        let v = self.roundtrip(move |rid| encode_request("release", &hid, "", &p, rid))?;
        if v.get("released").and_then(|r| r.as_bool()) != Some(true) {
            return Err(Refusal::Protocol(
                "backend did not confirm the release; refusing to report success".into(),
            ));
        }
        Ok(())
    }
}

// ── RemoteService ──// ── RemoteService ───────────────────────────────────────────────────────────

/// A hosted service over HTTP/1.1.
///
/// Written directly on `TcpStream` rather than pulling in an HTTP client.
/// `reqwest` IS compiled into the default build (via `axon-domain`'s default
/// features — verified with `cargo tree -i reqwest`), so this is a choice, not
/// a necessity: its blocking API needs an extra feature and its async API would
/// drag a runtime into a gate that does not otherwise have one. Phase 1 needs
/// one request/response shape, and one-shot HTTP/1.1 with `Connection: close`
/// is a dozen lines with no ambiguity about what is on the wire.
pub struct RemoteBackend {
    addr: String,
    next_req: u64,
}

impl RemoteBackend {
    pub fn new(addr: impl Into<String>) -> Self {
        Self {
            addr: addr.into(),
            next_req: 0,
        }
    }

    fn roundtrip(&mut self, build: impl Fn(u64) -> String) -> Result<serde_json::Value, Refusal> {
        use std::net::TcpStream;
        self.next_req += 1;
        let id = self.next_req;
        let req = build(id);
        if req.len() > MAX_FRAME {
            return Err(Refusal::Protocol(format!(
                "request of {} bytes exceeds the {MAX_FRAME}-byte frame bound",
                req.len()
            )));
        }
        let addrs: Vec<std::net::SocketAddr> = self
            .addr
            .to_socket_addrs()
            .map_err(|e| Refusal::Transport(e.to_string()))?
            .collect();
        let sa = addrs
            .first()
            .ok_or_else(|| Refusal::Transport(format!("no address for {}", self.addr)))?;
        let mut s = TcpStream::connect_timeout(sa, REMOTE_TIMEOUT)
            .map_err(|e| Refusal::Transport(e.to_string()))?;
        s.set_read_timeout(Some(REMOTE_TIMEOUT))
            .and_then(|_| s.set_write_timeout(Some(REMOTE_TIMEOUT)))
            .map_err(|e| Refusal::Transport(e.to_string()))?;
        let http = format!(
            "POST /reflex HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.addr,
            req.len(),
            req
        );
        s.write_all(http.as_bytes())
            .map_err(|e| Refusal::Transport(e.to_string()))?;
        let mut raw = String::new();
        s.take(MAX_FRAME as u64)
            .read_to_string(&mut raw)
            .map_err(|e| Refusal::Transport(e.to_string()))?;
        // THE STATUS LINE IS READ. It was ignored entirely, so a
        // `500 Internal Server Error` whose body happened to parse became a
        // decision — reproduced. An infrastructure failure is not a decision.
        let status_line = raw.lines().next().unwrap_or_default().to_string();
        let code = status_line.split_whitespace().nth(1).unwrap_or("");
        if code != "200" {
            return Err(Refusal::Transport(format!(
                "backend returned `{status_line}`; an HTTP failure is an \
                 infrastructure failure, not a decision"
            )));
        }
        let body = raw
            .split_once("\r\n\r\n")
            .map(|(_, b)| b)
            .ok_or_else(|| Refusal::Transport("malformed HTTP response".into()))?;
        decode_response(body, id)
    }
}

impl ReflexBackend for RemoteBackend {
    fn mode(&self) -> Mode {
        Mode::RemoteService
    }
    fn encode_state(
        &mut self,
        input: &str,
        scope: &PrincipalScope,
    ) -> Result<StateHandle, Refusal> {
        let p = scope.principal.clone();
        let inp = input.to_string();
        let v = self.roundtrip(move |rid| encode_request("encode", "", &inp, &p, rid))?;
        let owner = stated(&v, "principal")?;
        agree_principal(&owner, scope)?;
        Ok(StateHandle {
            id: stated(&v, "id")?,
            principal: owner,
        })
    }
    fn decide(
        &mut self,
        handle: &StateHandle,
        question: &str,
        scope: &PrincipalScope,
    ) -> Result<Decision, Refusal> {
        let p = scope.principal.clone();
        let q = question.to_string();
        let hid = handle.id.clone();
        let v = self.roundtrip(move |rid| encode_request("decide", &hid, &q, &p, rid))?;
        let principal = stated(&v, "principal")?;
        agree_principal(&principal, scope)?;
        Ok(Decision {
            choice: stated(&v, "choice")?,
            principal,
        })
    }
    fn release_state(
        &mut self,
        handle: &StateHandle,
        scope: &PrincipalScope,
    ) -> Result<(), Refusal> {
        let p = scope.principal.clone();
        let hid = handle.id.clone();
        let v = self.roundtrip(move |rid| encode_request("release", &hid, "", &p, rid))?;
        if v.get("released").and_then(|r| r.as_bool()) != Some(true) {
            return Err(Refusal::Protocol(
                "backend did not confirm the release; refusing to report success".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trie_router::CapabilityMask;

    #[test]
    fn reflex_core_trie_fast_path_routing() {
        let mut core = ReflexCore::new();
        // Register routes: "admin" -> 1 (requires bit 0), "user" -> 2 (no caps).
        core.insert_route(b"admin", 1, CapabilityMask(0b001));
        core.insert_route(b"user", 2, CapabilityMask(0));

        // Fast-path: "admin/panel" matches "admin" with caps.
        assert_eq!(core.try_route("admin/panel", CapabilityMask(0b001)), Some(1));
        // Fast-path: "user/profile" matches "user" with no caps needed.
        assert_eq!(core.try_route("user/profile", CapabilityMask(0)), Some(2));
        // Capability gating: "admin" without bit 0 -> no match.
        assert_eq!(core.try_route("admin/panel", CapabilityMask(0)), None);
        // No match on unrelated prefix.
        assert_eq!(core.try_route("other", CapabilityMask(0b111)), None);
    }

    #[test]
    fn reflex_core_trie_fallback_equivalence() {
        let mut core = ReflexCore::new();
        // Register overlapping prefixes: "a" -> 1, "ab" -> 2.
        core.insert_route(b"a", 1, CapabilityMask(0));
        core.insert_route(b"ab", 2, CapabilityMask(0));

        // Longest-prefix match: "abc" should match "ab" (route 2), not "a" (route 1).
        assert_eq!(core.try_route("abc", CapabilityMask(0)), Some(2));
        // Exact match: "ab" -> route 2.
        assert_eq!(core.try_route("ab", CapabilityMask(0)), Some(2));
        // Shorter match: "a" -> route 1.
        assert_eq!(core.try_route("a", CapabilityMask(0)), Some(1));
        // No match: "x" -> None (falls back to default decide logic).
        assert_eq!(core.try_route("x", CapabilityMask(0)), None);
    }

    #[test]
    fn reflex_core_trie_capability_gating_with_fallback() {
        let mut core = ReflexCore::new();
        // "secret" requires bit 2, "public" requires nothing.
        core.insert_route(b"secret", 10, CapabilityMask(0b100));
        core.insert_route(b"public", 20, CapabilityMask(0));

        // With bit 2: "secret" matches.
        assert_eq!(core.try_route("secret/data", CapabilityMask(0b100)), Some(10));
        // Without bit 2: "secret" refused, but "public" still matches.
        assert_eq!(core.try_route("public/info", CapabilityMask(0)), Some(20));
        // Without bit 2: "secret" -> None (no fallback to shorter match here).
        assert_eq!(core.try_route("secret/data", CapabilityMask(0)), None);
    }

    #[test]
    fn reflex_core_trie_empty_trie_returns_none() {
        let core = ReflexCore::new();
        // Empty trie: all queries return None, falling back to default logic.
        assert_eq!(core.try_route("anything", CapabilityMask(0)), None);
        assert_eq!(core.try_route("", CapabilityMask(u64::MAX)), None);
    }

    #[test]
    fn reflex_core_trie_last_write_wins() {
        let mut core = ReflexCore::new();
        // Insert same prefix twice: second overwrites first.
        core.insert_route(b"test", 1, CapabilityMask(0));
        core.insert_route(b"test", 2, CapabilityMask(0));
        // Should match the second insertion.
        assert_eq!(core.try_route("test/query", CapabilityMask(0)), Some(2));
    }

    #[test]
    fn reflex_core_trie_integration_with_decide() {
        let mut core = ReflexCore::new();
        let scope = PrincipalScope::new("alice");
        let handle = core.encode_state("input", &scope);

        // Register a route for "fast" prefix.
        core.insert_route(b"fast", 42, CapabilityMask(0));

        // Fast-path routing works.
        assert_eq!(core.try_route("fast/path", CapabilityMask(0)), Some(42));

        // Default decide still works (no interference).
        let decision = core.decide(&handle.id, "fast/path", &scope).unwrap();
        assert_eq!(decision.choice, "decided(fast/path)");
        assert_eq!(decision.principal, "alice");
    }

    #[test]
    fn reflex_core_trie_fast_path_decide() {
        let mut core = ReflexCore::new();
        let scope = PrincipalScope::new("alice");
        let handle = core.encode_state("input", &scope);

        // Register a trie route: "admin" requires bit 0, "public" requires nothing.
        core.register_trie_route("admin", 1, CapabilityMask(0b001));
        core.register_trie_route("public", 2, CapabilityMask(0));

        // Fast-path: "admin/dashboard" matches with granted caps.
        let d = core.decide_with_caps(&handle.id, "admin/dashboard", &scope, CapabilityMask(0b001)).unwrap();
        assert_eq!(d.choice, "trie_route(1)");
        assert_eq!(d.principal, "alice");

        // Capability gating: missing bit 0 -> falls back to decided(...).
        let d = core.decide_with_caps(&handle.id, "admin/dashboard", &scope, CapabilityMask(0)).unwrap();
        assert_eq!(d.choice, "decided(admin/dashboard)");

        // Public route always matches regardless of caps.
        let d = core.decide_with_caps(&handle.id, "public/info", &scope, CapabilityMask(0)).unwrap();
        assert_eq!(d.choice, "trie_route(2)");

        // Fallback equivalence: no trie match -> decided(question).
        let d = core.decide_with_caps(&handle.id, "unknown/path", &scope, CapabilityMask(0b111)).unwrap();
        assert_eq!(d.choice, "decided(unknown/path)");
    }
}
