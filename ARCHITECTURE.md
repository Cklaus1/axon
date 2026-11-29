# Axon — Architecture

**What generation cannot produce.** `AXON_REFERENCE.md` is generated from the compiler's own
tables and lists *what* this build supports — every verb, builtin and attribute, exhaustively and
gated against drift. This document is the other half: *how the thing is put together, and why the
design forks resolved the way they did.* Read this first; reach for the reference when you need the
exact surface.

Audience: someone — human or model — who needs to extend Axon, or decide whether to build on it.

> Counts below were **measured on 2026-09-17**, not copied from older specs. Three numbers in this
> document's first draft *were* copied — parity-harness count, heuristic size, `Expr::` site count —
> and all three had drifted from the specs that stated them. Re-measure before citing; the commands
> are in §8.

---

## 1. What Axon is, in one paragraph

A statically-typed systems language whose thesis is that **AI-written code should be sandboxed by
the compiler rather than by trust**. It has Hindley-Milner inference, no null and no exceptions
(`Option<T>` / `Result<T,E>`), structural typing, refinement types, row-polymorphic effects, and
first-class AI/agent annotations. It runs **interpreter-first** — the tree-walking interpreter is
the reference semantics and the default execution path; native LLVM codegen is an optimisation that
must match it, not the other way round. Source is `.ax`.

The thing that makes it unusual is not any one feature but the **direction of the safety argument**:
capabilities are checked statically at compile time (`@[contained]`, E1001–E1004), enforced again at
runtime (`sandbox_create`, exit 8), and consequential actions are recorded in a provenance log.

That sentence used to end "…and every consequential action is recorded in a provenance log that
can be replayed byte-for-byte with the environment stripped away", which merged TWO mechanisms
into one unconditional claim. They are separate, and the replay half is OFF BY DEFAULT:

* the **provenance log** is always-on and carries run-level evidence — `run_start` with the
  effective seed, `ai_call` and `agent_action` records (`axon trace`, `axon trace --ai`);
* **byte-for-byte replay** is the **host journal**, and it exists only when `AXON_RECORD=<path>`
  is set. Verified: a default `axon run` of a program that prints writes no journal at all;
  the same run under `AXON_RECORD` writes one. `AXON_REPLAY` then serves the run from it, and a
  divergence exits 11.

So replay is a capability the operator turns on per run, not a property every run has. The
distinction matters precisely where the claim was strongest — an auditor reading the old sentence
would expect to be able to replay a run that recorded nothing.

---

## 2. The two-engine rule (the invariant everything else rests on)

**I-2: the interpreter is the reference semantics.** There are two execution engines —
`interp.rs` (tree-walking, always available) and LLVM codegen (`codegen/`, feature-gated but on by
default). When they disagree, the interpreter is right and codegen is wrong. The interpreter runs fn
bodies either by walking the tree or by executing compiled ops against the same frames (R50,
`interp/vm/`, the default; `AXON_ENGINE=tree` selects the walk), and the tree-walker is the reference
for both.

This is not a stylistic preference. It is what makes every other guarantee checkable:

* the self-improving compiler (`improve.rs`) uses the interpreter as its **equivalence oracle** —
  a rewrite is correct iff `interp(P(c)) == interp(c)` over a corpus, never because a model said so;
* 54 `scripts/*parity*.sh` harnesses plus a differential fuzzer (`fuzz_parity.sh`) exist solely to
  find places the two engines diverge;
* a feature the interpreter has and codegen cannot express is **E0910-refused at build time**, not
  silently mis-lowered. Sound-by-refusal is the house pattern: `host_await`, `kernel_*`, the
  `Sandbox` builtins and non-`balanced` AI tiers are all interpreter-only and say so.

If you add anything that executes, you own the parity question. The cheapest way to get it wrong is
to implement a builtin in one engine and assume the other follows.

---

## 3. Pipeline

```mermaid
flowchart LR
    SRC([".ax<br/>source"]) --> LEX["lexer.rs<br/>tokenize"] --> PAR["parser.rs<br/>recursive<br/>descent"]
    PAR --> RES["resolver.rs<br/>names,<br/>scopes"] --> INF["infer.rs<br/>Hindley-<br/>Milner"]
    INF --> CHK["checker.rs<br/>semantic rules,<br/>refinements"]
    style SRC fill:#e8ecf2
```

```mermaid
flowchart LR
    CHK["checker.rs"] --> CAP["capabilities.rs<br/>effects.rs<br/>@[contained] +<br/>effect rows"]
    CAP --> INTERP["<b>interp.rs</b><br/>tree-walking<br/><i>the reference<br/>semantics</i>"]
    CAP --> CODEGEN["codegen/ + cc<br/>LLVM via inkwell<br/><i>E0910 refuses what<br/>it cannot lower</i>"]
    INTERP -. "every divergence is<br/>a codegen bug (I-2)" .-> CODEGEN
    style INTERP fill:#2d6a4f,color:#fff
    style CODEGEN fill:#40404a,color:#fff
    style CHK fill:#e8ecf2
```

**Each phase owns an error band**, so a code tells you which one rejected your program:

| Phase | Codes |
|---|---|
| `parser.rs` | `E0000` — the parse tier, historically where 100% of a model's failures landed, which is why it carries `help` naming the foreign habit (`mut`, `const`, `def`) rather than the confusing token |
| `resolver.rs` | `E0001`–`E0003`, `W0005` unreachable, `W0006` unused |
| `infer.rs` | `E0102` type mismatch, `E0305`–`E0308` |
| `checker.rs` | `E0304` non-exhaustive, `E0401`, `E0504` bounds, `E12xx` capabilities/purity, `E13xx` AI policy + effects |
| `capabilities.rs` | `E1001`–`E1005` (`E1005` = `--require-contained`, R45), `E1310` effect subsumption |
| `codegen/` | `E0910` — **a refusal, not a failure**: a construct the interpreter supports and codegen cannot faithfully lower is rejected at build time rather than mis-lowered. Sound-by-refusal is the house pattern |

Rough sizes, to calibrate where the mass is: `checker.rs` ~8k lines, `main.rs` ~7.9k (the CLI, 25
verbs), `interp.rs` ~5.1k, `parser.rs` ~4.8k, `builtins.rs` ~3.1k, `resolver.rs` ~3k. `axon-core` is
~99k lines; the workspace had 19 crates when this was measured (2026-09-17). The v0.22 candidate line adds three (`axon-loop-contracts`, `axon-loop`, `axon-fabric`); re-count with the §8 commands before citing.

**Known debt worth knowing before you touch the front end:** type information is derived *three
separate times* — authoritatively in `infer.rs`, again inside `checker.rs`, and a third time by a
178-line heuristic in codegen (`infer_expr_sem_type`) that every new collection builtin must be
patched into. Spec
`R2a-type-map-threading.md` is the fix (persist and thread an `ExprId → Type` map); it is XL and
strictly serial, touching ~2,080 `Expr::` construction sites across 16 files. Until it lands, a
codegen-disagrees-with-HM bug is a live category.

---

## 4. Crate map

| Crate | Role |
|---|---|
| `axon-core` | the compiler: lexer → codegen, the interpreter, the CLI (all 25 verbs) |
| `axon-rt` | C-ABI runtime the native binaries link against (`__axon_*` externs) |
| `axon-ai` | live model routing — provider codecs, gateway URL, keys, tiers |
| `axon-rt-ai` | `axon-rt` + `axon-ai` as ONE staticlib (one copy of std), linked only into native binaries that can reach an AI builtin |
| `axon-audit` | the capability audit ledger (append-only, integrity-checked) |
| `axon-web` | the approval-flow UI: a thin JSON proxy over the Phase-10 CLI verbs |
| `axon-cortex` | the Cortex control-plane slice: typed contracts, an authority-checked repair episode, and its conformance run. Its production caller is the crate's own `cortex` binary (`cortex repair` / `cortex locate`, `src/bin/cortex.rs`); no `axon` CLI verb calls it. Check dispatch goes through a `CheckExecutor` seam (`runner.rs`): `LocalInterpreterExecutor` (default) or, under `cortex repair --fabric-journal`, `FabricSubmitExecutor`, which SPAWNS the sha256-pinned `axon-fabric` binary rather than linking it (`axon-fabric` depends on this crate, so a library edge would be a cycle). `Runner::new` now pins the interpreter's sha256 on first use and refuses a changed binary thereafter |
| `cortex-policy-adapter` | the Axon side of the MiCode↔Cortex policy boundary. Reads one authorization request as JSON on stdin, asks `axon-cortex`, writes one decision on stdout. A separate executable rather than a library so neither repository depends on the other; the workspace deliberately does NOT cross, because the decisions Cortex is good at need identity and scope, not file bytes. See "Axon ↔ MiCode" below: the v0.22 MiCode consumer is not releasable until MiCode `tui` (`ed082601`) is merged |
| `axon-reflex` | the CX-35 serving boundary: one backend-neutral client over three deployment modes — Embedded (in-process), LocalSidecar (one JSON frame per line on stdin/stdout, the same seam `cortex-policy-adapter` uses) and RemoteService (HTTP/1.1 on a socket). A consumer holds a client and a protocol version; it never names a backend, so no downstream depends on any inference vendor. All three modes share ONE authority core — three copies of a principal check is three places for it to drift. Phase 1 enforces exactly one invariant, mutation-verified per mode: cross-principal state reuse is a REFUSAL, never a cache miss. There is no real inference backend yet |
| `axon-vm` | confidential microVM substrate, attestation, cross-VM quorum. Since v0.22 (B262) it has a **library target** (`axon_vm::run_in_firecracker`, `src/lib.rs` + `src/firecracker.rs`) as well as the CLI. The library is the moved launch path only: it requires an `AdmittedLaunch` from `axon_vm::admit`, which applies the gates `cmd_run` applies before launch — null-grant refusal, override-may-only-narrow, kernel attestation / no-TOFU baseline, extended-TCB compare (Stage 3, `80a46767`); quorum and chain stay CLI-only. Nothing but `main.rs` and `tests/lib_launch.rs` calls it today; a future library caller cannot launch without passing `admit` (the type forbids it), but does not get quorum or chain. Its profile (`BACKEND_PROFILE`, `axon-metal-fc-nojailer`) is a jailer-less Firecracker running the custom Axon guest kernel, NOT Linux, not qualified as protected. See `crates/axon-vm/README.md` |
| `axon-canonical` | **NH-R1 A0.** Leaf crate: the `cl22` canonical JSON writer and strict JSON parser, shared by `axon-loop-contracts`, `axon-cortex` and the `axon-os` repair envelope / run ledger. No I/O, no workspace dependencies |
| `axon-loop-contracts` | **v0.22, partial.** Pure closed-loop contract types (`axon.closed-loop.*/1`, `acf-compute-request/1`, `acf-execution-receipt/1`), strict parse, the `cl22:` canonical digest, no-I/O checks. Depends on `axon-cortex` for `parse_strict` only; `axon-cortex` must never depend on it. No I/O, no authentication. See its README |
| `axon-loop` | **v0.22, partial.** File-backed closed-loop store + `axon-loop` binary: fenced per-scope policy pointer and authority epoch, frozen experiment register, EVO proposal, EVL evaluation, CX-11 *policy* admission, TEL economics, MiCode episode intake. Depends on `axon-loop-contracts`. Its only in-workspace library caller is `axon-fabric` (authority-epoch reads); the `axon-loop` binary is driven by MiCode over files and by tests, and the interop harness `scripts/loop_interop_gate.sh` was invoked by nothing at `279da778`; `gate.sh --strict` runs it since 54f41c3, CI does not. Its ledger is a SECOND hash chain beside `axon-audit`'s. It is HMAC-keyed on `axon-audit`'s primitive (`axon_attest::hmac_sha256`, per-entry MAC plus authenticated head) only when `AXON_ATTEST_KEY` is set, and unkeyed otherwise. Snapshot restore (R1) is still open (conflict D-C1 partly closed, D-015). See its README |
| `axon-fabric` | **v0.22 M1, partial.** Durable operation journal (intent fsynced before effect, `OutcomeUnknown` on crash), aggregate reservations, and the `axon-fabric submit` path (`acf-compute-request/1` → `acf-execution-receipt/1`) over three truthful backend profiles. Depends on `axon-loop-contracts`, `axon-loop`, `axon-cortex`, `axon-os`, `axon-vm` — the top of the Cortex family. Only production caller: `cortex repair --fabric-journal`, through a process seam. `grant_ref` is resolved from an operator grant registry (sha256-pinned `.axjob`-format grant files, parsed by axon-os) and admission runs `axon-os` `supervise_requiring` under THAT grant; the executed check's `AXON_ALLOWED_EFFECTS` is derived from it (D-C2 closed for the Fabric). The principal is bound, not authenticated; cost is unmetered (`usage_state: unknown`). See its README |
| `axon-os` | supervisor: bounded jobs, operator kill, compliance monitor |
| `axon-jobctl` | whole-job cancellation for supervisors (libc only): a child runs as its own process group (`Job::spawn`), is killed as a group (`killpg`) at a deadline or on a termination signal, and is reaped exactly once; `forward_termination_signals` (`OnSignal::Continue` for `axon-os run`, `OnSignal::Die` for `cortex` and `axon-intent`) and time-bounded pipe drains. Callers: `axon-os`, `axon-cortex` (`cmd:` generators), `axon-intent` (synthesizer) |
| `axon-forge-intel` | **Forge v0.4 Intelligence profile (draft, partial).** Candidate compiler with no authority: typed `forge.intel.*` contracts checked against the package fixtures, verification reducer, guard, pathway graph compiler, weight-space core compiler, and the `forge-intel` CLI. Reaches `cortex repair` and `axon-loop` only as child processes |
| `axon-forge-fabric` | **Forge Intelligence over Compute Fabric (adapter, no authority).** `FabricRunner` implements `axon-forge-intel`'s process trait by submitting a registered check through `axon_fabric::submit`; the outcome cites the content reference of the `acf-execution-receipt/1` Fabric recorded. Registered checks only, no plain child process; a refusal or a timeout is never a pass and a refusal cites no receipt. Every run is on the process-scoped backend, which isolates nothing, so an observation built on its receipt is at most evidence class E2. `axon-forge-intel` does not depend on it |
| `axon-wasm` | the interpreter as a wasm cdylib (browser tier) |
| `axon-guest-kernel` / `axon-guest-init` | freestanding kernel + guest init (R17) |
| `axon-psv` | **v0.22 PSV (dev evidence only).** The protected suite-verdict protocol shared by Fabric and the guest: `axon-launch-manifest/1` (canonical, verified only under the digest Fabric names), the input check, the per-attempt completion key, `axon-guest-verdict/1`, `axon-preflight-observation/1` joins, and `axon-psv-runner`, the trusted guest runner that holds the per-attempt secret. See `governance/specs/v022-psv-protocol.md` |
| `axon-workspace-recipe` | the ONE WorkspaceVersion byte recipe + tree walker, shared by the host (`axon-cortex` re-exports it, `axon-fabric` walks with it) and the guest runner, so both compute a tree digest with the same code (sha2 + serde only; musl-linkable) |
| `axon-gfx` / `axon-gfx-mock` | native FFI graphics module and its mock twin (R13) |
| `axon-attest` · `axon-ledger` · `axon-signal` · `axon-certcheck` · `axon-domain` · `axon-intent` · `axon-surface` | attestation, provenance ledger, signals, certificate checking, domain modules, intent compilation, surface syntax |

### The Cortex family on the v0.22 candidate line

Dependency direction (acyclic; `A → B` means A depends on B), from
`Cargo.toml` at `279da778`:

```
axon-fabric          → axon-loop-contracts, axon-loop, axon-cortex, axon-os, axon-vm (lib)
axon-loop            → axon-loop-contracts, axon-attest (hmac_sha256)  (dev: axon-reflex)
axon-loop-contracts  → axon-cortex                    (parse_strict + ContractError only)
axon-reflex          → axon-cortex, axon-loop-contracts (shortlist.rs)
axon-os              → axon-audit → axon-attest
axon-vm              → axon-attest
axon-cortex          → axon-ai (optional, feature `ai`)

axon-cortex ··spawns the sha256-pinned axon-fabric BINARY (no Cargo edge)··> axon-fabric
```

The last line is how a cycle is avoided: the lowest crate reaches the highest
one at run time through a process seam, the same doctrine as
`cortex-policy-adapter`. The seam once cost a duplicate `acf1:` canonicaliser on each
side; there is now ONE, `axon_cortex::runner::acf1_canonical_bytes` (keys
sorted explicitly, `cl22` escaping), in the lowest crate both sides link, and
`axon-fabric`'s `executable_digest` / `workspace_digest` delegate to it (D-C3,
closed in Stage 2).

**"Admission" means two different things here, and they must not be confused.**
`axon-os::gate::admit` / `axon-intent`'s `admit.rs` are EFFECT admission: is
this job's effect row a subset of its grant? `axon-loop/src/admission.rs` is
CX-11 POLICY admission: does a frozen experiment's rule ACCEPT a candidate
policy? An ACCEPT, and the active-policy pointer it may move, is **never a
grant** — it confers no effect authority, and no code path may treat it as one
(open conflict D-C6). `axon-loop`'s `trusted_admitters` / `trusted_observers`
are operator-configured CX-11 premises read from `config.json`, not
authentication and not effect authority.

**Authority vocabularies.** Three existed before v0.22
(`axon-core::kernel::PrincipalRegistry`, `axon-os::grant::Grant`,
`axon-cortex::EditGrant`/`Authorized`). The candidate's
contracts carry `principal_ref` / `grant_ref` as opaque strings; the Fabric
now resolves them to an `axon_os::grant::Grant` through an operator registry
rather than adding a fourth vocabulary, and `cortex --fabric-journal` takes
principal, grant ref and a non-zero policy digest as required operator input
(D-C2, closed for the Fabric in Stage 2; `axon-loop` plan approval is not). The open conflicts are recorded in
`governance/cortex-v015/IMPLEMENTATION_MAP.md` §4a and
`governance/cortex-v015/DISCREPANCIES.md` D-014 … D-018.

### Axon ↔ MiCode

The bridge is file/JSON-only in both directions: MiCode asks
`cortex-policy-adapter` for authorization decisions (protocol v1, unchanged by
v0.22), and writes closed-loop episode sidecars that `axon-loop intake episode`
reads. Neither workspace has a Cargo dependency on the other.

**The MiCode v0.22 consumer is not releasable.** It lives on MiCode branch
`v022/micode`, based on `checkpoint/v014-reconciled`, which lacks MiCode `tui`
commit `ed082601` (a credential reaches only its own provider host) and 15
other `tui` commits. Operator decision D3 (2026-09-24) deferred that merge;
until `tui` is merged into the v0.22 MiCode line, no release or qualification
claim for the MiCode side holds.

---

## 5. How to extend it

### Adding a builtin

**Fast path** — a plain scalar/handle extern with no special call-site lowering:

1. `builtins.rs` — add a `BuiltinFn` row (name, params, ret, doc).
2. `crates/axon-rt/src/lib.rs` — write the `#[no_mangle] extern "C" fn __axon_*` impl.
3. `codegen/builtin_externs.rs` — add one `ExternSig` row. This single row replaces both the old
   LLVM-declare block and the `infer.rs` return-type insert.
4. Add a parity case (a `fuzz_parity.sh` row or a dedicated differential test). The drift tests
   catch arity skew between the two tables; they do **not** check behaviour — that is the parity
   test's job.

**Full path** — bespoke call-site lowering (out-params like `str_slice`, dict get/set, `to_str`):
steps 1–2 plus `codegen/mod.rs` `emit_call`, a `Type::` mapping in `infer.rs`, and an example.

Then regenerate the reference (`axon reference > AXON_REFERENCE.md`) — a test fails until you do.

### Adding a CLI verb

Add the variant to `enum Command` in `main.rs` with a doc comment (the first line becomes its row in
the generated reference), wire the dispatch arm, implement `cmd_*`. Regenerate the reference.

### Adding a spec

`governance/specs/` is spec-first for anything with an architectural fork: write the spec, state the
**decisive fork** and resolve it, get to Reviewed, *then* write code (`BUILD_PROTOCOL.md` Gate 1).
Every spec carries a ```spec-meta``` block (id, status-claim, depends-on, blocks, blocked-by,
reserves, evidence) that `scripts/verify_all_specs.sh` and `scripts/r39_slice5_dag_check.sh`
validate — cycles, stale `blocked-by` pointers, and non-Draft specs with no re-runnable evidence all
fail. A non-Draft status needs an `evidence:` line naming a gate script that actually runs.

**Before writing one, grep for prior art.** It hides in `tasks/*.md`, env-var-gated prototypes, and
test fixtures — none of which surface from reading `ROADMAP.md` or the spec index. R44's first draft
re-derived its decisive fork from scratch while a working prototype, a prior spec and passing tests
for it sat in the repo, and rejected the right answer on a property that implementation did not have.

---

## 6. The safety architecture

```mermaid
flowchart LR
    subgraph COMPILE["compile time"]
        direction TB
        L1["1 · static capability<br/>@[contained]<br/><b>E1001-E1004</b>"]
        L2["2 · effect rows<br/>fn f() -> T | {IO, Net}<br/><b>E1310</b>"]
    end
    subgraph RUN["run time"]
        direction TB
        L3["3 · runtime sandbox<br/>sandbox_run / AXON_ALLOWED_EFFECTS<br/><b>exit 8</b>"]
    end
    subgraph AFTER["after the fact"]
        direction TB
        L4["4 · provenance + replay<br/>AXON_RECORD / AXON_REPLAY<br/><b>exit 11 on divergence</b>"]
    end

    CODE["AI-written .ax"] --> L1 --> L2 --> L3 --> L4
    L1 -. "refuses I/O outside the grant,<br/>transitively" .-> X1["build fails"]
    L2 -. "refuses an effect<br/>hidden behind a helper" .-> X1
    L3 -. "refuses an effect above<br/>the ambient ceiling" .-> X2["run halts"]
    L4 -. "the run cannot claim<br/>to be one that did not happen" .-> X3["audit"]

    style L1 fill:#2d4a6a,color:#fff
    style L2 fill:#2d4a6a,color:#fff
    style L3 fill:#6a4a2d,color:#fff
    style L4 fill:#4a2d6a,color:#fff
```

Four layers, deliberately redundant:

1. **Static capability check.** `@[contained(fs: […], net: […], exec: none, never: […])]` is
   enforced by `capabilities.rs` (E1001–E1004). Transitive: a helper cannot launder the I/O one call
   away. Path traversal (`..`) is refused. `env_var` is denied inside `@[contained]` outright, because
   environment is an ungrantable ambient secret channel — read it outside the boundary and pass the
   value in.
2. **Effect rows.** `fn f() -> T | {IO, Net}` with subsumption checking (E1310) and handler
   discharge; anti-laundering is transitive here too.
3. **Runtime sandbox.** `sandbox_create` / `sandbox_run` enforce an effect ceiling at execution
   (`SandboxViolation`, exit 8). `AXON_ALLOWED_EFFECTS` is the ambient counterpart for a caller who
   cannot edit the program; an inner sandbox may only narrow it, never widen.
4. **Provenance + replay.** Every AI call and agent action lands in an append-only log with its
   principal and effect row. `AXON_RECORD` journals every host interaction; `AXON_REPLAY` serves a
   run from that journal with the filesystem and environment stripped, and any departure is a
   **divergence** the program cannot swallow (exit 11).

**Exit codes are a vocabulary, not a convention** (`governance/EXIT_CODES.md`): 3 verify-failed,
4 halted, 5 AI-policy, 6 refinement violation, 7 goal budget, 8 sandbox violation, 9 resource bound,
10 coalition bound, 11 replay divergence, 12 containment, 13/14 quorum, 15 chain verify, 101 panic.
Comparing only exit codes is lossy — Axon remaps returns 2..=15 and 101 onto exit 1 — so parity
harnesses must compare stdout, not just status.

The 15 numbered invariants in `governance/ARCHITECTURE_INVARIANTS.md` (I-1 … I-15) are citable in
commits and reviews (`preserves I-7`). A change that breaks one is wrong by definition, even if its
tests pass; the correct move is to propose the invariant change explicitly, as `R13-native-ffi.md`
did when native FFI forced I-11 from *total* to *edge-enforced + trusted-within*.

---

## 6.5 The accumulating session (R44), as a worked mechanism

The newest subsystem, and the one whose shape is least guessable from its name. A session is **text**,
not a live interpreter — which is what buys two properties that a live-value design cannot have.

```mermaid
sequenceDiagram
    participant H as host / human
    participant S as axon session
    participant C as checker
    participant I as interpreter

    H->>S: cell N (items + statements)
    S->>S: items replace by name<br/>statements go inside main
    Note over S: prelude = prior bindings,<br/>materialised as literals
    S->>C: check the WHOLE accumulated program
    alt an earlier item no longer type-checks
        C-->>S: E2400 naming the broken item
        S-->>H: refused — session unchanged
    else clean
        C-->>I: run only the new tail
        I-->>S: stdout + final bindings
        S->>S: materialise bindings for cell N+1
        S-->>H: axon-session/1 frame
    end
```

**Why materialise rather than keep values live?** Two reasons, both discovered by building it:

* **Types get pinned.** A binding arrives in the next cell as the literal it evaluated to. Keeping
  live values would re-infer `let x = make()` against a *redefined* `make` while the heap still held
  the old value — a wrong answer with a compile-time blessing on top.
* **The re-check stays idempotent.** Each cell is parsed fresh, so `load_use_decls` — which *prepends*
  imported items and tracks "already loaded" per call — runs exactly once. Re-checking one long-lived
  program would duplicate every import and fail cell 2 with `E0002`.

The cost is honest and reported, never silent: a closure, a `Chan`, an aliased dict or a native
`Handle` cannot cross a cell boundary, so each is **named with its reason** rather than dropped. A
name the model can see but not reuse is the case it most needs told about.

A live-`Interp` design (carrying closures across cells) is possible but blocked: `Interp<'p>` holds
`&'p FnDef` references into the `Program`, so appending to the accumulated program while the
interpreter borrows it cannot borrow-check. That is spec R44 §2.4 — a real refactor, not a tweak.

---

## 7. What is genuinely built vs. aspirational

Phases 1–14 are complete: the language, generics/traits/closures, LSP and tooling, refinement types,
effects and handlers, kernel runtime services, the goal/agent surface, replay+audit+sandbox, the
prose→AST CLI flow, risk-typed deployment gates, the web approval UI, probabilistic refinement, and
distributed types. R26–R34 (the attestation stack) are landed or implementing. R44 (the accumulating
typed session) is landed.

**Six Draft platform-vision specs are NOT committed work** — R36 (full ASI OS), R37 (nano kernel),
R38 (embedded SDK), R40 (AI-native research compiler), R41 (polyglot runtime), plus R16's UI fork.
The roadmap names the risk itself: six competing fronts is identity sprawl, and each is sized for a
founder decision rather than for building. Treat a Draft spec as a proposal, not a plan.

**Documentation lags code, systematically.** This has bitten repeatedly: `IMPLEMENTATION_PLAN.md`
described a critical path that had been landed for three months, and its own §4 lists six wrong
matrix entries. Verify a done-claim against the gate that proves it — the `evidence:` line — before
believing it. That is why `AXON_REFERENCE.md` is generated and test-gated rather than written.

---

## 8. Where to look next

| Question | File |
|---|---|
| What does this build support, exactly? | `AXON_REFERENCE.md` (generated, gated) |
| How do I write `.ax`? | `spec/axon-for-llms.md`, then `spec/language-tour.md`, `spec/stdlib.md` |
| Exact syntax? | `spec/grammar.ebnf` |
| Rules no change may break | `governance/ARCHITECTURE_INVARIANTS.md` |
| Why was X designed this way? | `governance/specs/R*.md` — each states its decisive fork and the resolution |
| What is planned? | `ROADMAP.md` (note §10.7's uncommitted candidates) |
| Build/test commands, curated | `CLAUDE.md` (explicitly a selection, not exhaustive) |
| Runtime C ABI | `spec/runtime.md` |

### Re-measuring this document's numbers

```bash
ls scripts/*parity*.sh | wc -l                      # parity harnesses
ls crates/ | wc -l                                  # crates
grep -oE 'I-[0-9]+' governance/ARCHITECTURE_INVARIANTS.md | sort -u | wc -l
grep -ro 'Expr::' crates/axon-core/src/ | wc -l      # R2a blast radius
axon reference | head -8                             # verbs / builtins / attributes
```

## Boundary doctrine — where Axon's defects actually live

> **Success must carry evidence; failure may never synthesize success.**

This is not a slogan; it is the generalization of what repeated adversarial
review has found. Across the capability kernel, the effect ceiling, the repair
loop, the gate, and the Reflex serving seam, the CORES have held up under
attack. A concrete example: `axon-reflex`'s single shared authority core
survived every attempt to break principal isolation, because there is exactly
one copy of the check and no drift between modes is possible. Every defect
found was in the layers AROUND it — transport framing, request/response
correlation, attribution, exit-status propagation, observability, and
completeness reporting.

So the working presumption is: **core semantics are safer than adapters and
transports.** Review effort, adversarial agents and mutation budget should be
spent at boundaries, not re-proving cores.

Every boundary must fail closed and independently establish four things, none
of which it may infer from the caller:

| property | the failure it prevents |
|---|---|
| **identity** | a response acquiring the caller's identity merely because the caller supplied it; a principal changed by duplicate-key parsing |
| **correlation** | a reply for one request read as the answer to another; a stray frame shifting alignment permanently |
| **evidence** | a decision that cannot say what it was computed over, or that echoes the request's own pins back as if they were resolved |
| **status propagation** | an infrastructure failure — timeout, 5xx, EOF, malformed frame — arriving as a successful decision |

The corollary is the FALSE GREEN, tracked as a first-class metric in
`AXON-COMPLETENESS.json` and rendered in `AXON-COMPLETENESS.md`. A false green
is a check that reported success while verifying nothing. It is strictly worse
than an `unknown`, because an unknown advertises itself and invites work while
a false green discourages the work and is believed. Driving the open false-green
count to zero is a harder release criterion than driving unknowns to zero, and
the two must never be traded: relabelling an unknown to improve its count
manufactures a false green.

The goal is not a greener matrix. The goal is that every green cell is
expensive to fake.
