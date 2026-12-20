# Axon OS AI-Native Master Architecture (`AXON_OS_AI_NATIVE_ARCHITECTURE` v0.1)

> **Status:** Master Architectural Specification (Option B + D: Unified 8-Subsystem Blueprint + Executable `@[verified]` Contracts in [spec/os/invariants.ax](../spec/os/invariants.ax))  
> **Companion Specs:** [AXON_OS_AI_RSI_SPEC.md](AXON_OS_AI_RSI_SPEC.md) · [AXON_COREUTILS_SPEC.md](AXON_COREUTILS_SPEC.md) · [AXON_METAL_SPEC.md](AXON_METAL_SPEC.md) · [AXON_PROOF_AI_SPEC.md](AXON_PROOF_AI_SPEC.md)

---

## 1. End-to-End Architecture & Cross-Cutting Invariants

Traditional operating systems (Linux, macOS, Windows) treat AI models as opaque user binaries, autonomous agents as ambient-privilege `$HOME` processes, and GUIs as pixel bitmaps. **Axon OS** elevates **Worlds, Capabilities, Taint Provenance, Silicon Scheduling, Semantic Memory, and Verified Self-Improvement** to first-class OS primitives coordinated by `axond` (PID 1 / overlay supervisor).

```mermaid
flowchart TD
    UI["4. Dual Semantic + Pixel Compositor (Wayland + OmniSurface)"]
    SEC["1. Zero-Trust Capability, Taint & Secret Broker (axon-vault)"]
    SCHED["2. Inference, KV-Cache & Silicon Scheduler (P0..P3)"]
    MEM["3. Semantic & Episodic OS Memory Fabric (Merkle Context Bus)"]
    IPC["6. Zero-Copy memfd IPC & Deterministic Flight Recorder"]
    NET["7. Capability-Gated Net Mesh & Fleet Fabric (Tailscale/nftables)"]
    PKG["8. Unified Package, Model, Adapter & Driver Store (A/B Gen)"]
    RSI["5. Constitutional RSI Governance (Disjoint Adjudicator + Morning Diffs)"]

    UI --> IPC
    SEC --> IPC
    IPC --> SCHED
    IPC --> MEM
    IPC --> NET
    PKG --> SCHED
    PKG --> RSI
    MEM --> RSI
    RSI --> UI
    SEC -. "TaintClass + Grants" .-> UI
    SEC -. "TaintClass + Grants" .-> MEM
    SEC -. "TaintClass + Grants" .-> NET
    SEC -. "GPU1 Prod Barrier" .-> SCHED
```

Every subsystem obeys **4 global invariants** (machine-checked in [spec/os/invariants.ax](../spec/os/invariants.ax)):
1. **No Ambient Authority:** Every agent/sandbox executes inside a World + Agent Room with explicit attenuated grants.
2. **Taint Monotonicity:** Combining `Clean` + `UntrustedExternal` data always yields `UntrustedExternal`; untrusted data cannot authorize privileged execution, network egress, or secret injection without out-of-band human HMAC approval.
3. **Hard Silicon Isolation:** Production inference (`GPU 1` / `cere-t4.service`) is strictly isolated from RSI, compilation, and untrusted workloads (`GPU 0` / CPU / KVM).
4. **Reversible State & Disjoint Grading:** Every OS mutation seals an A/B generation or World snapshot (`< 1 ms` rollback), and no agent/model ever grades its own patch (`OS-I5`).

---

## 2. Subsystem 1 — Zero-Trust Capability, Taint & Secret-Broker Security

### Problem
POSIX `uid`/`gid` grants every process full read/write access to `~/.ssh`, `~/.aws`, browser cookies, and shell history. One prompt injection in a browser tab or untrusted repo compromises the entire workstation.

### Architecture
- **Attenuated Room Capabilities:** Every Agent Room receives a minted `CapabilityToken` binding:
  - Read/write directory roots (enforced via Linux `Landlock` + `seccomp-bpf` or `< 16 ms` Firecracker KVM),
  - Egress domain allowlist (enforced by `axond`'s egress proxy + `nftables`),
  - Hard resource budgets (`fuel`, wall-time, token/dollar cap, max spawned KVMs).
- **OS-Enforced Information-Flow Taint (`TaintClass`):**
  - `Clean (0)` — signed local user input, verified OS artifacts, human-approved diffs.
  - `UntrustedExternal (1)` — browser DOM/web fetches, external email/chat, untrusted KVM stdout, third-party repos.
  - **Pivot Prevention (`OS-SEC-2`):** Any RPC invoking `Exec`, `WriteHost`, `NetEgress`, or `SecretUse` with `taint == UntrustedExternal` is **denied fail-closed** unless accompanied by a single-use HMAC-signed OS Approval Token issued outside the untrusted surface (e.g., Wayland `axon-hud` / hardware key confirmation).
- **Handle-Based Secret Broker (`axon-vault`, `OS-SEC-3`):**
  - Agents NEVER receive raw API keys, SSH private keys, or OAuth bearer tokens in env vars or files.
  - Agents pass opaque handles (`secret://github/repo-push`, `secret://openai/eval`) to `axond`'s TLS-terminating egress proxy; `axon-vault` injects the real credential **only** if `(session_grant allows handle) && (TLS peer SNI+cert matches handle's pinned host allowlist) && (taint == Clean || approved)`.
  - Clipboard (`ClipboardPolicy`) and Friction Harvester scrub secrets fail-closed before crossing trust boundaries.

---

## 3. Subsystem 2 — OS-Level Inference, KV-Cache & Silicon Scheduler

### Problem
Linux CFS/EEVDF schedules threads by CPU time slices, blind to token TTFT, VRAM residency, KV-cache prefix reuse, and multi-GPU/AVX-512/NPU placement.

### Architecture
- **4 Strict Latency Priority Classes (`OS-SCHED-1`):**
  - `P0 (Interactive Human / UI)`: `< 50 ms` TTFT target (`axon-launcher`, `axon-sh ?`, live IDE LSP/completion, OmniSurface voice/assist). Preempts `P2`/`P3` immediately.
  - `P1 (Foreground Agent)`: Active developer coding/debugging agents.
  - `P2 (Background Swarm)`: Parallel subagents, test/verify fan-out, batch code review.
  - `P3 (Idle RSI / Training / Harvest)`: Strictly preemptible, AC-power/thermal-gated, yields VRAM instantaneously when `P0`/`P1` arrives.
- **Zero-Copy Shared Weight & KV-Cache Pool (`OS-SCHED-2`):**
  - Base model weights live once in sealed `memfd` / DMA-BUF slabs shared read-only across sessions.
  - Prefix KV-cache pages are keyed by `KvScopeKey = (security_domain, lineage_root, taint, model_rev, prefix_sha256)` — zero cross-tenant or tainted-to-clean KV cache leakage (`OS-SCHED-3`).
- **Hard Silicon Isolation & Fleet Spillover (`OS-SCHED-4`):**
  - `gpu1-prod` broker enforces dedicated VRAM & compute queues for production inference (`cere-t4.service`); `gpu0-rsi` + AVX-512F CPU handle local dev/RSI/verification.
  - When local queues saturate, scheduler transparently routes eligible `P1`/`P2` jobs over authenticated Tailscale mesh to sibling fleet nodes (`megapc`, `evo`) or calibrated cloud escalation (`route.decide`).

---

## 4. Subsystem 3 — Semantic & Episodic OS Memory Fabric

### Problem
POSIX filesystems expose only paths and byte streams; every tool rebuilds its own stale vector DB, grep index, and chat history with no security boundaries.

### Architecture
- **Merkle-Synchronized Context Bus (`OS-MEM-1`):**
  - Hooked directly to `WorldManager::seal` and `axond` run ledgers: only changed Merkle subtrees are incrementally indexed into local embeddings + Temporal Knowledge Graph (TKG) + episodic fix store.
  - **Zero Re-Index on Fork (`OS-MEM-2`):** Forking a speculative World shares parent index slabs copy-on-write (`< 1 ms`), indexing only dirty overlay files.
- **Cryptographic Privacy Zones (`OS-MEM-3`):**
  - Password managers, private-browsing profiles, `.env`/PEM/SSH paths, and user-marked `Private` Agent Rooms are excluded **before** tokenization or storage (fail-closed denylist + secret scrubber).
- **Temporal & Provenance Queries (`OS-MEM-4`):**
  - Every memory entry carries `(gen_id, world_id, merkle_sha256, taint_class, timestamp_ns)`, enabling instant queries like *"what changed between gen_14 and gen_16 that regressed latency?"* or *"show verified episodic fixes for this compiler error"*.

---

## 5. Subsystem 4 — Dual Semantic + Pixel Compositor & Human-AI UX

### Problem
GUI agents today rely on slow, error-prone screenshot OCR and blind mouse clicks, while humans have zero visibility or instant veto over what background agents are doing.

### Architecture
- **Dual-Plane Window Surface (`OS-UI-1`):**
  - Every Wayland/OmniSurface window exports **(a)** 60 fps zero-copy DMA-BUF pixels (GPU-0 VA-API / WebRTC for remote peers) AND **(b)** a live **Merkle Semantic/Accessibility Tree** (structured roles, labels, bounds, focus state, terminal text) streamed at `< 10 KB/s` for remote Z Fold7/mobile and zero-OCR AI inspection.
- **Multiplayer Human + Agent Cursors with Instant Preemption (`OS-UI-2`):**
  - Distinct labeled cursors (Human = Teal, Agent = Amber). Any physical mouse movement or keypress **immediately revokes** active `CapabilityGrant::InjectInput` for that window so the human never fights an agent.
- **Visual Trust & Attention Hygiene (`OS-UI-3`):**
  - Window borders color-encode isolation tier (`Teal` = Clean Human, `Amber` = Landlock Agent Room, `Red` = Untrusted KVM/Browser).
  - Non-urgent agent completions batch into `axon-hud` **Morning Diff Cards** instead of interrupting focus with toast spam.
- **Hardware-Backed Panic Kill-Switch (`OS-UI-4`):**
  - `Super+Escape` trips `killchan.rs` + drains `MicroVmPool` + destroys all active Agent Rooms/KVMs in `< 50 ms` while preserving the human desktop session intact.

---

## 6. Subsystem 5 — Self-Improving OS Governance & Constitutional Safety

### Problem
An OS that can modify its own compiler, coreutils, scheduler, or desktop configs risks reward hacking, self-grading blind spots, silent regressions, or bricked boots.

### Architecture
- **Constitutional Invariants (`OS-RSI-1..5`):**
  1. **Disjoint Adjudicator (`OS-I5`):** The session/model proposing a candidate patch can NEVER be the session adjudicating or approving it (`proposer_lineage != adjudicator_lineage`).
  2. **Immutable Frozen Baselines:** Performance baselines, soundness ledgers, and verification harnesses are read-only mounts during RSI waves; candidates cannot edit the grading rubric.
  3. **Hard Mechanical Gates (`WrongAcc == 0` + ABBA):** Every candidate must pass static verification (`axon check --diag-json` / V1–V15 `@metal`), differential correctness (`WrongAcc == 0`), and interleaved hardware ABBA timing (`>= 5%` verified gain for perf waves).
  4. **Human-in-the-Loop Morning Diff Cards:** Idle RSI (`rsi.idle_tick`, `rsi.optimize_axon`) seals verified improvements into speculative Worlds and surfaces concise **Morning Diff Cards** in `axon-hud`. Active Slot A never mutates silently without explicit approval (or opt-in shadow-canary policy).
  5. **Atomic A/B Boot-Watch Rollback:** Approved promotions advance `gen_N -> gen_{N+1}` via `publish_generation_cas` and arm the A/B boot healthcheck (`ab_boot.rs`); any compositor or PID-1 crash automatically rolls back to the last sealed good slot and logs a secret-scrubbed ticket to `rsi_inbox`.

---

## 7. Subsystem 6 — Zero-Copy Typed Agent IPC & Deterministic Flight Recorder

### Problem
Spawning subprocesses and serializing megabytes of JSON over stdio pipes adds milliseconds per tool call and makes intermittent multi-agent failures irreproducible.

### Architecture
- **Hybrid `AF_UNIX` + `memfd` Ring-Buffer Bus (`OS-IPC-1`):**
  - Control messages use authenticated `SO_PEERCRED` `AF_UNIX` JSON-RPC (`axon.os.rpc/1`, `6.7 µs` p50).
  - Large payloads (tensors, ELF binaries, DOM trees, screen tiles, coreutil streams) pass by sealed `memfd` file descriptor via `SCM_RIGHTS` — **zero byte copies** between client, `axond`, and GPU broker.
- **Deterministic Flight Recorder (`OS-IPC-2`):**
  - Every `axond` RPC, World fork/seal, model route decision, and tool receipt is logged to an append-only hash-chained ledger (`run_ledger.rs` + `omnisurface_flight_recorder.py`).
  - Any session can be replayed deterministically (`axon replay`), scrubbed forward/backward, or rolled back to any prior sealed World Merkle root in 1 click.
- **Structured Diagnostic & Tool Schemas (`OS-IPC-3`):**
  - Compiler (`axon.diag/1`), Coreutils (`axon.cu.<tool>/1`), ABBA optimizer (`axon.abba.receipt/1`), and Tri-Silicon compiler (`axon.metal.tri_silicon/1`) share versioned schemas with machine-applicable `FixHint` edits.

---

## 8. Subsystem 7 — Capability-Gated Networking & Fleet Fabric

### Problem
Traditional Linux networking grants every local process unrestricted outbound internet access—enabling trivial data exfiltration by compromised agents or dependencies.

### Architecture
- **Default-Deny Agent Egress (`OS-NET-1`):**
  - Untrusted Firecracker KVMs and Landlock Agent Rooms boot with **zero** direct internet routes; outbound HTTP/HTTPS/git must traverse `axond`'s domain-allowlisted, secret-brokering proxy.
- **Cryptographic Identity Mesh (`OS-NET-2`):**
  - Peer-to-peer fleet communication (`gpumaster` ↔ `megapc` ↔ `evo` ↔ mobile) authenticates via Ed25519 + Tailscale WhoIs identity rather than static bearer tokens, with attended approval toasts (`mako`) for interactive remote control.
- **Semantic-First Fleet Switching & World Mobility (`OS-NET-3`):**
  - OmniSurface switches across local KVMs, Agent Rooms, and remote fleet machines in `< 50 ms`, streaming structured semantic text/Merkle state over low-bandwidth links and spinning up 60 fps hardware WebRTC on demand.

---

## 9. Subsystem 8 — Unified Package, Model, Adapter & Driver Registry

### Problem
Ubuntu scatters state across `apt`/`dpkg`, `snapd`, `flatpak`, `pip`, `cargo`, HuggingFace caches, and `/lib/firmware`—making atomic rollback impossible.

### Architecture
- **One Content-Addressed Immutable Store (`pkg_store.rs`, `OS-PKG-1`):**
  - Unifies OS packages, verified zero-glibc `.ax` coreutils (`axon-box`), hardware driver/firmware/ICD packs (`fw-*`, `mesa-vulkan`, `nvidia-icd`), AND **quantized model weights, LoRA adapters, tokenizers, and eval scorecards** under SHA-256 content addressing + Ed25519 signatures.
- **Reflink Deduplication & Atomic A/B Binding (`OS-PKG-2`):**
  - Every install/upgrade snapshots the current World first, deduplicates shared layers/weights via `FICLONE`, and binds active manifests to the OS A/B generation so `axonctl pkg rollback` or A/B boot recovery restores code, drivers, and model adapters together atomically.
- **Hardware Freeze & Universal Recovery (`OS-PKG-3`):**
  - Slot A runs the `hw-freeze` minimal driver/firmware set probed for the host (`hw.plan`), while Slot B retains the universal recovery pack so hardware swaps never brick boot.

---

## 10. Executable Architectural Invariants (`spec/os/invariants.ax`)

Per **Option D (Spec-as-Code)**, core invariants for Security/Secret-Broker admission, Silicon Scheduler isolation, and Constitutional RSI Governance are encoded as statically discharged `@[verified]` Axon contracts in **[spec/os/invariants.ax](../spec/os/invariants.ax)** and verified continuously via:

```bash
axon check --diag-json spec/os/invariants.ax
```

Any architectural change that weakens taint monotonicity, secret-broker host pinning, GPU 1 production isolation, or disjoint RSI adjudication fails static verification at compile time.
