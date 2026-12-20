# Axon OS AI-Native Master Architecture (`AXON_OS_AI_NATIVE_ARCHITECTURE` v0.2)

> **Status:** Master Architectural Specification (15 Subsystems: Part I Core Backbone + Part II Human/Hardware/Continuity/Trust + Executable `@[verified]` Contracts in [spec/os/invariants.ax](../spec/os/invariants.ax))  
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

## 10. Part II — Human Agency, Sensors, Power, Continuity & Trust (Subsystems 9–15)

### 11. Subsystem 9 — Human Agency, Risk-Tiered Approval Calculus & Cognitive Ergonomics

#### Problem
Autonomous OSes fail in practice through **cognitive overload and approval fatigue**: 20 agents firing noisy toasts cause humans to click "Allow" blindly or disable automation altogether.

#### Architecture
- **3-Tier Risk & Approval Calculus (`OS-HUMAN-1`):**
  - **Tier 0 (Read-Only / Speculative World):** Auto-runs silently inside an isolated World or Landlock/KVM sandbox; zero interruptions.
  - **Tier 1 (Reversible Local Mutation):** Batched into a concise **Morning Diff Card** in `axon-hud` (diff summary, benchmark delta, 1-click approve or rollback); never steals window focus.
  - **Tier 2 (Irreversible / External Blast Radius — `git push`, outbound network, spend, `axon-vault` secret use):** Requires explicit human approval outside the untrusted surface with a structured **blast-radius preview** and rollback plan.
- **OS Focus Modes (`OS-HUMAN-2`):**
  - `Deep Work (0)` — suppresses all non-critical notifications; batches Tier 1 cards until break/unlock.
  - `Co-Pilot (1)` — inline terminal/IDE previews and lightweight status pulses.
  - `Overnight Autopilot (2)` — bounded `/goal` execution inside hard token/wall-time/safety rails, producing a single Morning Diff Digest.
- **Provenance-on-Hover (`OS-HUMAN-3`):**
  - Every modified file, window, process, and GPU slice exposes `(agent_id, goal_id, world_id, merkle_diff)` on hover or `axonctl provenance <path>`.

---

### 12. Subsystem 10 — OS-Level Multimodal Sensor & Voice Bus

#### Problem
Legacy Linux exposes mic, camera, and screen capture as raw binary devices (`/dev/video0`, full framebuffer) with no semantic attenuation or taint labeling.

#### Architecture
- **Hardware-Indicator Gating (`OS-SENSOR-1`):** No agent or app may open mic, camera, or live screen streams unless the OS hardware/HUD indicator latch is active.
- **Selective Sensor Attenuation (`OS-SENSOR-2`):** Capabilities attenuate raw sensors into minimal semantic representations before crossing into an Agent Room:
  - Mic → *"local Whisper transcript only (no raw audio / voiceprint)"*,
  - Screen → *"Merkle semantic tree with privacy-zone windows redacted"*,
  - Camera → *"single anonymized frame or OCR text only"*.
- **Always-Local `P0` Voice & Multimodal Routing (`OS-SENSOR-3`):** Push-to-talk / local wake-word routes directly to `P0` local ASR (`< 150 ms`) with zero cloud egress unless explicitly granted.

---

### 13. Subsystem 11 — Power, Thermal, Acoustic & Suspend/Resume Intelligence

#### Problem
Local model serving and background RSI quickly drain laptop batteries, overheat VRMs, and spin fans at 100% unless power/thermal telemetry is first-class in the scheduler.

#### Architecture
- **Thermal & Battery RSI Gate (`OS-THERM-1`):** Background `P3` RSI (`rsi.idle_tick`, `rsi.optimize_axon`, training harvest) is **automatically paused** whenever:
  - On battery with SoC `< 80%`, OR
  - CPU/GPU package temperature `> 78 °C`, OR
  - Any `P0` interactive human inference request is active.
- **Graceful Acoustic/Thermal Scaling (`OS-THERM-2`):** Under sustained thermal pressure, `axond` automatically steps down quantization/batch size or offloads `P2` swarms to AC-powered fleet peers (`gpumaster`/`megapc`) rather than throttling human UI FPS.
- **Zero-Glitch Suspend/Resume (`OS-THERM-3`):** Pre-suspend hook invokes `microvm.pool_drain` cleanly (`0` orphan Firecracker VMs) and re-warms standby KVM slots in `< 25 ms` from persistent golden snapshots upon wake.

---

### 14. Subsystem 12 — Built-In Immutable OS Benchmark & Regression Suite

#### Architecture
- **Canonical Frozen OS KPIs (`OS-BENCH-1`):** Every kernel, compiler, coreutil, driver, model adapter, or RSI wave is evaluated against one immutable suite:
  - `TTFT_P0_ms`, `World_Fork_ms`, `KVM_Warm_ms`, `Coreutil_Spawn_ms`, `Compile_Cache_us`, `WrongAcc` (must be `0`), `Taint_Escape_Count` (must be `0`), `Boot_to_HUD_ms`, and `Idle_Watts`.
- **Promotion Gate Binding (`OS-BENCH-2`):** Frozen baselines are mounted read-only; no Morning Diff Card may be staged if any safety KPI regresses or perf gain falls below policy threshold.

---

### 15. Subsystem 13 — Cross-Device Continuity & Ephemeral Edge Pods

#### Architecture
- **Semantic-First Multi-Device Handoff (`OS-CONT-1`):** Start an Agent Room on `gpumaster`, inspect/approve Morning Diff Cards on `Z Fold7` over `< 10 KB/s` semantic streams (switching to 60 fps WebRTC only on demand), or teleport a sealed World snapshot to `megapc`/`evo` over Ed25519/Tailscale.
- **Zero-Install Browser Edge Pods (`OS-CONT-2`):** Any borrowed machine with a modern browser opens `axon_pod.html` (`685 KiB` Web Worker WASM) for instant local `.ax` execution, authenticating via short-lived token to sync verified Worlds back to the home fleet.

---

### 16. Subsystem 14 — Hardware Attestation, Measured Boot & Supply-Chain Provenance

#### Architecture
- **Measured Boot Chain (`OS-ATTEST-1`):** TPM 2.0 PCR measurements bind UEFI firmware → stripped modern Linux kernel → `axond --pid1` → frozen baseline digests; A/B boot refuses unmeasured or tampered Slot A promotions.
- **Reproducible Hermetic Builds & Signed Provenance (`OS-ATTEST-2`):** Every `.ax` zero-glibc ELF64 (`elf_sha256`), driver pack, model weight, and LoRA adapter carries an Ed25519 provenance receipt linking source hash, compiler hash, `axon check --diag-json` verification proof, and `WrongAcc == 0` test receipt.

---

### 17. Subsystem 15 — Zero-Lock-In Compatibility, Migration & Export Contract

#### Architecture
- **Day-1 Ecosystem Compatibility (`OS-INTEROP-1`):**
  - 1-click Ubuntu Compat World (`os/compat/`) + non-destructive GDM overlay (`1-click` Ubuntu rollback at login).
  - OCI/Docker image import directly into content-addressed Axon Worlds.
  - Full Wayland/XWayland, PipeWire screen-share (`xdg-desktop-portal`), Bluetooth, CUPS printing, and Steam/Proton compatibility.
- **Guaranteed Lossless Export (`OS-INTEROP-2`):** Every Axon World, semantic memory index, shell history, and config exports cleanly to standard POSIX files, Git repositories, and open JSONL — **zero proprietary lock-in**.

---

### 18. Executable Architectural Invariants & Live Compliance Scorecard (`spec/os/invariants.ax` + `axonctl doctor`)

Per **Option A + D (Spec-as-Code + Live Compliance)**, all core architectural invariants across Security, Silicon Isolation, RSI Governance, Human Agency Risk Tiers, Sensor Attenuation, and Thermal/Battery RSI Gating are encoded as statically discharged `@[verified]` Axon contracts in **[spec/os/invariants.ax](../spec/os/invariants.ax)** and verified continuously via:

```bash
axon check --diag-json spec/os/invariants.ax
```

Upcoming `axonctl doctor --json` evaluates every invariant (`OS-SEC`, `OS-SCHED`, `OS-MEM`, `OS-UI`, `OS-RSI`, `OS-IPC`, `OS-NET`, `OS-PKG`, `OS-HUMAN`, `OS-SENSOR`, `OS-THERM`, `OS-BENCH`, `OS-CONT`, `OS-ATTEST`, `OS-INTEROP`) live on the host and emits a structured readiness percentage.
