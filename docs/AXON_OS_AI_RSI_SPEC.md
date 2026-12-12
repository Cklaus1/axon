# Axon OS — AI & RSI-Native Operating System Specification (v0.3 — Ubuntu-Parity & Council-Hardened)

**Spec ID:** `AXON-OS-AI-RSI-0.3` (extends [`VISION_OS.md`](../VISION_OS.md), [`R21-axon-os-supervisor.md`](../governance/specs/R21-axon-os-supervisor.md), [`R26-confidential-microvm-substrate.md`](../governance/specs/R26-confidential-microvm-substrate.md), [`R36-full-asi-os.md`](../governance/specs/R36-full-asi-os.md), and [`AXON_METAL_SPEC.md`](AXON_METAL_SPEC.md))  
**Status:** v0.3 Ubuntu-Parity & Council-Hardened Spec (2026-12-12) — Incorporates full 3-way adversarial review from **Carbon/Neon**, **Astra**, and **Fable 5.2**, plus the **Two-Gear Distribution Strategy** (Linux overlay today → immutable bootable Axon OS ISO with VFIO driver jails)  
**Product Goal:** **On par with Ubuntu for hardware, drivers, and apps on Day 1, AI/RSI at its core, and substantially faster on everything** (boot, scripting, compilation, local AI inference, and continuous host-specific self-optimization).

---

## 0. Thesis & Honest Grounding

### 0.1 Why a Fresh AI/RSI-Native OS Perspective?
Traditional operating systems (Linux/POSIX) were designed around **humans running long-lived processes over byte-stream files on CPUs**.  
Existing Axon OS specs (`VISION_OS.md`, `R21`, `R26`, `R33`, `R36`) already solve the **containment half** of an AI OS better than POSIX: capability grants, effect ceilings, budgets, taint tracking, kill switches, attestation, and cross-VM safety quorums.

This specification defines the **missing Day-0 AI & RSI half**: what autonomous agents, swarms, neural models, and recursive self-improvement (RSI) loops need as **first-class OS primitives** so they stop fighting POSIX hacks (`git worktree` clones, ad-hoc `.jsonl` scraping, prose GPU-isolation rules, duplicate KV caches, and hand-ported inference binaries).

### 0.2 What Already Exists in This Repo vs. What This Spec Unifies

| Layer / Capability | Already Shipped in Repo | Unified by This Spec (`axond`) |
|---|---|---|
| **Layer 0 — Containment & TCB** | `crates/axon-os` (`grant.rs`, `gate.rs`, `corrigible.rs`, `killchan.rs`, `latch.rs`, `ledger.rs`, `replay.rs`, `coalition.rs`, `approval.rs`, `profile.rs`, `run_ledger.rs`), `crates/axon-vm` (`admit.rs`, `firecracker.rs`, `quorum`), `crates/axon-audit` | Authenticated per-task sessions, whole-device GPU-slice brokers (`GPU 0` ⊥ `GPU 1`), immutable Layer-0 policy floors, WAL budget persistence, and frozen-baseline write locks |
| **Layer 1 — Silicon & Compute** | `crates/axon-metal` (`verify.rs` V1–V15 + `FixHint`s, `emit.rs` x86_64/AVX-512/gfx1151/sm_120, `sandbox.rs` slice-aware `VerifiedSandbox`, `smt.rs` BV64 SMT + CEGIS, `machine.rs` `DispatchAdmissionReceipt`), `crates/axon-polyglot` | Expose `silicon.*` syscalls over per-slice unprivileged broker processes with sealed `memfd` tensors, verified kernel dispatch, and device-scoped fault containment |
| **Layer 2 — Worlds, Tasks & Models** | `crates/axon-metal/src/model_graph.rs` (`SafeTensorsArchive`, `ModelGraph → MetalModule`, `fuse_rmsnorm_linear`, `quantize_linear_to_q4_0`, AVX-512 GEMV, `ModelGraphShadowRouter`), `smallmodel_infer.rs`, `cere` inference daemon | Expose `task.*` (sandboxed process lifecycle), `world.*` (immutable-generation CoW snapshots/barriers), and `model.*` (shared model daemons, tenant-partitioned KV-prefix sharing, taint-labeled shadow hot-swap) |
| **Layer 3 — RSI & Promotion** | `crates/axon-metal/src/evolve.rs` (`SuperoptKnowledgeBase`, `ParetoGate`), `crates/axon-superopt` (`LearnedRewriteStore`, telemetry SASS), `tools/forge_inkling_eval/` (`micode_first_runner.py`, `dual_code_reviewer.py`, `calibration_bench.py` with temperature scaling) | Replace Python glue scripts with OS-native `promote.*` (snapshot-bound CAS + trusted-base harness), `route.*` (daemon-derived confidence + randomized fast-path audits), and `ledger.*` (ACL-checked artifacts + taint-gated harvest) |
| **Layer 4 — AI Userland** | `crates/axon-core` (`@[goal]`, `@[adaptive]`, `@[contained]`, `Uncertain<T>`, `Temporal<T>`, `PureFn`/`PureLoop` `metal-jit` auto-tiering, Wave F8 RSI builtins, `examples/asi/rsi_control_plane.ax`) | Sandboxed userland control plane driving `axond` over pre-bound capability socketpairs with zero ambient POSIX authority |

### 0.3 Kernel Strategy: Stripped AI-Tuned Linux Driver Chassis (Not a Legacy Driver Rewrite)
Achieving **Ubuntu-level hardware & application parity** (Blackwell `sm_120`, Strix Halo `gfx1151`, NVMe, Wi-Fi, USB-C, Wayland, Docker, 60k packages) without a 5–10 year driver sinkhole requires keeping a **stripped, AI-tuned Linux LTS kernel** strictly as the hardware-driver chassis, while **Axon OS owns everything above it** (and progressively isolates drivers beneath it):
- **Two-Gear Rollout:**
  1. **Gear 1 (Immediate — Host Overlay):** `axond`, `axon-polyglot`, `axon-metal`, and Cere/`ModelGraph` run cleanly on top of an existing Ubuntu/Debian Linux host today.
  2. **Gear 2 (Standalone — Immutable Bootable Axon OS ISO):** Bake the exact same stack onto a stripped, A/B-upgradable read-only Linux image (zero `snapd`/bloat, sub-2s boot, Btrfs/XFS reflink CoW default, `io_uring`, hugepages, and **`sched_ext` (`scx` BPF scheduler)** tuned for AI inference SLOs + low-latency interactive UX + background RSI).
- **Why Axon OS Is Way Faster Than Stock Ubuntu:**
  - **Transparent System-Wide `axon-polyglot` / `axon-metal` Speed Layer:** Measured on CompileBench (`latest-full`): **33× faster Python** (`axon-polyglot-python`), **4.9× faster TypeScript** (`axon-polyglot-ts`, 30.8 ms cold compile), and **14–28% faster than `clang -O3`** on C/Axon (`0.78×–0.88×` vs `clang`), with content-addressed `.o` and `SuperoptKnowledgeBase` caching.
  - **Sub-Millisecond Native Local AI:** `ModelGraph` + AVX-512 / `gfx1151` / `sm_120` + Cere shared KV-prefix daemons execute auxiliary routers/reviewers/drafters in **0.3–4 ms** (zero Python/PyTorch cold-start overhead).
  - **Continuous Host-Specific Self-Optimization:** Background `axon-superopt` + `ShadowSwapGate` profiles and accelerates hot host kernels/models into the local `SuperoptKnowledgeBase`.

---

## 1. Hard OS Invariants (`OS-I1` – `OS-I9`)

Every implementation of `axond` and future bare-metal Axon OS kernels **must** enforce all nine invariants fail-closed:

| ID | Invariant | Mechanical Enforcement |
|---|---|---|
| **OS-I1** | **Immutable Trusted Core (TCB Boundary) & Slot-Owned Policy Floors** | RSI jobs in Layer 4 **cannot** modify Layer 0 binaries, slot verification policies, `V1–V15` verifier rules, SMT checker, kill-switch daemon, or frozen baseline files (`*_baseline.json`). Slot minimum policies live in Layer 0; callers may only *strengthen*, never weaken them. Any candidate diff touching test/harness paths requires explicit human/quorum `approval.rs` sign-off. |
| **OS-I2** | **Whole-Device Hardware-Slice Broker Isolation** | Advisory env vars (`CUDA_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES`) are **banned from the security model**. Production hardware (`GPU 1` / `cere-t4.service`) and RSI hardware (`GPU 0`) are managed by **disjoint unprivileged per-slice broker processes** (never in-process inside `axond`), confined via `cgroup v2` (`BPF_CGROUP_DEVICE`, hard `memory.max`/`pids.max`/`cpu.max`), private `/dev`, empty `netns`, `pidns`, `ipcns`, `seccomp-bpf`, and `PR_SET_NO_NEW_PRIVS`. v0.1 enforces **whole-device `exclusive` slices only** (or hardware MIG partitions; never fictional software `compute_pct`). For multiplexed `/dev/kfd`, only the GPU-0 broker holds `/dev/kfd` and validates `gpu_id` before every `ioctl`. *(Honest residual risk in v0.1 Linux: a fatal shared-driver/PCIe bus reset on one GPU can still disturb siblings on the same host kernel until VFIO/IOMMU or separate-host isolation in Phase 3/4.)* |
| **OS-I3** | **Immutable-Generation CoW Worlds & Barrier Rollback** | Every speculative agent edit executes inside a `WorldId` backed by an **immutable base generation** (`G_n`) via genuine CoW (`overlayfs` in unprivileged `userns+mntns` with depth-capped flattened `lowerdir`, or block-level `FICLONE` reflinks, or full independent copy). **Writable hardlinks are permanently banned.** Committing produces a **new immutable generation `G_{n+1}`** via atomic CAS pointer swap (never mutating a `lowerdir` underneath mounted sibling worlds!). `world.rollback` and `world.destroy` are **execution barriers**: `cgroup.kill` all world tasks, drain in-flight brokered silicon/model calls, revoke handles, then discard state. Build directories use a read-only pre-warmed dependency cache + strictly per-world writable `CARGO_TARGET_DIR`. |
| **OS-I4** | **Snapshot-Bound Single-Use CAS Promotion Gate** | `promote.evaluate` accepts **only an immutable `SnapshotId`** (Merkle content digest), never a live mutable `WorldId`, and runs verification harnesses/oracles/ABBA drivers mounted **read-only from Layer 0 / immutable parent** in isolated per-leg sandboxes (`cgroup.kill` between ABBA legs). `PromotionReceipt` is signed by Layer 3 over `{snapshot_digest, parent_base_gen, target_slot, expected_slot_epoch, policy_digest, evidence_digests, nonce, expires_at}` and is **single-use**. World commit and slot activation execute as **one atomic Compare-And-Swap** (`Err(StaleBase)` on concurrent mismatch). Each `(lineage_root, target_slot, epoch)` carries a hard **attempt budget** to prevent statistical p-hacking of ABBA noise. |
| **OS-I5** | **Daemon-Derived Stratified Epistemic Routing & Randomized Audits** | `confidence` and `novelty` are **derived inside `axond`**, never caller-supplied. Outcomes (`route.record_outcome`) are accepted **only from disjoint-lineage adjudicators, mechanical verifiers, or injected canaries**. Graduation to `LocalFastPath` is stratified by `(model_revision, task_class, policy_epoch)` and requires minimum recent labeled coverage (`N_min`), sliding-window conservative bounds (upper-bound `ECE <= max_ece`, lower-bound `AUC >= min_auc`, one-sided upper bound on false-approve risk `<= 2%`), plus a **mandatory 5–10% randomized shadow audit** on `LocalFastPath` calls to prevent observability collapse and trigger automatic demotion on drift. |
| **OS-I6** | **Zero External Legacy Toolchains on Silicon Fast Path** | Verified `@metal` and `ModelGraph` compilation paths assert `external_tools_invoked == []` (zero hidden `clang`, `llc`, `nvcc`, or Python runtime dependency on the compiled execution path). |
| **OS-I7** | **WAL-Coupled Chained Telemetry & Honest Per-Operation Replay Classes** | State transitions (`world.commit`, `promote.apply`, budget high-water marks, active mounts) are coupled to a **crash-safe Layer-0 WAL** and hash-chained ledger (`crates/axon-audit`); on `axond` restart, orphans are reconciled (`cgroup.kill` + `umount`) and unexpired budgets are **never reset**. Authoritative event schemas are reserved exclusively for the performing daemon service (never user-forged via `ledger.emit`). Every operation declares its honest replay tier: `DeterministicReexec` (pinned CPU/pure `.ax`/V1–V15), `RecordedPlayback` (retained outputs for nondeterministic GPU/remote models), or `AuditOnly`. |
| **OS-I8** | **Authenticated Capability Sessions & Substrate Independence** | Every Layer-4 worker is spawned by `axond` (`task.spawn`) with a **pre-bound authenticated `AF_UNIX` `socketpair`** tied to `(session_id, lineage_root, grant_digest, generation)`—never relying on shared Unix UID / `SO_PEERCRED` alone. All handles are resolved server-side; delegation requires explicit delegate rights, intersects `child ⊆ parent`, reserves quota from parent, and revokes all descendant handles on termination. Replacing Linux `axond` (v0.1) with Firecracker microVMs (`R26`, v0.5) or bare-metal (`R36`/`R37`, v1.0) preserves the exact Layer-2/3 ABI. |
| **OS-I9** | **Tenant-Partitioned KV/Artifacts & Taint-Gated Training Harvest** | Content digests prove identity, **not read authority**: `ledger.get_artifact(digest)` enforces `(tenant, confidentiality, permitted_use)` read ACLs. `model.kv_pin` partitions KV caches strictly by `(security_domain, lineage_root, taint_label, model_revision)` (no implicit global cross-tenant prefix deduplication). `model.shadow_attach` requires a dedicated `shadow_observe` grant with taint-labeled mirroring. `ledger.harvest_dataset` excludes any trajectory carrying `Taint::UntrustedExternal` or lacking independent verification/review attestation—preventing recursive self-poisoning. |

---

## 2. Five-Layer Architecture

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ Layer 4: Sandboxed AI & RSI Userland (Mutable, Zero Ambient POSIX Privs)   │
│  • Axon (.ax) agents, swarms, @[goal] / @[adaptive] sprints, micode        │
│  • Spawned via `task.spawn` under seccomp-bpf + Landlock + userns/netns    │
│  • Talks ONLY over pre-bound authenticated capability socketpair           │
├────────────────────────────────────────────────────────────────────────────┤
│ Layer 3: Native RSI & Verification Plane (OS Promotion & Calibration)      │
│  • promote.*  — Immutable SnapshotId + slot-owned policy + trusted harness │
│  • route.*    — Daemon-derived confidence + stratified randomized audits   │
│  • ledger.*   — WAL-coupled hash chain + ACL artifacts + taint-gated SFT   │
├────────────────────────────────────────────────────────────────────────────┤
│ Layer 2: Agent World, Task & Model Runtime Services                        │
│  • task.*     — Sandboxed lifecycle (`spawn`, `pause`, `wait`, `kill`)     │
│  • world.*    — Immutable-generation CoW (`fork`, `seal`, barrier rollback)│
│  • model.*    — Shared daemons (Cere + ModelGraph + tenant-isolated KV)    │
├────────────────────────────────────────────────────────────────────────────┤
│ Layer 1: Silicon & Compute Plane (`axon-metal` + Per-Slice GPU Brokers)    │
│  • silicon.*  — Sealed `memfd` tensors + whole-device exclusive brokers    │
│  • Verified JIT/KFD/PTX dispatch (`VerifiedSandbox`, RDNA 3.5, sm_120)     │
│  • No raw GPU device nodes in workers or `axond` TCB                       │
├────────────────────────────────────────────────────────────────────────────┤
│ Layer 0: Immutable Trusted Core / TCB (`axon-os` R21 + `axon-vm` R26)      │
│  • Authenticated Sessions, Grant Algebra, Slot Policy Floors, Budgets WAL  │
│  • Attestation (`axtcb1:`), Kill-Switch (`killchan.rs`), Frozen Baselines  │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Native AI/RSI OS Syscall Surface (7 Families)

Every RPC executes over a supervisor-bound authenticated session (`OS-I8`); handles are opaque server-resolved tokens bound to `(session_id, rights, generation)`.

### 3.1 `task.*` — Sandboxed Worker Lifecycle (Phase 1 Mandatory Baseline)
Closes the Layer-4 POSIX escape hatch by ensuring all agent/build/bench processes are created and killed strictly through `axond`.

```text
task.spawn(
    world: WorldId,
    slice: Option<SliceCap>,     // optional compute slice delegated from caller
    budget: SubBudget,           // reserved & deducted from caller's WAL budget
    entrypoint: TaskEntrypoint,  // allowed binary/module digest + argv
    grant: AttenuatedGrant,      // intersected with caller grant (child ⊆ parent)
) -> Result<TaskId>

task.wait(task: TaskId, timeout_ms: u64) -> Result<TaskExit>
task.kill(task: TaskId, reason: str) -> Result<()> // cgroup.kill + revoke all descendant handles
```

- **Phase 1 Linux Sandbox Baseline:** Every spawned task runs with a pre-bound `AF_UNIX` `socketpair`, `PR_SET_NO_NEW_PRIVS`, `seccomp-bpf` allowlist, `Landlock` filesystem restriction to the world root + read-only dep cache, private `/dev` (no GPU nodes), empty `netns` (unless `Net` granted), `pidns`, `ipcns`, and `cgroup v2` `memory.max` / `pids.max` / `cpu.max`.

### 3.2 `world.*` — Immutable-Generation CoW Agent Worlds
Replaces `git worktree` hacks without violating `overlayfs` immutability or leaking open descriptors.

```text
world.fork(base_gen: GenId, label: str, grant: AttenuatedGrant) -> Result<WorldId>
world.seal(world: WorldId, tag: str) -> Result<SnapshotId>
  // Barrier: pauses/verifies clean state, computes immutable Merkle digest `SnapshotId`
world.diff(snap: SnapshotId) -> Result<WorldDiff>
world.rollback(world: WorldId, snap: SnapshotId) -> Result<()>
  // Barrier: cgroup.kill world tasks -> drain brokered calls -> revoke handles -> reset upper
world.destroy(world: WorldId) -> Result<()>
  // Barrier: cgroup.kill -> drain -> revoke -> umount -> free WAL lease
```

- **Commit Semantics:** There is **no separate unchecked `world.commit`**; committing a world is unified with `promote.activate(receipt)` (§3.6), which atomically advances `slot_head: GenId` from `expected_base_gen` to a **brand-new immutable generation `G_{n+1}`** (leaving live sibling worlds pinned to `G_n` untouched!).
- **Banned Fallback:** Writable hardlinks are **never** permitted (`OS-I3`).

### 3.3 `silicon.*` — Sealed Tensor Memory & Per-Slice GPU Brokers
Keeps raw GPU descriptors out of both Layer-4 workers and the `axond` TCB.

```text
silicon.delegate_slice(slice: SliceCap, target_session: SessionId, quota: SliceQuota) -> Result<SliceCap>
  // Requires explicit Delegate right on `slice`; whole-device exclusive or hardware MIG only

silicon.register_tensor(memfd: Fd, residency: Residency, immutable: bool) -> Result<RegionHandle>
  // If immutable: axond verifies F_GET_SEALS includes F_SEAL_WRITE|F_SEAL_SHRINK|F_SEAL_GROW|F_SEAL_SEAL

silicon.verify(src_or_ir: RegionHandle, target: TargetArch, strict: bool) -> Result<VerifyReport>
silicon.repair(src_or_ir: RegionHandle, max_steps: u32) -> Result<RepairReceipt>

silicon.dispatch(slice: SliceCap, kernel: VerifiedKernel, args: &[RegionHandle], timeout_us: u64)
  -> Result<DispatchReceipt>
  // Executed inside unprivileged per-slice broker process; timeout triggers cgroup.kill + fault receipt
```

- **Broker Isolation (`OS-I2`):** `axond` spawns one unprivileged broker per physical device (`gpu0-broker`, `gpu1-broker`). Only `gpu0-broker` opens `/dev/nvidia0` or `/dev/kfd` (enforcing `gpu_id == 0`). `silicon.dispatch` fails closed if a backend lacks a device-scoped completion/reset boundary that protects production `GPU 1`.

### 3.4 `model.*` — Shared Model Daemons, Tenant-Partitioned KV & Shadow Hot-Swap
Makes local/frontier models first-class capability-checked services with strict tenant & taint boundaries.

```text
model.open(model_id: str, slice: SliceCap) -> Result<ModelHandle>
model.compile_graph(graph: ModelGraph, weights: RegionHandle, opts: GraphOpts) -> Result<ModelHandle>
  // Compiles via axon-metal ModelGraph (RMSNorm+Linear fusion, Q4_0 gate, AVX-512/GPU)

model.kv_pin(model: ModelHandle, prefix_tokens: &[u32], ttl_ms: u64) -> Result<KvHandle>
  // Partitioned by (security_domain, lineage_root, taint_label, model_revision); explicit delegation only

model.infer(model: ModelHandle, kv: Option<KvHandle>, input: RegionHandle, budget: TokenBudget)
  -> Result<ModelOutput>

model.shadow_attach(prod_slot: str, candidate: ModelHandle, policy: ShadowPolicy) -> Result<ShadowGateId>
  // Requires dedicated `shadow_observe` grant; taint-labels mirrored inputs/outputs; instant rollback on drift
```

- **Cere Integration:** Cere (`cered`) remains the continuous-batching / paged-attention provider behind `model.*` for large LLMs; `axon-metal::model_graph` serves sub-ms auxiliary models and shadow-gated fused decode kernels.

### 3.5 `route.*` — Daemon-Derived Calibration & Randomized Audit Routing
Eliminates self-grading and fast-path selection bias.

```text
route.decide(task_class: str, local_model: ModelHandle, input: RegionHandle)
  -> Result<RouteDecision>
  // Daemon runs local_model internally to derive confidence & novelty;
  // Returns LocalFastPath { audit_sampled: bool } | DualReview | FrontierEscalate { reason }

route.record_outcome(decision_id: Uuid, adjudicator: AdjudicatorCap, ok: bool, latency_ms: f64)
  -> Result<()>
  // Rejected unless `adjudicator` holds disjoint-lineage oracle/verifier capability

route.calibration(model_id: str, model_rev: str, task_class: str) -> Result<CalibrationReport>
  // Sliding-window ECE/AUC/Brier, fitted temperature T, N_samples, one-sided false-approve upper bound
```

### 3.6 `promote.*` — Single Atomic CAS Promotion Chokepoint
Unifies `world.commit` and `promote.apply` so no unverified or stale state can ever activate.

```text
promote.evaluate(
    snap: SnapshotId,               // immutable sealed Merkle digest (NEVER a live WorldId)
    target_slot: str,               // Layer-0 slot owns immutable minimum VerifySpec/AbbaSpec/ReviewSpec
    extra_checks: Option<VerifySpec>, // caller may ONLY strengthen slot policy, never weaken
) -> Result<PromotionReceipt>
  // Runs trusted-base read-only harness + isolated per-leg ABBA; enforces per-lineage attempt budget

promote.activate(receipt: PromotionReceipt) -> Result<GenId>
  // Single atomic CAS: verifies signature, expiry, unused nonce, policy_digest, expected_base_gen,
  // expected_slot_epoch -> publishes new immutable GenId + updates SuperoptKB/LearnedRewriteStore in WAL

promote.rollback(target_slot: str, to_gen: GenId, reason: str) -> Result<()>
```

### 3.7 `ledger.*` — WAL-Coupled Telemetry, ACL Artifacts & Taint-Gated Harvest

```text
ledger.emit_note(tag: str, payload: Json) -> Result<ReceiptHash>
  // Userland advisory notes ONLY (schema `axon.user.note/1`); authoritative OS schemas are daemon-only!

ledger.put_artifact(schema: str, data: RegionHandle, acl: ArtifactAcl) -> Result<Sha256>
ledger.get_artifact(digest: Sha256) -> Result<RegionHandle>
  // Enforces caller Principal against stored ArtifactAcl (tenant, confidentiality, permitted_use)

ledger.harvest_dataset(kind: HarvestKind, grant: HarvestCap, since: Timestamp, limit: usize)
  -> Result<DatasetSlice>
  // Excludes Taint::UntrustedExternal and unattested records (OS-I9); preserves lineage taint metadata
```

---

## 4. Threat Model & Adversarial Failure Modes

| Attack / Failure Mode | Concrete Risk | v0.2 Council-Hardened Mitigation |
|---|---|---|
| **GPU 1 Production Disruption** | Unsetting `CUDA_VISIBLE_DEVICES`, multiplexed `/dev/kfd` ioctl, or host OOM stalls `cere-t4.service` | `OS-I2`: Unprivileged per-slice GPU brokers + `BPF_CGROUP_DEVICE` + private `/dev` + `memory.max` + empty `netns`; whole-device `exclusive` slices only |
| **Eval→Mutate→Commit TOCTOU & Receipt Replay** | Mutating world after verify, concurrent sibling overwrite, or replaying an old receipt to downgrade a slot | `OS-I3`/`OS-I4`: `promote.evaluate` takes sealed `SnapshotId`; `PromotionReceipt` binds `{snapshot_digest, parent_base_gen, target_slot, slot_epoch, policy_digest, nonce, expiry}` and activates via one atomic CAS |
| **Self-Grading / ABBA Sabotage / P-Hacking** | Weakening tests in candidate world, passing `min_speedup_x = 0`, hogging CPU during leg A, or retrying 50× until noise passes | `OS-I1`/`OS-I4`: Slot-owned Layer-0 minimum policy; read-only trusted-base harness; isolated per-leg sandboxes (`cgroup.kill` between legs); per-lineage attempt budget |
| **Hardlink / `overlayfs` Lowerdir Corruption** | Writing through a hardlink mutates parent; committing into a live `lowerdir` triggers Linux `overlayfs` UB | `OS-I3`: Writable hardlinks banned; immutable base generations (`G_n -> G_{n+1}`); barrier rollback/destroy kills tasks and drains broker work |
| **Shared-UID Spoofing & `memfd` Double-Fetch** | Two agents under one Unix UID forge each other's `Principal`, or mutate an unsealed `memfd` tensor after verification | `OS-I8`: Pre-bound authenticated `socketpair` per `task.spawn`; mandatory `F_SEAL_WRITE|F_SEAL_SHRINK|F_SEAL_GROW|F_SEAL_SEAL` check on immutable `memfd` tensors |
| **Self-Graduating Calibrator & Training Poisoning** | Caller submits fake confidence/outcomes, or prompt-injected trajectories enter SFT/DPO harvest | `OS-I5`/`OS-I9`: Daemon-derived confidence; disjoint-lineage adjudicators + 5–10% randomized fast-path audits; `OS-I9` taint-gated harvest + ACL-checked artifacts + tenant-partitioned KV cache |
| **Daemon Crash / Budget Refresh** | Crashing `axond` leaks mounts/GPU contexts and resets unexpired budgets | `OS-I7`: Layer-0 WAL persists mounts, leases, and budget high-water marks; startup reconciles orphans (`cgroup.kill` + `umount`) without resetting unexpired budgets |

---

## 5. Phased Delivery Plan (Grounded, Independently Shippable)

### Phase 1 — `axond` v0.1 (Linux-Hosted AI/RSI Hypervisor Inside `crates/axon-os`)
**Goal:** Replace bash/Python glue and prose safety rules on this host with one capability-gated daemon (`crates/axon-os` extended with `axond`) enforcing the full Phase 1 sandbox baseline.
1. **`task.*` + Authenticated Sessions:** `axond` spawns workers with pre-bound `AF_UNIX` `socketpair`, `PR_SET_NO_NEW_PRIVS`, `seccomp-bpf`, `Landlock`, private `/dev`, empty `netns`, `pidns`/`ipcns`, and `cgroup v2` resource ceilings.
2. **`world.*` Immutable-Generation CoW:** Unprivileged `userns+mntns` `overlayfs` (or `FICLONE` reflink) over immutable base generations (`G_n`), strictly per-world `CARGO_TARGET_DIR`, barrier `rollback`/`destroy`, and Layer-0 WAL orphan recovery.
3. **`silicon.*` Per-Slice GPU Broker:** Unprivileged `gpu0-broker` isolating `GPU 0` from `GPU 1` (`cere-t4.service`), sealed `memfd` tensor check, plus `silicon.verify`/`silicon.repair` backed by `axon-metal`.
4. **`promote.*` + `ledger.*` Atomic CAS Gate:** Slot-owned Layer-0 policy floors, trusted-base read-only harness, sealed `SnapshotId`, single-use `PromotionReceipt`, per-lineage attempt budget, and WAL-coupled `axon-audit` ledger + `SuperoptKnowledgeBase` auto-indexing.
5. **Exit Gate:** `examples/asi/rsi_control_plane.ax` runs a complete RSI wave (`world.fork → task.spawn → world.seal → promote.evaluate → promote.activate` or `world.rollback`) purely over `axond` RPC with zero bash wrappers, verified negative test proving worker cannot reach `GPU 1` or mutate frozen baselines, and verified crash-recovery test preserving budgets.

### Phase 2 — `model.*` & `route.*` Native Integration (v0.2)
1. Wrap Cere behind `model.*` with `(security_domain, lineage_root, taint_label, model_revision)` KV-prefix partitioning.
2. Wire `ModelGraphShadowRouter` (`crates/axon-metal/src/model_graph.rs`) into `model.shadow_attach` behind a dedicated `shadow_observe` grant with taint-labeled mirroring.
3. Wire `route.decide` (daemon-derived confidence + Wave S3 temperature scaling) + 5–10% randomized fast-path audits + disjoint-lineage adjudicators.
4. **Exit Gate:** Real served auxiliary checkpoint (`axon-small-reviewer` / router) promoted via `model.shadow_attach` (`WrongAcc == 0`, ABBA ≤ baseline) with automatic drift rollback and unbiased fast-path audit telemetry verified.

### Phase 3 — MicroVM & Inverted VFIO Driver-Domain Isolation (`R26` Convergence, v0.5)
- Move untrusted Layer-4 `task.*` workers inside attested Firecracker microVMs (`crates/axon-vm`, `axtcb1:` attestation) communicating with `axond` over `vsock`.
- **Inverted Driver-Domain GPU Isolation (Qubes/seL4 Pattern):** To eliminate the Linux shared-driver GPU reset blast radius without rewriting NVIDIA/AMD drivers, demote stripped Linux GPU drivers into **disjoint single-GPU VFIO driver VMs** (one ~15 MB Linux driver VM owns `GPU 0` via IOMMU/VFIO; a separate one owns `GPU 1`), so a fatal `GPU 0` driver hang physically cannot touch `GPU 1`.
- *(Explicit hardware constraint: Firecracker does not support direct PCIe/GPU passthrough; Firecracker worlds dispatch GPU work over `vsock` to the per-GPU VFIO driver VMs, while Cloud Hypervisor / KVM VFIO hosts the driver domains themselves.)*

### Phase 4 — Immutable Bootable Axon OS ISO & Selective Bare-Metal Convergence (v1.0)
- Ship an **A/B-upgradable immutable bootable Axon OS image** (Ubuntu hardware/app parity, stripped kernel + `sched_ext` + `io_uring` + Btrfs reflinks + system-wide `axon-polyglot`/`axon-metal` acceleration + `axond`), while selectively implementing direct bare-metal user-mode queues (`R36`/`R37`) only on target AI accelerators and constrained edge hardware.

### Explicit Non-Goals (Permanent)
- **Not a legacy driver rewrite:** We never burn years rewriting Wi-Fi, USB, ACPI, NVMe, or closed NVIDIA/AMD GPU drivers from scratch—Linux stays strictly as the driver chassis / VFIO driver jail.
- **Not an AIR-only source repository:** Concise human-readable source (`.ax`, `.rs`, `.py`) stays the Git source of truth; IR (`PolyIR`, `MetalModule`, `ModelGraph`) remains strictly an internal Layer-1/2/3 substrate.
- **Not a rewrite of Cere's paged-attention scheduler:** Cere plugs cleanly *under* `model.*` as a managed serving backend.

---

## 6. Resolved Council Decisions (Q1–Q3)

| Decision | Council-Hardened Resolution (v0.2) |
|---|---|
| **Q1. `axond` Wire & Auth Protocol** | Pre-bound per-task authenticated `AF_UNIX` `socketpair` carrying length-prefixed JSON-RPC (`axon.os.rpc/1`) + **`F_SEAL_*`-verified `memfd`** descriptors for zero-copy `silicon.*`/`model.*` tensors (never relying on shared Unix UID `SO_PEERCRED`). |
| **Q2. `world.fork` Linux CoW Backend** | **Immutable base generations (`G_n`)** with `overlayfs` inside unprivileged `userns+mntns` (depth-capped flattened `lowerdir`) or `FICLONE` reflinks; atomic CAS promotes to `G_{n+1}` without mutating live sibling lowerdirs. **Writable hardlinks permanently banned.** |
| **Q3. `axond` Crate Location** | Extend `crates/axon-os` (new `axond` binary + `world`/`broker`/`promote` modules) reusing `grant.rs`, `gate.rs`, `killchan.rs`, `ledger.rs`, `replay.rs`, `approval.rs`, and `coalition.rs` directly, while keeping GPU execution strictly out-of-process in per-slice brokers. |

---

## Appendix A — v0.1 → v0.2 Review Council Changelog

| # | Consensus Finding (Reviewers) | v0.2 Spec Delta |
|---|---|---|
| 1 | `*_VISIBLE_DEVICES` unenforceable; multiplexed `/dev/kfd` & shared NVIDIA driver; stock Linux lacks `compute_pct` (Neon, Astra, Fable — **3/3**) | Moved GPU execution to unprivileged per-slice broker processes (`BPF_CGROUP_DEVICE`, private `/dev`, `memory.max`, empty `netns`); whole-device `exclusive` slices only; documented shared-driver reset residual risk |
| 2 | Eval→Mutate→Commit TOCTOU, caller-supplied policy specs, self-graded candidate harness, receipt replay, ABBA p-hacking (Neon, Astra, Fable — **3/3**) | `promote.evaluate` takes immutable `SnapshotId`; slot-owned Layer-0 minimum policy; read-only trusted-base harness; isolated per-leg ABBA; single-use CAS `PromotionReceipt` + per-lineage attempt budget; unified `promote.activate` |
| 3 | Writable hardlink fallback breaks `OS-I3`; mutating `overlayfs` `lowerdir` under live siblings is UB; open processes survive rollback (Neon, Astra, Fable — **3/3**) | Permanently banned hardlink fallback; immutable base generations (`G_n -> G_{n+1}`); barrier semantics on `rollback`/`destroy`; per-world `CARGO_TARGET_DIR` |
| 4 | Unauthenticated "implicit `Principal`" (`SO_PEERCRED` shared UID), missing `task.*` lifecycle, unsealed `memfd` double-fetch, missing Phase 1 POSIX sandbox, Firecracker GPU passthrough gap (Neon, Astra, Fable — **3/3**) | Added 7th family `task.*` with pre-bound `socketpair` sessions + Phase 1 `seccomp-bpf`/`Landlock`/`no_new_privs` baseline; mandatory `F_GET_SEALS` check on `memfd`; Firecracker vsock GPU broker note |
| 5 | Caller-supplied `confidence`/`outcomes` self-graduation, fast-path selection bias, global AUC masking (Neon, Astra, Fable — **3/3**) | Daemon-derived confidence/novelty; disjoint-lineage adjudicators + injected canaries; per-`(model_rev, task_class, epoch)` conservative bounds + 5–10% randomized fast-path audits |
| 6 | Cross-tenant KV-cache side channels, digest-as-ACL bug, taint laundering into SFT/DPO harvest (Neon, Astra, Fable — **3/3**) | Added `OS-I9`: tenant/taint-partitioned `model.kv_pin`, ACL-enforced `ledger.get_artifact`, dedicated `shadow_observe` grant, taint-gated `ledger.harvest_dataset`, daemon-only authoritative ledger schemas |
| 7 | Daemon crash/restart leaks mounts & resets budgets; nondeterministic GPU/LLM cannot claim exact replay (Neon, Astra — **2/3**) | Added Layer-0 WAL crash reconciliation (preserving unexpired budgets) and explicit 3-tier replay classification (`DeterministicReexec` / `RecordedPlayback` / `AuditOnly`) |
