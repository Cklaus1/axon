# Deep Analysis: Anthropic Rattle vs. Axon (`.ax` + `@metal` + `axond`) & Concrete Borrowing Blueprint

**Date:** 2026-12-19  
**Primary Sources Analyzed:** `anthropics/rattle` (`README.md`, `rattle/README.md`, `rattle/docs/THREAT_MODEL.md`, `rattle/compiler/backend/refinement/README.md`, `rattle/examples/zlib/README.md`, `skills/rattle/SKILL.md`, `rattle/tests/programs/{vec,cat,counter,cp}`), Meta FAIR **COCONUT** / **Muse** (Neuralese), and the live Axon codebase (`crates/axon-core`, `crates/axon-metal`, `crates/axon-polyglot`, `crates/axon-os`).

---

## 1. Executive Summary

Anthropic's **Rattle** (Apache-2.0 research preview, Dec 2026) and **Axon** share the same core premise—**when AI writes the majority of systems code, human code review and unit tests no longer scale; mathematical & mechanical verification must move inside the compiler**—but they solve complementary halves of the problem:

- **Rattle's Moat:** End-to-end formal verification of Rust-like systems code (`requires` / `ensures` / `#[total]`) carried down to **x86-64 machine bytes** (`IsCompiledFrom`) via **AnTT** (a parallel Cartesian cubical proof assistant) and **`x86-model`**, achieving **1.5× `libdeflate`** on verified AVX-512 `zlib` with zero runtime bounds checks.
- **Rattle's Measured Costs & Gaps (from `anthropics/rattle`):**
  - **Heavy Proof Tax:** Real programs require **3.6×–16.2× lines (4.8×–27.1× bytes)** of handwritten `.antt` specs/proofs alongside `.rt` source (`vec`: 125 lines `.rt` vs. 2,021 lines `.antt`; `cp`: 178 vs. 2,388; `cat`: 50 vs. 352; `zlib`: 5,629 vs. 19,976).
  - **Bootstrap & Scope Limits:** 4–6 hours to bootstrap on 12 cores / 32 GiB RAM; **x86-64 Linux only** (no GPU ISA, no ARM, no WASM); unmaintained & unaudited research preview.
  - **Explicitly Unsolved in Rattle's Own `README.md` Open Questions — Already Solved in Axon:**
    1. *Effects unification* → Axon algebraic effect rows.
    2. *Contract legibility without a separate proof language* → Axon surface `where` / `@[verify]` / `requires` / `ensures`.
    3. *Stack/heap abort freedom & resource bounds* → Axon Metal V7 fixed frames + Axon OS `@[contained]` budgets & `cgroups v2`.
    4. *Constant-time / timing side channels* → Axon Metal **V15 `@constant_time`**.
    5. *Multi-target & GPU kernels* → Axon Metal **`x86_64` + `gfx1151` + `sm_120`** + `axon-wasm` Browser Pod.
    6. *Beyond a single userspace process* → Axon OS (`axond`, `OS-I1..I9`, CoW Worlds, Firecracker MicroVMs, GPU-0 ⊥ GPU-1 isolation, OmniSurface).

---

## 2. Empirical Proof-to-Code Footprint Measured Directly From `anthropics/rattle`

| Rattle Program | `.rt` Source Lines | `.rt` Bytes | `.antt` Spec+Proof Lines | `.antt` Bytes | Proof/Code Line Ratio | Proof/Code Byte Ratio |
|---|---:|---:|---:|---:|---:|---:|
| `tests/programs/vec` | 125 | 3,845 | 2,021 | 104,117 | **16.2×** | **27.1×** |
| `tests/programs/cp` | 178 | 5,545 | 2,388 | 111,652 | **13.4×** | **20.1×** |
| `tests/programs/cat` (base) | 50 | 1,347 | 352 | 16,556 | **7.0×** | **12.3×** |
| `tests/programs/counter` | 209 | 6,437 | 1,087 | 56,441 | **5.2×** | **8.8×** |
| `examples/zlib` (3 variants + AVX-512) | 5,629 | 190,603 | 19,976 | 908,152 | **3.55×** | **4.76×** |

**Key Takeaway:** Requiring LLMs (especially fast local models like `micode`) to author 5×–27× more handwritten cubical proof code than implementation code destroys RSI velocity. Axon's design target is **< 1.25× contract overhead** via automated SMT discharge + machine-byte translation validation + `FixHint`-driven 1-shot repair.

---

## 3. How Neuralese (Meta COCONUT / Muse), Rattle & Axon Fit Together

| Layer | Role | Technology | Strength / Risk |
|---|---|---|---|
| **1. Cognition (Latent Brain)** | Fast parallel hypothesis search & routing | **Neuralese** (Meta COCONUT / Muse continuous thought; Axon's own `axon-small-reviewer` latent decision head with `0` generated tokens in ~11 ms) | Huge latency & BFS planning gain, but **opaque/un-auditable** to humans. |
| **2. Verifiable Action Boundary** | Turns opaque latent proposals into safe, fast machine code | **Axon (`.ax` + `@metal`)** upgraded with **Rattle-grade contracts & down-to-bytes certificates** | Surface-readable, multi-silicon (`x86_64`, `gfx1151`, `sm_120`, WASM), automated SMT + `ByteProofCertificate` (`< 1 ms`), `WrongAcc == 0`. |
| **3. Runtime Containment** | Enforces OS/hardware boundaries even if proofs assume hardware/FFI | **Axon OS (`axond` + `OS-I1..I9` + KVM Worlds)** | Bounds stack/heap/GPU/network, tracks `TaintClass`, guarantees atomic CAS promotion & instant rollback. |

---

## 4. The 7 High-ROI Features to Borrow From Rattle Into Axon

| # | Feature Borrowed From Rattle | How Axon Adopts & Improves Upon It | Target Files | Status |
|---|---|---|---|---|
| **B1** | **Named `requires` / `ensures` Contracts + `#[total]` Totality Marker** | Add first-class named `ContractClause { Requires \| Ensures, name, expr }` + `is_total` to `MetalKernel` (in `axon-metal`) and surface `.ax` contract syntax, discharged automatically by BV64 SMT—no separate AnTT language required. | `crates/axon-metal/src/ir.rs`, `crates/axon-metal/src/byte_verify.rs`, `crates/axon-metal/src/smt.rs` | **Implementing Now (Wave R1)** |
| **B2** | **Proof-Discharged Bounds-Check Elision (`Vec::at` pattern)** | When a `requires` contract proves `idx < len` (or `offset + width <= slice_bytes`), mark the load/store as `bounds_proven_elided = true` so `emit.rs` omits runtime bounds traps with zero UB risk. | `crates/axon-metal/src/byte_verify.rs`, `crates/axon-metal/src/verify.rs` | **Implementing Now (Wave R1)** |
| **B3** | **"Down-to-the-Bytes" Machine-Code Verification (`IsCompiledFrom`)** | Add an independent **x86-64 Machine-Code Decoder & Translation Validator (`byte_verify.rs`)** that decodes the *actual emitted x86-64 bytes* from `emit.rs`, checks opcode allowlist, stack/callee-save balance, AVX `vzeroupper`-before-`ret` on raw bytes, bounded CFG for `#[total]`, and runs independent symbolic/concrete cross-check against the source `MetalModule` DAG, issuing a **`ByteProofCertificate` (`axon.metal.byte_proof/1`)** bound to `sha256(bytes)`. | `crates/axon-metal/src/byte_verify.rs`, `crates/axon-metal/src/lib.rs` | **Implementing Now (Wave R1)** |
| **B4** | **Explicit `VerdictAxioms` Manifest (`*.verdict.axioms`)** | Every `ByteProofCertificate` explicitly lists every FFI/hardware/environment assumption (`axioms_used`, `assumed_env`, `zero_axioms_pure`) and fails closed on unverified FFI or hidden `sorry`/unchecked escapes. | `crates/axon-metal/src/byte_verify.rs` | **Implementing Now (Wave R1)** |
| **B5** | **Adversarial Contract Vacuity / Mutation-Kill Check** *(from Rattle `SKILL.md` L222)* | Built-in `check_contract_non_vacuous()`: mutates the kernel output/predicate on purpose and asserts that the contract/validator **rejects** the broken body—preventing LLMs from gaming proofs with `ensures { true }` or wildcard traps. | `crates/axon-metal/src/byte_verify.rs`, `tools/langbench/langbench.py` | **Implementing Now (Wave R1 + R2)** |
| **B6** | **Reference-Spec "Twin" Pattern (`ensures { result == twin(args) }`)** | Formalize `refines_twin` linking a clean reference `.ax` interpreter/scalar spec to aggressively superoptimized AVX-512 / `gfx1151` / `sm_120` kernels verified by BV64 SMT + `ByteProofCertificate` + `WrongAcc == 0`. | `crates/axon-metal/src/byte_verify.rs`, `crates/axon-metal/src/evolve.rs` | **Implementing Now (Wave R1)** |
| **B7** | **Concise Agent Proof/Contract Skill + Exact Open-Goal `FixHint`s** | Pair Rattle's exact open-goal printout discipline (`skills/rattle/SKILL.md`) with Axon's structured JSON `FixHint`s (`InsertRequires`, `StrengthenEnsures`, `InsertVZeroUpper`, `ProveLoopMeasure`) so local models (`micode`) close obligations in 1 shot. | `crates/axon-metal/src/byte_verify.rs`, `docs/AXON_VERIFY_SKILL.md` | **Implementing Now (Wave R1)** |

### What We Deliberately Do **NOT** Borrow From Rattle
- **No separate handwritten proof language (`AnTT`) for everyday code:** 5×–27× byte proof tax kills small-model (`micode`) pass@1 and RSI velocity.
- **No 4–6 hour Bazel self-bootstrap loop:** Keep Axon's `< 1 ms` in-process zero-LLVM compilation & verification loop.
- **No stack-overflow vacuity loophole:** Unlike Rattle (where stack overflow trivially satisfies any contract), Axon Metal **V7** enforces bounded/known stack frames and Axon OS enforces hard `RLIMIT`/cgroup limits.
