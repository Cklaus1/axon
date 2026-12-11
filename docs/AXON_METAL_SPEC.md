# Axon Metal Specification (v0.4)

**An AI- & RSI-Native, Typed, Machine-Verifiable Hardware ISA Language**

*Status: Draft v0.4 — Grounded in `axon-polyglot` (`native_x86_64.rs`, `native_ssa.rs`, `native_magic_div.rs`, `native_elf64.rs`, `native_rdna35.rs`, `kfd_aql.rs`, `native_ptx.rs`), `axon-superopt` (`sass_ctrl_opt.rs`), and `axon-metal` (`verify.rs`, `layout.rs`, `machine.rs`, `schedule.rs`). v0.4 closes all remaining silicon-audit gaps: GFX11 `vm_vsrc` / `expcnt` / `RSRC1..3` rules, loop-exit `iter_tokens` & EBNF sync, `sm_100a` linear `tmem` ownership & SASS `.reuse` / `setmaxnreg` legality, `TilePtr` `CapBytes` & multi-word broadcast-exempt bank conflicts, `noalias` / cross-space alias table & `x86_64` caller-saved / `implicit_writes` protection, `V15` spill-zeroing / pointer-base / shuffle-lane / RSI-`declassify` lock, `V13` CTA aggregate register budget & `AddrSpace`/`@residency` separation, and `V11` post-write WC doorbell `sfence` ordering.*

---

## 1. Motivation & Design Thesis

Traditional assembly languages (x86 AT&T/Intel syntax, AMDGCN text asm, PTX/SASS disassembly) were designed in the 1970s–1990s for humans typing mnemonics line-by-line. For AI coding agents and Recursive Self-Improvement (RSI) loops, raw text assembly has five fatal flaws:

1. **Implicit mutable state everywhere:** Flags (`EFLAGS`/`VCC`/`EXEC`), implicit register pairs (`RDX:RAX` in `idiv`), and hardware scoreboards (`vmcnt`, `vscnt`, `lgkmcnt`, SASS barriers, `mbarrier`) are invisible in syntax and live only in thousand-page PDF manuals.
2. **Unstructured spaghetti control flow:** Arbitrary labels and jumps break dominance analysis, wavefront reconvergence (`EXEC` mask restoration), and ABI unwinding.
3. **Zero hazard typing:** Forgetting `s_waitcnt_vscnt`, `vzeroupper`, `fence.proxy.async`, a 16-byte `RSP` call alignment, or a SASS dependency barrier silently compiles into intermittent silicon corruption.
4. **Textual fragility for AI/RSI mutation:** Mutating assembly text wastes search budget on syntax errors, register clobbers, and ABI violations instead of exploring schedule and instruction-selection space.
5. **Disconnected semantics and encoding:** Assemblers encode bits, disassemblers print text, cost models guess latencies, and verifiers don't exist — so every target duplicates brittle logic.

**Axon Metal** replaces raw text assembly with a **typed, structured, resource-checked, dual-view hardware ISA tier (`@metal`)** built directly into Axon:

- **1-to-1 with real silicon instructions:** No hidden runtime, no LLVM, no `clang`, no `lld`, no ROCm/CUDA toolkit required on the compile/emit path.
- **Valid-by-construction for AI & RSI:** Every register class, async memory hazard, hardware fence, scheduling control word, residency/layout constraint, and ABI invariant is checked *statically* before a single machine byte is emitted.
- **Dual-view representation:** Concise Rust/Axon-like surface syntax for humans; canonical content-addressed typed SSA-DAG (`axon.metal.ir/1`) for direct in-memory mutation, e-graph rewriting, and RL/superopt search by AI agents.
- **Proof-carrying promotion:** Every `@metal` kernel can declare `refines = <reference_fn>`, binding it to static verification (`V1–V15`), formal SMT equivalence (when tractable) + parametric adversarial testing (`WrongAcc == 0`), and interleaved hardware ABBA timing before promotion.

---

## 2. Compilation & RSI Verification Pipeline

```text
  Axon / Python / TS / C         AI / RSI Agent (DAG / Schedule / E-Graph Mutator)
           │                                      │
           ▼                                      ▼
       PolyIR (High-Level) ──lowering──►  Axon Metal SSA-DAG (axon.metal.ir/1)
                                                  │
                                                  ▼
                                    Static Metal Verifier (V1–V15)
                          [Pre-Isel + Post-RegAlloc/Isel Hardware Invariants]
                                       │                    │
                                    REJECT                 PASS
                                (structured diag)           │
                               ┌───────────┬────────────────┼────────────────┐
                               ▼           ▼                ▼                ▼
                           x86_64       gfx1151          sm_120           sm_100a
                        (ELF64/JIT)  (RDNA3.5/KFD)  (Workstation BW)  (Datacenter BW)
                               └───────────┴────────────────┴────────────────┘
                                                            ▼
                                            Equivalence & Hardware Oracle
                                    [SMT Proved / Parametric Fuzz Tested + ABBA]
                                                            │
                                                            ▼
                                       Signed Receipt (`axon.metal.receipt/1`)
```

### 2.1 Strict 3-Layer Boundary (Preventing Spec Bloat)

To stay small, explicit, and formally verifiable while absorbing the strongest ideas across modern metal/kernel systems, Axon Metal enforces a strict 3-layer separation:

1. **Layer 1 — Core Language & Static Verifier Spec (this document, `V1–V15`):** Only statically checkable hardware invariants live here: typed register classes, structured control flow + SIMT uniformity, CFG-edge resource/FIFO tokens, **Vx-style residency/capability & static resource requirements (`V13`)**, **CuTe-style Layout Algebra (`V14`)**, **Jasmin-style post-isel `@constant_time` observable-trace rules (`V15`)**, and explicit `sched(...)` field legality (`V12`).
2. **Layer 2 — `std::metal` Standard Library (built on Layer 1, NOT core grammar):**
   - *ThunderKittens-style warp tiles* (`16×16` RDNA WMMA / `mma.sync` tiles, `128×256` `sm_100a` `tcgen05` TMEM tiles, warp-specialized producer/consumer `mbarrier` rings) are library types over `Layout<Shape, Stride, Swizzle>` + `token<mbar>`.
   - *TileLang-style convenience* (`alloc_shared`, `alloc_fragment`, opt-in thread-to-tile layout inference) is thin sugar / optional lowering pass over explicit `@residency` + `Layout`.
   - *User-mode queue wrappers (`std::metal::kfd`)* (`aql.reserve_slot`, `aql.write_payload`, `aql.publish_header`, `doorbell.ring`) are typed Layer-2 protocols built over Layer-1 `mmio(uc | wc)`, `fence`, and linear tokens (`V11`).
3. **Layer 3 — Compiler Backend, Schedule Lowering & RSI Engine (implementation, NOT trusted by Layer 1):**
   - *Exo-style decoupled `schedule` transforms* (§7.2) lower into explicit `axon.metal.ir/1` with precondition checks and are **always re-verified by `V1–V15`** (schedules are untrusted producers).
   - *Helion-style compile-time IR heuristics* live in `axon-metal-opt` (sub-millisecond tile/unroll prior before ABBA search).
   - *QBE / Cranelift ISLE-style instruction-selection tables* live in `axon-metal-isel`, compiling `MetalOpSpec` tables into sub-millisecond zero-LLVM Rust matchers.
   - *ABBA hardware timing & `WrongAcc == 0` promotion policy* (§10) is a Layer 3 oracle, never mixed into static verifier rules.

---

## 3. Target Profiles

Every `@metal` unit explicitly declares its target ISA profile. Axon Metal v0.4 defines four first-class silicon profiles (explicitly separating workstation Blackwell **`sm_120`** from datacenter Blackwell **`sm_100a`**):

| Target ID | Architecture | Execution Width | Primary Registers | Async Counters / Synchronization | Output Artifact |
|---|---|---|---|---|---|
| `x86_64` | System V AMD64 (`+avx2`, `+fma`, `+cmov`, optional `+avx512f`) | 1 scalar / 4×f64 / 8×f32 | `gp64` (16), `xmm`/`ymm`/`zmm` (16), `flags` | `fence(sfence/mfence)`, `avx_upper_dirty` CFG typestate | Raw JIT page / static ELF64 |
| `gfx1151` | AMD RDNA 3.5 (Strix Halo / Evo, Wave32) | 32-lane SIMT wavefront | `sgpr32`/`sgpr64` (106), `vgpr32`/`vgpr64` (256), `vcc`, `exec` | FIFO `token<vm>` (`vmcnt` 6b), `token<vs>` (`vscnt` 6b), `token<lds>`/`token<smem>` (`lgkmcnt` 6b), `expcnt`, `s_waitcnt_depctr` (`vm_vsrc`/`va_vdst`/`sa_sdst`) | 64B `amdhsa` desc (256B-aligned entry) + `.hsaco` / KFD blob |
| `sm_120` | NVIDIA Workstation Blackwell (RTX PRO 6000 / RTX 5090 — **no `tmem`/`tcgen05`**) | 32-lane warp | `r32`/`r64` (255), `ur32` (64), `pred` (7) | 6 SASS scoreboards `SB0..SB5` (`wr_bar`/`rd_bar`), TMA `token<mbar>`, `token<async_proxy>` | Direct PTX 8.7 / patched `.cubin` |
| `sm_100a` | NVIDIA Datacenter Blackwell (`+tcgen05`, `+tmem`) | 32-lane warp / 2-CTA MMA | `r32`/`r64`, `ur32`, `pred`, `tmem` | `SB0..SB5`, TMA `token<mbar>`, `token<async_proxy>`, `token<tmem_alloc>`, `tcgen05.commit` | Direct PTX 8.7+ / patched `.cubin` |

Targets are open-ended: adding `aarch64` (NEON/SVE2) or `gfx1201` (RDNA 4) requires only registering a new ISA Specification Table (§7), Machine File schema, and emitter.

---

## 4. Surface Syntax & Grammar (`@metal`)

### 4.1 Function / Kernel Header

```ebnf
MetalItem   ::= "@metal" "(" AttrList ")" ("fn" | "kernel") Ident
                "(" ParamList? ")" ("->" MetalType)? Block ;

AttrList    ::= Attr ("," Attr)* ;
Attr        ::= "target" "=" StringLit
              | "abi" "=" ("sysv64" | "amdhsa_wave32" | "ptx_kernel" | "sass_kernel")
              | "wave" "=" IntLit
              | "wg_size" "=" "[" IntLit "," IntLit "," IntLit "]"
              | "max_wg_size" "=" IntLit
              | "features" "=" "[" StringLit ("," StringLit)* "]"
              | "refines" "=" Ident
              | "fast_math" "=" BoolLit
              | "domain" "=" StringLit
              | "constant_time" "=" BoolLit
              | "machine" "=" StringLit
              | "vgpr_limit" "=" IntLit
              | "sgpr_limit" "=" IntLit
              | "no_frame" "=" BoolLit ;

Param       ::= Ident ":" ("noalias")? ("@residency" "(" ResidencySpec ")")? MetalType ("@" PinSpec)? ;
PinSpec     ::= "reg" "(" Ident ")"
              | "kernarg" "(" IntLit ")"
              | "stack" "(" IntLit ")" ;
```

### 4.2 Structured Statements & Expressions (Byte-Canonical Addressing)

Axon Metal forbids arbitrary `goto` spaghetti. All control flow is structured with explicit uniform vs. divergent constructs so dominance, register liveness, `EXEC` mask reconvergence, and CFG-edge resource tokens remain statically decidable:

```ebnf
Stmt        ::= "let" Pattern (":" MetalType)? ("@" PinSpec)? "=" Expr ";"
              | "mut" Ident ":" MetalType "=" Expr ";"
              | Ident "=" Expr ";"
              | "let" Ident "=" "store" "." AddrSpace ("." Order)? "<" Type ">" "(" Base "," ByteOff "," Val ")" ";"
              | "let" "(" Ident "," Ident ")" "=" "tmem.alloc" "<" Type ">" "(" IntLit ")" ";"
              | "tmem.dealloc" "(" Ident "," Ident ")" ";"
              | "await" "(" TokenList ")" ";"
              | "fence" "(" Scope "," Order ")" ";"
              | "fence.proxy" "(" ProxyKind ")" "(" TokenList ")" ";"
              | "barrier" "(" Scope ("," BarId "," Participants)? ")" ";"
              | "if" UniformCond Block ("else" Block)?               // Wave-uniform branch (incl. `disjoint_bytes(...)`)
              | "mask" "(" DivCond ")" Block ("else" Block)?         // SIMT EXEC/predicated block
              | "loop" "(" LoopInit? ";" UniformCond ";" LoopStep? ")"
                  ("iter_tokens" "(" TokenList ")" ("->" "(" TokenList ")")?)? Block
              | "while" "(" UniformCond ")" Block                    // Wave-uniform while loop
              | "while.mask" "(" DivCond ")" Block                   // Divergent EXEC-mask loop (s_and_saveexec / break mask)
              | "break" ("(" TokenList ")")? ";" | "continue" ("(" TokenList ")")? ";"
              | "return" Expr? ";"
              | "sched" "(" SchedAttrList ")" Stmt ;                 // Explicit schedule/stall metadata

Expr        ::= Literal
              | Ident
              | OpName ("<" TypeArgs ">")? "(" ArgList? ")"
              | "load" "." AddrSpace "." ("sync" | "async") "<" Type ">" "(" Base "," ByteOff ")"
              | "index" "<" ScalarType ">" "(" Expr ")"              // Sugar: widen_u64(i) * sizeof(T) -> byte offset
              | "disjoint_bytes" "(" Base "," Expr "," Base "," Expr ")" // Verifier-recognized V5 non-overlap predicate
              | "select" "(" Cond "," Expr "," Expr ")"              // Lowers to CMOVcc / v_cndmask / SEL
              | "declassify" "(" Expr ")"                            // Audited CT strip (locked out of RSI mutators)
              | "cast" "<" MetalType ">" "(" Expr ")" ;
```

**Canonical Offset Unit:** Every `load` and `store` takes a **byte displacement** (`ByteOff: u64` or proven non-overflowing `u32`). Element indexing uses explicit `index<T>(i)` (which widens `i` to `u64` before multiplying by `sizeof(T)`, preventing 32-bit wrap bugs at `gid >= 2^29` for `f64`).

---

## 5. Type System, Register Classes, Tokens, Layout Algebra & Constant-Time

### 5.1 Scalar & Vector Value Types

```text
ScalarType ::= u8 | i32 | u32 | i64 | u64 | f16 | bf16 | f32 | f64 | bool
             | ptr<AddrSpace, T, Layout?, CapBytes?>
VecType    ::= vec<N, ScalarType>        // e.g. vec<4, f64>, vec<8, f32>, vec<4, i64>
SecretType ::= secret<ScalarType | VecType | flags | pred>
```

### 5.2 Physical Register-Class Qualifiers & Uniformity

Every SSA value has a **register class** (explicit or inferred from the target's default class):

| Qualifier | Meaning | Targets |
|---|---|---|
| `gp<T>` | Scalar general-purpose integer/pointer register | `x86_64` (`rax..r15`), `sm_120`/`sm_100a` (`R0..R254`) |
| `xmm<T>` / `ymm<T>` / `zmm<T>` | 128 / 256 / 512-bit vector register | `x86_64` |
| `sgpr<T>` | Uniform wavefront scalar register (1 value per wave) | `gfx1151` (`s0..s105`), `sm_120`/`sm_100a` (`UR0..UR63`) |
| `vgpr<T>` | Per-lane vector register (32 lanes/wave) | `gfx1151` (`v0..v255`), `sm_120`/`sm_100a` (`R0..R254`) |
| `pred` / `flags` | Hardware predicate mask or condition code | `x86_64` (`EFLAGS`), `gfx1151` (`vcc_lo`/`exec_lo`), `sm_120`/`sm_100a` (`P0..P6`) |
| `tile<M, N, T>` | Matrix accelerator fragment (`mma.sync` reg fragment on `sm_120`, `WMMA` on `gfx1151`, `tcgen05` `tmem` on `sm_100a`) | `sm_120`, `sm_100a`, `gfx1151` |

**Target Register Legality (`V3`):**
- `vgpr<T>` → `sgpr<T>` demotion is a **compile error** unless performed via an explicit lane-reduction op (`readfirstlane`, `wave_reduce_add`, `ballot`).
- On `gfx1151`, `sgpr<T>` → `vgpr<T>` operand forwarding is **bounded by the RDNA 3.5 Constant Bus rule (`max_scalar_bus_reads <= 2` distinct SGPR/literal operands per VALU instruction; VOP2 `vsrc1` must be a VGPR)**; exceeding it requires explicit `v_mov_b32` materialization.
- Multi-word SGPR/VGPR tuples (`sgpr64`, `s_load` 128-bit descriptors) enforce target alignment (`align_regs: 2 | 4`, e.g., even-aligned `s[2k:2k+1]`).
- On `x86_64`, overlapping register slices (`rax`/`eax`/`al`, `xmmN`/`ymmN`/`zmmN`), implicit fixed-reg operands (`RAX:RDX` in `idiv`/`mul`, `RCX` in variable shifts), destructive two-address `InOut` tying, and live-range preservation of `MetalOpSpec.implicit_writes` (`EFLAGS`, `VCC`, `RDX:RAX`) are modeled and verified explicitly so no pass or RSI mutator can clobber live flags/implicit registers.

### 5.3 Hardware-Faithful Async Resource Tokens & CFG-Edge Tracking

Asynchronous operations return linear tokens tagged with **(hardware queue/mechanism, issue sequence or barrier ID)**:

| Token Kind | Target & Hardware Mechanism | Ordering Semantics |
|---|---|---|
| `token<vm, seq>` | `gfx1151` VMEM reads (`vmcnt`, 6-bit) | Monotonic FIFO per queue: `await(t)` lowers to `s_waitcnt vmcnt(N)` where `N = #{younger in-flight vm ops}` (clamped to counter width). |
| `token<vs, seq>` | `gfx1151` VMEM stores (`vscnt`, 6-bit) & `vm_vsrc` | Tracks store completion (`s_waitcnt_vscnt null, N`) and guards async source VGPRs until `s_waitcnt_depctr vm_vsrc(0)` or non-reuse; mandatory drain (`vscnt == 0`) before `barrier(wg)`, `release` fences, and `s_endpgm`. |
| `token<lds, seq>` / `token<smem>` | `gfx1151` LDS (`ds_*`) & SMEM (`s_load_*`) (`lgkmcnt`, 6-bit) | `lds` is FIFO when alone; `smem` is `ordered = false` — if both `smem` and `lds` tokens are live simultaneously, `await` forces `lgkmcnt(0)`. |
| `token<sb_wr(id)>` / `token<sb_rd(id)>` | `sm_120`/`sm_100a` SASS scoreboards `SB0..SB5` | Tracks destination RAW (`wr_bar`) and async source WAR (`rd_bar`) across physical registers on every CFG path. |
| `token<mbar(id, phase, tx_bytes)>` | `sm_120`/`sm_100a` TMA (`cp.async.bulk`) / warp-spec | Tracks `mbarrier` initialization, expected arrivals + transaction byte counts, and phase parity completion (separate from SASS `wait_mask`). |
| `token<async_proxy>` | `sm_120`/`sm_100a` generic ↔ async proxy | Consumed by `fence.proxy(async)` before generic writes become visible to TMA or TMA completions become visible to generic reads. |
| `token<tmem_alloc(cols)>` | `sm_100a` Tensor Memory lifecycle | Linear capability returned by `tmem.alloc` and consumed by `tmem.dealloc` before kernel exit (forbids TMEM leaks; rejected on `sm_120`). |
| `avx_upper_dirty` *(CFG typestate)* | `x86_64` YMM/ZMM upper state (`Clean \| Dirty`) | Modeled as a CFG dataflow lattice (not a single-use SSA token); emits `vzeroupper` before calls/returns **only when upper YMM lanes are dead** (preserving live `__m256` ABI arguments). |

**CFG-Edge Linearity & Divergence Rules (`V4–V6`):**
1. **No RAW / WAW hazard (`V4`):** Reading a pending destination or overwriting a register/destination with an unconsumed `wr_bar`/`vm`/`lds`/`mbar` token is a compile error. Overwriting a source register guarded by `rd_bar` before await is a compile error.
2. **No WAR / Cross-Space / Intra-Wave Aliasing (`V5`):** Issuing a `store` to a potentially aliasing space with unconsumed loads requires `await`, a proven `noalias` parameter contract (or dominating `if (disjoint_bytes(...))` guard), AND **intra-wave lane injectivity** (distinct active lanes write distinct addresses unless using atomics). Conservative cross-space alias table: on `gfx1151`, `flat` aliases `{global, lds, stack}`; on `x86_64`, escaped `stack` pointers alias `global`.
3. **Must-Equal CFG Joins & Loop Invariants (`V6`):**
   - At every control-flow join (`if`/`else` merge, `loop` header == back-edge, and every `break`/`continue`/`return`), the live token set and FIFO ordering MUST match. Pipelined loops declare explicit `iter_tokens(in_toks) -> (exit_toks)`: every `continue`/back-edge re-binds `in_toks`, while every `break`/loop-false edge yields `exit_toks` for epilogue drain.
   - `break`/`continue`/`return` MUST discharge or explicitly transfer all block-local tokens.
   - `if`, `while`, and `loop` require **wave-uniform** conditions (`sgpr`/uniform `pred`). Divergent conditions require `mask` or `while.mask` (lowered with saved `EXEC` + per-lane break mask); `break`/`continue`/`return` are forbidden inside `mask`, and scalar side-effects inside `mask` require `@wave_uniform_effect`.
   - `barrier(wg)` requires **workgroup-uniform** control flow (or explicit named split barrier `(bar_id, participant_count)` for `warp_specialize`).

### 5.4 Layout Algebra (CuTe-Inspired Tile & Swizzle Typing)

Shared memory (`smem`/`lds`), `sm_100a` Tensor Memory (`tmem`), and TMA/WMMA tiles carry an explicit compile-time **Layout Algebra** descriptor:

```text
LayoutType ::= Layout<Shape, Stride, Swizzle?>
Swizzle    ::= swizzle<B, M, S>              // Exact CuTe byte-offset bijection (requires |S| >= B, M >= log2(atom_bytes)):
                                             //   yyy = ((1 << B) - 1) << (M + S)
                                             //   swizzled = byte_off ^ ((byte_off & yyy) >> S)    (for S >= 0)
                                             //            = byte_off ^ ((byte_off & yyy) << (-S)) (for S < 0)
TilePtr    ::= ptr<AddrSpace, T, LayoutType, CapBytes?>
```

- **Algebraic composition:** `compose(L1, L2)`, `tile_divide(L, TileShape)`, and `coalesce(L)` evaluate completely at compile time; non-divisible `tile_divide` requires an explicit tail predicate. When `CapBytes` is attached (mandatory for statically allocated `lds`/`shared`/`tmem` tiles), `V14` proves `cosize(Layout) * sizeof(T) <= CapBytes`.
- **Phase-aware, multi-word, broadcast-exempt bank-conflict & opcode alignment verification (`V14`):**
  - Swizzles MUST satisfy `|S| >= B` and valid bit-shift bounds (`0 <= M + S` and `max(M, M + S) + B <= 63`) for guaranteed bijectivity so distinct logical writes never alias.
  - Alignment is **opcode-specific** (`vmovupd` requires 1B unaligned; `vmovapd` requires 32B; TMA requires 16B/128B swizzle atoms; `wmma`/`tcgen05` match ISA rules).
  - Bank-conflict claims are evaluated over a declared lane-to-coordinate mapping (`ThreadLayout`) and access width `W ∈ {4, 8, 16}` bytes **per hardware transaction phase** using `(lds_banks, bank_bytes, phase_lanes(W))` from the target Machine File. Each active lane expands across all `W / bank_bytes` consecutive words it touches, and conflicts count **distinct word addresses per bank** (`conflicts = max_b |{word : word % lds_banks == b}| - 1`), so identical word reads across lanes broadcast with 0 conflict.

### 5.5 Constant-Time Observable-Trace Typing (Jasmin-Inspired, Post-Isel Verified)

When a `@metal` item sets `constant_time = true`, sensitive inputs carry the zero-cost compile-time qualifier `secret<T>`. Under the declared observer model (control flow, active memory lanes, memory addresses, fault/termination traces, residual stack frames, and modeled variable-latency hardware ops), **Rule `V15`** enforces:

1. **Integer/Bit-Sliced Only & No `fast_math`:** Floating-point `secret<f16 | bf16 | f32 | f64>` is **forbidden**, and `constant_time = true` with `fast_math = true` is rejected fail-closed (prevents IEEE-754 subnormal microcode timing traps and non-constant-time algebraic rewrites).
2. **Full Taint Propagation & Spill Zeroing:** Secret taint propagates through ALU ops, `secret<flags>`/`secret<pred>`, CFG joins, **memory (store-to-load tainting of memory cells and stack spills)**, and interprocedural call summaries. Every stack spill slot touched by a `secret<T>` MUST be explicitly zeroed before function exit.
3. **Opcode Whitelist (`ct_safe`) & RSI `declassify` Lock:** Only `MetalOpSpec` instructions marked `ct_safe = true` may accept `secret` operands (`idiv`, unknown-latency ops, and SASS `.reuse` hints on secret operands are rejected fail-closed). `declassify(x)` is **locked out of the RSI mutator vocabulary** and accepted by `V15` only at sites explicitly mirrored in the audited `refines` specification.
4. **Zero Secret Control, Address, or Lane-Index Flow:** No `secret<T>` may appear in any `if`/`while`/`loop`/`mask`/`while.mask` condition, memory **base pointer or offset**, GPU warp-shuffle/permute lane index (`shfl.sync`, `ds_permute`, `v_permlanex16`), or non-warp-uniform GPU coalescing address.
5. **Post-Isel Re-Verification:** `V15` runs **both pre-isel and post-isel/regalloc** to guarantee `select` actually lowered to branchless `CMOVcc`/`v_cndmask`/`SEL` and no spill/reload dropped taint or skipped zeroization.

---

## 6. Memory Model, Hardware Queues & Static-vs-Runtime Admission

### 6.1 Address Spaces, Ordering & Target Cache Lowering Table

- **Address Spaces (in-kernel hardware instruction spaces):** `global`, `flat` (`gfx1151`), `lds` (RDNA) / `shared` (SASS), `tmem` (`sm_100a` only), `stack`, `kernarg` (read-only uniform, 8-byte aligned), `mmio(uc | wc)` (volatile, never reordered or CSE'd; explicit uncacheable vs. write-combining attribute).
- **Memory Orders:** `relaxed`, `acquire`, `release`, `acq_rel`, `seq_cst`.
- **Scopes:** `lane`, `wave`, `wg`, `device`, `system`.

Because `s_waitcnt` / SASS `wait_mask` only wait for local queue/register completion and do **not** provide cross-agent cache coherency, every legal `(Target, AddrSpace, Order, Scope)` tuple lowers deterministically via the Target Memory-Model Table (unsupported tuples are rejected fail-closed):

| Target | `(AddrSpace, Order, Scope)` | Required Hardware Lowering |
|---|---|---|
| `gfx1151` | `(global, release, wg\|device\|system)` | `s_waitcnt_vscnt null, 0` + `GLC`/`SLC`/`DLC` store modifiers + GL0/GL2 writeback (`buffer_gl0_inv` / `s_dcache_inv` for SMEM coherency) |
| `gfx1151` | `(global, acquire, device\|system)` | `GLC`/`DLC` bypass load + `s_waitcnt vmcnt(0)` + GL0/K$ invalidation before subsequent reads |
| `sm_120`/`sm_100a` | `(global, release\|acquire, cta\|gpu\|sys)` | `.strong.cta`/`.gpu`/`.sys` PTX/SASS qualifiers + `MEMBAR`/`ERRBAR` (+ `fence.proxy.async` for TMA) |
| `x86_64` | `(global, release\|acquire, system)` | TSO store/load ordering (`mfence`/`lock` for `seq_cst`; `sfence` required for WC MMIO/ring mappings) |

### 6.2 User-Mode Hardware Queue Protocols (`std::metal::kfd`, Verified by `V11`)

To support zero-ROCm / zero-CUDA user-mode dispatch (matching [kfd_aql.rs](file:///home/cklaus/projects/axon/crates/axon-polyglot/src/kfd_aql.rs)), `std::metal::kfd` (Layer 2) builds typed queue dispatch over Layer-1 `mmio(uc | wc)`, `fence`, and linear **(queue, reserved ticket)** capabilities checked by `V11`:

- `aql.reserve_slot(queue) -> (slot, ticket, token<aql_slot(queue, ticket)>)` — atomically checks `wptr - atomic_load_acq(rptr) < capacity` so wraparound can never overwrite an in-flight packet.
- `aql.write_payload(queue, slot, pkt_body, tok_slot) -> token<aql_body(queue, ticket)>` — writes packet body while `header == INVALID`.
- `aql.publish_header(queue, slot, hdr_and_setup_u32, tok_body) -> token<aql_pub(queue, ticket)>` — performs an **atomic 32-bit `Release` store** (`system` scope) of `header | (setup << 16)` (preventing `setup` vs `header` race).
- `doorbell.ring(queue, new_wptr_u64, tok_pub)` — consumes `tok_pub`, updates the memory-resident `wptr` with `Release` (emitting `_mm_sfence()` **before** the doorbell store if the ring/wptr mapping is `wc`), writes the 64-bit `mmio` doorbell value per the queue ABI (e.g., `new_wptr` on GFX11 MES), and emits `_mm_sfence()` **after** the doorbell store whenever the doorbell MMIO mapping is `wc` (flushing the write-combining buffer immediately).

### 6.3 Typed Residency, Machine File & Static-vs-Runtime Admission (`V13`)

Axon Metal strictly separates **in-kernel `AddrSpace`** (§6.1) from **host/topology `@residency`**, and separates **compile-time static requirements** from **runtime dispatch admission**:

- **Residency Qualifiers (`@residency` — backing memory domains only):** `cpu_dram`, `gpu_vram(node)`, `gpu_gtt(node, coherent | uncached)` (in-kernel scratchpads `lds`/`shared`/`tmem` belong strictly to `AddrSpace`, not `@residency`). Cross-domain dereference (e.g., dereferencing `gpu_vram` inside `x86_64`) is a compile error.
- **Explicit Placement & Transfers:** `spawn on(node) { ... }`, discrete DMA `transfer<Dst>(buf) -> token<dma>`, and zero-copy `view_coherent<Dst>(buf)` (legal only when the target Machine File declares `zero_copy: true` between domains).
- **Declarative Machine File (`axon.metal.machine/1`):** Declares ISA capabilities (`features`), per-wave and **per-CTA/SIMD aggregate register file limits** (`max_vgpr_per_wave`, `vgpr_granule`, `max_regs_per_cta`, `waves_per_simd`), LDS/SMEM bank geometry (`lds_banks`, `bank_bytes`, `phase_lanes`), memory-type attributes (`ring_memtype`, `doorbell_memtype`: `wb | uc | wc`), and KFD CWSR/driver backing requirements:

```json
{
  "schema": "axon.metal.machine/1",
  "node": "evo_strix_halo_gfx1151",
  "isa": "gfx1151",
  "features": ["wave32", "wmma_f16", "uma_coherent_gtt"],
  "wave_size": 32,
  "max_vgpr_per_wave": 256,
  "vgpr_granule": 8,
  "max_sgpr_per_wave": 106,
  "max_regs_per_cta": 49152,
  "waves_per_simd": 16,
  "lds_bytes_per_wg": 65536,
  "lds_banks": 32,
  "bank_bytes": 4,
  "ring_memtype": "wc",
  "doorbell_memtype": "wc",
  "kfd_cwsr_bytes": 19185664,
  "kfd_ctl_stack_bytes": 16384,
  "kfd_debug_bytes": 24576,
  "interconnects": [{"from": "cpu_dram", "to": "gpu_gtt", "zero_copy": true}]
}
```

- **Compile-Time (`V13`) vs. Runtime Dispatch Admission:**
  - `V13` compiles exact rounded register, CTA aggregate register (`ceil_granule(regs) * waves_per_wg * wave_size <= max_regs_per_cta`, including `setmaxnreg` producer/consumer sums for `warp_specialize`), `lds`/`smem`/`tmem`, and required ISA feature metadata into the artifact and rejects static violations against the Machine File (e.g., `tmem` on `sm_120`).
  - **Runtime Dispatch Admission** verifies the live target node/ISA, launch grid/workgroup shape, dynamic shared memory, live BO mappings/permissions/coherence (including KFD GTT `wptr` & 2×-aliased `AQL_QUEUE_MEM` backing and CWSR sizes), and retains buffer lifetimes through completion. A Machine File is never confused with a live allocation receipt.

---

## 7. Unified ISA Specification Table & Untrusted Schedule Directives

### 7.1 `MetalOpSpec` (Single Source of Truth)

Every target instruction is defined **once** as a declarative Rust/JSON record used by the ISLE encoder, disassembler, static verifier, SMT exporter, and RSI mutator:

```rust
pub struct MetalOpSpec {
    pub target: TargetArch,
    pub mnemonic: &'static str,              // e.g. "v_fma_f64", "vfmadd231pd", "FFMA"
    pub operands: &'static [OperandSpec],    // class, width, align_regs (1|2|4), role (Def/Use/InOut)
    pub max_scalar_bus_reads: u8,            // e.g. 2 on gfx1151 VALU
    pub implicit_reads: &'static [HwState],  // e.g. [ExecLo] or [Flags]
    pub implicit_writes: &'static [HwState], // e.g. [Flags] or [Rdx]
    pub hazard_kind: Option<TokenKind>,      // e.g. Some(TokenKind::Vm | TokenKind::Vs | TokenKind::SbWr)
    pub ct_safe: bool,                       // Legal for secret<T> operands under V15
    pub latency_cycles: u8,
    pub throughput_per_cycle: f32,
    pub encoding: EncodingRule,              // Bit-exact field packer (VEX3, VOP3, SASS 128b)
    pub smt_semantics: Option<BvSemantics>,  // Exact bit-vector / IEEE-754 transfer function
}
```

### 7.2 Microarchitectural `sched(...)` Metadata vs. Layer-3 `schedule` Directives

- **Instruction-level `sched(...)` (Layer 1 checked by `V12`):** Exposes fixed-latency stall counts, `yield_hint`, `.reuse`, and scoreboard slot assignments (`wr_bar`, `rd_bar`, `wait_mask`) for static verification.
- **Exo-style `schedule { ... }` blocks (Layer 3 lowering — untrusted):** High-level transforms (`tile`, `stage_mem`, `double_buffer`, `unroll(dual_accum = true)`, `warp_specialize`) live in Layer 3 and MUST declare explicit preconditions checked before lowering:
  - `tile(k, T)`: requires exact divisibility or emits a checked tail loop.
  - `stage_mem` / `double_buffer`: requires proven WAR/aliasing freedom and synchronization before buffer reuse.
  - `unroll(..., dual_accum = true)` on FP reductions: requires `fast_math = true` + `@domain(...)` (because FP addition is non-associative).
  - `warp_specialize`: lowers to explicit `token<mbar>` producer/consumer rings and split barriers.
  - Every lowered IR output is **always re-verified from scratch by `V1–V15`** and gated by §10.

---

## 8. Canonical AI / RSI Representation (`axon.metal.ir/1`)

Humans author `.axon` files using `@metal` syntax; AI and RSI agents operate directly on the canonical **typed SSA-DAG JSON/binary schema** (`axon.metal.ir/1`) with explicit block arguments for loop-carried values and tokens:

```json
{
  "schema": "axon.metal.ir/1",
  "name": "evo_daxpy_metal",
  "target": "gfx1151",
  "abi": "amdhsa_wave32",
  "refines": "evo_daxpy",
  "params": [
    {"id": "p0", "name": "x", "type": "ptr<global,f64>", "class": "sgpr64", "kernarg_off": 0},
    {"id": "p1", "name": "y", "type": "ptr<global,f64>", "class": "sgpr64", "kernarg_off": 8},
    {"id": "p2", "name": "a", "type": "f64",             "class": "sgpr64", "kernarg_off": 16},
    {"id": "p3", "name": "n", "type": "u64",             "class": "sgpr64", "kernarg_off": 24}
  ],
  "nodes": [
    {"id": "v1", "op": "gfx.gid_x_u64", "type": "u64", "class": "vgpr64"},
    {"id": "m0", "op": "mask.lt", "lhs": "v1", "rhs": "p3", "body": [
      {"id": "v4", "op": "shl", "type": "u64", "class": "vgpr64", "args": ["v1", 3]},
      {"id": "l0", "op": "load.global.async", "type": "f64", "class": "vgpr64", "args": ["p0", "v4"], "token": "t0:vm#0"},
      {"id": "l1", "op": "load.global.async", "type": "f64", "class": "vgpr64", "args": ["p1", "v4"], "token": "t1:vm#1"},
      {"id": "w0", "op": "await", "tokens": ["t0:vm#0", "t1:vm#1"]},
      {"id": "f0", "op": "fma", "type": "f64", "class": "vgpr64", "args": ["p2", "l0", "l1"]},
      {"id": "s0", "op": "store.global", "type": "f64", "args": ["p1", "v4", "f0"], "token": "t2:vs#0"},
      {"id": "w1", "op": "await", "tokens": ["t2:vs#0"]}
    ]}
  ],
  "dag_sha256": "<deterministic-canonical-hash>"
}
```

---

## 9. Static Verifier Rules (Fail-Closed Invariants `V1–V15`)

Every `@metal` module MUST pass all 15 static checks (pre-isel and post-regalloc/isel where applicable); any failure returns a structured diagnostic `(rule_id, node_id, message)` feeding directly back into the RSI repair loop. **No runtime checks exist inside `V1–V15`.**

| Rule | Static Check |
|---|---|
| **V1** | **SSA Dominance & Block-Arg Well-Formedness:** Every value use is strictly dominated by its definition in structured regions; block arguments match across all incoming edges. |
| **V2** | **Type, Width & Byte-Offset Exactness:** No implicit int/float bit-punning or mixed-width arithmetic; all `load`/`store` offsets are explicit byte displacements (widened or proven non-overflowing). |
| **V3** | **Register-Class, Bus, Tuple & Implicit-State Legality:** Operand physical classes, fixed-reg clobbers, destructive `InOut` ties, and live ranges of `implicit_writes` (`EFLAGS`, `VCC`, `RDX:RAX`) match `MetalOpSpec`; no illegal `vgpr -> sgpr` demotion; `gfx1151` `max_scalar_bus_reads <= 2` and SGPR tuple alignment (`2`/`4`); pinned `@reg` bindings never alias overlapping live ranges or sub-registers. |
| **V4** | **Async Resource & FIFO Counter Soundness:** No pending RAW/WAW/WAR register hazard (`vm`, `vs`/`vm_vsrc`, `lds`, `smem`, `sb_wr`, `sb_rd`, `mbar`, `async_proxy`, `tmem_alloc`); `gfx1151` partial `vmcnt(N)`/`lgkmcnt(N)` lowers strictly via FIFO issue depth, forcing `lgkmcnt(0)` when SMEM and LDS are both live. |
| **V5** | **Memory Alias, Cache Scope & Lane-Injectivity Soundness:** Stores with pending loads in potentially aliasing spaces (`flat` aliases `global|lds|stack`; escaped `stack` aliases `global`) require `await` or proven `noalias` / dominating `disjoint_bytes(...)` guard + intra-wave lane injectivity; `(AddrSpace, Order, Scope)` tuples must have a legal lowering in the Target Memory-Model Table (§6.1). |
| **V6** | **CFG-Edge Token, Divergence & Barrier Hygiene:** Identical live token sets at every merge/back-edge (`iter_tokens(in) -> (exit)` for pipelined loops); `break`/`continue`/`return` discharge or transfer block-local tokens; `if`/`while`/`loop` require wave-uniform conditions; divergent control uses `mask`/`while.mask` (no `break`/`continue`/`return` inside `mask`; scalar side-effects require `@wave_uniform_effect`); `barrier(wg)` requires WG-uniform control or typed split-barrier `(bar_id, count)`. |
| **V7** | **System V AMD64 ABI (`x86_64`):** `(rsp + 8) % 16 == 0` on function entry; 16-byte `RSP` alignment at every `call` (`no_frame = true` forbids `call` unless `RSP` adjusted by `8 mod 16`); callee-saved GP regs (`RBX, RBP, R12–R15`), `DF = 0`, and MXCSR/x87 CW preserved on all exits; caller-saved clobbers (`RAX, RCX, RDX, RSI, RDI, R8–R11, XMM/YMM/ZMM, k0–k7`) modeled across `call`; no red-zone value live across a `call`. |
| **V8** | **AVX/SSE Upper-State Typestate (`x86_64`):** Tracks `avx_upper_dirty ∈ {Clean, Dirty}` across CFG edges; emits `vzeroupper` before calls/returns when `Dirty` **and** upper YMM lanes are dead (forbids clobbering live `__m256` ABI arguments/returns). |
| **V9** | **Non-Trapping Speculation:** `select` (`CMOVcc`) and hoisted expressions contain no calls, unchecked loads, or trapping integer divisions (requires proving `divisor != 0` **and** `(dividend != INT_MIN || divisor != -1)` for signed `idiv`). |
| **V10** | **RDNA 3.5 Hardware Contract (`gfx1151`):** `(desc_va + kernel_code_entry_byte_offset) % 256 == 0`; Wave32 VGPRs rounded to 8-VGPR granule within limits (`RSRC1.SGPRS == 0`, `RSRC1/2/3` consistent with `@kernarg`/`wg_id_*`); `s_waitcnt_depctr` inserted for `EXEC`/VALU→SALU/`vm_vsrc` hazards; all outstanding `vmcnt`/`vscnt`/`lgkmcnt`/`expcnt` drained before `s_endpgm`; mandatory post-`s_endpgm` `s_code_end` I-cache prefetch padding. |
| **V11** | **User-Mode Queue Ordering Contract:** Strict linear chain `aql.reserve_slot -> aql.write_payload -> aql.publish_header (atomic 32-bit Release) -> doorbell.ring (64-bit wptr + pre-doorbell sfence iff ring_memtype == wc + post-doorbell sfence iff doorbell_memtype == wc)` for each `(queue, ticket)` capability. |
| **V12** | **Static Blackwell SASS & Async Scoreboard Safety (`sm_120`, `sm_100a`):** Purely static post-regalloc verification of physical RAW/WAR/WAW hazards, fixed-latency `min_stall` (`[0, 15]`), `wr_bar`/`rd_bar` (`0..5`) assignment/waits, `.reuse` legality (unmodified source reg with matching subsequent reader in same basic block and no intervening write/branch/barrier), and TMA `mbarrier` phase + `fence.proxy.async` readiness. |
| **V13** | **Residency, Capability & Static Capacity Admission:** No cross-domain pointer dereference; `view_coherent` requires Machine File `zero_copy == true`; `tmem`/`tcgen05` rejected unless Machine File `features ∋ "tcgen05"` (rejected on `sm_120`!) and all `token<tmem_alloc>` deallocated before exit; static `lds`/`smem`/`tmem`, per-wave VGPR/SGPR limits, CTA aggregate register budget (`ceil_granule(regs) * waves_per_wg * wave_size <= max_regs_per_cta`, incl. `setmaxnreg`), and `kernarg` size/alignment fit within `axon.metal.machine/1`. |
| **V14** | **Layout Algebra, Swizzle & Phase Bank Legality:** Exact CuTe byte-offset `swizzle<B, M, S>` with `|S| >= B` bijectivity; in-bounds composition/tiling (`cosize * sizeof(T) <= CapBytes`); opcode-specific alignment (`vmovupd` 1B, `vmovapd` 32B, TMA 16B/128B); multi-word broadcast-exempt bank-conflict checks per hardware phase over `ThreadLayout` from Machine File geometry. |
| **V15** | **Post-Isel Constant-Time Observable Trace:** When `constant_time = true`, bans `fast_math = true` and FP `secret<T>`, propagates taint through memory/spills/flags/predicates/calls, requires zeroization of spilled secret stack slots before exit, enforces `ct_safe == true` ops (no `idiv`, no SASS `.reuse`), locks `declassify` out of RSI mutators, forbids secret-dependent control/base-pointers/offsets/shuffle-lane-indices/non-uniform coalescing, and re-verifies post-isel that `select` emitted branchless machine ops. |

---

## 10. Equivalence Oracle & Hardware ABBA Promotion Policy (`refines` — Layer 3)

When a `@metal` item declares `refines = reference_fn`, Layer 3 runs a mandatory 3-stage promotion gate:

1. **Stage 1 — Static Verification (`V1–V15`):** Must pass with 0 findings (both pre-isel and post-regalloc/isel).
2. **Stage 2 — Equivalence Verification (Proved vs. Tested):**
   - **Formally Proved (SMT):** For loop-free / bounded blocks (`collatz_step`, magic/pow2 div/mod, `CMOVcc` selects, bit-hacks), translate `reference_fn` and `@metal` via `MetalOpSpec.smt_semantics` and prove `UNSAT(ref(x) != metal(x))` across the full `i64`/IEEE-754 domain. Receipt records `equivalence: "smt_proved"`.
   - **Empirically Tested (Parametric Adversarial Execution):** Always execute both `reference_fn` and compiled `@metal` binary on live silicon across boundary values (`0, ±1, ±2, i64::MIN, i64::MAX, NaN, ±Inf, -0.0`), forward-aliased buffers, AND **lengths derived parametrically from the kernel's `schedule` tile/unroll/pipeline factors** (`k * s ± {0, 1, 2}` for all tile sizes `k` and stages `s`). Require **`WrongAcc == 0`** (bit-exact for integer; `@domain(...)` relative-error bounded when `fast_math = true`). Receipt records `equivalence: "differential_tested"`.
3. **Stage 3 — Interleaved Hardware ABBA Timing:**
   - Run `A-B-B-A` interleaved measurements (`rdtsc`/wall on `x86_64`, `cuEventElapsedTime` on `sm_120`/`sm_100a`, KFD `HsaAmdSignal.start_ts`/`end_ts` on `gfx1151`), plus live `WrongAcc == 0` confirmation for any Layer-3 SASS `sched(...)` search mutations.
   - Emit a signed `axon.metal.receipt/1` JSON containing `dag_sha256`, `binary_sha256`, `equivalence`, `wrong_acc: 0`, `speedup_x`, and `external_tools_invoked: []`.

---

## 11. Concrete Examples Across Targets

### 11.1 `x86_64` — Branchless `collatz_step` + 4-Wide AVX2/FMA `dot_f64` (Byte-Canonical)

```axon
@metal(target = "x86_64", abi = "sysv64", features = ["cmov"], no_frame = true, refines = collatz_step)
fn collatz_step_metal(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let half: gp<i64> = sar(x, 1);                  // exact when (x & 1) == 0 for ALL i64
    let odd:  gp<i64> = lea_affine(x, 3, 1);        // 1-instruction `lea [rdi + rdi*2 + 1]`
    return select(test_zero(x, 1), half, odd);      // zero-branch `test rdi, 1; cmove`
}

@metal(target = "x86_64", abi = "sysv64", features = ["avx2", "fma"], fast_math = true,
       domain = "finite(|x| <= 1e6)", no_frame = true, refines = dot_f64)
fn dot_f64_metal(a: ptr<global, f64>, b: ptr<global, f64>, n: gp<u64>) -> xmm<f64> {
    mut i: gp<u64> = 0;
    mut vacc: ymm<vec<4, f64>> = vxorpd();          // transitions avx_upper_dirty -> Dirty
    let chunks: gp<u64> = shr(n, 2);
    loop (mut c: gp<u64> = chunks; c != 0; c = c - 1) {
        let off: gp<u64> = index<f64>(i);           // byte offset = i * 8 (64-bit, zero wrap)
        let va = load.global.sync<vec<4, f64>>(a, off);  // vmovupd (1B alignment legal per V14)
        let vb = load.global.sync<vec<4, f64>>(b, off);
        vacc = vfmadd231pd(vacc, va, vb);
        i = i + 4;
    }
    mut acc: xmm<f64> = hsum_f64(vacc);             // vextractf128 + vzeroupper -> avx_upper_dirty = Clean
    while (i < n) {
        let off: gp<u64> = index<f64>(i);
        let sa = load.global.sync<f64>(a, off);
        let sb = load.global.sync<f64>(b, off);
        acc = acc + sa * sb;
        i = i + 1;
    }
    return acc;
}
```

### 11.2 AMD `gfx1151` (Evo / Strix Halo) — Batched-MLP `evo_daxpy` (64-bit Byte Offset + `vscnt`)

```axon
@metal(target = "gfx1151", abi = "amdhsa_wave32", wave = 32, vgpr_limit = 16,
       machine = "evo_strix_halo_gfx1151", refines = evo_daxpy)
kernel evo_daxpy_metal(
    x: ptr<global, f64> @kernarg(0),
    y: ptr<global, f64> @kernarg(8),
    a: sgpr<f64>        @kernarg(16),
    n: sgpr<u64>        @kernarg(24),
) {
    let gid: vgpr<u64> = widen_u64(s_mul(wg_id_x(), wg_size_x()) + tid_x());
    mask (gid < n) {
        let off: vgpr<u64> = index<f64>(gid);               // 64-bit byte offset (no 2^29 wrap!)
        let (xv, t0) = load.global.async<f64>(x, off);      // global_load_b64 #1 (vm#0)
        let (yv, t1) = load.global.async<f64>(y, off);      // global_load_b64 #2 (vm#1, 2x MLP)
        await(t0, t1);                                      // single s_waitcnt vmcnt(0)
        let out: vgpr<f64> = fma<f64>(a, xv, yv);           // single v_fma_f64 (1 scalar bus read <= 2)
        let t_st = store.global<f64>(y, off, out);          // increments vscnt (vs#0)
        await(t_st);                                        // s_waitcnt_vscnt null, 0 before s_endpgm
    }
}
```

### 11.3 NVIDIA `sm_120` (Workstation Blackwell) — Schedule-Annotated SASS Micro-Kernel

```axon
@metal(target = "sm_120", abi = "sass_kernel", wave = 32, refines = saxpy_f32)
kernel saxpy_sm120(x: ptr<global, f32>, y: ptr<global, f32>, a: f32, n: u64) {
    let gid: vgpr<u64> = widen_u64(cta_id_x() * ntid_x() + tid_x());
    mask (gid < n) {
        let off: vgpr<u64> = index<f32>(gid);               // 64-bit byte offset
        sched(stall = 1, wr_bar = 0)
        let (xv, t0) = load.global.async<f32>(x, off);
        sched(stall = 1, wr_bar = 1)
        let (yv, t1) = load.global.async<f32>(y, off);
        await(t0, t1);                                      // lowers wait_mask = 0b000011 on consumer
        sched(stall = 6, yield_hint = false)
        let out: vgpr<f32> = fma<f32>(a, xv, yv);
        let t_st = store.global<f32>(y, off, out);
        await(t_st);
    }
}
```

---

## 12. Phased Implementation Plan (Mapping to Existing Axon Crates)

| Phase | Crate / Files | Deliverable | Est. LOC |
|---|---|---|---|
| **Phase 1: Core IR & Static Verifier** | `crates/axon-metal/src/{ir.rs, verify.rs, spec.rs, layout.rs, machine.rs}` | Canonical `axon.metal.ir/1` region/block-arg SSA-DAG, `MetalOpSpec` tables (compiled via ISLE matchers in `axon-metal-isel`), exact CuTe `Layout`/`Swizzle` algebra, `axon.metal.machine/1` loader, and full Static Verifier `V1–V15` (pre-isel + post-regalloc/isel). | ~1,200 LOC |
| **Phase 2: Surface Parser, Schedules & PolyIR Bridge** | `crates/axon-metal/src/{parse.rs, schedule.rs, lower.rs}`, `std::metal::tile` | `@metal` block parser, Layer-3 Exo `schedule` lowering with precondition checks, `std::metal::tile` (`mma.sync` / `WMMA` / `sm_100a` `tcgen05` library types), and `PolyIR` → `axon.metal.ir/1` lowering. | ~1,000 LOC |
| **Phase 3: Backend Codegen Unification** | `crates/axon-polyglot/src/{native_x86_64.rs, native_rdna35.rs, native_ptx.rs, kfd_aql.rs}`, `crates/axon-superopt/src/sass_ctrl_opt.rs` | Wire `X86Asm`, `Rdna35Asm` (with `vscnt`, `s_code_end` pad, 256B entry alignment), `native_ptx`, `kfd_aql`, and `sass_ctrl_opt` directly as `axon.metal.ir/1` emitters (zero LLVM, zero ROCm, zero `clang`/`lld`). | ~650 LOC |
| **Phase 4: RSI Mutator, Heuristics & MetalBench Gate** | `crates/axon-superopt/src/metal_rsi.rs`, `tools/metalbench/` | Helion-style sub-ms IR config prior, e-graph + schedule/DAG mutators, SMT proof + parametric `WrongAcc == 0` oracle, interleaved ABBA gate (`rdtsc` / KFD / `cuEvent`), and `MetalBench` cross-silicon scoreboard. | ~800 LOC |

---

## 13. Summary of Non-Negotiable Guarantees

1. **Zero external legacy toolchains** required on the compile/emit path (`external_tools_invoked == []`).
2. **Zero raw-assembly UB** — register classes, FIFO/scoreboard/mbarrier tokens, memory scopes, residency/capacity, tile layouts, post-isel constant-time flow, `EXEC` reconvergence, and ABI frames are verified statically (`V1–V15`).
3. **Zero silent regressions** — every AI/RSI-mutated `@metal` kernel must clear static `V1–V15`, SMT proof / parametric `WrongAcc == 0`, and hardware ABBA timing before promotion.
