# Axon Metal Specification (v0.2)

**An AI- & RSI-Native, Typed, Machine-Verifiable Hardware ISA Language**

*Status: Draft v0.2 — Grounded in `axon-polyglot` (`native_x86_64.rs`, `native_ssa.rs`, `native_magic_div.rs`, `native_elf64.rs`, `native_rdna35.rs`, `kfd_aql.rs`, `native_ptx.rs`) and `axon-superopt` (`sass_ctrl_opt.rs`). v0.2 adds Vx-style residency/topology/Machine File capacity admission (`V13`), CuTe-style Layout Algebra (`V14`), Exo-style decoupled `schedule` directives, and Jasmin-style `@constant_time` taint verification (`V15`).*

---

## 1. Motivation & Design Thesis

Traditional assembly languages (x86 AT&T/Intel syntax, AMDGCN text asm, PTX/SASS disassembly) were designed in the 1970s–1990s for humans typing mnemonics line-by-line. For AI coding agents and Recursive Self-Improvement (RSI) loops, raw text assembly has five fatal flaws:

1. **Implicit mutable state everywhere:** Flags (`EFLAGS`/`VCC`/`EXEC`), implicit register pairs (`RDX:RAX` in `idiv`), and hardware scoreboards (`vmcnt`, `lgkmcnt`, SASS barriers) are invisible in syntax and live only in thousand-page PDF manuals.
2. **Unstructured spaghetti control flow:** Arbitrary labels and jumps break dominance analysis, wavefront reconvergence (`EXEC` mask restoration), and ABI unwinding.
3. **Zero hazard typing:** Forgetting `s_waitcnt vmcnt(0)`, `vzeroupper`, `_mm_sfence()`, a 16-byte `RSP` call alignment, or a SASS dependency barrier silently compiles into intermittent silicon corruption.
4. **Textual fragility for AI/RSI mutation:** Mutating assembly text wastes search budget on syntax errors, register clobbers, and ABI violations instead of exploring schedule and instruction-selection space.
5. **Disconnected semantics and encoding:** Assemblers encode bits, disassemblers print text, cost models guess latencies, and verifiers don't exist — so every target duplicates brittle logic.

**Axon Metal** replaces raw text assembly with a **typed, structured, linear-token-checked, dual-view hardware ISA tier (`@metal`)** built directly into Axon:

- **1-to-1 with real silicon instructions:** No hidden runtime, no LLVM, no `clang`, no `lld`, no ROCm/CUDA toolkit required on the hot path.
- **Valid-by-construction for AI & RSI:** Every register class, async memory hazard, hardware fence, scheduling control word, and ABI constraint is checked *statically* before a single machine byte is emitted.
- **Dual-view representation:** Concise Rust/Axon-like surface syntax for humans; canonical content-addressed typed SSA-DAG (`axon.metal.ir/1`) for direct in-memory mutation, e-graph rewriting, and RL/superopt search by AI agents.
- **Proof-carrying promotion:** Every `@metal` kernel can declare `refines = <reference_fn>`, binding it to automatic static verification, SMT / differential equivalence (`WrongAcc == 0`), and interleaved hardware ABBA timing before promotion.

---

## 2. Compilation & RSI Verification Pipeline

```text
  Axon / Python / TS / C         AI / RSI Agent (DAG / E-Graph Mutator)
           │                                      │
           ▼                                      ▼
       PolyIR (High-Level) ──lowering──►  Axon Metal SSA-DAG (axon.metal.ir/1)
                                                  │
                                                  ▼
                                   Static Metal Verifier (V1–V15)
                          [Types · RegClass · Tokens · Residency · Layout · CT]
                                       │                    │
                                    REJECT                 PASS
                                (structured diag)           │
                                       ┌────────────────────┼────────────────────┐
                                       ▼                    ▼                    ▼
                               x86_64 + ELF64        AMD gfx1151 + KFD     NVIDIA sm_120
                             (native_x86_64.rs)     (native_rdna35.rs +   (native_ptx.rs +
                                                    kfd_aql.rs AQL)       sass_ctrl_opt.rs)
                                       └────────────────────┼────────────────────┘
                                                            ▼
                                            Equivalence & Hardware Oracle
                                    [SMT/Fuzz WrongAcc==0 + ABBA Cycle Gate]
                                                            │
                                                            ▼
                                       Signed Receipt (`axon.metal.receipt/1`)
```

### 2.1 Strict 3-Layer Boundary (Preventing Spec Bloat)

To stay small, explicit, and formally verifiable while absorbing the strongest ideas across modern metal/kernel systems, Axon Metal enforces a strict 3-layer separation:

1. **Layer 1 — Core Language & Verifier Spec (this document, `V1–V15`):** Only type-checked hardware invariants live here: typed register classes, structured control flow, linear async hazard tokens (`token<K>`), **Vx-style residency/topology & Machine File capacity admission (`V13`)**, **CuTe-style Layout Algebra (`V14`)**, **Exo-style deterministic `schedule` blocks**, **Jasmin-style `@constant_time` taint rules (`V15`)**, and `refines` proof-carrying promotion.
2. **Layer 2 — `std::metal` Standard Library (built on Layer 1, NOT core grammar):**
   - *ThunderKittens-style warp tiles* (`16×16` RDNA WMMA / Hopper tiles, `128×256` Blackwell `tcgen05` TMEM tiles, warp-specialized producer/consumer rings) are library types over `Layout<Shape, Stride, Swizzle>` + `warp_specialize`.
   - *TileLang-style convenience* (`alloc_shared`, `alloc_fragment`, opt-in thread-to-tile layout inference) is thin sugar / optional lowering pass over explicit `@residency` + `Layout`.
3. **Layer 3 — Compiler Backend & RSI Engine (implementation, NOT language spec):**
   - *Helion-style compile-time IR heuristics* live in `axon-metal-opt` (sub-millisecond tile/unroll prior before hardware ABBA superopt).
   - *QBE / Cranelift ISLE-style instruction-selection tables* live in `axon-metal-isel`, compiling `MetalOpSpec` definitions into fast zero-LLVM Rust matchers.

---

## 3. Target Profiles

Every `@metal` unit explicitly declares its target ISA profile. Axon Metal v0.1 defines three first-class silicon targets matching Axon's zero-legacy backends:

| Target ID | Architecture | Execution Width | Primary Registers | Async Queues / Scoreboards | Output Artifact |
|---|---|---|---|---|---|
| `x86_64` | System V AMD64 (`+avx2`, `+fma`, `+cmov`, optional `+avx512f`) | 1 scalar / 4×f64 / 8×f32 | `gp64` (16), `xmm` (16), `ymm` (16), `flags` | `fence(sfence/mfence)`, `vzeroupper` state | Raw JIT page / static ELF64 |
| `gfx1151` | AMD RDNA 3.5 (Strix Halo / Evo, Wave32) | 32-lane SIMT wavefront | `sgpr32`/`sgpr64` (106), `vgpr32`/`vgpr64` (256), `vcc`, `exec` | `token<vm>` (`vmcnt`), `token<lgkm>` (`lgkmcnt`), `token<exp>` | 64B `amdhsa` desc + raw ISA / ELF64 `.hsaco` / KFD AQL |
| `sm_120` | NVIDIA Blackwell (`sm_120` SASS / PTX 8.7) | 32-lane warp | `r32`/`r64` (255), `ur32` (64), `pred` (7), `tmem` | `token<bar(0..5)>` (6 HW barriers), 23-bit SASS ctrl word | Direct PTX 8.7 / patched `.cubin` |

Targets are open-ended: adding `aarch64` (NEON/SVE2) or `gfx1201` (RDNA 4) requires only registering a new ISA Specification Table (§7) and emitter.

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
              | "features" "=" "[" StringLit ("," StringLit)* "]"
              | "refines" "=" Ident
              | "fast_math" "=" BoolLit
              | "constant_time" "=" BoolLit
              | "machine" "=" StringLit
              | "vgpr_limit" "=" IntLit
              | "sgpr_limit" "=" IntLit
              | "no_frame" "=" BoolLit ;

Param       ::= Ident ":" MetalType ("@" PinSpec)? ;
PinSpec     ::= "reg" "(" Ident ")"
              | "kernarg" "(" IntLit ")"
              | "stack" "(" IntLit ")" ;
```

### 4.2 Structured Statements & Expressions

Axon Metal forbids arbitrary `goto` spaghetti. All control flow is structured so dominance, register liveness, `EXEC` mask reconvergence, and linear hazard tokens remain statically decidable:

```ebnf
Stmt        ::= "let" Pattern (":" MetalType)? ("@" PinSpec)? "=" Expr ";"
              | "mut" Ident ":" MetalType "=" Expr ";"
              | Ident "=" Expr ";"
              | "store" "." AddrSpace ("." Order)? "<" ScalarType ">" "(" Expr "," Expr "," Expr ")" ";"
              | "await" "(" TokenList ")" ";"
              | "fence" "(" Scope "," Order ")" ";"
              | "barrier" "(" Scope ")" ";"
              | "if" Cond Block ("else" Block)?
              | "mask" "(" Cond ")" Block ("else" Block)?     // SIMT EXEC/predicated block
              | "loop" "(" LoopInit? ";" Cond ";" LoopStep? ")" Block
              | "while" "(" Cond ")" Block
              | "break" ";" | "continue" ";"
              | "return" Expr? ";"
              | "sched" "(" SchedAttrList ")" Stmt ;          // Explicit schedule/stall hint

Expr        ::= Literal
              | Ident
              | OpName ("<" TypeArgs ">")? "(" ArgList? ")"
              | "load" "." AddrSpace "." ("sync" | "async") "<" Type ">" "(" Base "," Offset ")"
              | "select" "(" Cond "," Expr "," Expr ")"       // Lowers to CMOVcc / v_cndmask / SEL
              | "cast" "<" MetalType ">" "(" Expr ")" ;
```

---

## 5. Type System, Register Classes & Linear Hazard Tokens

### 5.1 Scalar & Vector Value Types

```text
ScalarType ::= u8 | i32 | u32 | i64 | u64 | f16 | bf16 | f32 | f64 | bool | ptr<AddrSpace, T>
VecType    ::= vec<N, ScalarType>        // e.g. vec<4, f64>, vec<8, f32>, vec<4, i64>
```

### 5.2 Physical Register-Class Qualifiers

Every SSA value has a **register class** (either explicit or inferred from the target's default class for its type):

| Qualifier | Meaning | Targets |
|---|---|---|
| `gp<T>` | Scalar general-purpose integer/pointer register | `x86_64` (`rax..r15`), `sm_120` (`R0..R254`) |
| `xmm<T>` / `ymm<T>` / `zmm<T>` | 128 / 256 / 512-bit vector register | `x86_64` |
| `sgpr<T>` | Uniform wavefront scalar register (1 value per wave) | `gfx1151` (`s0..s105`), `sm_120` (`UR0..UR63`) |
| `vgpr<T>` | Per-lane vector register (32 lanes/wave) | `gfx1151` (`v0..v255`), `sm_120` (`R0..R254`) |
| `pred` / `flags` | Hardware predicate mask or condition code | `x86_64` (`EFLAGS`), `gfx1151` (`vcc_lo`/`exec_lo`), `sm_120` (`P0..P6`) |
| `tile<M, N, T>` | Matrix accelerator accumulator fragment | `sm_120` (tcgen05/MMA), `gfx1151` (WMMA) |

**Uniformity / Divergence Checking (GPU targets):**
- `sgpr<T>` → `vgpr<T>` promotion is implicit and zero-cost (broadcast).
- `vgpr<T>` → `sgpr<T>` demotion is a **compile error** unless performed via an explicit lane-reduction op (`readfirstlane`, `wave_reduce_add`, `ballot`).

### 5.3 Linear Hazard Tokens (`token<K>`)

Asynchronous loads, matrix instructions, and hardware queues return a **linear token** of kind `K`:

- `token<vm>`: Global/flat VMEM load in flight (tracks `vmcnt` on RDNA 3.5).
- `token<lgkm>`: SMEM/LDS load in flight (tracks `lgkmcnt` on RDNA 3.5).
- `token<bar(id)>`: Scoreboard barrier `id ∈ 0..5` on NVIDIA `sm_120` SASS.
- `token<avx>`: Dirty upper-YMM state on `x86_64` (consumed by `vzeroupper` before SSE/ABI transitions).

**Linearity Rules (checked statically by Verifier V4–V6):**
1. An async load `let (val, tok) = load.global.async<f64>(base, off);` binds `val` in **pending** state guarded by `tok`.
2. **No RAW hazard:** Reading `val` in any ALU, store, branch, or return is a **compile error** unless `tok` has already been consumed by `await(..., tok, ...)`.
3. **No WAW hazard:** Overwriting a mutable physical/virtual binding whose previous load token is unconsumed is a **compile error**.
4. **No WAR aliasing hazard:** Issuing a `store` to an address space that may alias an unconsumed load token requires `await(tok)` (or an explicit `noalias` proof on the base pointers).
5. **No Control-Flow Token Leaks:** Every token created before entering an `if` / `mask` block MUST either be awaited *before* entering the block or remain unawaited until *after* reconvergence — awaiting a pre-branch token *inside* a conditional branch (where skipped lanes/paths wouldn't execute the wait) is a **compile error**. Tokens created *inside* a `mask` block MUST be awaited before the block restores `EXEC`.

> *Concrete win already proved in Axon:* This exact rule set eliminates the two real RDNA 3.5 `s_waitcnt` / `shift_cse` hazards we caught during dual review of [native_rdna35.rs](file:///home/cklaus/projects/axon/crates/axon-polyglot/src/native_rdna35.rs), while allowing back-to-back `global_load_b64` instructions to overlap in flight before a single `s_waitcnt vmcnt(0)`.

### 5.4 Layout Algebra (CuTe-Inspired Tile & Swizzle Typing)

Shared memory (`smem`/`lds`), Blackwell Tensor Memory (`tmem`), and TMA/WMMA tiles carry an explicit compile-time **Layout Algebra** descriptor:

```text
LayoutType ::= Layout<Shape, Stride, Swizzle?>
Swizzle    ::= swizzle<B, M, S>              // XOR bit-swizzle: offset ^ ((offset >> S) & ((1<<B)-1)) << M
TilePtr    ::= ptr<AddrSpace, T, LayoutType>
```

- **Algebraic composition:** `compose(L1, L2)`, `tile_divide(L, TileShape)`, and `coalesce(L)` evaluate completely at compile time with zero runtime overhead.
- **Static bank-conflict & alignment verification (`V14`):** The verifier evaluates lane-to-bank mappings across a 32-lane wave/warp (`bank = (byte_addr / 4) % 32`) and validates alignment requirements for `vmovupd` (32B), `TMA` (16B/128B swizzle atoms), `tcgen05`, and RDNA 3.5 `WMMA` at compile time.

### 5.5 Constant-Time & Secret Taint Typing (Jasmin-Inspired)

When a `@metal` item sets `constant_time = true`, sensitive inputs and derived values are wrapped in a zero-cost compile-time qualifier `secret<T>`:

- **Taint propagation:** Any pure ALU operation reading a `secret<T>` produces a `secret<T>` (except explicit audited `declassify(x)`).
- **Information-flow enforcement (`V15`):** A `secret<T>` value MUST NEVER appear in:
  1. An `if`, `while`, `loop`, or `mask` condition (must use branchless `select` / `CMOVcc` / `v_cndmask`),
  2. Any memory address offset (`load`/`store` index — prevents cache-timing side channels), or
  3. Variable-latency hardware instructions (`idiv`, non-constant-time `div`).

---

## 6. Memory Model, Scopes, Residency & Zero-Syscall Hardware Queues

### 6.1 Address Spaces & Ordering

- **Address Spaces:** `global`, `lds` (RDNA) / `shared` (SASS), `tmem` (Blackwell Tensor Memory), `stack`, `kernarg` (read-only uniform), `mmio` (volatile, never reordered or CSE'd).
- **Memory Orders:** `relaxed`, `acquire`, `release`, `acq_rel`, `seq_cst`.
- **Scopes:** `lane`, `wave`, `wg` (workgroup/CTA), `device`, `system` (host-coherent CPU+GPU unified memory, e.g., Strix Halo APU GTT).

### 6.2 First-Class Hardware Queue Primitives

To support zero-ROCm / zero-CUDA user-mode dispatch (matching [kfd_aql.rs](file:///home/cklaus/projects/axon/crates/axon-polyglot/src/kfd_aql.rs)), Axon Metal includes typed queue/doorbell intrinsics whose memory-ordering invariants are enforced by the type checker:

- `aql.write_payload(ring, slot, pkt)` → writes packet body with `header = INVALID`, returns `token<aql_body>`.
- `aql.publish_header(ring, slot, hdr, tok_body)` → consumes `tok_body`, performs `Release` store of 16-bit header, returns `token<aql_pub>`.
- `doorbell.ring(mmio_reg, new_wptr, tok_pub)` → consumes `tok_pub`, emits `SeqCst` + `_mm_sfence()` before volatile MMIO store (`pkt_idx + 1` on GFX11+ MES).

Attempting to ring a doorbell without first publishing the packet header and issuing a store barrier is a **type error**.

### 6.3 Typed Residency, Topology & Machine File Capacity Admission (Vx-Inspired)

To eliminate host/device pointer bugs, discrete-vs-UMA transfer mistakes, and runtime LDS/CWSR/HBM allocation faults, Axon Metal elevates physical memory residency and node topology into the type system:

- **Residency Qualifiers (`@residency`):** Every host-managed or cross-device buffer carries a physical residency domain:
  `cpu_dram`, `gpu_vram(node)`, `gpu_gtt(node, coherent | uncached)`, `lds`, `smem`, or `tmem`.
  Dereferencing a `gpu_vram(node)` pointer inside a `target = "x86_64"` function — or binding a `userptr` buffer to a GFX11 KFD `wptr` slot — is a **compile error**.
- **Explicit Placement & Transfers:**
  - `spawn on(Topology::GPU[0]) { ... }` binds kernel dispatch to a concrete node in the topology graph.
  - `transfer<DstResidency>(src_buf)` performs an explicit DMA copy across discrete interconnects (e.g. PCIe Gen5 to RTX PRO 6000 `sm_120`) and returns a linear `token<dma>`.
  - `view_coherent<DstResidency>(src_buf)` performs a zero-copy coherent alias *only* when the target Machine File proves hardware cache coherency between source and destination domains (e.g. Strix Halo `gfx1151` `cpu_dram ↔ gpu_gtt`).
- **Declarative Machine File (`axon.metal.machine/1`):** Each deployment node supplies a small declarative JSON/TOML hardware descriptor verified at compile time (**Rule `V13`**):

```json
{
  "schema": "axon.metal.machine/1",
  "node": "evo_strix_halo_gfx1151",
  "isa": "gfx1151",
  "wave_size": 32,
  "max_vgpr_per_wave": 256,
  "max_sgpr_per_wave": 106,
  "lds_bytes_per_wg": 65536,
  "kfd_cwsr_bytes": 19185664,
  "kfd_ctl_stack_bytes": 16384,
  "kfd_debug_bytes": 24576,
  "uma_coherent_gtt": true,
  "interconnects": [{"from": "cpu_dram", "to": "gpu_gtt", "zero_copy": true}]
}
```

Compile-time **Capacity Admission (`V13`)** statically checks total declared `lds`/`smem`/`tmem` bytes, VGPR/SGPR limits, CWSR backing sizes, and interconnect reachability before emitting a binary or enqueueing a dispatch.

---

## 7. Unified ISA Specification Table (Single Source of Truth)

Every target instruction is defined **once** as a declarative Rust/JSON record used simultaneously by the **encoder**, **disassembler**, **static verifier**, **SMT equivalence checker**, and **RSI schedule mutator**:

```rust
pub struct MetalOpSpec {
    pub target: TargetArch,
    pub mnemonic: &'static str,              // e.g. "v_fma_f64", "vfmadd231pd", "FFMA"
    pub operands: &'static [OperandSpec],    // class, width, role (Def/Use/InOut)
    pub implicit_reads: &'static [HwState],  // e.g. [ExecLo] or [Flags]
    pub implicit_writes: &'static [HwState], // e.g. [Flags] or [Rdx]
    pub hazard_kind: Option<TokenKind>,      // e.g. Some(TokenKind::Vm)
    pub latency_cycles: u8,
    pub throughput_per_cycle: f32,
    pub encoding: EncodingRule,              // Bit-exact field packer (VEX3, VOP3, SASS 128b)
    pub smt_semantics: Option<BvSemantics>,  // Exact bit-vector / IEEE-754 transfer function
}
```

### Explicit Microarchitectural Scheduling Annotations (`sched(...)`)

For silicon with software-controlled pipelines (such as NVIDIA Blackwell `sm_120`'s 23-bit SASS control word implemented in [sass_ctrl_opt.rs](file:///home/cklaus/projects/axon/crates/axon-superopt/src/sass_ctrl_opt.rs)), Axon Metal exposes scheduling fields as **first-class typed metadata** separate from functional semantics:

```axon
sched(stall = 4, yield_hint = false, wr_bar = 0, wait_mask = 0b000001, reuse = [src0])
let y = fma<f32>(a, x, b);
```

Because `sched(...)` annotations are separated from the SSA dataflow graph, an RSI tuner (like `sass_ctrl_abba_tuner.py`) can safely search schedules while the static verifier guarantees barrier soundness and the ABBA oracle catches any hardware hazard fail-closed.

### 7.2 Decoupled Schedule Directives (Exo-Inspired)

Alongside low-level instruction-level `sched(...)` annotations, `@metal` kernels may attach an optional, deterministic **`schedule { ... }` block** that separates *how* a loop nest maps onto memory hierarchies from *what* math it computes:

```axon
schedule {
    tile(k, 32);
    stage_mem(a_tile, lds, layout = Layout<(16, 32), (32, 1), swizzle<3, 0, 3>>);
    double_buffer(a_tile, stages = 2);
    unroll(inner_k, 2, dual_accum = true);
    warp_specialize(producer = 0..1, consumer = 1..4);
}
```

Every `schedule` directive is a **pure, semantics-preserving rewrite** lowered deterministically into explicit `axon.metal.ir/1` nodes (explicit async loads, linear tokens, barriers, and layout offsets) *before* Static Verification (`V1–V15`). This gives RSI agents a small, high-leverage action space (mutating schedules without risking functional bugs) while keeping the lowered Metal IR 100% explicit.

---

## 8. Canonical AI / RSI Representation (`axon.metal.ir/1`)

Humans author `.axon` files using `@metal` syntax; AI and RSI agents operate directly on the canonical **typed SSA-DAG JSON/binary schema** (`axon.metal.ir/1`). Every valid mutation produces a well-typed DAG without ever going through string parsing:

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
    {"id": "p3", "name": "n", "type": "u32",             "class": "sgpr32", "kernarg_off": 24}
  ],
  "nodes": [
    {"id": "v1", "op": "gfx.gid_x", "type": "u32", "class": "vgpr32"},
    {"id": "m0", "op": "mask.lt", "lhs": "v1", "rhs": "p3", "body": [
      {"id": "v4", "op": "shl", "type": "u32", "class": "vgpr32", "args": ["v1", 3]},
      {"id": "l0", "op": "load.global.async", "type": "f64", "class": "vgpr64", "args": ["p0", "v4"], "token": "t0"},
      {"id": "l1", "op": "load.global.async", "type": "f64", "class": "vgpr64", "args": ["p1", "v4"], "token": "t1"},
      {"id": "w0", "op": "await", "tokens": ["t0", "t1"]},
      {"id": "f0", "op": "fma", "type": "f64", "class": "vgpr64", "args": ["p2", "l0", "l1"]},
      {"id": "s0", "op": "store.global", "type": "f64", "args": ["p1", "v4", "f0"]}
    ]}
  ],
  "dag_sha256": "<deterministic-canonical-hash>"
}
```

**Canonical RSI Mutation Operators (Closed Over Valid Graphs):**
- `FuseOp` (`mul` + `add` → `fma`; `cmp` + `branch` → `fused_jcc`; `k*x + c` → `lea`)
- `HoistLoad` / `BatchAsyncLoads` (pull independent `load.async` nodes earlier, merge `await` barriers)
- `SelectIfConvert` (`if/else` pure diamond → `select` / `CMOVcc`)
- `UnrollAndDualAccum` (2×/4× loop unrolling with independent vector accumulators)
- `TuneSchedCtrl` (mutate `stall`, `yield_hint`, `reuse`, barrier slots on `sm_120` / `gfx1151`)
- `PinReg` / `SplitLiveRange` (override register allocator on hot inner-loop bindings)

---

## 9. Static Verifier Rules (Fail-Closed Invariants `V1–V15`)

Every `@metal` module MUST pass all 15 static checks before code emission; any failure returns a structured diagnostic `(rule_id, node_id, message)` that feeds directly back into the RSI agent's repair loop:

| Rule | Check |
|---|---|
| **V1** | **SSA Dominance:** Every value use is strictly dominated by its definition in structured control flow. |
| **V2** | **Type & Width Exactness:** No implicit int/float bit-punning or mixed-width arithmetic (e.g. `i32 * f64` rejected fail-closed). |
| **V3** | **Register-Class Legality:** Every operand's physical class matches the target `MetalOpSpec`; no illegal `vgpr -> sgpr` demotion; pinned `@reg` bindings never collide across overlapping live ranges. |
| **V4** | **Linear Token RAW/WAW Soundness:** No value bound to an unconsumed `token<K>` may be read or overwritten before `await`. |
| **V5** | **Memory Alias / WAR Soundness:** No `store` may execute with pending loads in a potentially aliasing address space unless `noalias` or a runtime overlap guard is proven. |
| **V6** | **Control-Flow Token Hygiene:** Pre-branch tokens are never consumed solely inside one arm of `if`/`mask`; in-`mask` tokens are consumed before `EXEC` restore. |
| **V7** | **System V AMD64 ABI (`x86_64`):** 16-byte `RSP` alignment at every `call`; callee-saved GP registers (`RBX, RBP, R12–R15`) preserved on all exits; incoming arg registers never clobbered during prologue moves. |
| **V8** | **AVX/SSE Transition Hygiene (`x86_64`):** Any block entering `ymm`/`zmm` state acquires `token<avx>` and MUST emit `vzeroupper` before scalar SSE returns or external calls. |
| **V9** | **Non-Trapping Speculation:** `select` (`CMOVcc`) and hoisted LICM expressions contain no calls, unchecked memory loads, or non-const-nonzero integer divisions. |
| **V10** | **RDNA 3.5 Hardware Contract (`gfx1151`):** 256-byte aligned kernel entry PC (`kernel_code_entry_byte_offset = 256`), VGPR/SGPR counts within `vgpr_limit`/`sgpr_limit` and granule-rounded in `COMPUTE_PGM_RSRC1`, `s_waitcnt_all` before `s_endpgm`. |
| **V11** | **KFD Queue Contract (`gfx1151`):** `aql.publish_header` precedes `doorbell.ring`; `wptr` BO forbids `AQL_QUEUE_MEM`; `AQL_QUEUE_MEM` reserves `2 * ring_size` VA. |
| **V12** | **Blackwell SASS Control Safety (`sm_120`):** Every `wr_bar`/`rd_bar` bit matches a legal barrier index `0..5`; stall counts stay within `[0, 15]`; modified control words require live `WrongAcc == 0` confirmation. |
| **V13** | **Residency, Reachability & Capacity Admission (Vx-Inspired):** No cross-domain pointer dereference (`cpu_dram` vs `gpu_vram`); `view_coherent` requires Machine File `zero_copy == true`; static `lds`/`smem`/`tmem`, VGPR/SGPR, and KFD CWSR footprints fit within the target `axon.metal.machine/1` limits. |
| **V14** | **Layout Algebra & Swizzle Legality (CuTe-Inspired):** Tile/buffer `Layout<Shape, Stride, Swizzle>` compositions are statically in-bounds, meet ISA alignment (`32B` AVX2, `16B/128B` TMA, WMMA/`tcgen05`), and satisfy declared zero-bank-conflict constraints on `lds`/`smem`. |
| **V15** | **Constant-Time Information Flow (Jasmin-Inspired):** When `constant_time = true`, no `secret<T>` value flows into a branch/loop/`mask` condition, memory index/address, or variable-latency op (`idiv`) without explicit audited `declassify`. |

---

## 10. Formal Equivalence & Hardware ABBA Promotion Contract (`refines`)

When a `@metal` item specifies `refines = reference_fn`, Axon runs a mandatory 3-stage promotion gate:

1. **Stage 1 — Static Verification (`V1–V15`):** Must pass with 0 findings.
2. **Stage 2 — Equivalence Proof (`WrongAcc == 0`):**
   - **SMT Bit-Vector Proof (when tractable):** For loop-free / bounded blocks (`collatz_step`, `pow2` div/mod, `CMOVcc` selects, bit-hacks), translate both `reference_fn` and the `@metal` DAG via `MetalOpSpec.smt_semantics` and assert `UNSAT(ref(x) != metal(x))` across the full `i64` / IEEE-754 domain.
   - **Adversarial Differential Execution (always):** Execute both `reference_fn` and compiled `@metal` binary on live silicon across boundary corpora (`0, ±1, ±2, i64::MIN, i64::MAX, NaN, ±Inf, -0.0`, tail remainders `n ∈ {0,1,2,3,4,5,7,8,9,131}`, forward-aliased overlapping buffers) and require **`WrongAcc == 0`** (bit-exact for integer, ULP-bounded for `fast_math=true`).
3. **Stage 3 — Interleaved Hardware ABBA Timing:**
   - Run `A-B-B-A` interleaved measurements (`rdtsc`/wall on `x86_64`, `cuEventElapsedTime` on `sm_120`, KFD `HsaAmdSignal.start_ts`/`end_ts` on `gfx1151`).
   - Emit a signed `axon.metal.receipt/1` JSON containing `dag_sha256`, `binary_sha256`, `wrong_acc: 0`, `speedup_x`, and `external_tools_invoked: []`.
   - Reject fail-closed if `wrong_acc != 0` or `speedup_x < min_threshold`.

---

## 11. Concrete Examples Across All 3 Targets

### 11.1 `x86_64` — Branchless `collatz_step` + 4-Wide AVX2/FMA `dot_f64`

```axon
@metal(target = "x86_64", abi = "sysv64", features = ["cmov"], no_frame = true, refines = collatz_step)
fn collatz_step_metal(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let half: gp<i64> = sar(x, 1);                  // exact when (x & 1) == 0 for ALL i64
    let odd:  gp<i64> = lea_affine(x, 3, 1);        // 1-instruction `lea [rdi + rdi*2 + 1]`
    return select(test_zero(x, 1), half, odd);      // zero-branch `test rdi, 1; cmove`
}

@metal(target = "x86_64", abi = "sysv64", features = ["avx2", "fma"], no_frame = true, refines = dot_f64)
fn dot_f64_metal(a: ptr<global, f64>, b: ptr<global, f64>, n: gp<i64>) -> xmm<f64> {
    mut i: gp<i64> = 0;
    mut vacc: ymm<vec<4, f64>> = vxorpd();          // acquires token<avx>
    let chunks: gp<i64> = shr(n, 2);
    loop (mut c: gp<i64> = chunks; c != 0; c = c - 1) {
        let va = load.global.sync<vec<4, f64>>(a, i);
        let vb = load.global.sync<vec<4, f64>>(b, i);
        vacc = vfmadd231pd(vacc, va, vb);
        i = i + 4;
    }
    mut acc: xmm<f64> = hsum_f64(vacc);             // emits vextractf128 + vzeroupper (consumes token<avx>)
    while (i < n) {
        let sa = load.global.sync<f64>(a, i);
        let sb = load.global.sync<f64>(b, i);
        acc = acc + sa * sb;
        i = i + 1;
    }
    return acc;
}
```

### 11.2 AMD `gfx1151` (Evo / Strix Halo) — Batched-MLP `evo_daxpy`

```axon
@metal(target = "gfx1151", abi = "amdhsa_wave32", wave = 32, vgpr_limit = 16, refines = evo_daxpy)
kernel evo_daxpy_metal(
    x: ptr<global, f64> @kernarg(0),
    y: ptr<global, f64> @kernarg(8),
    a: sgpr<f64>        @kernarg(16),
    n: sgpr<u32>        @kernarg(24),
) {
    let gid: vgpr<u32> = s_mul(wg_id_x(), wg_size_x()) + tid_x();
    mask (gid < n) {
        let off: vgpr<u32> = shl(gid, 3);                   // single v_lshlrev_b32 (CSE'd)
        let (xv, t0) = load.global.async<f64>(x, off);      // global_load_b64 #1
        let (yv, t1) = load.global.async<f64>(y, off);      // global_load_b64 #2 (2x MLP!)
        await(t0, t1);                                      // single s_waitcnt vmcnt(0)
        let out: vgpr<f64> = fma<f64>(a, xv, yv);           // single v_fma_f64
        store.global<f64>(y, off, out);                     // reuses `off`
    }
}
```

### 11.3 NVIDIA `sm_120` (Blackwell) — Schedule-Annotated SASS Micro-Kernel

```axon
@metal(target = "sm_120", abi = "sass_kernel", wave = 32, refines = saxpy_f32)
kernel saxpy_sm120(x: ptr<global, f32>, y: ptr<global, f32>, a: f32, n: u32) {
    let gid: vgpr<u32> = cta_id_x() * ntid_x() + tid_x();
    mask (gid < n) {
        let off: vgpr<u64> = widen_u64(gid) << 2;
        sched(stall = 1, wr_bar = 0)
        let (xv, t0) = load.global.async<f32>(x, off);
        sched(stall = 1, wr_bar = 1)
        let (yv, t1) = load.global.async<f32>(y, off);
        await(t0, t1);                                      // sets wait_mask = 0b000011 on consumer
        sched(stall = 6, yield_hint = false, reuse = [src0])
        let out: vgpr<f32> = fma<f32>(a, xv, yv);
        store.global<f32>(y, off, out);
    }
}
```

---

## 12. Phased Implementation Plan (Mapping to Existing Axon Crates)

| Phase | Crate / Files | Deliverable | Est. LOC |
|---|---|---|---|
| **Phase 1: Core IR & Verifier** | `crates/axon-metal/src/{ir.rs, verify.rs, spec.rs, layout.rs, machine.rs}` | Canonical `axon.metal.ir/1` SSA-DAG structs, `MetalOpSpec` tables (compiled via ISLE-style matchers in `axon-metal-isel`), CuTe `Layout` algebra, `axon.metal.machine/1` admission, and full Static Verifier `V1–V15` with structured JSON diagnostics. | ~1,100 LOC |
| **Phase 2: Surface Parser, Schedules & PolyIR Bridge** | `crates/axon-metal/src/{parse.rs, schedule.rs, lower.rs}`, `std::metal::tile` | `@metal` block parser, Exo-style deterministic `schedule` lowering, `std::metal::tile` (ThunderKittens/TileLang sugar), and lowering from `PolyIR` → `axon.metal.ir/1`. | ~950 LOC |
| **Phase 3: Backend Codegen Unification** | `crates/axon-polyglot/src/{native_x86_64.rs, native_rdna35.rs, native_ptx.rs}`, `crates/axon-superopt/src/sass_ctrl_opt.rs` | Wire `X86Asm`, `Rdna35Asm`, `native_ptx`, and `sass_ctrl_opt` directly as `axon.metal.ir/1` emitters (zero LLVM, zero ROCm, zero `clang`/`lld`). | ~600 LOC |
| **Phase 4: RSI Mutator, Heuristics & Proof Gate** | `crates/axon-superopt/src/metal_rsi.rs`, `tools/metalbench/` | Helion-style sub-ms IR config prior, e-graph + schedule/DAG mutators, bit-vector SMT equivalence + adversarial fuzz oracle (`WrongAcc == 0`), interleaved ABBA hardware gate (`rdtsc` / KFD / `cuEvent`), and `MetalBench` cross-silicon scoreboard. | ~800 LOC |

---

## 13. Summary of Non-Negotiable Guarantees

1. **Zero external legacy toolchains** required on the compile/emit path (`external_tools_invoked == []`).
2. **Zero raw-assembly UB** — register classes, async load tokens, memory residency/capacity, tile layouts, constant-time flow, `EXEC` reconvergence, and ABI frames are verified statically (`V1–V15`).
3. **Zero silent regressions** — every AI/RSI-mutated `@metal` kernel must clear `WrongAcc == 0` + hardware ABBA speedup before promotion.
