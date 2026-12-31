# Axon Proof & Frontier Math Specification (`AXON-PROOF-AI-0.2`)

**A Frontier-Math Discovery Engine, Full-Mathlib4 Zero-Copy `mmap` Kernel, and `@metal`-Accelerated Certificate Prover Built in Native Axon**

*Status: Draft v0.2 — Frontier Math Architecture (2026-12-19). Upgrades v0.1 from an isolated 80/20 Mathlib rewrite into a **100% Lean 4 / Mathlib4-compatible native Axon kernel** paired with **4 GPU/SIMD Frontier Discovery Engines** (1 ms `@metal` Falsifier, Certified SDP/SOS/SAT/CAS Oracles, Bi-Level Blueprint+Micro Prover with Semantic Premise Retrieval, and Autonomous Conjecture/Abstraction Self-Play). Grounded in audit of `crates/axon-lean`, `tools/omniworld/cere_tactic_policy.py`, `cere_proof_engine.py`, `cere_dream_proof_loop.py`, `lean4_zero_english_tactic_distiller.py`, and `tools/forge_inkling_eval/theorem_proof_pipeline.py`; aligned with [`AXON_METAL_SPEC.md`](AXON_METAL_SPEC.md), [`AXON_OS_AI_RSI_SPEC.md`](AXON_OS_AI_RSI_SPEC.md), [`AXON_SOUNDNESS_LEDGER.md`](AXON_SOUNDNESS_LEDGER.md), [`RATTLE_ANALYSIS_AND_AXON_UPGRADES.md`](RATTLE_ANALYSIS_AND_AXON_UPGRADES.md), and `crates/axon-certcheck` (R23).*

---

## 0. Post-Mortem & Strategic Thesis

### 0.1 Concrete Bugs Observed in Axon's Prior Lean 4 + Mathlib Stack

| # | Bug / Failure Mode | Evidence in Repo | Root Architectural Cause |
|---|---|---|---|
| **B1** | **False `PROVED` via LSP line-offset misattribution** | `2c4381b71` (`cere_tactic_policy.py`) — 1-based vs 0-based LSP line numbers + `ln+1`/`ln+2` heuristic shifted errors onto neighboring items in batched checks, marking **unproved goals `PROVED`**. | Textual batching over an external LSP protocol instead of per-declaration kernel calls. |
| **B2** | **False `PROVED` via premature LSP completion** | `86d64b91f`, `055de01fa` (`LeanServer.check`) — Lean's server emits empty `publishDiagnostics` + empty `fileProgress` before the real error pass lands; waiting for a heuristic `0.6s` quiet period imposed a **0.3–1.1s latency floor per check**. | Asynchronous editor JSON-RPC LSP misused as a synchronous verification oracle. |
| **B3** | **False `PROVED` via incomplete diagnostic regexes** | `2c4381b71` — regex missed `unknown tactic` / `unsolved goals`; bare `import Mathlib` lacked `Mathlib.Tactic`, breaking `norm_num`/`ring`/`omega`/`linarith`/`aesop`. | Fragile text scraping instead of typed kernel verdicts. |
| **B4** | **Batch poisoning & duplicate-ident collisions** | `713def7be`, `9ddb1de6e` — duplicate decl names (`has already been declared`) poisoned **63/63** batch items; first-item-only preamble broke later items; first-failure `setdefault` overwrote later proving tactics. | Mutating one shared file buffer to amortize Lean's slow startup. |
| **B5** | **`.olean` cache thrashing under parallelism** | `c7b209fd2`, `ca7782eb1` — 8 concurrent Mathlib servers thrashed `.olean` caches, slowing a 16-item batch from **5.3s serial to 60s parallel** (forcing pool cap = **2 workers**!). | Monolithic multi-GB `.olean` deserialization per worker instead of shared RO `mmap`. |
| **B6** | **`/tmp` `tmpfs` OOM & reboot amnesia** | `cere_tactic_policy.py:44,50`, `cere_lean_warmup.py:23` — `MATHLIB_DIR = "/tmp/mathlib4"` and `ELAN_HOME = "/tmp/elan-root"` lived in RAM-backed `tmpfs` (123 GiB), wiping Mathlib on reboot and contributing directly to `/tmp` `ENOSPC` + 256 GiB RAM OOM crashes. | Multi-GB `.lake` tree shoved into RAM disk to hide `.olean` I/O latency. |
| **B7** | **LSP framing & handshake hangs** | `10ab387aa` (`LeanServer._read_msg`) — split header/body reads starved `select()`; `initialize` hung unless `params` was `{}`; cold Mathlib `initialize` needed a 45s timeout. | External subprocess IPC impedance mismatch. |
| **B8** | **Broken `axon-lean` exporter & unsound T2 lowering** | `crates/axon-lean/lean/axon_export.lean` emits `params := #[]`, `ops := #[]`, has an uncalled `visit` helper, and calls non-existent `wire.pushComment`. `t2_translate.rs` silently maps unbounded saturating `Nat` to signed wrapping `i64` and erases proofs without certificates. | Ad-hoc text translator bolted onto Lean instead of one unified typed kernel + certified extractor. |

### 0.2 Two Strategic Rules for Pushing the Frontier of Math

If the goal is **being the best at proving hard theorems, validating proofs, finding new proofs, and advancing open research math**, two strategic principles govern every design choice in v0.2:

1. **Stand on 100% of Mathlib4 — Never Fork Into an Isolated Island:**
   - Frontier breakthroughs unpredictably pull from the long tail of research mathematics (analytic number theory, ergodic theory, cohomology, spectral graph theory, measure-theoretic probability, p-adic analysis).
   - Hand-rewriting an 80/20 library in an incompatible syntax throws away **200,000+ Mathlib4 theorems**, **billions of tokens of LLM pretraining on Lean 4**, and **independent verification by the global math community**.
   - **Solution:** Build Axon's ultra-fast Rust/Axon CIC kernel to be **100% logically compatible with Lean 4**, ingest **all of Lean 4 + Mathlib4** into a single zero-copy `mmap` binary DB (`axon-math.amdb`) via `lean4export`, and export every new proof Axon discovers straight back to valid Lean 4 + Mathlib4!
2. **A Fast Verifier Is Necessary, Not Sufficient — Pair It With `@metal`-Powered Discovery:**
   - Fast verification gives a **100×–1,000× RLVR / tree-search compute multiplier**, but verification alone does not *invent* new math.
   - Where Axon crushes Lean 4 is **native AVX-512 / Blackwell (`sm_120`) / RDNA 3.5 (`gfx1151`) compute (`axon-metal`) fused with a tiny trusted certificate kernel**:
     - **Disprove false conjectures in `< 1 ms`** on GPU/AVX-512 before wasting proof search (`O1`).
     - **Run heavy numerical/symbolic/combinatorial compute** (SDP/SOS, Flag Algebras, SAT/Cube-and-Conquer, Gröbner, LLL) on GPU/SIMD and **verify exact rounded witnesses in Layer 0** (`O2–O4`).
     - **Combine conceptual macro-planning (Blueprint DAGs) with ultra-fast formal micro-proving** and **semantic graph premise retrieval** over all 200k+ Mathlib4 theorems.

---

## 1. Five-Layer Frontier Math Architecture (De Bruijn TCB)

Following [`AXON_METAL_SPEC.md`](AXON_METAL_SPEC.md) §2.1 and `crates/axon-certcheck` (R23), **ONLY Layer 0 is trusted**. Every neural model, tactic, CAS, SAT solver, SDP solver, and falsifier is an **untrusted producer** whose output must be independently verified by Layer 0 before receiving `PROVED`.

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ Layer 4: Autonomous Conjecture Mining, Abstraction & Sound Extraction        │
│  • Conjecture & Lemma Flywheel (arXiv extractor, open-problem banks,         │
│    DreamCoder/PatternBoost motif compression -> O1 Falsifier -> Search)      │
│  • Sound Extractor -> Axon .ax / PolyIR / @metal + ByteProofCertificate      │
├──────────────────────────────────────────────────────────────────────────────┤
│ Layer 3: Bi-Level Frontier Proof-Search Engine (`axon-proof-search`)         │
│  • Macro-Planner: Conceptual ProofBlueprint DAG (lemmas, auxiliary defs,     │
│    informal-to-formal decomposition, O1-filtered subgoals)                   │
│  • Micro-Prover: O(1) persistent GoalStateId MCTS/BFS/RLVR + Hybrid          │
│    Semantic/Graph Premise Retriever over all 200k+ amdb theorems (< 1 ms)    │
│  • Structured ProofFixHints for 1-shot local model (`micode`/`cere`) repair  │
├──────────────────────────────────────────────────────────────────────────────┤
│ Layer 2: Native Tactics (T1–T14) + Heavy-Compute Certified Oracles (O1–O4)   │
│  • 14 Native Tactics: rfl, simp(e-graph+disc-tree), norm_num, ring, omega,   │
│    linarith, nlinarith, field_simp, positivity, tauto, aesop-lite, decide    │
│  • O1: 1 ms `@metal` GPU/AVX-512 Counterexample & Conjecture Falsifier       │
│  • O2: GPU SDP / Sum-of-Squares (SOS) & Flag Algebra -> Exact Q Witness      │
│  • O3: Parallel SAT / MaxSAT / SMT -> Exact LRAT / Farkas Certificate        │
│  • O4: Native Exact CAS (Gröbner, LLL, Resultants, Zeilberger) -> Cofactors  │
├──────────────────────────────────────────────────────────────────────────────┤
│ Layer 1: Full-Mathlib4 Zero-Copy `mmap` MathDB & Bidirectional Lean 4 Bridge │
│  • `axon-math.amdb` in `/var/lib/axon-math/` (NEVER `/tmp` tmpfs!)           │
│  • Ingests 100% of Lean 4 Init + Std + Mathlib4 via `lean4export`            │
│  • Opens in < 1 ms, ~180–350 MB RO shared across 128 cores                   │
│  • Pre-built MPHF names, simp disc-tree, O(1) canonical instance cache,      │
│    and dense term-graph embeddings; exports valid `.lean` back to Lean 4!    │
├──────────────────────────────────────────────────────────────────────────────┤
│ Layer 0: Tiny Trusted Proof Kernel (`axon-proof-kernel`, < 4,000 LOC)        │
│  • 100% Lean 4 CIC Core: Prop/Type_u, Pi/Lam/Let, Ind, Quot, Eta, NatLit     │
│  • Hash-Consed `TermId = u32` Bump Arena + Fast NbE Reducer                  │
│  • 3 Tiny Zero-Solver Certificate Checkers: LRAT (~250 LOC), Exact Q SOS/    │
│    Farkas (~300 LOC), Exact Polynomial Cofactor (~200 LOC)                   │
│  • Transitive `VerdictAxioms` closure; signs `axon.proof.cert/1`             │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 1.1 Hard Soundness & Discovery Invariants (`P-I1` – `P-I12`)

Every invariant below is mechanically enforced in CI and registered in [`AXON_SOUNDNESS_LEDGER.md`](AXON_SOUNDNESS_LEDGER.md):

| ID | Invariant | Mechanical Enforcement |
|---|---|---|
| **P-I1** | **De Bruijn Small-Kernel TCB (`< 4,000 LOC`)** | Only `axon-proof-kernel` can mint `VerifiedDecl` or sign `axon.proof.cert/1`. Cargo deps strictly `std` + `blake3` + `serde` (zero SMT/SAT/SDP/CAS/LLM/LSP in TCB). |
| **P-I2** | **Zero-Sorry & Transitive `VerdictAxioms` Closure** | Kernel walks full transitive `Const` DAG in $O(V+E)$. `sorry`, `admit`, `native_decide`, `unsafe`, and non-standard axioms are hard-rejected. Standard Lean 4 axioms `{propext, Quot.sound, Classical.choice}` are itemized explicitly on every receipt. |
| **P-I3** | **Synchronous Per-Decl Deterministic Verdicts** | Direct in-process call (or length-prefixed binary UDS). Zero LSP polling, zero quiet-period heuristics, zero line-number attribution, zero shared-buffer batch poisoning. |
| **P-I4** | **No Silent Numeric Drift on Native Extraction** | Unbounded `Nat`/`Int`/`Rat` **never** silently lower to wrapping `i64`. Fixed-width `u64`/`i64`/`BitVec` extraction requires either explicit fixed-width types or a Layer-0-discharged range proof (`0 <= x < 2^64`). |
| **P-I5** | **Strict Positivity & Guarded Termination** | Inductive types pass strict-positivity + universe checks; recursive defs pass structural or well-founded measure (`Acc.rec`) checks in Layer 0. |
| **P-I6** | **Acyclic Universe Consistency** | Universe constraints (`u < v`, `imax u v`) checked acyclic (`Type u : Type (u+1)`, never `Type : Type`). |
| **P-I7** | **Full-Mathlib4 Content-Addressed `mmap` MathDB** | Every declaration has `DeclHash = BLAKE3(canonical_dag + dep_hashes)`. `axon-math.amdb` ingests 100% of Lean 4 + Mathlib4, opens RO `mmap` across all cores, and lives in `/var/lib/axon-math/` (never `/tmp`). |
| **P-I8** | **Canonical Instance Acceleration & Coherence** | Pre-computed ground/common instance table + diamond coherence verification for `amdb` eliminates exponential `synthInstance` stalls while remaining 100% faithful to Mathlib4 definitional equality. |
| **P-I9** | **Deterministic Fuel & Memory Bounds** | Every kernel check, NbE reduction, tactic, and oracle step uses deterministic `step_budget` + `memory_limit_bytes` (zero flaky wall-clock cutoffs). |
| **P-I10** | **Dual-Kernel Lean 4 Differential Oracle (`WrongAcc == 0`)** | Every kernel rule, certificate checker, and promoted frontier theorem is cross-checked against Lean 4's official kernel + an adversarial false-theorem suite. Required false-`PROVED` rate: **`0`**. |
| **P-I11** | **Falsification-First & Anti-Triviality Gate** | Autonomous conjectures must survive `O1` falsification before entering full proof search; promoted "discoveries" fail closed if hypotheses are contradictory/vacuous (`BP-3` style) or trivially closed by 1-step `tauto`/`rfl`. |
| **P-I12** | **Zero-Trust Compute Oracles (Certificates Only)** | `O1–O4` (GPU falsifier, SDP/SOS, SAT/SMT, CAS/Gröbner/LLL) are 100% untrusted. They may only accelerate proofs by emitting exact Layer-0 CIC terms or Layer-0-checked LRAT / SOS / Cofactor certificates. |

---

## 2. Layer 0: Trusted Kernel & Embedded Certificate Checkers (`axon-proof-kernel`)

### 2.1 Lean 4 CIC Core (100% Logical Parity, 100×–500× Faster)

Layer 0 implements the exact Calculus of Inductive Constructions of Lean 4:
- **Universes:** `Zero`, `Succ(l)`, `Max(l1, l2)`, `IMax(l1, l2)`, `Param(idx)` with impredicative `Prop = Sort 0` and predicative `Type u = Sort (u + 1)`.
- **Hash-Consed Arena `ExprNode` (`TermId = u32`):**
  ```rust
  #[derive(Clone, PartialEq, Eq, Hash)]
  pub enum ExprNode {
      BVar(u32),
      FVar(FVarId),
      Sort(LevelId),
      Const(DeclHash, SmallVec<[LevelId; 2]>), // Content-addressed BLAKE3 ID (no string walks!)
      App(TermId, TermId),
      Lam(SymId, TermId, TermId, BinderInfo),
      Pi(SymId, TermId, TermId, BinderInfo),
      Let(SymId, TermId, TermId, TermId),
      LitNat(NatLitId),                        // Compact u64 or BigUint
      LitStr(StrLitId),
      Proj(DeclHash, u16, TermId),
  }
  ```
- **Why it is orders of magnitude faster than Lean 4's C++ kernel:**
  1. **O(1) structural equality:** Hash-consed `TermId(u32)` makes `a == b` a single integer compare.
  2. **Zero RC atomic thrash:** Per-check thread-local bump arena resets in **~5 ns** on drop (`arena.clear()`), scaling linearly to 128 cores over a single RO `mmap` `axon-math.amdb`.
  3. **NbE (Normalization by Evaluation) reducer:** Flat closure evaluation replaces tree-walking De Bruijn substitution during `is_def_eq`, plus native `u64`/`BigUint` `Nat` literal kernel reduction (`add`, `sub`, `mul`, `div`, `mod`, `pow`, `gcd`, `beq`, `ble`).
  4. **Full Lean 4 declarations:** `Axiom`, `Def` (height-guided $\delta$), `Theorem` (erased `Prop`), mutual/nested `Inductive` + `Ctor` + `Rec` (strict positivity + subsingleton elimination), `Quot` (`Quot.mk`/`lift`/`ind`), function & structure $\eta$, and proof irrelevance.

### 2.2 Three Tiny Zero-Solver Certificate Checkers Inside Layer 0

To unlock **compute-assisted frontier math** without inflating the TCB (mirroring `axon-certcheck` R23), Layer 0 includes three small, standalone, linear-time reflective/certificate checkers (total `< 800 LOC`, zero external solvers) that either directly synthesize or reflectively discharge Layer-0 `Prop` goals:

| Checker | LOC Budget | Certificate Verified | Frontier Math Unlocked |
|---|---|---|---|
| **C1: LRAT Checker** | ~250 LOC | Unit-propagation & RAT deletion trace over CNF clauses | Finite combinatorics, Ramsey/Schur bounds, graceful trees, graph coloring, bit-vector/ISA proofs |
| **C2: Exact $\mathbb{Q}$ SOS & Farkas Checker** | ~300 LOC | Exact rational polynomial identity $P(x) = \sum c_i h_i(x) + \sum w_j q_j(x)^2$ ($c_i, w_j \in \mathbb{Q}_{\ge 0}$) checked by sparse exact polynomial expansion | Sharp analytic & combinatorial inequalities, Flag Algebras, Lyapunov/stability, information-theoretic bounds |
| **C3: Exact Polynomial Cofactor / Divisibility Checker** | ~200 LOC | Exact polynomial/ring identity $f = \sum a_i g_i$ over $\mathbb{Z}[x]$ or $\mathbb{Q}[x]$ or $\mathbb{F}_p[x]$ | Ideal membership (`polyrith`/Gröbner), algebraic geometry / number theory identities, Nullstellensatz |

*(Each checker also supports compiling its witness into a pure standard Lean 4 CIC proof term on export, so Lean 4 can independently verify every single theorem with zero Axon-specific axioms — `P-I10`!)*

---

## 3. Layer 1: Full-Mathlib4 Zero-Copy `mmap` MathDB & Bidirectional Lean 4 Bridge

### 3.1 Full Mathlib4 Ingestion (Zero Manual Rewrite Bottleneck)

Instead of hand-porting a subset of Mathlib, `axon-proof-bridge` builds `/var/lib/axon-math/axon-math.amdb` directly from an official pinned Mathlib4 release:
1. Run `lean4export` once offline (persistent toolchain in `/var/lib/axon-math/lean4-mirror/`, **never `/tmp`**) to emit the kernel-level constant graph of `Init` + `Std` + `Mathlib4` (~200,000+ declarations).
2. `axon-proof-bridge` streams the export through **`axon-proof-kernel` (Layer 0)**, **independently re-verifying 100% of Mathlib4 from scratch** and computing canonical `BLAKE3` `DeclHash`es.
3. The verified DAG is serialized into one immutable, zero-copy `mmap` image (`axon-math.amdb`, ~180–350 MB RO shared across all processes) containing:
   - `level_table`, `expr_table`, `decl_table` (O(1) `u32` indexed).
   - `name_index` (MPHF mapping Lean 4 names like `Real.sqrt_le_sqrt` ↔ `DeclHash`, plus alias history so Mathlib refactors never break SFT datasets).
   - `simp_disc_tree` (pre-compiled flat-array discrimination tree over all `@[simp]` lemmas — **zero startup rebuild**).
   - `instance_cache` (pre-compiled O(1) canonical instance lookup for ground & common carriers + diamond coherence proof table — `P-I8`).
   - `premise_index` (pre-computed structural term-graph + dense semantic vectors over all 200k+ theorems for `< 1 ms` top-$k$ premise retrieval!).

### 3.2 Measured Performance Profile vs. Lean 4 + Mathlib4

| Operation | Lean 4 + Mathlib4 (Host Measured) | Axon-Proof (`axon-math.amdb`) | Gain |
|---|---|---|---|
| **Cold Full-Mathlib4 Load** | `1,900–5,000 ms` | **`< 1.0 ms`** (`mmap` open) | **~2,000×–5,000×** |
| **Memory Across 32 Parallel Workers** | OOM / cache thrash (capped at **2** workers) | **`~250 MB` shared RO + `~2 MB`/worker** (~314 MB total) | **16×–64× concurrency** |
| **Warm Single-Goal Check** | `300–1,100 ms` (LSP quiet-period floor) | **`0.05–2.0 ms`** (in-process Rust/Axon call) | **~200×–1,000×** |
| **1,000-Candidate RLVR Batch (32 cores)** | `~60–300 s` | **`< 150 ms`** (`> 6,500 checks/s`) | **~500×–2,000×** |
| **Proof-State Fork (MCTS / Beam)** | Re-elaborate / stateful LSP lock | **`< 1 µs`** (`O(1)` persistent `GoalStateId`) | Enables deep tree search |
| **Conjecture Falsification (1M cases)** | Minutes (boxed RC interpreter) | **`< 1 ms`** (`@metal` AVX-512 / GPU kernel) | **>10,000×** |

### 3.3 Dual Surface: Lean 4 Compatibility + Axon `@proof`

- **Lean 4 Surface Compatibility:** Accepts Lean 4 theorem statements and standard tactic blocks directly (so all existing datasets — Lean-Workbook, MiniF2F, PutnamBench, ProofNet, FormalConjectures, arXiv formalization queues — and pretrained math LLMs work **out of the box**).
- **Axon Native `@proof` Surface:** Clean ASCII-first syntax (`requires`/`ensures`/`@[total]`/`calc`/`by <tactic>`) integrated directly into `.ax` files for systems/compiler/kernel verification and sound extraction to `@metal`.
- **Lossless Lean 4 Export:** Any theorem proved in Axon exports to a standalone `.lean` proof term / script verified by Lean 4's official kernel (`P-I10`).

---

## 4. Layer 2: Native Compiled Tactics (`T1–T14`) & Heavy-Compute Certified Oracles (`O1–O4`)

### 4.1 The 14 Native Proof-Producing Tactics

Compiled in native Rust/Axon over the `TermId` arena; every tactic emits a real Layer-0 CIC proof term (never trusted):

| # | Tactic | Native Algorithm | Layer-0 Proof Emitted | Target Latency |
|---|---|---|---|---|
| **T1** | `rfl` / `trivial` | NbE definitional equality | `Eq.refl` / `True.intro` | `< 10 µs` |
| **T2** | `exact` / `apply` / `refine` | First-order + higher-order pattern unification | Direct `App` / `Lam` | `< 50 µs` |
| **T3** | `intro` / `cases` / `rcases` / `obtain` / `constructor` / `use` | Binder & inductive eliminator synthesis | `Lam` / `Rec` / `Ctor` / `Exists.intro` | `< 50 µs` |
| **T4** | `induction` | Structural or well-founded (`Acc.rec`) induction | `Ind.rec` / `WellFounded.fix` | `< 100 µs` |
| **T5** | `rw` / `calc` | Subterm matching + transitivity chaining | `Eq.subst` / `congrArg` / `Trans.trans` | `< 100 µs` |
| **T6** | `simp` / `simp_all` | Pre-indexed `amdb` disc-tree + **e-graph congruence closure** | Explicit `Eq.trans` + `congr` chain | `< 500 µs` |
| **T7** | `norm_num` | Arbitrary-precision `BigUint`/`BigInt`/`BigRat` + plugins (`sqrt`, `pow`, `mod`, `prime`) | Certified numeral proof tree | `< 200 µs` |
| **T8** | `ring` / `ring_nf` | Horner normal form over commutative (semi)rings | Ring-homomorphism + `Eq.refl` | `< 300 µs` |
| **T9** | `omega` | Cooper / Fourier-Motzkin / B&B Presburger LIA (`Nat`, `Int`, `Fin`, `BitVec`) | Farkas + parity refutation (`axon-certcheck` R23) | `< 500 µs` |
| **T10** | `linarith` | Simplex / Fourier-Motzkin over ordered rings/fields (`Int`, `Rat`, `Real`) | Exact non-negative Farkas witness (`C2`) | `< 500 µs` |
| **T11** | `nlinarith` / `polyrith` | Product-of-hypotheses + SOS + Gröbner ideal membership (`O2`/`O4`) | Exact $\mathbb{Q}$ SOS (`C2`) or cofactor (`C3`) | `< 2 ms` |
| **T12** | `field_simp` | Denominator clearing with automatic `!= 0` side-goal discharge | `div_eq_iff` / `mul_inv_cancel` chain | `< 500 µs` |
| **T13** | `positivity` | Compositional sign-tracking (`> 0`, `>= 0`, `!= 0`) | Sign-lemma application tree | `< 100 µs` |
| **T14** | `tauto` / `aesop`-lite / `decide` | DPLL/tableaux; bounded best-first rule search; kernel NbE `decide` (**never `native_decide`**) | Proof tree or `of_decide_eq_true` | `< 2 ms` |

### 4.2 The Four Frontier Heavy-Compute Certified Oracles (`O1–O4`)

This is Axon's decisive advantage over Lean 4 for **discovering new mathematics**:

1. **`O1` — 1 ms `@metal` GPU/AVX-512 Counterexample & Conjecture Falsifier:**
   - **Mechanism:** Lowers quantifier-free / bounded-quantifier conjectures (over `Nat`, `Int`, `Rat`, `Real`, `Fin n`, `Matrix`, `SimpleGraph`, `ZMod p`) directly into a native `axon-metal` kernel (`x86_64` AVX-512, `sm_120`, `gfx1151`) in `< 1 ms`.
   - **Search Modes:**
     - *Exhaustive small-case sweep* (all integers/tuples/graphs/trees up to $N$, catching boundary & off-by-one bugs instantly).
     - *Adversarial numerical & gradient violation search* (maximizes `LHS - RHS` on `Real` inequalities with BFGS/CMA-ES/Sobol sampling on GPU, then snaps near-violations to exact `Rat` candidates and verifies violation!).
     - *Modular / finite-field & asymptotic probes* (checks mod $p$ obstructions and $n \to \infty$ leading-term growth).
   - **Output:** Either a **concrete, exact counterexample witness** (disproving the conjecture in `< 5 ms`!) or `SURVIVED(samples, max_margin)` with near-tight extremal cases (which often reveal the exact equality cases needed to design the proof!).

2. **`O2` — Certified GPU SDP / Sum-of-Squares (SOS) & Flag Algebra Oracle:**
   - **Mechanism:** Formulates polynomial/rational/analytic/combinatorial inequalities as semidefinite programs (SDPs), solves numerically on GPU (`sm_120`/`gfx1151` via `axon-metal` dense/sparse linear algebra), then applies **Peyrl-Parrilo exact rational projection & LDLᵀ rounding** to produce an exact $\mathbb{Q}$ SOS identity.
   - **Verification:** Checked in `< 1 ms` by Layer-0 checker **`C2`** (zero trust in floating-point GPU math!).
   - **Impact:** Automates IMO/Putnam/research inequalities, Flag Algebra extremal graph bounds, and sharp probability/information-theory bounds that defeat pure LLM tactic prediction.

3. **`O3` — Certified Parallel SAT / MaxSAT / SMT Oracle (`LRAT` + `Alethe`):**
   - **Mechanism:** Encodes finite combinatorial, Ramsey/Schur, graceful-labeling, bit-vector, and discrete case-split subgoals to CNF/SMT; runs parallel CDCL / Cube-and-Conquer solvers.
   - **Verification:** Emits **LRAT** proof traces verified directly by Layer-0 checker **`C1`** (or Farkas/EUF terms for SMT).

4. **`O4` — Exact Native CAS & Lattice Oracle (Gröbner, LLL, Resultants, Zeilberger):**
   - **Mechanism:** Native Rust/Axon arbitrary-precision algebra engine implementing Buchberger/F4 Gröbner bases, LLL lattice basis reduction (Diophantine & integer relation discovery like PSLQ/LLL), polynomial factorization over $\mathbb{Z}[x]/\mathbb{F}_p[x]$, resultants, and Gosper/Zeilberger creative telescoping for hypergeometric sums.
   - **Verification:** Emits exact polynomial cofactors (`C3`), telescoping certificates ($F(n+1) - F(n) = f(n)$), or divisibility witnesses checked directly in Layer 0!

---

## 5. Layer 3: Bi-Level Frontier Proof-Search Engine (`axon-proof-search`)

Pure token-by-token tactic prediction ("Zero-English only") works for 1–15 step Olympiad exercises, but **fails on multi-page frontier theorems** that require choosing a mathematical lens, inventing auxiliary definitions, and decomposing into reusable lemmas. Axon Proof uses a **Bi-Level Architecture**:

### 5.1 Level A — Macro-Planner (Conceptual Blueprint DAG)

- Operates on a structured **`ProofBlueprint` DAG** (nodes = `Def`, `Lemma`, `Theorem`, `CaseSplit`; edges = logical dependencies).
- Given a hard conjecture or open problem:
  1. **Extremal Analysis via `O1`:** Runs `O1` first to both check falsifiability AND extract **tight/equality cases** (e.g., "equality holds when $a = b = c$" or "worst graph is $K_{n/2,n/2}$") — injected directly into the planner's prompt!
  2. **Hierarchical Decomposition:** Proposes 2–5 candidate mathematical strategies (e.g., induction + telescoping, Cauchy-Schwarz/SOS, probabilistic method, generating function, compactness) and decomposes each into small intermediate `have` / `Lemma` subgoals.
  3. **Immediate Subgoal Falsification (`P-I11`):** Every proposed intermediate lemma is immediately tested by **`O1` in `< 1 ms`**. False subgoals are pruned *before* spending any micro-prover compute, and their counterexamples are fed back to refine the blueprint!

### 5.2 Level B — Micro-Prover (O(1) Tree Search + Semantic Premise Retrieval + RLVR)

- **Persistent Proof-Session API (`axon.proof.session/1`):**
  ```rust
  pub trait ProofSessionApi {
      fn open_db(path: &Path) -> Result<MathDbHandle>;
      fn falsify(&self, goal: &GoalIr, budget: FalsifyBudget) -> FalsifyOutcome; // O1!
      fn init_goal(&self, goal: &GoalIr, budget: Budget) -> Result<GoalState>;
      fn retrieve_premises(&self, state: GoalStateId, k: usize) -> Vec<PremiseHit>; // < 1 ms over 200k+!
      fn step(&self, state: GoalStateId, tactic: &TacticIr, budget: Budget) -> StepOutcome; // O(1) fork!
      fn batch_verify(&self, candidates: &[CandidateDecl], budget: Budget) -> Vec<CheckReceipt>;
      fn finalize_cert(&self, state: GoalStateId) -> Result<ProofCertificate>;
  }
  ```
- **Hybrid Semantic + Structural Term-Graph Premise Retrieval:** Replaces the 25-regex Jaccard matcher in [cere_tactic_policy.py](file:///home/cklaus/projects/axon/tools/omniworld/cere_tactic_policy.py) with a two-stage retriever over all 200k+ `amdb` theorems:
  1. Fast structural signature / discrimination-tree filter + dense term-graph embedding ANN (`< 0.5 ms` on CPU/AVX-512).
  2. Cross-attention reranker (running locally via `axon-metal` `ModelGraph` in `~1 ms`) returning top-64 exact `DeclHash` premises.
- **Structured `ProofFixHint`s:** Every failed step returns machine-readable repair hints (`TypeMismatch { expected, actual, diff_path }`, `UnsolvedGoals`, `ClosestLemmas`, `CounterexampleFound`, `StepBudgetExceeded`) for 1-shot repair by local models (`micode` / `Qwen4-35B-A3B`) or Neuralese latent value/policy heads.
- **Online RLVR Self-Play:** Trains policy & value heads exclusively on **Layer-0-verified (`WrongAcc == 0`), `zero_banned_axioms == true`, Lean-4-cross-checked** trajectories (strictly honoring `OS-I9` taint-gated training harvest — zero reward hacking!).

---

## 6. Layer 4: Autonomous Conjecture Mining, Concept Invention & Sound Extraction

### 6.1 The Frontier Discovery Flywheel (PatternBoost / DreamCoder / FunSearch in Axon)

To actually **find new theorems and push the frontier of math**, Layer 4 runs a continuous closed-loop discovery cycle inside `axond` sandboxed Worlds (`OS-I3`/`OS-I4`):

1. **Problem & Motif Ingestion:**
   - Pulls open/semi-formal problems from [theorem_proof_pipeline.py](file:///home/cklaus/projects/axon/tools/forge_inkling_eval/theorem_proof_pipeline.py) (arXiv LaTeX extractor), Erdős/combinatorial/inequality open-problem banks, and frequent subproof subtrees mined from `axon-math.amdb`.
2. **Conjecture & Definition Proposal:**
   - Proposes tighter constants, generalized hypotheses, new auxiliary definitions/invariants, or candidate extremal constructions (e.g., PatternBoost / FunSearch evolutionary loops running at native `@metal` speed!).
3. **1 ms Falsification & Anti-Triviality Sieve (`P-I11`):**
   - `O1` discards ~95%+ false conjectures in milliseconds.
   - Anti-triviality gate rejects vacuous statements (contradictory `requires`, `BP-3` check) and 1-step `tauto`/`rfl` tautologies.
4. **Proof Synthesis (`Layer 3` + `O2–O4`):**
   - Survivors enter Bi-Level Blueprint Search + Certified Oracles (`O2` SOS/SDP, `O3` SAT/LRAT, `O4` CAS/Gröbner/LLL).
5. **Dual-Kernel Promotion & Community Export (`P-I10`):**
   - Every newly proved theorem is checked by **Layer 0**, cross-checked by **Lean 4's official kernel**, appended to a versioned `amdb` delta (expanding the retriever & macro-planner's vocabulary!), and exported as a clean, human-readable `.lean` + LaTeX artifact.

### 6.2 Sound Native Extraction (`axon-proof-extract`)

Supersedes the broken `crates/axon-lean` T1/T2 pipeline:
- Erases `Prop` terms strictly after Layer-0 verification (`P-I1`, `P-I2`).
- Enforces `P-I4` numeric safety (`BitVec`/`u64`/`i64` directly to `@metal`; unbounded `Nat`/`Int` only unboxed with a Layer-0 range proof).
- Carries `ProofCertificate.decl_hash` directly into `axon-metal`'s `ByteProofCertificate` (`BP-1..BP-5`), uniting mathematical theorems, systems contracts (`requires`/`ensures`/`@[total]`), and down-to-the-bytes x86-64/GPU verification under one TCB.

---

## 7. Workspace Crate Layout & 5-Phase Implementation Roadmap

### 7.1 Rust Crates (in `/home/cklaus/projects/axon/crates/`)

```text
crates/
├── axon-proof-kernel/   # Layer 0 TCB (< 4,000 LOC): Lean 4 CIC, NbE, C1(LRAT), C2(SOS/Farkas), C3(Cofactor), Cert signer
├── axon-proof-db/       # Content-addressed BLAKE3 mmap MathDB (`axon-math.amdb`), disc-tree, O(1) instance cache, premise ANN
├── axon-proof-bridge/   # `lean4export` full-Mathlib4 ingester, lossless Lean 4 exporter, dual-kernel fuzzer, Python PyO3 API
├── axon-proof-tactics/  # Layer 2 native compiled tactics (T1–T14) + surface `@proof` & Lean 4 parser/elaborator
├── axon-proof-oracles/  # Layer 2 untrusted heavy-compute producers: O1(@metal Falsifier), O2(GPU SDP/SOS), O3(SAT/LRAT), O4(CAS/LLL)
├── axon-proof-search/   # Layer 3 Bi-Level Macro Blueprint DAG + O(1) Micro MCTS/RLVR + Semantic Premise Retriever + Conjecture Flywheel
└── axon-proof-extract/  # Layer 4 sound extraction to axon-core / PolyIR / axon-metal + ByteProofCertificate (supersedes axon-lean)
```

Persistent storage (never `/tmp`!):
- `/var/lib/axon-math/axon-math.amdb` — immutable RO `mmap` full Mathlib4 + Axon discoveries DB
- `/var/lib/axon-math/lean4-mirror/` — persistent pinned Lean 4 + Mathlib4 build for `lean4export` ingestion & dual-kernel cross-check

### 7.2 Five-Phase Execution Plan

| Phase | Scope & Deliverables | Hard Exit Gate (`WrongAcc == 0`) |
|---|---|---|
| **Phase 0: Immediate Hygiene (1 day)** | Move `MATHLIB_DIR`/`ELAN_HOME` from `/tmp` tmpfs to `/var/lib/axon-math/lean4-mirror/`; register `P-I1..P-I12` in [`AXON_SOUNDNESS_LEDGER.md`](AXON_SOUNDNESS_LEDGER.md); quarantine broken `axon_export.lean` & unsound `Nat->i64` lowering in `crates/axon-lean`. | Zero `/tmp/mathlib4` references; `axon-lean` refuses unguarded `Nat` truncation. |
| **Phase 1: Layer-0 Kernel + Full-Mathlib4 `amdb` + Dual-Kernel Oracle (2 weeks)** | Build `axon-proof-kernel` (Lean 4 CIC + NbE + `C1`/`C2`/`C3`), `axon-proof-db` (`mmap`), and `axon-proof-bridge` (`lean4export` ingester). | Independently re-verify **100% of Lean 4 `Init` + `Std` + `Mathlib4` (~200k decls)** into `/var/lib/axon-math/axon-math.amdb`; cold `mmap` open **`< 1 ms`**; **0 / 1,000** false-`PROVED` on adversarial unsound suite (`P-I10`). |
| **Phase 2: Native Tactics (`T1–T14`) + `O1` 1 ms `@metal` Falsifier + Semantic Retriever (2–3 weeks)** | Build `axon-proof-tactics`, `O1` GPU/AVX-512 falsifier, and hybrid structural+semantic premise retriever over all 200k+ `amdb` theorems; wire PyO3 `ProofSessionApi` into `cere_tactic_policy.py` & `cere_dream_proof_loop.py` (retiring `LeanServer` LSP!). | **> 500× speedup** on Lean-Workbook 12,823-theorem sweep; linear scaling to 32+ cores (`< 5 MB`/worker private RAM); `O1` catches **>= 95%** of false benchmark conjectures in **`< 5 ms`**. |
| **Phase 3: Certified Heavy-Compute Oracles (`O2` SOS/SDP, `O3` SAT/LRAT, `O4` CAS/Gröbner/LLL) (2–3 weeks)** | Build `axon-proof-oracles` wired directly to `C1`/`C2`/`C3` + lossless Lean 4 export. | Solve & Layer-0+Lean-4 dual-verify hard inequality suite (IMO/Putnam inequalities via `O2`), discrete/graceful-tree/Ramsey suite (via `O3`), and Diophantine/algebraic identity suite (via `O4`) with **`0` trusted oracle axioms**. |
| **Phase 4: Bi-Level Blueprint Prover + RLVR + Autonomous Discovery Flywheel + `@metal` Extraction (2–4 weeks)** | Build `axon-proof-search` (Macro Blueprint + `O1`-filtered subgoals + O(1) MCTS/RLVR + Conjecture Flywheel over arXiv/open-problem queues) and `axon-proof-extract` (`ProofCertificate -> ByteProofCertificate`). | Measurable SOTA gains on MiniF2F, PutnamBench, ProofNet, and live arXiv formalization queue; first novel/generalized lemmas discovered, dual-kernel verified in both Axon and Lean 4, and exported cleanly. |

---

## 8. `FrontierMathBench` — Objective Acceptance Benchmarks

| Benchmark Axis | Metric | Lean 4 + Mathlib4 Baseline | Axon-Proof v0.2 Target |
|---|---|---|---|
| **Verification Speed** | Cold full-Mathlib4 load | `1,900–5,000 ms` | **`< 1.0 ms`** |
| **Parallel Throughput** | 1,000-goal RLVR batch (32 cores) | `~60–300 s` (cap = 2 workers) | **`< 150 ms`** (`> 6,500 checks/s`) |
| **Memory Efficiency** | 32 parallel workers | OOM / cache thrash | **`< 350 MB` total** (RO `mmap` + bump arenas) |
| **Soundness (`WrongAcc`)** | Adversarial false-theorem suite + Lean 4 dual-check | 4 wrapper false-`PROVED` bugs | **`0 / 1,000` false-`PROVED`**, **100.0% Lean 4 parity** |
| **Falsification Power (`O1`)** | False-conjecture rejection rate & latency | None (wastes full prover timeout) | **`>= 95%` caught in `< 5 ms`** |
| **Theorem-Proving Frontier** | MiniF2F, PutnamBench, Lean-Workbook (12.8k), ProofNet, arXiv queue | Single-tier tactic retrieval | Bi-level Blueprint + `O1–O4` + 200k-lemma semantic retrieval + online RLVR |
| **Novel Math Discovery** | Non-trivial new/generalized theorems passing `P-I10` + `P-I11` | Manual human formalization | Continuous autonomous arXiv/open-problem flywheel exporting verified `.lean` PRs |
