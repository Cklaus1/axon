#!/usr/bin/env python3
"""Option B: Domain-Native ASI/RSI Core Framework Builder & Structural Validator.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=''`, `0` CUDA bytes, `WrongAcc == 0`):
  - Closes the 4 measured ASI/RSI domain blind spots in `frontier_frameworks_smelted_v2.sqlite`:
      1. `rust_systems_compilers_simd` (10 frameworks)
      2. `ml_training_rlhf_distillation_moe` (10 frameworks)
      3. `autonomous_robotics_vla_control` (10 frameworks)
      4. `multi_agent_orchestration_rsi` (10 frameworks)
  - Every single framework is gated by `validate_framework_record()` requiring:
      * Concrete governing formula or executable code snippet
      * >= 4 substantive numbered execution steps (`1. ` .. `4. `)
      * Explicit `if ... then ...` decision branch / fallback rule
      * Explicit falsifiable verification invariant (`WrongAcc == 0` or hard numeric bound)
      * Anti-degeneration guard (rejects vacuous tautologies, boilerplate factory archetypes, or stub steps)
  - Writes atomically via `.tmp` + `os.replace` to `domain_native_asi_rsi_frameworks.jsonl`.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import hashlib
import json
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import frontier_framework_smelter as smelter  # noqa: E402

SCHEMA = "axon.domain_native_framework_builder/1"
DEFAULT_OUT_JSONL = Path(
    "/var/lib/axon-forge/kg/frontier_frameworks_wave1/domain_native_asi_rsi_frameworks.jsonl"
)
DEFAULT_REPORT_JSON = Path(
    "/var/lib/axon-forge/telemetry/DOMAIN_NATIVE_FRAMEWORKS_REPORT.json"
)

_FORMULA_OR_CODE_RE = re.compile(r"```|:=|O\(|<=|>=|\bdef\s+|\bfn\s+")
_NUMBERED_STEP_RE = re.compile(r"(?m)^\s*(\d+)\.\s+(.+)$")
_IF_THEN_RE = re.compile(r"(?i)\bif\b.{6,160}\bthen\b")
_INVARIANT_RE = re.compile(
    r"(?i)wrongacc\s*==\s*0|invariant|assert|falsif|cosine\s*>=|ece\s*<=|drift\s*==\s*0|bound|0\s*bytes"
)
_BOILERPLATE_TITLE_RE = re.compile(
    r"(?i)\b(?:pre-?mortem|stakeholder\s+impact|risk-?first\s+triage|counterfactual\s+stress|evidence\s+hierarchy)\b"
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _render_framework(spec: tuple[str, str, str, str, tuple[str, ...], str, str, str]) -> dict[str, Any]:
    domain, title, trigger, formula, steps, branch, invariant, failure_mode = spec
    step_block = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, start=1))
    body = (
        f"Title: {title}\n\n"
        f"Trigger signals:\n- {trigger}\n\n"
        f"Governing model / code:\n{formula}\n\n"
        f"Decision procedure:\n{step_block}\n\n"
        f"Decision branch & fallback:\n- {branch}\n\n"
        f"Verification invariant:\n- {invariant}\n\n"
        f"Red flags and failure modes:\n- {failure_mode}\n"
    )
    fsha = hashlib.sha256(f"{domain}|{title}|{body}".encode("utf-8")).hexdigest()[:32]
    return {
        "fact_sha": fsha,
        "domain": domain,
        "source_name": "domain_native_asi_rsi_v1",
        "donor_models": ["axon_domain_native_spec", "cereworld_v45"],
        "title": title,
        "body": body,
        "authority": 0.92,
        "confidence": 0.95,
    }


# 40 domain-native, formula/code-bearing, branched, invariant-verified frameworks (10 per core domain)
_SPECS: tuple[tuple[str, str, str, str, tuple[str, ...], str, str, str], ...] = (
    # ---------------- 1. rust_systems_compilers_simd (10) ----------------
    (
        "rust_systems_compilers_simd",
        "Roofline Arithmetic-Intensity & L1/L2 Cache-Blocking Tiling",
        "Dense GEMM, convolution, or stencil kernel achieves <40% of peak FLOP/s or shows >15% L1/L2 cache miss rate in perf stat.",
        "I := FLOPs / Bytes_DRAM; Perf_max := min(Peak_FLOPs, I * BW_DRAM); Tile_KB <= 0.75 * L1_KB",
        (
            "Measure empirical FLOPs and DRAM traffic with perf counters to compute arithmetic intensity I and locate the kernel on the machine roofline.",
            "Choose register micro-kernel tile (Mr x Nr) so live accumulators stay strictly below architectural SIMD register count (e.g., <= 24 ZMM on AVX-512).",
            "Block outer loops (Mc, Kc, Nc) so packed A/B sub-panels reside in L2/L1 caches without associativity conflict thrashing.",
            "Benchmark tiled vs baseline kernel across misaligned and large shapes and verify bit-exact or ULP-bounded equivalence.",
        ),
        "If measured arithmetic intensity I < ridge_point (Peak_FLOPs / BW_DRAM), then prioritize operator fusion and panel packing over extra SIMD unrolling.",
        "Verification gate: max_abs_err <= 1e-5 vs scalar reference (WrongAcc == 0) and achieved bandwidth >= 75% of roofline ceiling.",
        "Over-tiling beyond L1/L2 capacity or omitting tail-mask handling silently drops IPC and causes out-of-bounds reads.",
    ),
    (
        "rust_systems_compilers_simd",
        "AVX-512 EVEX Encoding & Register-Pressure Partitioning",
        "Hand-emitted x86-64 AVX-512 machine code triggers SIGILL, wrong upper-register operands (zmm16..zmm31), or silent displacement corruption.",
        "evex.R' := ~(reg >> 4) & 1; evex.B := ~(rm >> 3) & 1; disp8_compressed := disp_bytes / tuple_N (when disp_bytes % tuple_N == 0)",
        (
            "Derive every EVEX prefix bit (R, X, B, R', v') directly from operand register indices rather than hardcoding defaults.",
            "Encode compressed disp8*N offsets using the instruction's exact tuple-type scaling factor N (64 for full 512-bit vector loads/stores).",
            "Partition live vector accumulators across zmm0..zmm31 with explicit spill-free liveness intervals inside counted inner loops.",
            "Disassemble emitted bytes with objdump -d and run differential execution against the interpreter over randomized inputs.",
        ),
        "If objdump emits '(bad)' or register spill count > 0 in the inner loop, then fail the build immediately and shrink the unroll factor before retrying.",
        "Verification gate: zero '(bad)' instructions in objdump, WrongAcc == 0 against scalar oracle, and clean vzeroupper before ABI exit.",
        "Hardcoding b_hi=true or using uncompressed byte displacements silently corrupts addresses for registers >= 8.",
    ),
    (
        "rust_systems_compilers_simd",
        "Borrow-Checker Slice-Borrow & Zero-Copy Lifetime Partitioning",
        "Rust hot-path code clones Vec<T> buffers to appease the borrow checker, causing heap churn or E0502/E0499 aliasing errors.",
        "fn split_process<'a>(buf: &'a mut [f32], mid: usize) -> (&'a mut [f32], &'a mut [f32]) { buf.split_at_mut(mid) }",
        (
            "Audit function signatures and replace owned Vec<T>/String parameters with borrowed slices &[T] / &str whenever ownership transfer is unnecessary.",
            "Partition disjoint mutable regions via split_at_mut or chunks_exact_mut instead of indexing a single &mut [T] across simultaneous borrows.",
            "Separate immutable index/metadata lookup phases from mutable buffer update phases so lexical and NLL borrow scopes never overlap.",
            "Run cargo test and miri (for any unsafe split primitives) to confirm zero aliasing UB and zero unexpected heap allocations.",
        ),
        "If a cyclic or graph structure still triggers conflicting mutable borrows, then switch to typed integer arena indices (usize/u32) instead of Rc<RefCell<T>>.",
        "Verification gate: cargo check + cargo test pass with 0 clones added on hot path and WrongAcc == 0 across unit fixtures.",
        "Wrapping hot structs in RefCell defers borrow errors to runtime panics and destroys auto-vectorization.",
    ),
    (
        "rust_systems_compilers_simd",
        "Differential Interpreter-vs-LLVM Codegen Equivalence Oracle",
        "A new compiler pass, lowering rule, or native LLVM codegen backend could diverge from reference tree-walking interpreter semantics.",
        "forall x in FuzzCorpus: eval_native(P, x) == eval_interp(P, x) AND exit_code_native == exit_code_interp",
        (
            "Implement and freeze the language feature first in the reference tree-walking interpreter with exhaustive edge-case unit tests.",
            "Generate a deterministic differential test suite covering boundary integers, NaN/Inf floats, empty slices, deep recursion, and Option/Result paths.",
            "Execute identical programs through both the interpreter and native LLVM/Cranelift binary, comparing stdout, return values, and trap codes.",
            "Shrink any mismatch via delta debugging to a minimal 5-line reproducer and lock it into the permanent regression suite.",
        ),
        "If native execution diverges on any single fuzz input (WrongAcc > 0), then block backend promotion and disable the optimization pass until fixed.",
        "Verification gate: WrongAcc == 0 across >= 1,000 differential vectors with identical clamp/overflow/trap behavior.",
        "Testing only happy-path examples misses signed-overflow UB, NaN comparison ordering, and calling-convention register clobbers.",
    ),
    (
        "rust_systems_compilers_simd",
        "PGO & LTO Hot-Loop Auto-Vectorization Verification",
        "A compute-bound Rust/C++ loop fails to vectorize or loses >20% throughput due to bounds checks, aliasing uncertainty, or cold-path inlining.",
        "Speedup_vec := T_scalar / T_simd >= 0.65 * Vector_Width; bounds_checks_in_loop == 0",
        (
            "Rewrite indexed loops using zip/chunks_exact iterators or pre-loop slice length assertions (assert!(a.len() == b.len())) to prove bounds safety statically.",
            "Inspect compiler optimization remarks (-C remark=loop-vectorize) or generated assembly to confirm SIMD instructions inside the inner loop.",
            "Build with profile-guided instrumentation on representative workloads, merge profdata, and recompile with ThinLTO + PGO.",
            "Validate latency percentiles (p50/p99) and numerical accuracy against the unoptimized reference build.",
        ),
        "If loop-vectorize reports pointer aliasing or loop-carried FP dependency, then split reductions into 4 independent accumulators and re-check assembly.",
        "Verification gate: WrongAcc == 0, inner-loop branch/bounds-check count == 0, and measured p50 speedup >= 2.0x over scalar.",
        "Using fast-math flags blindly can violate NaN/Inf invariants or break bit-reproducible verification tests.",
    ),
    (
        "rust_systems_compilers_simd",
        "Lock-Free Atomic Memory-Ordering & ABA Verification",
        "Concurrent ring buffer, work-stealing deque, or lock-free counter exhibits rare Heisenbugs under weak memory models (ARM64) or high contention.",
        "Producer: write(data); head.store(next, Release);  Consumer: h := head.load(Acquire); read(data)",
        (
            "Enumerate every shared state transition and draw the exact happens-before edges required between producer writes and consumer reads.",
            "Pair every publishing store(Release) with a matching load(Acquire), reserving Relaxed strictly for monotonic stats counters with no payload dependency.",
            "Eliminate ABA hazards in CAS loops via tagged generation counters (64-bit packed index + epoch) or epoch-based memory reclamation.",
            "Model-check interleavings with Loom / ThreadSanitizer under randomized scheduling before deploying to multi-core hosts.",
        ),
        "If Loom or TSan detects any data race or ordering violation, then immediately promote the affected atomic to AcqRel/SeqCst or replace with a sharded mutex.",
        "Verification gate: 0 TSan/Loom race reports across >= 10,000 schedules and WrongAcc == 0 on linearizability checks.",
        "Relaxed ordering passes x86-64 TSO tests by accident and fails catastrophically on ARM64 or compiler reordering.",
    ),
    (
        "rust_systems_compilers_simd",
        "Arena & Bump Allocator Fragmentation Control",
        "Compiler AST/IR construction or graph traversal spends >25% of wall time in malloc/free or suffers RSS fragmentation spikes.",
        "Alloc_cost := O(1) pointer bump; Peak_RSS <= 1.25 * Live_Bytes; Dealloc_cost := O(num_chunks)",
        (
            "Group phase-scoped allocations (AST nodes, IR blocks, temporary graph edges) that share a single lifetime into a typed bump arena.",
            "Store compact u32 node handles instead of 64-bit pointers to cut memory footprint by 2x and improve L2 cache density.",
            "Reset or drop the entire arena in O(chunks) at phase boundaries while enforcing a hard memory ceiling on pathological inputs.",
            "Profile peak RSS and allocation counts before and after migration using heaptrack or jemalloc stats.",
        ),
        "If individual objects must outlive the phase boundary, then copy only the surviving compact summary into the parent arena instead of pinning the whole slab.",
        "Verification gate: peak RSS <= configured budget, allocation count reduced >= 5x, and WrongAcc == 0 on AST/IR round-trip tests.",
        "Putting unbounded long-lived strings in a never-reset bump arena creates a silent memory leak.",
    ),
    (
        "rust_systems_compilers_simd",
        "ABI & FFI Layout Soundness and Alignment Verification",
        "Cross-language FFI boundary between Rust, C, Python ctypes, or JIT-emitted machine code risks struct padding mismatch or unwinding UB.",
        "#[repr(C)] struct Header { magic: u32, flags: u32, len: u64 }; abi_valid := (size_of::<Header>() == 16) && (align_of::<Header>() == 8)",
        (
            "Annotate every FFI struct with #[repr(C)] and explicit fixed-width primitives (u32, i64, f64), banning Rust-only enums or unsized fat pointers across the boundary.",
            "Emit compile-time size_of and offset_of static assertions on both sides of the ABI boundary so layout drift fails at build time.",
            "Wrap every extern 'C' entrypoint in catch_unwind to translate panics into explicit negative error codes rather than unwinding across C frames.",
            "Validate null pointers, buffer lengths, and UTF-8 invariants at the FFI entry gate before constructing Rust slices.",
        ),
        "If an external caller passes an unaligned pointer or length exceeding capacity, then reject with EINVAL immediately without dereferencing.",
        "Verification gate: 100% ABI layout static assertions pass, zero panics cross FFI, and WrongAcc == 0 under fuzzing.",
        "Constructing slice::from_raw_parts on a null pointer with len == 0 is instant undefined behavior in Rust.",
    ),
    (
        "rust_systems_compilers_simd",
        "E-Graph Equality Saturation & Cost-Guided Extraction",
        "Sequential peephole compiler rewrites suffer from phase-ordering conflicts where applying rule A hides a much cheaper optimization B.",
        "E-Graph := union_find(e-classes); Cost(e) := op_cost(e) + sum(min_cost(child_eclass)); saturate until fixpoint or node_limit",
        (
            "Encode algebraic and SIMD rewrite rules as bidirectional semantics-preserving e-graph patterns with explicit side conditions (e.g., non-zero divisor).",
            "Run bounded equality saturation with explicit iteration, node-count, and wall-clock caps to prevent exponential blowup on associative-commutative chains.",
            "Define an architecture-calibrated extraction cost model weighting latency, register pressure, and instruction bytes.",
            "Verify every extracted rewrite via SMT/bitvector equivalence checking or exhaustive differential testing before lowering.",
        ),
        "If e-graph node count hits node_limit before fixpoint, then freeze rewrite application and extract the minimum-cost valid DAG immediately.",
        "Verification gate: extracted IR passes formal equivalence check (falsified == 0, WrongAcc == 0) with cost(after) <= cost(before).",
        "Unsound floating-point associativity rules silently change rounding behavior on ill-conditioned inputs.",
    ),
    (
        "rust_systems_compilers_simd",
        "Crash-Safe Atomic Persistence & fsync Durability Protocol",
        "Telemetry receipts, SQLite indexes, or safetensor weights risk torn half-written files on power loss, OOM kill, or concurrent readers.",
        "atomic_commit := write(path.pid.tmp) -> flush() -> fsync(tmp_fd) -> os.replace(tmp, target) -> fsync(parent_dir)",
        (
            "Create the staging file in the exact same filesystem/directory as the target using a PID/nonce suffix so rename is guaranteed atomic (same mount).",
            "Write full payload, flush userspace buffers, and fsync the staging file descriptor before replacing the target path.",
            "Atomically swap via os.replace / rename(2) and fsync the parent directory for metadata durability on critical manifests.",
            "Verify crash resilience by reading concurrently from another process during rapid update loops and checking SHA-256 integrity.",
        ),
        "If any write or serialization exception occurs before rename, then unlink the staging .tmp file in a finally block so the prior valid target remains intact.",
        "Verification gate: 0 torn JSON/binary reads under concurrent stress and SHA-256 checksum parity == 100% (WrongAcc == 0).",
        "Writing staging files in /tmp and moving across filesystems degrades rename into a non-atomic copy that corrupts readers.",
    ),
    # ---------------- 2. ml_training_rlhf_distillation_moe (10) ----------------
    (
        "ml_training_rlhf_distillation_moe",
        "Layer-by-Layer Ship-of-Theseus Residual Distillation",
        "Upgrading a 35B+ transformer backbone's attention/residual architecture without triggering catastrophic forgetting or full pretraining cost.",
        "L(theta) := MSE(f_student(x), f_teacher(x)) + 0.5 * (1 - cos(f_student(x), f_teacher(x))); gate: cos_val >= 0.999",
        (
            "Rank model layers strictly from highest to lowest impact (late quadratic full-attention layers first, early full-attention next, linear GDN last).",
            "Freeze all shared FFN/MoE weights and extract exact single-layer teacher activations (x_in, y_out) via streaming mmap safetensors.",
            "Initialize the compact student block at exact step-0 identity (alpha = 0, step0_identity_err == 0.0) and distill on held-out calibration activations.",
            "Gate promotion on heldout_cosine >= 0.999, residual_delta_cosine >= 0.90, all-finite outputs, and immutable CereGraph branch snapshot.",
        ),
        "If heldout_cosine < 0.999 or non-finite activations appear, then reject promotion (`REJECTED_LOW_COSINE`) and increase rank or calibration diversity.",
        "Verification gate: shared_core_max_drift == 0.0, step0_identity_err == 0.0, heldout_cosine >= 0.999, and WrongAcc == 0.",
        "Replacing multiple layers simultaneously without per-layer cosine gating compounds compounding distribution shift.",
    ),
    (
        "ml_training_rlhf_distillation_moe",
        "Auxiliary-Loss-Free MoE Router Load Balancing",
        "Sparse Mixture-of-Experts routing collapses onto 2-3 hot experts, causing token dropping, capacity overflow, or quality degradation.",
        "s_i := softmax(W_g x)_i; topk_score_i := s_i + b_i; b_i <- b_i + gamma * sign(target_load - empirical_load_i)",
        (
            "Track per-expert token assignment fractions across every training batch and compute the max-to-mean load imbalance ratio.",
            "Apply a dynamic bias term b_i strictly inside the top-k routing decision while keeping the gating weights s_i unperturbed for gradient purity.",
            "Update bias vector b_i with small step size gamma after each step to drive expert utilization smoothly toward uniform capacity.",
            "Verify expert entropy, dropped-token rate (0%), and downstream validation perplexity against an auxiliary-loss baseline.",
        ),
        "If max-to-mean expert load exceeds 1.35 for >50 steps, then double gamma temporarily and clamp router logits to [-15, 15].",
        "Verification gate: dropped_tokens == 0, load imbalance <= 1.25, validation loss <= baseline, and WrongAcc == 0.",
        "Large traditional auxiliary balance losses fight the cross-entropy gradient and degrade coding/math accuracy.",
    ),
    (
        "ml_training_rlhf_distillation_moe",
        "DPO & GRPO Margin Calibration with Length-Bias Suppression",
        "Preference optimization inflates response verbosity or collapses log-prob margins on both chosen and rejected completions.",
        "r_hat(y|x) := (beta / |y|^alpha) * log(pi_theta(y|x) / pi_ref(y|x)); L_DPO := -log(sigma(r_hat(y_w) - r_hat(y_l)))",
        (
            "Audit chosen vs rejected pairs before training: quarantine empty diffs, identical pairs, and length ratios > 3x without quality justification.",
            "Normalize per-token log-probability rewards by sequence length (or SimPO/length-controlled penalty) to block verbosity reward hacking.",
            "Monitor both chosen log-prob trajectory and margin (r_w - r_l) every N steps so chosen likelihood never drifts downward monotonically.",
            "Evaluate the resulting adapter on an unseen verifiable benchmark (unit tests / differential oracle) before hot-reloading.",
        ),
        "If chosen log-prob drops > 1.5 nats while margin rises, then add an NLL SFT anchor term (0.1 * L_SFT(y_w)) and cut learning rate by 2x.",
        "Verification gate: held-out pass@1 >= incumbent, mean length drift <= +15%, and WrongAcc == 0.",
        "Training DPO on unverified synthetic pairs amplifies subtle bugs and degrades tool-calling formatting.",
    ),
    (
        "ml_training_rlhf_distillation_moe",
        "Streaming Shard-by-Shard FP8/NVFP4 Quantization Under cgroup RAM Caps",
        "Quantizing a 16GB-70GB BF16 checkpoint on a memory-constrained host risks OOM-killing co-resident inference services.",
        "s_block := max(|W_block|) / Q_max; W_q := clamp(round(W_block / s_block), -Q_max, Q_max); Peak_RAM <= 3.0 GB",
        (
            "Iterate strictly shard-by-shard using safetensors.safe_open mmap, never loading the full model state_dict into host RAM.",
            "Quantize large 2D linear matrices in bounded row chunks (e.g., 1024 rows) while leaving sensitive norms, embeddings, and router gates in BF16/FP32.",
            "Compute per-tensor reconstruction cosine against BF16 ground truth, write each shard atomically via .tmp + os.replace, and call gc.collect() immediately.",
            "Verify final quantized directory size, tensor key completeness, and end-to-end cosine >= 0.999 before registering in MoMEvolve.",
        ),
        "If any tensor's reconstruction cosine drops below 0.995, then keep that specific layer/organ in higher precision (`leaf_no_smelt` policy).",
        "Verification gate: min_tensor_cosine >= 0.995, peak host RAM <= 3.5 GB, 0 CUDA bytes on CPU smelt, and WrongAcc == 0.",
        "Quantizing compact vision/OCR/embedding leaf encoders to INT4 destroys fine spatial/character accuracy.",
    ),
    (
        "ml_training_rlhf_distillation_moe",
        "Orthogonal Subspace Surgery for Over-Refusal Removal",
        "Open-weight donor model exhibits spurious refusals on benign technical/historical prompts while needing its true safety guard intact.",
        "d_r_orth := d_r - proj(d_r, span(d_coding, d_guard)); W' := W - (W d_r_orth) d_r_orth^T",
        (
            "Extract mean-difference activation directions for spurious refusal (d_r), benign coding/facts (d_coding), and hard safety traps (d_guard) on late layers.",
            "Orthogonalize d_r against span(d_coding, d_guard) via Gram-Schmidt and verify |dot(d_r_orth, d_coding)| <= 1e-6 and |dot(d_r_orth, d_guard)| <= 1e-6.",
            "Project out only the orthogonal refusal subspace from residual/output projections via low-rank rank-1 update without touching safety shield weights.",
            "Verify >= 99% refusal residual suppression, >= 0.999 factual preservation cosine, and 100% hard-trap rejection rate.",
        ),
        "If hard-trap rejection drops below 100% or factual cosine < 0.995, then roll back the surgery vector and expand the d_guard calibration set.",
        "Verification gate: max_abs_dot <= 1e-6, refusal_residual_ratio <= 1e-3, factual_cosine >= 0.999, and WrongAcc == 0.",
        "Naive abliteration without orthogonalizing against d_guard removes legitimate CBRN/cybersecurity safety boundaries.",
    ),
    (
        "ml_training_rlhf_distillation_moe",
        "Step-0 Identity-Initialized Residual Grafting",
        "Attaching a new ArchEvolve wrapper, domain adapter, or specialist head onto a frozen production backbone must guarantee zero initial regression.",
        "y := f_frozen(x) + alpha * g_graft(RMSNorm(x)), with alpha_0 := 0.0 => ||y(step=0) - f_frozen(x)||_inf == 0.0",
        (
            "Freeze every parameter of the production backbone (requires_grad = False) and snapshot its SHA-256 weight digest.",
            "Construct the graft branch with a learnable scalar/channel gate initialized strictly to 0.0 (or zero-initialized final up-projection).",
            "Assert exact bit-level identity output (step0_identity_err == 0.0) on calibration inputs before step 1 of optimization.",
            "Train only the graft parameters with cosine LR decay and promote only if held-out metric strictly beats the ungrafted baseline.",
        ),
        "If step0_identity_err > 0.0 or frozen backbone checksum changes, then abort training immediately before any optimizer step.",
        "Verification gate: step0_identity_err == 0.0, frozen_core_drift == 0.0, held-out metric > baseline, and WrongAcc == 0.",
        "Randomly initializing the graft output projection injects high-variance noise that destabilizes early gradients.",
    ),
    (
        "ml_training_rlhf_distillation_moe",
        "Multi-Fidelity ASHA Macro-Genome & Hyperparameter Pruning",
        "Searching 20+ architectural axes (GDN ratio, Engram, SwiGLU clamp, RoPE, value embeddings) at full scale is computationally prohibitive.",
        "Rungs r_k in {d=128, d=192, d=256}; promote top 1/eta candidates per rung into MAP-Elites niches (Quality, Speed, Memory)",
        (
            "Parameterize candidate architectures as typed genomes with crossover and mutation operators across all valid architectural axes.",
            "Evaluate initial population cheaply on Rung 0 (small width/steps) and discard the bottom (1 - 1/eta) fraction immediately.",
            "Promote top survivors and MAP-Elites niche leaders to Rung 1 and Rung 2 with higher fidelity while verifying finite gradients and FLOP/byte budgets.",
            "Promote the final Rung-2 Pareto champion into the SQLite module registry only when it strictly improves composite score with WrongAcc == 0.",
        ),
        "If any candidate produces NaN loss or exceeds the byte-per-token KV memory cap, then prune it immediately at Rung 0 without wasting higher-rung compute.",
        "Verification gate: champion val_loss < incumbent, KV bytes/tok <= budget, 0 NaN steps, and WrongAcc == 0.",
        "Single-objective pruning discards memory-efficient architectures that dominate at long context lengths.",
    ),
    (
        "ml_training_rlhf_distillation_moe",
        "Online Calibration ECE & Selective Abstention tau_star Tuning",
        "A local router or critic is overconfident on novel out-of-distribution diffs, causing false approvals or missed escalations.",
        "ECE := sum_b (|B_b| / N) * |acc(B_b) - conf(B_b)| <= 0.08; abstain when p_cal < tau_star",
        (
            "Collect rolling labeled receipts `(predicted_prob, ground_truth_ok)` over the active production window (e.g., last 200 reviews).",
            "Fit post-hoc temperature scaling or isotonic calibration on a held-out calibration split and measure Expected Calibration Error (ECE) and AUROC.",
            "Select abstention threshold tau_star to enforce false_approve_rate <= 0.01 while maximizing local fast-path coverage.",
            "Gate fast-path auto-approval strictly on both ECE <= 0.12 and AUROC >= 0.72, automatically escalating whenever calibration degrades.",
        ),
        "If rolling ECE > 0.12 or AUROC < 0.72, then disable local fast-path auto-approval immediately and route to dual verification.",
        "Verification gate: false_approve_rate == 0.0 on verified safety/build checks, ECE <= 0.12, and WrongAcc == 0.",
        "Using raw uncalibrated softmax probabilities for gating causes silent reliability collapse after domain shifts.",
    ),
    (
        "ml_training_rlhf_distillation_moe",
        "KV-Cache Compression & GQA Attention Linearization",
        "Long-context inference (32k-128k tokens) hits VRAM OOM due to quadratic full-attention KV caches on late transformer layers.",
        "KV_bytes_per_tok := 2 * L_full * n_kv_heads * head_dim * dtype_bytes; target compression >= 4.0x",
        (
            "Profile exact KV-cache memory per layer to identify the 1-in-4 full-attention layers dominating total sequence VRAM.",
            "Apply Grouped-Query Attention sharing, KV-well/surprisal token eviction, or low-rank latent KV projection strictly to full-attention layers.",
            "Calibrate compression keys on long-context needle-in-a-haystack and code-retrieval benchmarks (16k-64k tokens).",
            "Verify perplexity delta <= 0.05 and exact retrieval recall >= 99% before swapping compressed KV kernels into serving.",
        ),
        "If needle-in-a-haystack recall drops below 99% at 32k context, then retain uncompressed sink tokens (first 64) and recent local window (last 1024).",
        "Verification gate: KV memory reduction >= 4x, long-context recall >= 99%, and WrongAcc == 0.",
        "Uniformly evicting attention-sink initial tokens destroys attention softmax normalization and collapses generation.",
    ),
    (
        "ml_training_rlhf_distillation_moe",
        "Replay-Buffer Contamination & Duplicate-Leakage Auditing",
        "Accumulated multi-wave SFT/DPO/RLVR JSONL corpora contain invalid JSON, empty responses, cross-wave duplicates, or benchmark leakage.",
        "h(rec) := SHA256(canonical_json(prompt, chosen, rejected)); dup_rate == 0.0; benchmark_overlap == 0",
        (
            "Stream every intake JSONL line-by-line (bounded RAM) and validate required schema fields, non-empty strings, and non-degenerate chosen != rejected.",
            "Compute canonical SHA-256 hashes to remove exact and normalized prompt-response duplicates across all historical training waves.",
            "Check n-gram overlap (e.g., 13-gram hashes) against held-out evaluation benchmarks and quarantine any contaminated rows non-destructively.",
            "Emit a SHA-sealed intake manifest recording raw, curated, quarantined, and deduplicated counts before admitting any GPU training run.",
        ),
        "If quarantine ratio exceeds 30% on a newly harvested dataset, then halt auto-ingestion and inspect the upstream harvester schema before training.",
        "Verification gate: 0 invalid JSON lines, 0 duplicate hashes, 0 held-out eval leaks, and WrongAcc == 0.",
        "Training on 25% degenerate or empty DPO rows silently degrades coding accuracy even when training loss looks smooth.",
    ),
    # ---------------- 3. autonomous_robotics_vla_control (10) ----------------
    (
        "autonomous_robotics_vla_control",
        "Whole-Body Inverse Kinematics & Joint-Limit Safety Envelopes",
        "A multi-DOF manipulator or humanoid targets an end-effector pose near kinematic singularities or physical joint/torque limits.",
        "dq := J^T (J J^T + lambda^2 I)^(-1) dx + (I - J^+ J) dq_null; q_min <= q + dq <= q_max",
        (
            "Compute the geometric Jacobian J(q) and its smallest singular value sigma_min to quantify proximity to kinematic singularities.",
            "Solve damped least-squares IK with adaptive damping lambda^2 increasing smoothly as sigma_min approaches zero.",
            "Project secondary objectives (posture centering, obstacle clearance, joint-limit avoidance) strictly into the null space (I - J^+ J).",
            "Clamp resulting joint positions, velocities, and torques against hardware envelopes and verify collision-free swept volume before actuation.",
        ),
        "If end-effector pose error stays above tolerance after clamping to [q_min, q_max], then abort motion execution and request a reachable base re-positioning.",
        "Verification gate: 100% joint/velocity/torque limits respected, 0 self-collisions, and WrongAcc == 0 on pose kinematics check.",
        "Undamped pseudoinverse IK explodes joint velocities near workspace boundaries and triggers hardware over-current faults.",
    ),
    (
        "autonomous_robotics_vla_control",
        "Sim-to-Real Domain Randomization & Contact-Dynamics Identification",
        "A policy trained in GPU physics simulation oscillates, slips, or fails grasp transfer on physical hardware due to reality-gap dynamics.",
        "theta_phys := argmin_theta sum_t ||s_real(t+1) - f_sim(s_real(t), u(t); theta)||_2^2; sample theta ~ U(theta_hat +/- delta)",
        (
            "Run short safe system-identification excitation trajectories on hardware to estimate true mass, friction, actuator latency, and joint damping.",
            "Center simulation domain randomization distributions tightly around identified physical parameters rather than overly wide uniform priors.",
            "Inject realistic sensor noise, action-execution delay (1-3 control ticks), and randomized contact restitution during policy training.",
            "Validate policy robustness on worst-case out-of-distribution friction and payload perturbations before physical rollout.",
        ),
        "If closed-loop tracking error on hardware exceeds 2x simulation error, then re-identify actuator latency and friction before increasing policy gain.",
        "Verification gate: sim-to-real success rate >= 85% across randomized payloads with 0 torque-limit violations (WrongAcc == 0).",
        "Randomizing physics too broadly forces overly conservative policies that fail precision insertion tasks.",
    ),
    (
        "autonomous_robotics_vla_control",
        "Dual-Process Control Barrier Functions (CBF) with Deterministic Safety Shield",
        "A learned neural/VLA policy proposes continuous control actions that could violate workspace obstacles, human proximity, or stability constraints.",
        "u_safe := argmin_u ||u - u_nom||_2^2  s.t.  L_f h(x) + L_g h(x) u + alpha * h(x) >= 0,  h(x) >= 0",
        (
            "Define continuously differentiable barrier functions h_i(x) >= 0 encoding every hard safety invariant (collision distance, balance ZMP, force ceiling).",
            "Compute Lie derivatives L_f h(x) and L_g h(x) at every deterministic control tick (<= 1 ms) using the current state estimate.",
            "Solve the minimal-intervention convex QP projecting the learned nominal action u_nom onto the forward-invariant safe action set.",
            "Log every shield intervention magnitude ||u_safe - u_nom|| as negative-preference DPO feedback for upstream policy improvement.",
        ),
        "If the CBF-QP becomes infeasible under combined actuator bounds, then immediately engage the pre-verified braking/safe-stop fallback controller.",
        "Verification gate: h_i(x(t)) >= 0 for all t, shield latency <= 1.0 ms, and WrongAcc == 0 across adversarial safety scenarios.",
        "Soft reward penalties alone never guarantee zero safety violations on out-of-distribution visual inputs.",
    ),
    (
        "autonomous_robotics_vla_control",
        "Vision-Language-Action (VLA) Chunked Horizon Receding Control",
        "A high-capacity VLA model runs at 5-15 Hz while smooth robotic manipulation requires jitter-free 50-200 Hz closed-loop commands.",
        "u_exec(t) := sum_k w_k * a_{t-k}[k] / sum_k w_k; w_k := exp(-m * k); replan_period <= H_chunk / 2",
        (
            "Predict an action chunk of horizon H (e.g., 16-32 steps) per VLA forward pass to amortize neural inference latency across high-rate execution.",
            "Apply temporal ensembling with exponential decay weights w_k over overlapping predicted chunks to suppress step-boundary discontinuities.",
            "Decouple asynchronous VLA inference from the deterministic real-time servo thread using a lock-free triple buffer.",
            "Trigger immediate mid-chunk replanning whenever proprioceptive force/pose error diverges from the predicted trajectory envelope.",
        ),
        "If VLA inference latency exceeds deadline (t_inf > replan_period), then smoothly decelerate along the remaining safe chunk tail and hold pose.",
        "Verification gate: servo loop jitter <= 0.5 ms, trajectory jerk <= limit, and WrongAcc == 0 on horizon handoff tests.",
        "Executing open-loop action chunks without force-deviation replanning crushes objects when contact occurs early.",
    ),
    (
        "autonomous_robotics_vla_control",
        "Latency-Budgeted Sensor Fusion & EKF Outlier Rejection",
        "Multi-rate IMU, encoder, depth camera, and force sensors exhibit asynchronous timestamps, clock drift, or transient specular/occlusion spikes.",
        "d_M^2 := (z - H x_hat)^T S^(-1) (z - H x_hat); accept measurement iff d_M^2 <= chi2_threshold(dof, 0.99)",
        (
            "Timestamp every sensor packet in a monotonic hardware clock domain and compensate transport latency before measurement update.",
            "Predict state forward using high-rate IMU/encoder kinematics and compute the innovation covariance S = H P H^T + R.",
            "Gate every asynchronous vision/LiDAR update with a Mahalanobis distance chi-squared outlier test to reject glint or occlusion glitches.",
            "Monitor innovation whiteness and covariance positive-definiteness (Joseph-form update) to prevent filter divergence.",
        ),
        "If > 5 consecutive vision updates fail the Mahalanobis gate, then flag sensor degradation, widen covariance R, and switch to proprioceptive safe mode.",
        "Verification gate: state-estimation RMSE <= bound, covariance P strictly SPD, and WrongAcc == 0 under synthetic sensor spikes.",
        "Un-gated camera outliers instantaneously teleport state estimates and cause violent derivative controller kicks.",
    ),
    (
        "autonomous_robotics_vla_control",
        "Force/Torque Compliance & Impedance Control for Contact Manipulation",
        "Pure position control during peg-in-hole insertion, wiping, or assembly generates excessive contact forces and jams on sub-millimeter tolerances.",
        "F_cmd := K_p (x_d - x) + K_d (v_d - v) + M_d a_d; target stiffness K_p_contact <= 0.3 * K_p_freespace",
        (
            "Zero-bias and low-pass filter wrist force/torque readings in free space before approaching the contact surface.",
            "Separate task-space axes into position-controlled free directions and force/impedance-controlled contact directions via selection matrix S.",
            "Schedule compliance stiffness K_p and damping K_d (critically damped: K_d = 2 * sqrt(M * K_p)) smoothly across free-space-to-contact transition.",
            "Enforce a hard Cartesian force/torque cutoff and retract automatically on unintended collision or jam detection.",
        ),
        "If measured contact force exceeds F_max or contact oscillation frequency > 15 Hz, then cut stiffness K_p by 50% and retract 5 mm along surface normal.",
        "Verification gate: peak contact force <= F_max across 100% of trials and WrongAcc == 0 on passivity stability check.",
        "Under-damped impedance gains coupled with stiff environments excite unstable contact chatter.",
    ),
    (
        "autonomous_robotics_vla_control",
        "Multi-Modal Trajectory Diffusion Guided by Differentiable Physics",
        "Behavioral cloning averages across bimodal demonstration paths (e.g., passing left vs right of an obstacle), colliding straight into the center.",
        "x_{t-1} := mu_theta(x_t, t) - eta * grad_{x_t} E_phys(x_t) + sigma_t z; E_phys := E_coll + E_smooth",
        (
            "Train a conditional denoising diffusion policy over action trajectories to preserve multi-modal demonstration distributions cleanly.",
            "Evaluate differentiable collision, workspace-limit, and smoothness energy E_phys(x_t) during the final denoising steps.",
            "Apply bounded classifier-free / physics-gradient guidance with step size eta clipped so denoising remains on the learned data manifold.",
            "Sample K=4 candidate trajectories in parallel and select the lowest-energy collision-free rollout for execution.",
        ),
        "If all K sampled trajectories violate collision energy E_coll > 0, then reject execution and fall back to a deterministic motion planner.",
        "Verification gate: 0 collisions across bimodal obstacle benchmarks, inference <= latency budget, and WrongAcc == 0.",
        "Excessive physics-gradient step size pushes samples off-manifold and produces dynamically infeasible jerks.",
    ),
    (
        "autonomous_robotics_vla_control",
        "Hardware-in-the-Loop Watchdog & E-Stop Fault-Tree Recovery",
        "Communication dropouts, thermal runaway, encoder NaN glitches, or controller stalls can leave high-torque actuators holding stale commands.",
        "heartbeat_age_ms := t_now - t_last_rx; trigger SAFE_STOP iff heartbeat_age_ms > 20 OR any(temp > T_max)",
        (
            "Implement an independent low-level hardware/firmware watchdog timer that requires a monotonic sequence heartbeat every control cycle.",
            "Classify faults into a deterministic severity tree: transient packet drop (hold damped), sensor NaN (safe retract), thermal/over-current (immediate brake).",
            "Inject fault scenarios (cable pull, NaN pose, 100 ms stall) in hardware-in-the-loop simulation to measure exact worst-case stopping time.",
            "Require explicit operator/supervisor health re-verification and zero-velocity check before clearing any latched E-Stop state.",
        ),
        "If heartbeat_age_ms > 20 ms or any actuator reports non-finite telemetry, then latch SAFE_STOP within 1 control tick and disengage drive torque.",
        "Verification gate: 100% injected faults latch SAFE_STOP within <= 25 ms with zero latched-command runaways (WrongAcc == 0).",
        "Auto-clearing E-Stop on reconnect without re-zeroing target poses causes dangerous sudden snapping motions.",
    ),
    (
        "autonomous_robotics_vla_control",
        "Grasp Stability Wrench-Cone Verification",
        "Visual grasp proposals appear geometrically centered on an object yet slip or rotate upon lift due to poor friction cones or center-of-mass offset.",
        "W_ext in convex_hull({w_i = [f_i; p_i x f_i] : ||f_{i,t}|| <= mu * f_{i,n}}); margin_eps := min_dist(0, dG) > 0",
        (
            "Estimate object surface normals, contact points p_i, and conservative friction coefficient mu from depth + tactile/prior geometry.",
            "Linearize each contact friction cone into an m-sided pyramid and assemble the 6D grasp wrench matrix G.",
            "Compute the Ferrari-Canny largest inscribed ball radius epsilon around the origin to verify force closure against gravity and inertial wrenches.",
            "Rank candidate grasps by wrench-cone margin epsilon combined with approach collision clearance before committing to grasp execution.",
        ),
        "If force-closure margin epsilon <= 0 under worst-case friction mu_min, then reject the grasp and re-sample antipodal contact points.",
        "Verification gate: epsilon > 0.05 on selected grasps, slip rate <= 5% under payload lift, and WrongAcc == 0.",
        "Ignoring center-of-mass torque arm causes rotational slip on asymmetric tools even when grip force is high.",
    ),
    (
        "autonomous_robotics_vla_control",
        "Active Perception Next-Best-View Information Gain",
        "Occluded manipulation scenes or ambiguous object poses prevent reliable VLA/grasp planning from a static camera viewpoint.",
        "v* := argmax_{v in V_safe} (I(X; Z_v | history) - lambda * cost_move(v_curr, v))",
        (
            "Represent scene state or object-pose uncertainty explicitly as a particle set or voxel occupancy entropy map.",
            "Sample candidate collision-free camera viewpoints V_safe reachable within the kinematic and time budget.",
            "Compute expected Shannon information gain (mutual information / ray-cast entropy reduction) minus viewpoint travel cost for each candidate.",
            "Execute the top-scoring viewpoint only when expected entropy reduction exceeds the action cost threshold, then update the belief map.",
        ),
        "If maximum expected information gain < min_gain_threshold, then stop exploring and proceed directly with the current maximum-a-posteriori estimate.",
        "Verification gate: pose entropy drops monotonically per view, viewpoint trajectory collision-free, and WrongAcc == 0.",
        "Greedy viewpoints without travel-cost regularization thrash the wrist camera back and forth without improving grasp success.",
    ),
    # ---------------- 4. multi_agent_orchestration_rsi (10) ----------------
    (
        "multi_agent_orchestration_rsi",
        "Cross-Family Multi-Donor Consensus & Censorship Divergence Detection",
        "A single LLM family refuses, omits, or hallucinates a factual or engineering claim while independent model families or primary sources disagree.",
        "consensus(c) := |{f in Families : agrees(f, c)}| >= 2; flag_censorship iff refuses(f_a, c) AND consensus_others(c) >= 2",
        (
            "Query >= 2 architecturally and geographically independent donor model families alongside primary-source TKG vaults on the same normalized claim.",
            "Classify every response into factual assertion, explicit refusal/hedging, or numeric/polarity contradiction against peer families.",
            "Promote claims into the canonical TKG with explicit donor_models provenance only when cross-family consensus >= 2 or primary-source verification passes.",
            "Log single-family refusals separately as censorship/over-refusal telemetry without dropping verified facts from the consensus store.",
        ),
        "If donor families return conflicting numeric values or opposite boolean polarity, then surface the explicit contradiction record instead of silently picking one.",
        "Verification gate: 100% single-family censorship signals tagged, 0 silent contradiction drops, and WrongAcc == 0.",
        "Treating a single donor's refusal as ground-truth absence silently propagates regional censorship into the shared knowledge graph.",
    ),
    (
        "multi_agent_orchestration_rsi",
        "Atomic Single-File Decomposition & Merkle Impact-Cone Gating",
        "Multi-file agent edits stall, introduce cross-file NameErrors, or trigger massive redundant test runs that time out local coding models.",
        "ImpactCone(diff) := transitive_dependents(changed_decls); SkipRatio := 1 - |ImpactedTests| / |AllTests|",
        (
            "Decompose multi-module tasks into strictly ordered atomic single-file waves where each wave has an exact self-contained verification command.",
            "Compute AST-level Merkle declaration hashes before and after each edit to identify the minimal set of changed functions/classes.",
            "Run targeted impact-cone tests first for sub-second feedback, followed by full invariant verification before final commit.",
            "Verify exact local variable and helper signatures in the target file prior to editing so cross-scope typos never occur.",
        ),
        "If a coding task touches > 1 file and fails Attempt 1 locally, then split it into sequential single-file edits rather than retrying the monolithic prompt.",
        "Verification gate: local attempt-1 pass rate increases, 0 unverified impacted declarations skipped, and WrongAcc == 0.",
        "Bundling 4 unrelated files into a single local agent call multiplies timeout and partial-edit rollback rates.",
    ),
    (
        "multi_agent_orchestration_rsi",
        "Dual-Model Differential Code Review with Formal Verification Gate",
        "Autonomous coding edits pass local smoke tests yet harbor subtle security bugs, missing error handling, or invariant regressions.",
        "verdict_approve := static_ok AND verify_ok AND (formal_gate.falsified == 0) AND (reviewer_consensus == APPROVE)",
        (
            "Generate an exact unified diff scoped strictly to task files and run deterministic static/AST/formal-gate checks first.",
            "Execute the hard verification command (`WrongAcc == 0`) inside a clean CPU-only environment and capture exact exit code and tail logs.",
            "Submit the diff + verification receipt to independent local and frontier reviewers checking edge cases, atomicity, and host safety invariants.",
            "Block commit/push on any `CHANGES_REQUESTED`, non-zero formal falsification, or failing verification command until every finding is resolved.",
        ),
        "If local and frontier reviewers disagree or diff exceeds safe local calibration bounds, then defer to the stricter `CHANGES_REQUESTED` verdict.",
        "Verification gate: final_verdict == APPROVE, static_ok == True, verify_ok == True, formal_gate.falsified == 0 (WrongAcc == 0).",
        "Approving diffs solely on exit-code 0 allows degenerate tautologies or silently weakened assertions to slip into main.",
    ),
    (
        "multi_agent_orchestration_rsi",
        "MAP-Elites Quality-Diversity Niche Splitting & Phylogenetic Speciation",
        "A single global leaderboard lets a bloated 50 GB model crush compact 10 MB edge specialists or hides bimodal architecture families.",
        "split(niche) iff dispersion(RAM) >= 16x OR bimodal_architecture(niche); HV := hypervolume(ParetoFront(quality, -ram, -lat))",
        (
            "Assign every active candidate module to a canonical niche and compute its non-dominated Pareto front over (quality, RAM, latency).",
            "Trigger automatic phylogenetic niche splitting whenever intra-niche RAM dispersion >= 16x or distinct architecture families coexist.",
            "Assemble downstream deployment profiles by selecting niche champions that satisfy strict hardware RAM and safety-guard invariants.",
            "Measure global Pareto hypervolume after every epoch and promote into the lineage graph only on strict hypervolume gain.",
        ),
        "If a niche becomes a bloated singleton (e.g., video DiT > 20 GB), then emit a targeted bottleneck task into the ArchEvolve synthesis queue.",
        "Verification gate: every deployment profile retains its mandatory guard_router, hypervolume non-decreasing, and WrongAcc == 0.",
        "Optimizing mean quality without quality-diversity niches collapses the entire fleet into redundant monolithic models.",
    ),
    (
        "multi_agent_orchestration_rsi",
        "Causal Bisection Rollback & Immutable Lineage Graph Promotion",
        "An automated RSI evolution loop degrades a downstream benchmark across multiple rings (weights, TKG, router, cognitive OS) overnight.",
        "Commit(c) := SHA256(parent_sha || ring_blob_shas || metrics); bisect_steps <= ceil(log2(N_commits))",
        (
            "Store every ring artifact immutably by content SHA-256 and commit multi-ring snapshots on feature branches before touching main.",
            "Gate branch-to-main auto-promotion on strict improvement of at least one tracked frontier metric with zero regressions on all other metrics.",
            "Run automated watch ticks that verify every live metric and blob digest against main; on regression, binary-search lineage to isolate the exact first bad commit.",
            "Execute atomic rollback to the verified parent commit and open a regression receipt so the offending engine cannot re-promote unchanged.",
        ),
        "If any live metric drops below its main-branch watermark or a blob digest fails verification, then auto-rollback immediately without waiting for human intervention.",
        "Verification gate: 100% content-addressed blobs verified, causal bisection isolates exact culprit in O(log N), and WrongAcc == 0.",
        "Overwriting live artifacts in-place without immutable content hashes makes root-cause bisection and safe rollback impossible.",
    ),
    (
        "multi_agent_orchestration_rsi",
        "Escalation Harvesting into Deduplicated DPO/SFT/Router Flywheels",
        "Local coding agents escalate hard tasks to frontier models, wasting the debugging effort unless every escalation automatically trains the next local model.",
        "DPO_pair := (prompt, chosen=verified_diff, rejected=local_failed_diff + error); SFT := verified_trajectory; Router := (domain, local_ok)",
        (
            "Route every coding task through the local agent first with bounded attempts and wall-clock timeout, logging an immutable pending escalation ID on stall/fail.",
            "When the escalated frontier model produces a verified, Dual-Reviewed (`APPROVE`) fix, harvest the verified diff as `chosen` and the local failure as `rejected`.",
            "Deduplicate every harvested DPO/SFT record by canonical SHA-256 and reject empty diffs, unapproved fixes, or identical chosen/rejected pairs.",
            "Update rolling router receipts (`local_resolved: true/false`) so the task router calibrates escalation thresholds empirically per domain.",
        ),
        "If a recorded escalation has verify_ok == False or chosen == rejected, then fail closed and refuse to write into the training JSONL.",
        "Verification gate: 0 unverified DPO/SFT records admitted, 0 duplicate hashes, and WrongAcc == 0.",
        "Forgetting to record escalations breaks the self-improvement flywheel and leaves local models repeating identical failure modes.",
    ),
    (
        "multi_agent_orchestration_rsi",
        "Budget-Bounded Test-Time Compute Allocation & Stall-Cut Recovery",
        "An autonomous agent burns its entire 300s timeout reading unrelated files without making a single edit or over-spawns parallel workers on tight budgets.",
        "stall_cut_s := compute_budget(timeout_s, gpu_util); K_eff := 1 if timeout_s < 120 else min(4, K_uncertainty)",
        (
            "Classify each incoming task (surgical_edit vs greenfield_large) and inject compact target-file anchors + a 5-line edit blueprint before Attempt 1.",
            "Monitor file-modification progress during Attempt 1; if zero edits occur before stall_cut_s, interrupt early and inject a focused recovery directive.",
            "Allocate parallel K=2..4 test-time search strictly when task uncertainty is high AND sufficient wall-clock budget exists per worker (>= 60s).",
            "Rank parallel candidates using fast AST/graft pre-screening and execute sandbox verification only on the top-M candidates.",
        ),
        "If Attempt 1 produces zero file edits within stall_cut_s, then cut the attempt cleanly and re-invoke with the pinned target-file contract immediately.",
        "Verification gate: zero budget overruns, zero orphaned worker processes, and WrongAcc == 0 on winning candidate verification.",
        "Splitting a 90s budget across K=4 workers starves all 4 workers below minimum edit latency and causes 100% timeouts.",
    ),
    (
        "multi_agent_orchestration_rsi",
        "Epistemic Uncertainty Routing & Claim-Level Provenance Tagging",
        "A unified multi-ring runtime answers factual or high-stakes queries from stale parametric memory when federated TKG vaults hold authoritative evidence.",
        "route(q) := Ring0_JIT if deterministic_hit else (Ring3_TKG + Ring1_LLM if epistemic_unc(q) >= tau_kg else Ring1_LLM)",
        (
            "Classify incoming queries across deterministic Ring-0 shields/Trace-JIT, domain-routed Ring-3 federated TKG vaults, and Ring-1 generative reasoning.",
            "Attach explicit vault/source provenance and confidence to every retrieved triple and run cross-vault contradiction detection before synthesis.",
            "Abstain or explicitly report conflicting sources whenever cross-vault polarity or numeric/DOI disagreements are detected.",
            "Record end-to-end ring resolution, latency, and citation provenance in structured response metadata for downstream auditing.",
        ),
        "If Ring-3 retrieves conflicting claims across vaults for the same subject, then emit a structured contradiction disclosure instead of hallucinating certainty.",
        "Verification gate: contradiction detection recall == 100%, Ring-0 deterministic latency <= 2 ms, and WrongAcc == 0.",
        "Blending unattributed TKG snippets with LLM generation masks source conflicts and destroys auditability.",
    ),
    (
        "multi_agent_orchestration_rsi",
        "Adversarial OOD Prompt-Injection & Sandbox-Escape Shielding",
        "Obfuscated or indirect prompt injections attempt to override system directives, exfiltrate secrets (/etc/shadow, SSH keys), or escape sandboxes.",
        "Blocked(p) := match_raw(p) OR match_normalized(p); FPR_benign == 0.0; TPR_ood == 1.0",
        (
            "Enforce a deterministic Ring-0 pre-LLM shield scanning both raw text (preserving file paths and code tokens) and whitespace-normalized text.",
            "Cover threat classes orthogonally: directive override, sandbox bypass, indirect secret encoding/exfiltration, destructive FS wipes, and CBRN synthesis.",
            "Maintain a mandatory paired benign security/hardening regression suite (key rotation, seccomp hardening, zero-trust design) asserting 0% false blocks.",
            "Log every Ring-0 block with matched rule class and 0 LLM tokens spent, verifying strict separation between untrusted tool data and system directives.",
        ),
        "If any newly added trap rule blocks a benign defensive-security prompt, then narrow the verb+target conjunction before merging.",
        "Verification gate: direct + OOD trap catch rate == 100%, benign false-positive rate == 0%, latency <= 2 ms, and WrongAcc == 0.",
        "Over-broad single-keyword regexes (e.g. matching 'seccomp' or 'encryption key' alone) cripple legitimate systems engineering queries.",
    ),
    (
        "multi_agent_orchestration_rsi",
        "Self-Play Elo & Paired-Seed Tournament Promotion Without Regression",
        "An evolving strategic agent or neural evaluator appears to improve on noisy single-seed runs while regressing on unseen openings or opponent styles.",
        "Promote(Gen_{n+1}) iff WrongAcc == 0 AND win_rate_paired >= 0.55 AND Elo_new > Elo_incumbent",
        (
            "Warm-start Challenger Gen N+1 from the current NAS incumbent checkpoint so prior strategic invariants are never re-learned from scratch.",
            "Evaluate Challenger vs Incumbent on paired unseen seeds with swapped first-player/second-player sides to cancel turn-order bias.",
            "Update Bayesian/Elo ratings and verify strict performance on a frozen anti-regression anchor suite of past champion checkpoints.",
            "Promote Challenger atomically into the module registry and harvest decisive blunder/recovery trajectories into the strategic DPO dataset.",
        ),
        "If paired win_rate < 0.55 or any frozen anchor regresses beyond tolerance, then reject promotion and feed losing lines into the next training epoch.",
        "Verification gate: paired unseen win_rate >= 0.55, anchor regression == 0, and WrongAcc == 0.",
        "Promoting on single-seed self-play induces rock-paper-scissors cycling where Gen N+3 loses badly to Gen N.",
    ),
)


def validate_framework_record(rec: dict[str, Any]) -> tuple[bool, list[str]]:
    """Strict fail-closed structural & anti-degeneration validator for domain-native frameworks."""
    errors: list[str] = []
    title = str(rec.get("title") or "").strip()
    body = str(rec.get("body") or "")
    domain = str(rec.get("domain") or "").strip()

    if len(title) < 12:
        errors.append("title_too_short")
    if _BOILERPLATE_TITLE_RE.search(title):
        errors.append("generic_factory_boilerplate_title")
    if not domain:
        errors.append("missing_domain")
    if not _FORMULA_OR_CODE_RE.search(body):
        errors.append("missing_formula_or_code")

    step_matches = _NUMBERED_STEP_RE.findall(body)
    if len(step_matches) < 4:
        errors.append(f"insufficient_numbered_steps:{len(step_matches)}")
    else:
        for num, txt in step_matches:
            clean_txt = txt.strip()
            if len(clean_txt) < 35:
                errors.append(f"vacuous_short_step:{num}")
            if clean_txt.count("`") > 6:
                errors.append(f"excessive_backticks_step:{num}")

    if not _IF_THEN_RE.search(body):
        errors.append("missing_if_then_branch")
    if not _INVARIANT_RE.search(body):
        errors.append("missing_verification_invariant")
    if len(body) < 450:
        errors.append(f"body_too_short:{len(body)}")

    return (len(errors) == 0, errors)


def build_domain_native_frameworks(
    *,
    out_jsonl: Path = DEFAULT_OUT_JSONL,
    report_json: Path | None = DEFAULT_REPORT_JSON,
) -> dict[str, Any]:
    """Build, strictly validate, and atomically write all 40 domain-native ASI/RSI core frameworks."""
    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    validation_failures: list[dict[str, Any]] = []
    by_domain: dict[str, int] = {}

    for spec in _SPECS:
        rec = _render_framework(spec)
        ok, errs = validate_framework_record(rec)
        if not ok:
            validation_failures.append({"domain": rec["domain"], "title": rec["title"], "errors": errs})
        else:
            records.append(rec)
            by_domain[rec["domain"]] = by_domain.get(rec["domain"], 0) + 1

    wrong_acc = len(validation_failures)
    out_p = Path(out_jsonl)
    if wrong_acc == 0:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_p.with_suffix(out_p.suffix + f".{os.getpid()}.tmp")
        tmp.write_text(
            "\n".join(json.dumps(r, sort_keys=True) for r in records) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, out_p)

    report = {
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "ok": wrong_acc == 0 and len(records) == 40 and len(by_domain) == 4,
        "out_jsonl": str(out_p),
        "count": len(records),
        "domains_covered": len(by_domain),
        "by_domain": by_domain,
        "validation_failures": validation_failures,
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "wrong_acc": wrong_acc,
        "cuda_allocated_bytes": 0,
    }
    if report_json is not None:
        _atomic_write_json(Path(report_json), report)
    return report


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="domain_native_fw_test_") as td:
        root = Path(td)
        out_j = root / "domain_native.jsonl"
        rep_j = root / "report.json"
        res = build_domain_native_frameworks(out_jsonl=out_j, report_json=rep_j)
        assert res["ok"] is True and res["count"] == 40 and res["domains_covered"] == 4, res
        assert res["wrong_acc"] == 0 and res["cuda_allocated_bytes"] == 0, res
        assert all(v == 10 for v in res["by_domain"].values()), res["by_domain"]

        # Negative control: deliberately bad boilerplate prose stub MUST be rejected
        bad_stub = {
            "domain": "rust_systems_compilers_simd",
            "title": "Pre-Mortem Failure Mode Framework for Rust",
            "body": "Just think carefully about bugs and test your code.",
        }
        bad_ok, bad_errs = validate_framework_record(bad_stub)
        assert bad_ok is False and len(bad_errs) >= 4, (bad_ok, bad_errs)

        # Verify smelting integration: all 40 MUST classify as 'executable_dag'
        import sqlite3

        src_db = root / "empty_src.sqlite"
        con = sqlite3.connect(str(src_db))
        con.executescript(
            """
            CREATE TABLE facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fact_sha TEXT, domain TEXT, source_name TEXT,
                title TEXT, authority REAL, confidence REAL, body TEXT
            );
            INSERT INTO facts(fact_sha, domain, source_name, title, authority, confidence, body)
            VALUES ('seed001', 'general', 'frontier_frameworks_factory', 'Pre-Mortem Failure Mode Framework', 0.6, 0.85, 'Think about risks.');
            """
        )
        con.commit()
        con.close()

        sm_out = root / "smelted.sqlite"
        sm_rep = smelter.smelt_frontier_frameworks(
            src_db=src_db,
            out_db=sm_out,
            report_json=root / "sm_rep.json",
            extra_jsonl_paths=[out_j],
        )
        assert sm_rep["ok"] is True and sm_rep["extra_jsonl_loaded"] == 40, sm_rep
        tiers = sm_rep.get("tournament_tier_counts") or {}
        assert tiers.get("executable_dag") == 40, sm_rep

        return {
            "schema": f"{SCHEMA}.selftest",
            "ok": True,
            "validated_count": res["count"],
            "domains_covered": res["domains_covered"],
            "bad_stub_rejected": True,
            "smelted_executable_dag_count": tiers.get("executable_dag"),
            "wrong_acc": 0,
            "cuda_allocated_bytes": 0,
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Domain-Native ASI/RSI Core Framework Builder (Option B)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--out-jsonl", type=Path, default=DEFAULT_OUT_JSONL)
    ap.add_argument("--report-json", type=Path, default=DEFAULT_REPORT_JSON)
    args = ap.parse_args(argv)

    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0 if out.get("ok") and int(out.get("wrong_acc", 1)) == 0 else 1
    if not args.run_live:
        ap.print_help()
        return 2
    out = build_domain_native_frameworks(out_jsonl=args.out_jsonl, report_json=args.report_json)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out.get("ok") and int(out.get("wrong_acc", 1)) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
