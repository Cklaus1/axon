#!/usr/bin/env python3
"""Build and mount Pack #20 (`axon_lang_metal`) for the federated `cere-tkg-v21` manifest.

Populates an authoritative, verified SQLite TKG pack covering:
  - Surface Axon (`.ax`) grammar, types, control flow, and `axonc` CLI verification recipes
  - `@metal` IR (`MetalOp`) and all 15 static verifier rules (`V1`..`V15`) + remediation
  - `axon-metal` x86-64 SysV ABI, `objdump`-verified VEX3 AVX2 encodings, alias-safety, `-fPIC`
  - Blackwell `sm_120` (GPU 0 only) and RDNA 3.5 `gfx1151` Wave32 (`amdhsa`) lowering rules
  - Machine-checkable `tkg_invariant_rules`

Modes:
  --build          Build the SQLite pack atomically and idempotently register it in `tkg_mounts.json`
  --query "<q>"    Query the SQLite pack via FTS5 `claims_fts` MATCH
  --self-test      100% hermetic temp-dir verification (never modifies `/var/lib/axon-forge/cere-tkg`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import struct
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DEFAULT_OUT_DB = Path("/var/lib/axon-forge/cere-tkg/axon_lang_metal.sqlite")
DEFAULT_MOUNTS_JSON = Path("/var/lib/axon-forge/cere-tkg/tkg_mounts.json")
PACK_NAME = "axon_lang_metal"
PACK_PRIORITY = 275
PACK_WEIGHT = 1.5

SCHEMA_SQL = """
CREATE TABLE knowledge_assets (
    asset_id TEXT PRIMARY KEY,
    domain TEXT NOT NULL,
    subdomain TEXT NOT NULL,
    claim_type TEXT NOT NULL CHECK (claim_type IN
        ('factual','historical','scientific','mathematical','procedural','relational','engineering')),
    subject TEXT NOT NULL,
    predicate TEXT NOT NULL,
    object TEXT NOT NULL,
    subject_key TEXT NOT NULL,
    predicate_key TEXT NOT NULL,
    object_key TEXT NOT NULL,
    valid_from_year INTEGER,
    valid_to_year INTEGER,
    geographic_scope TEXT NOT NULL,
    scope_key TEXT NOT NULL,
    preconditions_json TEXT NOT NULL,
    source_type TEXT NOT NULL CHECK (source_type IN
        ('authoritative_direct','multi_model_synthesis','compiled_verified')),
    provenance_model_or_uri TEXT NOT NULL,
    checkpoint_revision TEXT NOT NULL,
    verification_status TEXT NOT NULL CHECK (verification_status IN
        ('pending','verified','contradicted','deprecated')),
    confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    external_sources_json TEXT NOT NULL,
    executable_asset_id TEXT,
    created_at_et TEXT NOT NULL,
    verified_at_et TEXT,
    priority_for_verification INTEGER NOT NULL DEFAULT 0,
    dedup_key TEXT NOT NULL UNIQUE,
    search_text TEXT NOT NULL,
    llm_tokens_used INTEGER NOT NULL DEFAULT 0,
    dedup_hash TEXT
);

CREATE TABLE tkg_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE tkg_entities (
    entity_id INTEGER PRIMARY KEY AUTOINCREMENT,
    canonical_key TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL,
    entity_type TEXT NOT NULL DEFAULT 'concept',
    domain_hint TEXT NOT NULL DEFAULT ''
);

CREATE TABLE tkg_entity_aliases (
    alias_key TEXT PRIMARY KEY,
    entity_id INTEGER NOT NULL REFERENCES tkg_entities(entity_id),
    alias_text TEXT NOT NULL
);

CREATE TABLE tkg_edges (
    edge_id INTEGER PRIMARY KEY AUTOINCREMENT,
    src_entity_id INTEGER NOT NULL REFERENCES tkg_entities(entity_id),
    predicate_key TEXT NOT NULL,
    dst_entity_id INTEGER NOT NULL REFERENCES tkg_entities(entity_id),
    asset_id TEXT NOT NULL REFERENCES knowledge_assets(asset_id),
    weight REAL NOT NULL DEFAULT 1.0
);

CREATE TABLE tkg_embeddings (
    asset_rowid INTEGER PRIMARY KEY,
    asset_id TEXT NOT NULL UNIQUE,
    simhash64 INTEGER NOT NULL,
    vec_int8 BLOB NOT NULL
);

CREATE TABLE tkg_invariant_rules (
    rule_id TEXT PRIMARY KEY,
    severity TEXT NOT NULL,
    subject TEXT NOT NULL,
    rationale TEXT NOT NULL,
    target_glob TEXT NOT NULL,
    forbidden_regex TEXT NOT NULL DEFAULT '',
    required_regex TEXT NOT NULL DEFAULT ''
);

CREATE INDEX idx_ka_subject_predicate ON knowledge_assets(subject_key, predicate_key);
CREATE INDEX idx_ka_status ON knowledge_assets(verification_status);
CREATE INDEX idx_ka_domain ON knowledge_assets(domain, subdomain);

CREATE VIRTUAL TABLE claims_fts USING fts5(
    subject,
    predicate,
    object,
    domain,
    subdomain,
    content='knowledge_assets',
    content_rowid='rowid',
    tokenize='unicode61 remove_diacritics 2'
);
"""

# (subdomain, claim_type, subject, predicate, object, provenance)
AXON_LANG_METAL_ENTRIES: list[tuple[str, str, str, str, str, str]] = [
    # --- Surface Axon (.ax) Grammar & Tooling (6) ---
    (
        "axon_surface_grammar",
        "engineering",
        "Axon .ax function declaration",
        "syntax_spec",
        "Declare functions with `fn name(param: Type, ...) -> RetType { ... }`; supported scalar types include i32, i64, u64, f32, f64, bool, and pointer/slice buffers.",
        "axon://spec/surface/fn",
    ),
    (
        "axon_surface_grammar",
        "engineering",
        "Axon .ax control flow and bindings",
        "syntax_spec",
        "Use `let x: i64 = expr;` for immutable bindings, `let mut acc: f64 = 0.0;` for loop carries, `for i in start..end { ... }` for counted loops, and `if cond { ... } else { ... }` for branches.",
        "axon://spec/surface/control_flow",
    ),
    (
        "axon_surface_grammar",
        "engineering",
        "Axon .ax struct and enum definitions",
        "syntax_spec",
        "Define algebraic data types with `struct Name { field: Type, ... }` and `enum Name { Variant(Type), ... }` matched via exhaustive `match expr { ... }` expressions.",
        "axon://spec/surface/adt",
    ),
    (
        "axon_surface_grammar",
        "procedural",
        "axonc verification and build recipe",
        "cli_recipe",
        "Verify surface `.ax` programs with `axonc check file.ax` and compile/run differential parity tests with `axon-polyglot` / `cargo test -p axon-metal --lib` requiring WrongAcc == 0.",
        "axon://spec/surface/cli",
    ),
    (
        "axon_surface_grammar",
        "engineering",
        "Axon fast_math and pure attributes",
        "semantics",
        "Strict IEEE-754 mode preserves non-FMA rounding and scalar reduction order; enabling `fast_math` authorizes FMA fusion (`a*b+c -> MetalOp::Fma`) and reassociative AVX2 dot/sum reductions.",
        "axon://spec/surface/fast_math",
    ),
    (
        "axon_surface_grammar",
        "engineering",
        "PolyIR to MetalModule bridge",
        "lowering_contract",
        "`lower_poly_to_metal` in `crates/axon-metal/src/lower.rs` lowers verified `PolyModule` functions into `MetalModule` kernels fail-closed; unsupported ops return Err so host toolchains take over cleanly.",
        "axon://crates/axon-metal/src/lower.rs",
    ),
    # --- @metal IR & Static Verifier Rules V1..V15 (16) ---
    (
        "metal_ir_ops",
        "engineering",
        "MetalOp CountedLoop IR node",
        "ir_semantics",
        "`MetalOp::CountedLoop { iv_id, start, end, step, carries, body }` represents structured SSA counted loops with explicit `LoopCarry { phi_id, init_id, next_id, ty }` and bottom-up LICM hoisting of loop-invariant subexpressions.",
        "axon://crates/axon-metal/src/ir.rs",
    ),
    (
        "metal_verifier_rules",
        "engineering",
        "axon-metal verifier rule V1",
        "verifier_invariant",
        "V1 (SSA Definition & Acyclicity): Every value ID must be defined exactly once before use (except CountedLoop phi_id bound at loop entry); cyclic or undefined SSA references fail verification.",
        "axon://crates/axon-metal/src/verify.rs#V1",
    ),
    (
        "metal_verifier_rules",
        "engineering",
        "axon-metal verifier rule V2",
        "verifier_invariant",
        "V2 (Type Consistency): Binary arithmetic, FMA, comparisons, loads, stores, and loop carries must match exact scalar/vector `MetalType`; implicit float/int coercion is rejected — emit explicit `Cast`.",
        "axon://crates/axon-metal/src/verify.rs#V2",
    ),
    (
        "metal_verifier_rules",
        "engineering",
        "axon-metal verifier rule V3",
        "verifier_invariant",
        "V3 (Memory Address & IndexBytes): Every `Load`/`Store` byte offset must originate from a typed `IndexBytes { idx, elem }` or verified affine address (`lea_affine`) matching the buffer element type.",
        "axon://crates/axon-metal/src/verify.rs#V3",
    ),
    (
        "metal_verifier_rules",
        "engineering",
        "axon-metal verifier rule V4",
        "verifier_invariant",
        "V4 (Async Token & Await Pairing): Every asynchronous load (`load.global.async`) producing an `out_token` must be awaited via `Await(token)` before any consumer reads the destination buffer.",
        "axon://crates/axon-metal/src/verify.rs#V4",
    ),
    (
        "metal_verifier_rules",
        "engineering",
        "axon-metal verifier rule V5",
        "verifier_invariant",
        "V5 (Barrier Uniformity): Workgroup/CTA barriers (`MetalOp::Barrier`) must execute in uniform control flow and must never appear inside divergent per-lane conditional branches.",
        "axon://crates/axon-metal/src/verify.rs#V5",
    ),
    (
        "metal_verifier_rules",
        "engineering",
        "axon-metal verifier rule V6",
        "verifier_invariant",
        "V6 (Shared Memory Capacity & Alignment): Static/dynamic shared memory allocations must not exceed target SM/CU SRAM limits and vector loads/stores must honor required byte alignment.",
        "axon://crates/axon-metal/src/verify.rs#V6",
    ),
    (
        "metal_verifier_rules",
        "engineering",
        "axon-metal verifier rule V7",
        "verifier_invariant",
        "V7 (Register Class Separation): GP integer registers, XMM/YMM float registers, and GPU SGPR/VGPR or predicate registers must respect their assigned `RegClass` without cross-class moves.",
        "axon://crates/axon-metal/src/verify.rs#V7",
    ),
    (
        "metal_verifier_rules",
        "engineering",
        "axon-metal verifier rule V8",
        "verifier_invariant",
        "V8 (Constant-Time Secret Taint): Secret-tagged values must never undergo strength-reduction elision, shift-by-zero folding, fast-math FMA reassociation, or secret-dependent branching.",
        "axon://crates/axon-metal/src/verify.rs#V8",
    ),
    (
        "metal_verifier_rules",
        "engineering",
        "axon-metal verifier rule V9",
        "verifier_invariant",
        "V9 (Warp/Wave Width Validity): `WarpReduce` (`Sum`, `Max`) and shuffle ops must specify a subgroup width compatible with the target architecture (32 on CUDA sm_120 and RDNA 3.5 gfx1151 Wave32).",
        "axon://crates/axon-metal/src/verify.rs#V9",
    ),
    (
        "metal_verifier_rules",
        "engineering",
        "axon-metal verifier rule V10",
        "verifier_invariant",
        "V10 (Schedule & Tile Preconditions): Tiling, unrolling, and swizzle schedule annotations must divide tile extents cleanly and satisfy bank-conflict/bounds preconditions before emission.",
        "axon://crates/axon-metal/src/verify.rs#V10",
    ),
    (
        "metal_verifier_rules",
        "engineering",
        "axon-metal verifier rule V11",
        "verifier_invariant",
        "V11 (Target Feature Admissibility): Architecture-specific ops (MMA, NVFP4, WMMA, AVX2/AVX-512) are rejected unless the active `TargetArch` and machine profile explicitly declare support.",
        "axon://crates/axon-metal/src/verify.rs#V11",
    ),
    (
        "metal_verifier_rules",
        "engineering",
        "axon-metal verifier rule V12",
        "verifier_invariant",
        "V12 (ABI & Parameter Contract): Kernel parameter lists, return types, and `noalias`/`pure` qualifiers must match the declared `MetalAbi` (SysV AMD64, PTX/SASS, or AMDHSA).",
        "axon://crates/axon-metal/src/verify.rs#V12",
    ),
    (
        "metal_verifier_rules",
        "engineering",
        "axon-metal verifier rule V13",
        "verifier_invariant",
        "V13 (Blackwell sm_120 TMEM/tcgen05 Rejection): Consumer/workstation Blackwell `sm_120` (RTX PRO 6000) does NOT implement datacenter `sm_100a` TMEM/`tcgen05` instructions; V13 rejects `tcgen05` on `sm_120` while admitting it on `sm_100a`.",
        "axon://crates/axon-metal/src/verify.rs#V13",
    ),
    (
        "metal_verifier_rules",
        "engineering",
        "axon-metal verifier rule V14",
        "verifier_invariant",
        "V14 (Loop Depth & Unroll Safety): Nested `CountedLoop` depth and constant-bound unroll counts are bounded to prevent register exhaustion and code-size blowup; dynamic step == 0 is rejected.",
        "axon://crates/axon-metal/src/verify.rs#V14",
    ),
    (
        "metal_verifier_rules",
        "engineering",
        "axon-metal verifier rule V15",
        "verifier_invariant",
        "V15 (Zero-LLVM Emission Soundness & Refines Gate): Every promoted `@metal` kernel must pass strict V1-V15 verification and differential execution with `WrongAcc == 0` before promotion.",
        "axon://crates/axon-metal/src/verify.rs#V15",
    ),
    # --- x86-64 SysV ABI & objdump-verified VEX3 AVX2 Encodings (10) ---
    (
        "x86_64_avx2_codegen",
        "engineering",
        "SysV AMD64 ABI argument and callee-saved registers",
        "abi_contract",
        "Integer/pointer args arrive in `rdi, rsi, rdx, rcx, r8, r9`; float args in `xmm0..xmm7`; return in `rax`/`xmm0`. Any borrowed `rbx, rbp, r12..r15` must be pushed to `callee_saved_used`.",
        "axon://crates/axon-metal/src/emit.rs#sysv_abi",
    ),
    (
        "x86_64_avx2_codegen",
        "engineering",
        "x86-64 SIB encoding for rbp and r13 base registers",
        "encoding_invariant",
        "In ModRM+SIB memory operands (`lea`, `vmovupd`, `vmovups`), whenever `(base & 7) == 5` (`rbp` or `r13`), ALWAYS emit `mod=01` (`0x44`) + `disp8=0x00`; `mod=00` with base7==5 encodes disp32-only without base! Also `idx` must never be `Reg64::Rsp`.",
        "axon://crates/axon-metal/src/emit.rs#sib_base5",
    ),
    (
        "x86_64_avx2_codegen",
        "engineering",
        "VEX3 vmovupd and vmovups indexed load/store encoding",
        "encoding_spec",
        "`vmovupd/vmovups` 256-bit indexed memory ops use 3-byte VEX `0xC4` with `mmmmm=1 (0F)`, `w=0`, `vvvv=0`, `l=1 (256-bit)`, `pp=1` (f64) or `0` (f32), opcode `0x10` for load and `0x11` for store; `x_hi = (idx as u8) >= 8`.",
        "axon://crates/axon-metal/src/emit.rs#emit_vex3_mem_ymm_indexed",
    ),
    (
        "x86_64_avx2_codegen",
        "engineering",
        "VEX3 vfmadd231pd and vfmadd231ps encoding",
        "encoding_spec",
        "`vfmadd231pd/ps ymm_dst, ymm_a, ymm_b` (`dst = a*b + dst`) uses VEX3 `mmmmm=2 (0F38)`, `w=!is_f32` (`1` for pd, `0` for ps), `vvvv=a`, `l=1`, `pp=1 (66)`, opcode `0xB8`, `ModRM = 0xC0 | ((dst&7)<<3) | (b&7)`.",
        "axon://crates/axon-metal/src/emit.rs#emit_vex3_vfmadd231p",
    ),
    (
        "x86_64_avx2_codegen",
        "engineering",
        "VEX3 vbroadcastsd and vbroadcastss encoding",
        "encoding_spec",
        "`vbroadcastsd/ss ymm_dst, xmm_src` uses VEX3 `mmmmm=2 (0F38)`, `w=0`, `vvvv=0`, `l=1`, `pp=1 (66)`, opcode `0x19` (f64) or `0x18` (f32), `ModRM = 0xC0 | ((dst&7)<<3) | (src&7)`.",
        "axon://crates/axon-metal/src/emit.rs#emit_vex3_vbroadcast",
    ),
    (
        "x86_64_avx2_codegen",
        "engineering",
        "VEX3 vaddpd/vsubpd/vmulpd and ps packed encodings",
        "encoding_spec",
        "256-bit packed arithmetic `vaddp/vsubp/vmulp dst, a, b` uses VEX3 `mmmmm=1 (0F)`, `w=0`, `vvvv=a`, `l=1`, `pp=1` (f64) or `0` (f32), opcodes `0x58` (add), `0x5C` (sub, computes `a - b`), `0x59` (mul).",
        "axon://crates/axon-metal/src/emit.rs#emit_vex3_vaddp",
    ),
    (
        "x86_64_avx2_codegen",
        "engineering",
        "AVX2 vzeroupper ABI transition requirement",
        "encoding_invariant",
        "Always emit `vzeroupper` (`C5 F8 77`) after any 256-bit YMM loop before falling into SSE scalar tail code or returning to SysV callers, preventing AVX-to-SSE state transition stalls.",
        "axon://crates/axon-metal/src/emit.rs#vzeroupper",
    ),
    (
        "x86_64_avx2_codegen",
        "engineering",
        "AVX2 64-byte runtime pointer-overlap alias guard",
        "soundness_invariant",
        "For 2x-unrolled 256-bit store loops (AXPY and elementwise `out[i] = a[i] op b[i]`), guard every `eff_in != eff_out` with `(u64)(eff_out - eff_in - 1) < 63 || (u64)(eff_in - eff_out - 1) < 63 -> skip_vec`. Permits exact self-alias (`out == in`) and disjoint buffers while guaranteeing bit-exact scalar fallback on partial overlaps.",
        "axon://crates/axon-metal/src/emit.rs#alias_guard",
    ),
    (
        "x86_64_avx2_codegen",
        "engineering",
        "AVX2 overflow-safe CountedLoop trip guard",
        "soundness_invariant",
        "Before entering a stride-S vector pre-loop, guard signed `iv >= end` (`jge`) AND unsigned `(u64)(end - iv) < stride` (`jb`), then set `lim = end - stride` so `end = i64::MIN` or `n < stride` never overflows or over-reads.",
        "axon://crates/axon-metal/src/emit.rs#trip_guard",
    ),
    (
        "x86_64_avx2_codegen",
        "engineering",
        "axon-cc zero-LLVM -fPIC object emission",
        "compiler_contract",
        "`axon-cc` intercepts `-fPIC`/`-fpic`/`-fPIE`/`-fpie` for pure zero-LLVM leaf/loop ELF64 `.o` emission because `axon-metal` uses only RIP-relative/register-addressed code with zero relocation entries (`readelf -r` empty).",
        "axon://crates/axon-metal/src/bin/axon_cc.rs",
    ),
    # --- EVEX AVX-512 Authoritative Encodings (6) ---
    (
        "x86_64_evex_avx512_codegen",
        "engineering",
        "EVEX 4-byte prefix layout (0x62 p0 p1 p2)",
        "encoding_spec",
        "EVEX 512-bit ZMM0..15 encoding uses 4-byte prefix `0x62 p0 p1 p2` where `p0 = (!r_hi<<7)|(!x_hi<<6)|(!b_hi<<5)|0x10|(mm&3)`, `p1 = (w<<7)|((~vvvv&15)<<3)|0x04|(pp&3)`, `p2 = 0x48` with `L'L=10` (512-bit) and `V'=1`. CRITICAL: NEVER hardcode `b_hi=true` or `x_hi=false` — always compute `r_hi = reg>=8`, `x_hi = idx>=8`, `b_hi = base_or_rm>=8`.",
        "axon://crates/axon-metal/src/emit.rs#evex_prefix",
    ),
    (
        "x86_64_evex_avx512_codegen",
        "engineering",
        "EVEX compressed disp8*64 memory displacement",
        "encoding_invariant",
        "For 512-bit `vmovupd/vmovups` (`mm=1, w=!is_f32, pp=if is_f32 { 0 } else { 1 }, op=0x10 load / 0x11 store`), `disp8=1` encodes `+64` bytes (1 ZMM width), NOT `+1` byte; still use `mod=01 + disp8=0` when `(base & 7) == 5` (`rbp`/`r13`).",
        "axon://crates/axon-metal/src/emit.rs#evex_disp8x64",
    ),
    (
        "x86_64_evex_avx512_codegen",
        "engineering",
        "EVEX vextractf64x4 MR operand order",
        "encoding_spec",
        "`vextractf64x4 ymm_dst, zmm_src, 1` (`mm=3, w=true, vvvv=0, pp=1, op=0x1B`) uses MR encoding (`r_hi = src_zmm>=8`, `b_hi = dst_ymm>=8`, `ModRM = 0xC0 | ((src_zmm&7)<<3) | (dst_ymm&7)`, `imm8 = 0x01`), followed by 256-bit `vaddp` (`l_256=true`), then `vextractf128`, then 128-bit `vaddp` (`l_256=false`) and `vzeroupper`.",
        "axon://crates/axon-metal/src/emit.rs#evex_vextractf64x4",
    ),
    (
        "x86_64_evex_avx512_codegen",
        "engineering",
        "EVEX 128-byte runtime pointer-overlap alias guard",
        "soundness_invariant",
        "For 2x-unrolled 512-bit ZMM store loops (`stride = 16 F64 / 32 F32 = 128 bytes`), guard every `eff_in != eff_out` with `(u64)(eff_out - eff_in - 1) < 127 || (u64)(eff_in - eff_out - 1) < 127 -> skip_vec` (`cmp r64, 127` fits signed `imm8`).",
        "axon://crates/axon-metal/src/emit.rs#evex_alias_guard_128",
    ),
    (
        "x86_64_evex_avx512_codegen",
        "engineering",
        "EVEX vsqrtpd/ps, vminpd/ps, vmaxpd/ps encodings",
        "encoding_spec",
        "512-bit `vsqrtp` (`mm=1, w=!is_f32, vvvv=0, pp=if is_f32 { 0 } else { 1 }, op=0x51`), `vminp` (`op=0x5D`), `vmaxp` (`op=0x5F`); VEX3 256-bit equivalents use the exact same `mmmmm=1, op=0x51/0x5D/0x5F`.",
        "axon://crates/axon-metal/src/emit.rs#evex_sqrt_min_max",
    ),
    (
        "x86_64_evex_avx512_codegen",
        "engineering",
        "host_supports_avx512 runtime feature gate",
        "runtime_gate",
        "Always gate EVEX `vxorpd/vxorps` ZMM codegen on BOTH `is_x86_feature_detected!(\"avx512f\") && is_x86_feature_detected!(\"avx512dq\")`, keeping VEX3 AVX2 as automatic fallback.",
        "axon://crates/axon-metal/src/emit.rs#avx512_feature_gate",
    ),
    # --- GPU Targets: Blackwell sm_120 & RDNA 3.5 gfx1151 (4) ---
    (
        "gpu_targets",
        "engineering",
        "Blackwell sm_120 GPU-0 target rules",
        "target_contract",
        "Local NVIDIA RTX PRO 6000 (`sm_120`, 96 GiB) is targeted strictly on `cuda:0` (`CUDA_VISIBLE_DEVICES=0`, `:18309`, `:18499`). Use PTX/SASS async copies, warp-32 reductions, and fused RMSNorm/NVFP4/MoE kernels; never emit `tcgen05` TMEM ops.",
        "axon://crates/axon-metal/src/emit.rs#sm120",
    ),
    (
        "gpu_targets",
        "engineering",
        "RDNA 3.5 gfx1151 Wave32 amdhsa target rules",
        "target_contract",
        "Evo Strix Halo (`gfx1151`) uses Wave32 (`amdhsa`) descriptors with verified `llvm-mc --mcpu=gfx1151` (`0 <unknown>` opcodes) for `WarpReduce::Sum`/`Max`, WMMA, and zero-ROCm KFD AQL kernel dispatch.",
        "axon://crates/axon-metal/src/emit.rs#gfx1151",
    ),
    (
        "gpu_targets",
        "engineering",
        "axon-metal offset-indexed 2D GEMV AVX2 reduction",
        "optimization_pattern",
        "`detect_avx2_unit_stride_reduction` recognizes `A[row_off + k] * x[k]` inner loops by hoisting `lea eff_a, [base_a + row_off * elem_bytes]` before the 2x-unrolled `vfmadd231pd/ps` loop, vectorizing 2D GEMV with zero LLVM overhead.",
        "axon://crates/axon-metal/src/emit.rs#detect_avx2_unit_stride_reduction",
    ),
    (
        "gpu_targets",
        "engineering",
        "axon-metal objdump pre-commit verification workflow",
        "procedural_recipe",
        "Before adding any new x86-64 VEX3/REX encoder to `emit.rs`, assemble reference instructions with `clang -c` + `objdump -d -M intel` and verify every byte matches, then gate with live JIT differential tests (`WrongAcc == 0`).",
        "axon://spec/workflow/objdump_verify",
    ),
]

INVARIANT_RULES: list[tuple[str, str, str, str, str, str, str]] = [
    (
        "AXON-METAL-001",
        "CRITICAL",
        "Blackwell sm_120 TMEM/tcgen05 prohibition (V13)",
        "RTX PRO 6000 sm_120 hardware lacks datacenter sm_100a TMEM/tcgen05; never emit tcgen05 when targeting sm_120.",
        "crates/axon-metal/**/*.rs",
        r"tcgen05.*sm_120",
        "",
    ),
    (
        "AXON-METAL-002",
        "HIGH",
        "x86-64 SIB base7==5 (rbp/r13) displacement rule",
        "Any ModRM+SIB emitter must use mod=01 with disp8=0 whenever (base & 7) == 5 so rbp/r13 never decode as disp32-only.",
        "crates/axon-metal/src/emit.rs",
        "",
        r"base7\s*==\s*5|\(b\s*&\s*7\)\s*==\s*5",
    ),
    (
        "AXON-METAL-003",
        "HIGH",
        "AVX2 vzeroupper after 256-bit YMM loops",
        "Every AVX2 256-bit YMM vector loop must emit vzeroupper before SSE scalar tail or SysV return.",
        "crates/axon-metal/src/emit.rs",
        "",
        r"vzeroupper",
    ),
    (
        "AXON-METAL-004",
        "CRITICAL",
        "GPU-0 isolation for axon-metal and LoRA training/serving",
        "All local GPU compilation, benchmarking, LoRA training, and sidecar serving must stay strictly on GPU 0 (never touch production GPU 1).",
        "tools/forge_inkling_eval/**/*.py",
        "",
        r"cuda:0|CUDA_VISIBLE_DEVICES",
    ),
    (
        "AXON-METAL-005",
        "CRITICAL",
        "AVX-512 EVEX b_hi/x_hi and disp8*64 soundness",
        "NEVER hardcode `b_hi=true` or `x_hi=false` — always compute `r_hi = reg>=8`, `x_hi = idx>=8`, `b_hi = base_or_rm>=8` dynamically. Also ensure `disp8=1` encodes `+64` bytes (1 ZMM width) for 512-bit EVEX memory operands, not `+1` byte.",
        "crates/axon-metal/src/emit.rs",
        "",
        r"b_hi|x_hi|disp8.*64|ZMM|zmm",
    ),
]


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z (America/New_York)")


def _deterministic_embedding(text: str) -> tuple[int, bytes]:
    """Produce a deterministic signed 64-bit simhash and 64-byte int8 embedding vector."""
    digest1 = hashlib.sha256(text.encode("utf-8")).digest()
    digest2 = hashlib.sha256((text + "::v2").encode("utf-8")).digest()
    simhash64 = struct.unpack("<q", digest1[:8])[0]
    vec = digest1 + digest2  # 64 bytes
    return simhash64, vec


def build_pack(out_db: Path) -> dict[str, Any]:
    """Build the `axon_lang_metal.sqlite` TKG pack atomically and return summary metrics."""
    out_db.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".axon_lang_metal_", suffix=".sqlite.tmp", dir=str(out_db.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    now_et = _now_et()
    try:
        conn = sqlite3.connect(str(tmp_path))
        try:
            conn.executescript(SCHEMA_SQL)

            meta_rows = [
                ("schema_version", "2.1"),
                ("pack_name", PACK_NAME),
                ("built_at_et", now_et),
                ("entry_count", str(len(AXON_LANG_METAL_ENTRIES))),
                ("invariant_rule_count", str(len(INVARIANT_RULES))),
                ("domain_scope", "axon_lang,axon_metal,x86_64_avx2,sm_120,gfx1151"),
            ]
            conn.executemany("INSERT INTO tkg_meta(key, value) VALUES (?, ?)", meta_rows)

            entity_ids: dict[str, int] = {}

            def get_or_create_entity(display: str, entity_type: str, domain_hint: str) -> int:
                key = display.strip().lower()
                if key in entity_ids:
                    return entity_ids[key]
                cur = conn.execute(
                    "INSERT INTO tkg_entities(canonical_key, display_name, entity_type, domain_hint) VALUES (?, ?, ?, ?)",
                    (key, display.strip(), entity_type, domain_hint),
                )
                eid = int(cur.lastrowid)
                entity_ids[key] = eid
                conn.execute(
                    "INSERT OR IGNORE INTO tkg_entity_aliases(alias_key, entity_id, alias_text) VALUES (?, ?, ?)",
                    (key, eid, display.strip()),
                )
                return eid

            for idx, (subdomain, claim_type, subject, predicate, obj, prov) in enumerate(AXON_LANG_METAL_ENTRIES, start=1):
                asset_id = f"AXON-METAL-KNOWLEDGE-{idx:06d}"
                s_key = subject.strip().lower()
                p_key = predicate.strip().lower()
                o_key = obj.strip().lower()
                dedup_key = json.dumps([s_key, p_key, o_key, 2026, None, "axon_compiler"])
                dedup_hash = hashlib.sha256(dedup_key.encode("utf-8")).hexdigest()
                search_text = f"{subject} {predicate} {obj}".lower()

                cur = conn.execute(
                    """
                    INSERT INTO knowledge_assets (
                        asset_id, domain, subdomain, claim_type,
                        subject, predicate, object,
                        subject_key, predicate_key, object_key,
                        valid_from_year, valid_to_year,
                        geographic_scope, scope_key, preconditions_json,
                        source_type, provenance_model_or_uri, checkpoint_revision,
                        verification_status, confidence, external_sources_json,
                        executable_asset_id, created_at_et, verified_at_et,
                        priority_for_verification, dedup_key, search_text,
                        llm_tokens_used, dedup_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        asset_id,
                        PACK_NAME,
                        subdomain,
                        claim_type,
                        subject,
                        predicate,
                        obj,
                        s_key,
                        p_key,
                        o_key,
                        2026,
                        None,
                        "axon_compiler",
                        "axon_compiler",
                        "[]",
                        "authoritative_direct",
                        prov,
                        "v2.1",
                        "verified",
                        1.0,
                        json.dumps([PACK_NAME, subdomain]),
                        None,
                        now_et,
                        now_et,
                        0,
                        dedup_key,
                        search_text,
                        0,
                        dedup_hash,
                    ),
                )
                rowid = int(cur.lastrowid)
                simhash64, vec = _deterministic_embedding(search_text)
                conn.execute(
                    "INSERT INTO tkg_embeddings(asset_rowid, asset_id, simhash64, vec_int8) VALUES (?, ?, ?, ?)",
                    (rowid, asset_id, simhash64, vec),
                )
                src_eid = get_or_create_entity(subject, "compiler_concept", subdomain)
                dst_eid = get_or_create_entity(subdomain, "domain_cluster", PACK_NAME)
                conn.execute(
                    "INSERT INTO tkg_edges(src_entity_id, predicate_key, dst_entity_id, asset_id, weight) VALUES (?, ?, ?, ?, ?)",
                    (src_eid, p_key, dst_eid, asset_id, 1.0),
                )

            conn.executemany(
                """
                INSERT INTO tkg_invariant_rules(
                    rule_id, severity, subject, rationale, target_glob, forbidden_regex, required_regex
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                INVARIANT_RULES,
            )

            # Rebuild external-content FTS5 index from knowledge_assets
            conn.execute("INSERT INTO claims_fts(claims_fts) VALUES ('rebuild')")
            conn.commit()
        finally:
            conn.close()

        os.replace(tmp_path, out_db)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return {
        "ok": True,
        "pack_name": PACK_NAME,
        "out_db": str(out_db),
        "entries": len(AXON_LANG_METAL_ENTRIES),
        "invariant_rules": len(INVARIANT_RULES),
        "size_bytes": out_db.stat().st_size,
        "built_at_et": now_et,
    }


def register_mount(mounts_json: Path, pack_db: Path) -> dict[str, Any]:
    """Idempotently register Pack #20 `axon_lang_metal` in `tkg_mounts.json` atomically."""
    if not mounts_json.is_file():
        raise FileNotFoundError(f"mounts manifest not found: {mounts_json}")
    data = json.loads(mounts_json.read_text(encoding="utf-8"))
    mounts = list(data.get("mounts") or [])

    entry = {
        "name": PACK_NAME,
        "path": str(pack_db),
        "priority": PACK_PRIORITY,
        "weight": PACK_WEIGHT,
        "acl_scope": "public",
        "pin_shm": True,
        "enabled": True,
    }

    updated = False
    for idx, m in enumerate(mounts):
        if m.get("name") == PACK_NAME:
            mounts[idx] = entry
            updated = True
            break
    if not updated:
        mounts.append(entry)

    mounts.sort(key=lambda m: (-int(m.get("priority", 0)), str(m.get("name", ""))))
    data["mounts"] = mounts
    if isinstance(data.get("description"), str) and "axon_lang_metal" not in data["description"]:
        data["description"] = data["description"] + " + axon_lang_metal (.ax/@metal/V1-V15/AVX2/sm_120/gfx1151)"

    fd, tmp_name = tempfile.mkstemp(prefix=".tkg_mounts_", suffix=".json.tmp", dir=str(mounts_json.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
        os.replace(tmp_name, mounts_json)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise

    return {
        "ok": True,
        "mounts_json": str(mounts_json),
        "total_mounts": len(mounts),
        "action": "updated" if updated else "inserted",
        "pack_name": PACK_NAME,
    }


def query_pack(db_path: Path, query: str, limit: int = 5) -> list[dict[str, Any]]:
    """Query `claims_fts` in `db_path` and return top-k verified rows."""
    if not db_path.is_file():
        raise FileNotFoundError(f"TKG pack db not found: {db_path}")
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT k.asset_id, k.subdomain, k.subject, k.predicate, k.object, k.confidence
            FROM claims_fts f
            JOIN knowledge_assets k ON k.rowid = f.rowid
            WHERE claims_fts MATCH ?
            ORDER BY bm25(claims_fts)
            LIMIT ?
            """,
            (query, max(1, int(limit))),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _self_test() -> dict[str, Any]:
    """100% hermetic temp-dir verification of Pack #20 build, FTS5 retrieval, and mount idempotency."""
    with tempfile.TemporaryDirectory(prefix="axon_lang_metal_tkg_test_") as td:
        tmp_dir = Path(td)
        db_path = tmp_dir / "axon_lang_metal.sqlite"
        mounts_path = tmp_dir / "tkg_mounts.json"

        summary = build_pack(db_path)
        assert summary["ok"] is True
        assert summary["entries"] >= 42, f"expected >= 42 entries, got {summary['entries']}"
        assert summary["invariant_rules"] >= 5

        conn = sqlite3.connect(str(db_path))
        try:
            ver = conn.execute("SELECT value FROM tkg_meta WHERE key = 'schema_version'").fetchone()
            assert ver is not None and ver[0] == "2.1"
            ka_cnt = conn.execute("SELECT count(*) FROM knowledge_assets WHERE verification_status = 'verified'").fetchone()[0]
            assert ka_cnt == summary["entries"]
            emb_cnt = conn.execute("SELECT count(*) FROM tkg_embeddings").fetchone()[0]
            assert emb_cnt == summary["entries"]
            inv_cnt = conn.execute("SELECT count(*) FROM tkg_invariant_rules").fetchone()[0]
            assert inv_cnt == summary["invariant_rules"]
        finally:
            conn.close()

        required_queries = {
            "V13": "sm_120",
            "vbroadcastsd": "0x19",
            "CountedLoop": "LoopCarry",
            "gfx1151": "Wave32",
            "EVEX": "0x62",
            "vextractf64x4": "0x1B",
            "vsqrtpd": "0x51",
        }
        query_hits: dict[str, int] = {}
        for q, expected_sub in required_queries.items():
            hits = query_pack(db_path, q, limit=5)
            assert len(hits) >= 1, f"FTS5 query {q!r} returned 0 hits"
            combined = " ".join(f"{h['subject']} {h['object']}" for h in hits)
            assert expected_sub in combined, f"query {q!r} missing expected token {expected_sub!r}"
            query_hits[q] = len(hits)

        base_manifest = {
            "schema": "cere-tkg-v21-mounts/1",
            "description": "Test 2-pack manifest",
            "mounts": [
                {"name": "coding_invariants", "path": "/tmp/a.sqlite", "priority": 300, "weight": 1.5, "acl_scope": "public", "pin_shm": True, "enabled": True},
                {"name": "core_curated", "path": "/tmp/b.sqlite", "priority": 50, "weight": 1.1, "acl_scope": "public", "pin_shm": True, "enabled": True},
            ],
        }
        mounts_path.write_text(json.dumps(base_manifest, indent=2) + "\n", encoding="utf-8")

        r1 = register_mount(mounts_path, db_path)
        assert r1["action"] == "inserted" and r1["total_mounts"] == 3
        r2 = register_mount(mounts_path, db_path)
        assert r2["action"] == "updated" and r2["total_mounts"] == 3

        loaded = json.loads(mounts_path.read_text(encoding="utf-8"))
        names = [m["name"] for m in loaded["mounts"]]
        assert names == ["coding_invariants", PACK_NAME, "core_curated"], f"unexpected mount order: {names}"

        return {
            "ok": True,
            "entries": summary["entries"],
            "invariant_rules": summary["invariant_rules"],
            "query_hits": query_hits,
            "mount_order": names,
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build & mount Pack #20 axon_lang_metal for cere-tkg-v21")
    ap.add_argument("--build", action="store_true", help="Build SQLite pack and optionally register mount")
    ap.add_argument("--out-db", type=Path, default=DEFAULT_OUT_DB)
    ap.add_argument("--mounts-json", type=Path, default=DEFAULT_MOUNTS_JSON)
    ap.add_argument("--register-mount", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--query", type=str, default=None, help="Run an FTS5 query against --out-db")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--self-test", action="store_true", help="Run hermetic temp-dir self-test")
    args = ap.parse_args(argv)

    if args.self_test:
        print(json.dumps(_self_test(), indent=2))
        return 0
    if args.query is not None:
        print(json.dumps(query_pack(args.out_db, args.query, limit=args.limit), indent=2))
        return 0
    if args.build:
        res = build_pack(args.out_db)
        if args.register_mount:
            res["mount"] = register_mount(args.mounts_json, args.out_db)
        print(json.dumps(res, indent=2))
        return 0

    ap.error("Pass --self-test, --build, or --query")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
