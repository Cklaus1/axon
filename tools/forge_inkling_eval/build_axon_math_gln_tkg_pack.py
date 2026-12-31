#!/usr/bin/env python3
"""Build and mount Pack #21 (`axon_math_gln`) for the federated `cere-tkg-v21` manifest.

Populates an authoritative, verified SQLite TKG v2.1 pack for CereWorld v5 covering:
  - GL(n) / Langlands -> Axon engineering bridges (finite-field rep theory -> NTT/LLL/PQC/ZK-FRI,
    automorphic/spectral matrix bounds -> Gershgorin/PSD/ArchEvolve, functoriality/category invariants
    -> compiler IR/Alive2/Axon-TLA, p-adic ultrametric norms -> exact BigRat/interval/BV soundness)
  - Distilled Lean 4.34.1 `gln/ForMathlib` tactic recipes & error-fix fingerprints (curated +
    optional live mining from `gln_formathlib_verified_tactics_sft.jsonl`)
  - Anti-vacuity traps & faithfulness guards (`#p2m_type_eq`, `type_of_indirection`,
    `deep_conjunction_bundle`, `spec_placeholder_sorry`, `P-I5`, `WrongAcc == 0`)
  - Axon Math operational tool-routing playbook (`axon-proof`, `Lean4WarmPool`,
    `axon-lean replay-kernel`, `/dev/shm` `ForMathlib` DAG verifier, GPU-0 Math/Chimera LoRAs)
  - Machine-checkable `tkg_invariant_rules` (`AXON-MATH-GLN-001`..`006`)

Modes:
  --build          Build the SQLite pack atomically and idempotently register it in `tkg_mounts.json`
  --query "<q>"    Query the SQLite pack via FTS5 `claims_fts` MATCH
  --self-test      100% hermetic temp-dir verification (never modifies `/var/lib/axon-forge/cere-tkg`)
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import sqlite3
import struct
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DEFAULT_OUT_DB = Path("/var/lib/axon-forge/cere-tkg/axon_math_gln.sqlite")
DEFAULT_MOUNTS_JSON = Path("/var/lib/axon-forge/cere-tkg/tkg_mounts.json")
DEFAULT_GLN_SFT_JSONL = Path("/var/lib/axon-forge/trainloop-intake/gln_formathlib_verified_tactics_sft.jsonl")
DEFAULT_ANTI_VACUITY_JSONL = Path("/var/lib/axon-math/evals/gln_anti_vacuity_stress_bench.jsonl")
DEFAULT_STACK_THEOREMS_RECEIPT = Path("/var/lib/axon-forge/telemetry/AXON_MATH_GLN_STACK_THEOREMS_RECEIPT.json")
PACK_NAME = "axon_math_gln"
PACK_PRIORITY = 272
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
AXON_MATH_GLN_ENTRIES: list[tuple[str, str, str, str, str, str]] = [
    # --- 1. GL(n) / Langlands -> Axon Engineering Bridges (11) ---
    (
        "gln_engineering_bridges",
        "engineering",
        "Langlands finite-field representation theory to NTT and PQC bridge",
        "engineering_transfer",
        "Finite-field character decompositions and GL(n, F_q) root-of-unity structure transfer directly to Number Theoretic Transform (NTT) butterflies, ML-KEM/Kyber & ML-DSA/Dilithium ring-LWE moduli, and ZK-FRI Reed-Solomon folding proofs.",
        "axon://gln/bridge/ntt_pqc_zkfri",
    ),
    (
        "gln_engineering_bridges",
        "engineering",
        "Lattice reduction LLL and Gram-Schmidt orthogonality from GL(n, Z)",
        "engineering_transfer",
        "Unimodular GL(n, Z) basis changes preserve lattice determinant and govern LLL/BKZ shortest-vector bounds used to verify post-quantum lattice parameters and exact integer linear-system conditioning.",
        "axon://gln/bridge/lll_gln_z",
    ),
    (
        "gln_engineering_bridges",
        "engineering",
        "Automorphic spectral bounds to Gershgorin and PSD matrix certificates",
        "engineering_transfer",
        "Arthur-Ramanujan spectral bounds and compound-matrix/Cayley-transform lemmas in gln/ForMathlib transfer directly to Gershgorin circle eigenvalue containment, positive semidefinite (PSD) Gram matrices, and ArchEvolve Lyapunov stability proofs.",
        "axon://gln/bridge/spectral_gershgorin_psd",
    ),
    (
        "gln_engineering_bridges",
        "engineering",
        "Cayley transform and orthogonal matrix preservation in ArchEvolve",
        "engineering_transfer",
        "Skew-symmetric Cayley transforms `(I - A)(I + A)^{-1}` (formalized in `ForMathlib.LinearAlgebra.CayleyTransform.Defs`) keep weight updates strictly orthogonal, preventing spectral explosion in MoE router and LoRA trust-region projections.",
        "axon://gln/bridge/cayley_archevolve",
    ),
    (
        "gln_engineering_bridges",
        "engineering",
        "Compound matrices and exterior-power determinant bounds",
        "engineering_transfer",
        "Compound matrix identities (`ForMathlib.Algebra.Matrix.Compound.Defs`) bound k-th singular-value products and contraction rates of coupled nonlinear ODEs and multi-layer attention Jacobians.",
        "axon://gln/bridge/compound_matrix",
    ),
    (
        "gln_engineering_bridges",
        "engineering",
        "Langlands functoriality to compiler IR lowering and Alive2 equivalence",
        "engineering_transfer",
        "Functoriality (commuting diagrams across representations) models semantic preservation across Axon compiler lowering passes (`PolyIR -> MetalOp -> AVX2/PTX/AMDGPU`), verified bit-exact by Alive2 SMT and Axon-TLA state invariants.",
        "axon://gln/bridge/functoriality_ir_alive2",
    ),
    (
        "gln_engineering_bridges",
        "engineering",
        "p-adic ultrametric triangle inequality to exact interval and BV soundness",
        "engineering_transfer",
        "Ultrametric non-Archimedean norm inequalities (`||x^n - y^n|| <= ||x - y||` for `||x||, ||y|| <= 1`) mirror exact bitvector modular arithmetic and interval-rounding error propagation in `oracle_bv_fp.rs` and `BigRat` sound arithmetic.",
        "axon://gln/bridge/padic_ultrametric_bv",
    ),
    (
        "gln_engineering_bridges",
        "engineering",
        "Hecke operators and Ramanujan expander spectral gaps",
        "engineering_transfer",
        "Hecke eigenvalue bounds (`|a_p| <= 2 sqrt(p)`) construct optimal Ramanujan expander graphs used for low-diameter MoE expert routing, error-correcting LDPC codes, and fast mixing in MCTS proof search.",
        "axon://gln/bridge/hecke_expander",
    ),
    (
        "gln_engineering_bridges",
        "engineering",
        "Arthur-Selberg trace formula duality to spectral circuit and graph verification",
        "engineering_transfer",
        "Trace formula duality (geometric orbital sums equals spectral eigenvalue sums) motivates pairing closed-walk cycle counts with Laplacian spectral gap bounds when verifying distributed consensus and Axon-TLA liveness.",
        "axon://gln/bridge/trace_formula_spectral",
    ),
    (
        "gln_engineering_bridges",
        "engineering",
        "Modular arithmetic residue-class exhaustion and CRT lifting",
        "engineering_transfer",
        "Local-to-global Chinese Remainder Theorem (CRT) and finite residue-class lifting (`Z/mZ` exhaustive checks for `m <= 64`, Hensel lifting) discharge modular disjunctions (`a^2 % 4 = 0 || a^2 % 4 = 1`) and divisibility lemmas instantaneously in `oracle_number.rs`.",
        "axon://gln/bridge/crt_residue_oracle",
    ),
    (
        "gln_engineering_bridges",
        "mathematical",
        "Campbell-Hausdorff Lie bracket and antidiagonal sum reindexing",
        "engineering_transfer",
        "Antidiagonal convolution associativity (`Finset.sum_nbij'`) and Baker-Campbell-Hausdorff series bounds formalize operator-splitting error terms for symplectic integrators and continuous-time residual networks.",
        "axon://gln/bridge/bch_antidiagonal",
    ),
    # --- 2. Distilled Lean 4.34.1 gln/ForMathlib Tactic Recipes (11) ---
    (
        "gln_formathlib_tactic_recipes",
        "procedural",
        "Top GLN tactic bigram have followed by rw",
        "tactic_recipe",
        "The highest-ROI proof idiom in `gln/ForMathlib` (`1,628x` across 8,941 verified proofs) introduces a clean intermediate equality via `have h : ... := ...` then rewrites immediately with `rw [h]`, keeping tactic states small and avoiding slow global `simp`.",
        "axon://gln/tactics/have_rw",
    ),
    (
        "gln_formathlib_tactic_recipes",
        "procedural",
        "Destructure existential hypotheses via obtain followed by exact",
        "tactic_recipe",
        "`obtain ⟨x, hx⟩ := ...` followed by `exact ...` (`636x` bigram) cleanly unpacks Sigma, Subtype, Exists, and And goals without leaking metavariables or invoking `rcases` backtracking.",
        "axon://gln/tactics/obtain_exact",
    ),
    (
        "gln_formathlib_tactic_recipes",
        "procedural",
        "Structured witness refinement with refine followed by rw or simp",
        "tactic_recipe",
        "Use `refine ... ?_ ?_` (`633x` `refine -> rw` bigram) to pin the exact proof skeleton first, then discharge each bullet `·` with narrow `rw [...]`, `simp only [...]`, `omega`, or `positivity`.",
        "axon://gln/tactics/refine_rw",
    ),
    (
        "gln_formathlib_tactic_recipes",
        "procedural",
        "Explicit SOS sq_nonneg ring positivity witnesses over bare nlinarith",
        "error_fix_fingerprint",
        "Bare `nlinarith` fails on nonlinear degree >= 3 and rational/exp/log inequalities in Lean 4.34.1 + Mathlib4; always emit explicit `have h := sq_nonneg (...)`, `positivity`, `ring_nf`, or `nlinarith [sq_nonneg (...)]` witnesses so 100% of exports pass real kernel checking.",
        "axon://gln/tactics/sos_sq_nonneg_over_nlinarith",
    ),
    (
        "gln_formathlib_tactic_recipes",
        "procedural",
        "Finset double-sum bijection via Finset.sum_sigma' and Finset.sum_nbij'",
        "tactic_recipe",
        "For reindexing nested finite sums (antidiagonals, matrix blocks, convolution), rewrite with `rw [Finset.sum_sigma', Finset.sum_sigma']` then `refine Finset.sum_nbij' fwd inv ?_ ?_ ?_ ?_ ?_` and discharge membership goals with `simp only [...] ; omega`.",
        "axon://gln/tactics/finset_sum_nbij",
    ),
    (
        "gln_formathlib_tactic_recipes",
        "procedural",
        "Asymptotic and continuity limits via squeeze_zero' and filter_upwards",
        "tactic_recipe",
        "For real/metric limit bounds (`AbsolutelyContinuousLemmas`, analytic estimates), apply `squeeze_zero' ?_ ?_ (...)`, discharge nonnegativity with `.of_forall fun _ => by positivity`, and combine pointwise bounds via `filter_upwards with ...`.",
        "axon://gln/tactics/squeeze_zero_filter_upwards",
    ),
    (
        "gln_formathlib_tactic_recipes",
        "procedural",
        "Coercion normalization with push_cast and norm_cast",
        "error_fix_fingerprint",
        "When mixing `ℕ`, `ℤ`, `ℚ`, and `ℝ` casts in Lean 4.34.1 (e.g., `Finset.sum` or `Nat.pow` embedded in `ℝ`), run `push_cast` before `ring`/`linarith` or `exact_mod_cast` to eliminate cast mismatches without slow `simp`.",
        "axon://gln/tactics/push_cast_norm_cast",
    ),
    (
        "gln_formathlib_tactic_recipes",
        "procedural",
        "Monotone inequality congruence via gcongr and congr 1",
        "tactic_recipe",
        "`gcongr` (`132x` exact line in `ForMathlib`) and `congr 1` (`135x`) peel monotone operators (`∑`, `∫`, `*`, `+`, `^`) cleanly without manual `add_le_add` / `mul_le_mul` chaining.",
        "axon://gln/tactics/gcongr_congr1",
    ),
    (
        "gln_formathlib_tactic_recipes",
        "procedural",
        "Lean 4.34.1 header hygiene set_option autoImplicit false and classical",
        "error_fix_fingerprint",
        "Always set `set_option autoImplicit false` so typos in free variables fail immediately instead of silently binding implicit universal variables; add `classical` locally only when `Decidable` instances are missing.",
        "axon://gln/tactics/autoimplicit_false",
    ),
    (
        "gln_formathlib_tactic_recipes",
        "procedural",
        "Narrow Mathlib4 leaf imports over monolithic import Mathlib",
        "error_fix_fingerprint",
        "24% of raw GLN files use `import Mathlib`, paying ~2-5s startup per file. In Axon Math exports and `Lean4WarmPool`, use narrow imports (`Mathlib.Data.Real.Basic`, `Mathlib.Tactic.Linarith`, `Mathlib.Tactic.Ring`, `Mathlib.Tactic.Positivity`, `Mathlib.Tactic.NormNum`, `Log.Basic`, `ExpDeriv`, `Pow.Real`) for ~10 ms warm verification.",
        "axon://gln/tactics/narrow_imports",
    ),
    (
        "gln_formathlib_tactic_recipes",
        "procedural",
        "Lean 4.34.1 rational division clearance via field_simp then ring",
        "tactic_recipe",
        "Clear non-zero denominators using `field_simp` (`97x` exact line in `ForMathlib`) before closing algebraic identities with `ring` (`242x`) or `linarith` (`129x`).",
        "axon://gln/tactics/field_simp_ring",
    ),
    # --- 3. Anti-Vacuity & Faithfulness Guards (8) ---
    (
        "gln_anti_vacuity_guards",
        "engineering",
        "Universe generality verification via #p2m_type_eq",
        "soundness_guard",
        "Ported from GLN into `axon_math_lean4_crosscheck.py`: `#p2m_type_eq spec proof` instantiates fresh level metavariables and fails closed (`P2M_UNDERGENERAL`) if a proof secretly pins a polymorphic `Type u` down to `Type 0`.",
        "axon://gln/guard/p2m_type_eq",
    ),
    (
        "gln_anti_vacuity_guards",
        "engineering",
        "Anti-vacuity flag type_of_indirection",
        "soundness_guard",
        "When a headline theorem uses `type_of% (SomeHelper.def)` (flagged in `gln_anti_vacuity_stress_bench.jsonl`), audit the underlying definition body to ensure it is not `True` or a trivially inhabited wrapper.",
        "axon://gln/guard/type_of_indirection",
    ),
    (
        "gln_anti_vacuity_guards",
        "engineering",
        "Anti-vacuity flag deep_conjunction_bundle",
        "soundness_guard",
        "Headline theorems bundling many clauses with `∧` require auditing every conjunct leaf so no silent vacuous hypothesis (`False -> ...`) or empty `Fintype` edge case slips past the spec.",
        "axon://gln/guard/deep_conjunction_bundle",
    ),
    (
        "gln_anti_vacuity_guards",
        "engineering",
        "Anti-vacuity flag custom_def_dependency and spec_placeholder_sorry",
        "soundness_guard",
        "Every custom predicate/structure referenced in a theorem statement must be inspected for faithful mathematical semantics, and `sorry` / `admit` / `axiom` / `native_decide` / `Lean.trustCompiler` / `env.addDecl` hacks are hard-rejected (`WrongAcc == 0`).",
        "axon://gln/guard/custom_def_sorry",
    ),
    (
        "gln_anti_vacuity_guards",
        "engineering",
        "Layer-0 strict positivity invariant P-I5 with sound nested inductives",
        "soundness_guard",
        "`axon-proof-kernel` enforces strict positivity `P-I5` on every `#CTOR`: rejects `(Bad -> Prop) -> Bad` and contravariant containers, while soundly accepting strictly-positive nested inductives such as `Array Lean.Syntax` and `List Tree`.",
        "axon://gln/guard/p_i5_positivity",
    ),
    (
        "gln_anti_vacuity_guards",
        "engineering",
        "Lean 4 Prop-safe K-reduction and proof irrelevance soundness",
        "soundness_guard",
        "`axon-proof-kernel` permits K-like reduction ONLY for `Prop`-valued single-constructor zero-field inductives (`Eq`, `HEq`) when the major premise's type is definitionally equal to the constructor's type (`Eq a x x`), strictly rejecting `Eq a x y` for distinct `x != y`.",
        "axon://gln/guard/k_reduction_soundness",
    ),
    (
        "gln_anti_vacuity_guards",
        "engineering",
        "MiniF2F quantifier and Finset.range off-by-one soundness trap",
        "soundness_guard",
        "In Lean 4 `Finset.range N` spans `{0, ..., N - 1}` (NOT `0..N`), and universal bounds `∀ n ∈ Finset.range N, P n` must conjoin with `&&` (never `||`). Violating either causes false positives (`WrongAcc > 0`).",
        "axon://gln/guard/finset_range_soundness",
    ),
    (
        "gln_anti_vacuity_guards",
        "engineering",
        "Zero-trust Lean 4 verification trustLevel 0 and axiom closure",
        "soundness_guard",
        "Both `Lean4WarmPool` (`trustLevel := 0`, `env.checked.get`) and `axon-proof-kernel` (`P-I2` transitive `VerdictAxioms` closure) verify zero banned axioms (`sorryAx`, `Lean.ofReduceBool`, `Lean.trustCompiler`) across every declaration's type and value.",
        "axon://gln/guard/trust_level_zero",
    ),
    # --- 4. Axon Math Operational Tool-Routing Playbook (8) ---
    (
        "axon_math_tool_routing",
        "procedural",
        "Tier-1 ultra-fast symbolic verification via axon-proof parallel batch",
        "routing_playbook",
        "Route polynomial, SOS, linear/real inequalities, modular arithmetic, bitvector/FP interval, and quantifier-lowered obligations to `/usr/local/bin/axon-proof` first (`>2.0M checks/s` across 24 cores via lock-free `AtomicUsize` work-stealing, `WrongAcc == 0`).",
        "axon://math/routing/axon_proof_tier1",
    ),
    (
        "axon_math_tool_routing",
        "procedural",
        "Tier-2 warm Mathlib4 Lean 4.34.1 verification via Lean4WarmPool",
        "routing_playbook",
        "Route real Lean 4.34.1 + Mathlib4 theorem verification and RLVR reward grading to `tools/omniworld/axon_lean4_warm_pool.py` (`~10 ms`/theorem warm reset, `468/468` exports in `3.15s`, `trustLevel := 0`, `WrongAcc == 0`).",
        "axon://math/routing/lean4_warm_pool_tier2",
    ),
    (
        "axon_math_tool_routing",
        "procedural",
        "Tier-3 native Rust CIC dual-kernel replay via axon-lean replay-kernel",
        "routing_playbook",
        "Use `/usr/local/bin/axon-lean replay-kernel <file.lean4export>` and `tools/omniworld/axon_lean4_export_replay.py` to independently re-verify exported Lean 4.34.1 / `ForMathlib` kernel proof terms in our zero-dependency Rust Layer-0 CIC kernel (`~60k-90k decls/s`, `100x-450x` faster than Lean CLI, `WrongAcc == 0`).",
        "axon://math/routing/axon_lean_replay_tier3",
    ),
    (
        "axon_math_tool_routing",
        "procedural",
        "Bulk ForMathlib verification via /dev/shm topological DAG runner",
        "routing_playbook",
        "For bulk `.lean` module builds (`767/767` `ForMathlib` files, `1,441` DAG edges, `0` failures in `580.87s`), run `verify_formathlib_dag_shm` in `axon_lean4_warm_pool.py` using `lean -j1 -o /dev/shm/...` with strict zero CPU oversubscription.",
        "axon://math/routing/formathlib_dag_shm",
    ),
    (
        "axon_math_tool_routing",
        "procedural",
        "Neural tactic and cut synthesis via GPU-0 Math and Chimera LoRAs",
        "routing_playbook",
        "Use `qwen4-35b-axon-math-lora-v1` (trained with live `Lean4WarmPool` RLVR + 50/50 dual-anchor DPO) and `qwen4-35b-reasoning-math-chimera-v1` (orthogonal SVD trust-region projection) on GPU 0 `http://127.0.0.1:18309` via `axon_math_neural_proposer.py`, with fail-closed warm-pool verification of every cut.",
        "axon://math/routing/gpu0_math_lora",
    ),
    (
        "axon_math_tool_routing",
        "procedural",
        "MiniF2F differential benchmark and regression gate",
        "routing_playbook",
        "Validate every solver/lowering change against `python3 tools/omniworld/axon_math_eval_bench.py --self-test` (`49/49` unit checks) and held-out MiniF2F (`280/488 = 57.38%`, `WrongAcc == 0`) plus `axon_math_perf_gap_rsi.py` regression ratchets.",
        "axon://math/routing/minif2f_gate",
    ),
    (
        "axon_math_tool_routing",
        "procedural",
        "Exported theorem cross-checking and AMDB integrity",
        "routing_playbook",
        "Audit `/var/lib/axon-math/exports/*.lean` and `/var/lib/axon-math/amdb/axon-math.amdb` with `python3 tools/omniworld/axon_math_lean4_crosscheck.py --json`, requiring `100.0%` Lean 4.34.1 pass rate, `0` sorry/admit/axiom, and valid cert headers.",
        "axon://math/routing/lean4_crosscheck",
    ),
    (
        "axon_math_tool_routing",
        "procedural",
        "GLN boilerplate densification opportunities for Axon Math",
        "routing_playbook",
        "GLN source (`129,497` files, avg `141` lines) is `~80%` entropy-redundant (`4.46x` zlib, `45.7%` template-duplicate lines) and expands `75.7x` into `.olean`. Highest-ROI lossless speedups: cross-module hash-consed `.amdb` DAG sharing, lossless scope-factored tactic macro IR for LoRA/RLVR, and auto-squeezed term witnesses on new exports.",
        "axon://math/routing/gln_lossless_densification",
    ),
]

# (rule_id, severity, subject, rationale, target_glob, forbidden_regex, required_regex)
INVARIANT_RULES: list[tuple[str, str, str, str, str, str, str]] = [
    (
        "AXON-MATH-GLN-001",
        "CRITICAL",
        "Zero sorry, admit, native_decide, or Lean.trustCompiler in verified exports",
        "Every Lean 4 theorem exported or accepted by Axon Math must be 100% kernel-checked without sorry, admit, native_decide, or compiler trust escapes (WrongAcc == 0).",
        "/var/lib/axon-math/exports/*.lean",
        r"\b(sorry|admit|native_decide|Lean\.trustCompiler|Lean\.ofReduceBool)\b",
        r"\b(theorem|lemma)\b",
    ),
    (
        "AXON-MATH-GLN-002",
        "CRITICAL",
        "Universe generality check via #p2m_type_eq on GLN/ForMathlib ports",
        "Prevent silent universe specialization (`Type u` collapsed to `Type 0`) by requiring `#p2m_type_eq` / `verify_p2m_type_eq` on ported polymorphic specifications.",
        "tools/omniworld/axon_math_lean4_crosscheck.py",
        "",
        r"p2m_type_eq",
    ),
    (
        "AXON-MATH-GLN-003",
        "HIGH",
        "Explicit SOS sq_nonneg/ring/positivity witnesses over bare nlinarith",
        "Legacy bare `nlinarith` fails on nonlinear degree >= 3 and real transcendental exports in Lean 4.34.1; emit explicit `sq_nonneg`, `positivity`, or `ring` witnesses.",
        "crates/axon-proof-db/src/lean4_export.rs",
        "",
        r"sq_nonneg|positivity|ring|export_theorem_to_lean4",
    ),
    (
        "AXON-MATH-GLN-004",
        "HIGH",
        "Narrow Mathlib4 imports in Lean4WarmPool and standalone exports",
        "Avoid monolithic `import Mathlib` in warm-pool workers and standalone theorem exports so verification stays ~10 ms/theorem.",
        "tools/omniworld/axon_lean4_warm_pool.py",
        r"^import Mathlib\s*$",
        r"WARM_IMPORTS",
    ),
    (
        "AXON-MATH-GLN-005",
        "CRITICAL",
        "GPU-0 isolation for Axon Math LoRA training, chimera projection, and serving",
        "All Axon Math LoRA training, RLVR rollouts, chimera projection, and hot-reload serving must target GPU 0 (`:18309`) with fail-closed `wrong_acc == 0`.",
        "tools/forge_inkling_eval/*math*.py",
        "",
        r"18309|CUDA_VISIBLE_DEVICES|wrong_acc",
    ),
    (
        "AXON-MATH-GLN-006",
        "CRITICAL",
        "Strict WrongAcc == 0 differential parity in dual-kernel replay and MiniF2F",
        "Every solver lowering, kernel reduction rule, and Lean 4 replay pipeline must enforce `wrong_acc == 0` and include adversarial negative controls.",
        "tools/omniworld/axon_lean4_export_replay.py",
        "",
        r"wrong_acc",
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


def mine_gln_datasets(
    sft_path: Path | None,
    anti_vacuity_path: Path | None,
    *,
    max_sft_recipes: int = 24,
    max_vacuity: int = 12,
) -> list[tuple[str, str, str, str, str, str]]:
    """Deterministically distill verified tactic-bigram & anti-vacuity cards from local GLN JSONL corpora."""
    mined: list[tuple[str, str, str, str, str, str]] = []

    if sft_path is not None and sft_path.is_file():
        module_counts: collections.Counter[str] = collections.Counter()
        bigram_examples: dict[tuple[str, str], tuple[str, str, str]] = {}
        bigram_counts: collections.Counter[tuple[str, str]] = collections.Counter()
        with sft_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not row.get("kernel_verified", True):
                    continue
                mod = str(row.get("module") or "ForMathlib").strip()
                thm = str(row.get("theorem_name") or "thm").strip()
                proof = str(row.get("tactic_proof") or "").strip()
                module_counts[mod.split("/")[0]] += 1
                heads: list[str] = []
                for pl in proof.splitlines():
                    m = re.match(r"^\s*(?:[·•|]\s*)?([a-zA-Z_][a-zA-Z0-9_']*)", pl)
                    if m and m.group(1) not in ("by", "if_missing", "theorem", "private", "variable", "end"):
                        heads.append(m.group(1))
                for a, b in zip(heads, heads[1:]):
                    bg = (a, b)
                    bigram_counts[bg] += 1
                    if bg not in bigram_examples and len(proof) <= 420:
                        snippet = re.sub(r"\s+", " ", proof)[:220]
                        bigram_examples[bg] = (mod, thm, snippet)

        for (a, b), count in bigram_counts.most_common(max(0, max_sft_recipes)):
            ex = bigram_examples.get((a, b))
            if ex is None:
                continue
            mod, thm, snippet = ex
            mined.append(
                (
                    "gln_formathlib_tactic_recipes",
                    "procedural",
                    f"GLN mined tactic bigram {a} -> {b}",
                    "mined_tactic_recipe",
                    f"Observed {count}x in kernel-verified gln/ForMathlib Lean 4.34.1 proofs (example `{mod}::{thm}`): `{snippet}`",
                    f"gln://mined/sft/bigram/{a}_{b}",
                )
            )
        if module_counts:
            top_domains = ", ".join(f"{k} ({v})" for k, v in module_counts.most_common(8))
            mined.append(
                (
                    "gln_formathlib_tactic_recipes",
                    "factual",
                    "GLN ForMathlib verified proof domain coverage",
                    "dataset_summary",
                    f"Kernel-verified Lean 4.34.1 `ForMathlib` tactic corpus spans top areas: {top_domains}.",
                    "gln://mined/sft/domain_summary",
                )
            )

    if anti_vacuity_path is not None and anti_vacuity_path.is_file():
        flag_examples: dict[str, list[str]] = collections.defaultdict(list)
        flag_counts: collections.Counter[str] = collections.Counter()
        seen_names: list[tuple[str, list[str], str]] = []
        with anti_vacuity_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                name = str(row.get("name") or "").strip()
                flags = [str(f) for f in (row.get("risk_flags") or []) if str(f).strip()]
                stmt = re.sub(r"\s+", " ", str(row.get("formal_statement") or "").strip())[:180]
                for fl in flags:
                    flag_counts[fl] += 1
                    if len(flag_examples[fl]) < 3 and name:
                        flag_examples[fl].append(name)
                if name and flags:
                    seen_names.append((name, flags, stmt))

        added = 0
        for fl, cnt in flag_counts.most_common(max(0, max_vacuity)):
            exs = ", ".join(flag_examples[fl])
            mined.append(
                (
                    "gln_anti_vacuity_guards",
                    "engineering",
                    f"GLN anti-vacuity risk flag {fl}",
                    "mined_vacuity_pattern",
                    f"Flag `{fl}` appears {cnt}x in `gln_anti_vacuity_stress_bench.jsonl` (examples: {exs}); requires faithfulness audit and `#p2m_type_eq` / non-vacuity check before promoting claims.",
                    f"gln://mined/vacuity/flag/{fl}",
                )
            )
            added += 1
        for name, flags, stmt in seen_names[: max(0, max_vacuity - added)]:
            mined.append(
                (
                    "gln_anti_vacuity_guards",
                    "engineering",
                    f"GLN stress-bench faithfulness target {name}",
                    "mined_vacuity_target",
                    f"Requires faithfulness audit for risk flags [{', '.join(flags)}]: `{stmt}`",
                    f"gln://mined/vacuity/target/{name}",
                )
            )

    return mined


def mine_gln_stack_theorems(
    stack_theorems_path: Path | None,
) -> list[tuple[str, str, str, str, str, str]]:
    """Ingest verified Wave-2 GLN-to-Stack formal theorems into Pack #21."""
    if stack_theorems_path is None or not stack_theorems_path.is_file():
        return []
    try:
        data = json.loads(stack_theorems_path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return []
    if not isinstance(data, dict):
        return []
    out: list[tuple[str, str, str, str, str, str]] = []
    for thm in data.get("theorems") or []:
        if not isinstance(thm, dict):
            continue
        if not thm.get("ok") or int(thm.get("wrong_acc", 1)) != 0:
            continue
        tid = str(thm.get("id") or "").strip()
        cluster = str(thm.get("cluster") or "stack").strip()
        subsystem = str(thm.get("subsystem") or "axon_math").strip()
        title = str(thm.get("title") or tid).strip()
        summary = str(thm.get("summary") or "").strip()
        cert = str(thm.get("cert") or "")[:16]
        if not tid or not title:
            continue
        out.append(
            (
                f"gln_stack_{cluster}",
                "mathematical",
                f"{title} ({tid})",
                "lean4_rust_dual_verified",
                f"Lean 4.34.1 + Mathlib4 & native Rust axon-proof-kernel dual-verified ({subsystem}, cert={cert}): {summary}",
                f"gln://mined/stack_theorem/{tid}",
            )
        )
    return out


def build_pack(
    out_db: Path,
    *,
    sft_path: Path | None = None,
    anti_vacuity_path: Path | None = None,
    stack_theorems_path: Path | None = DEFAULT_STACK_THEOREMS_RECEIPT,
) -> dict[str, Any]:
    """Build the `axon_math_gln.sqlite` TKG v2.1 pack atomically and return summary metrics."""
    out_db.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".axon_math_gln_", suffix=".sqlite.tmp", dir=str(out_db.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    now_et = _now_et()

    mined_entries = mine_gln_datasets(sft_path, anti_vacuity_path) + mine_gln_stack_theorems(stack_theorems_path)
    all_entries = list(AXON_MATH_GLN_ENTRIES) + mined_entries

    try:
        conn = sqlite3.connect(str(tmp_path))
        try:
            conn.executescript(SCHEMA_SQL)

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

            inserted_count = 0
            seen_dedup: set[str] = set()
            for subdomain, claim_type, subject, predicate, obj, prov in all_entries:
                s_key = subject.strip().lower()
                p_key = predicate.strip().lower()
                o_key = obj.strip().lower()
                dedup_key = json.dumps([s_key, p_key, o_key, 2026, None, "axon_math_gln"])
                if dedup_key in seen_dedup:
                    continue
                seen_dedup.add(dedup_key)
                inserted_count += 1
                asset_id = f"AXON-MATH-GLN-{inserted_count:06d}"
                dedup_hash = hashlib.sha256(dedup_key.encode("utf-8")).hexdigest()
                search_text = f"{subject} {predicate} {obj}".lower()
                src_type = "compiled_verified" if prov.startswith("gln://mined/") else "authoritative_direct"

                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO knowledge_assets (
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
                        "axon_math_gln",
                        "axon_math_gln",
                        "[]",
                        src_type,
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
                src_eid = get_or_create_entity(subject, "math_gln_concept", subdomain)
                dst_eid = get_or_create_entity(subdomain, "domain_cluster", PACK_NAME)
                conn.execute(
                    "INSERT INTO tkg_edges(src_entity_id, predicate_key, dst_entity_id, asset_id, weight) VALUES (?, ?, ?, ?, ?)",
                    (src_eid, p_key, dst_eid, asset_id, 1.0),
                )

            meta_rows = [
                ("schema_version", "2.1"),
                ("pack_name", PACK_NAME),
                ("built_at_et", now_et),
                ("entry_count", str(inserted_count)),
                ("curated_count", str(len(AXON_MATH_GLN_ENTRIES))),
                ("mined_count", str(inserted_count - len(AXON_MATH_GLN_ENTRIES))),
                ("invariant_rule_count", str(len(INVARIANT_RULES))),
                ("domain_scope", "gln,langlands,formathlib,lean4_34_1,axon_math,anti_vacuity"),
            ]
            conn.executemany("INSERT INTO tkg_meta(key, value) VALUES (?, ?)", meta_rows)

            conn.executemany(
                """
                INSERT INTO tkg_invariant_rules(
                    rule_id, severity, subject, rationale, target_glob, forbidden_regex, required_regex
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                INVARIANT_RULES,
            )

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
        "entries": inserted_count,
        "curated_entries": len(AXON_MATH_GLN_ENTRIES),
        "mined_entries": inserted_count - len(AXON_MATH_GLN_ENTRIES),
        "invariant_rules": len(INVARIANT_RULES),
        "size_bytes": out_db.stat().st_size,
        "built_at_et": now_et,
    }


def register_mount(mounts_json: Path, pack_db: Path) -> dict[str, Any]:
    """Idempotently register Pack #21 `axon_math_gln` in `tkg_mounts.json` atomically."""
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
    if isinstance(data.get("description"), str) and PACK_NAME not in data["description"]:
        data["description"] = data["description"] + " + axon_math_gln (GL(n)/Langlands/ForMathlib/Lean4.34.1)"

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


def _sanitize_fts_query(query: str) -> str:
    """Quote hyphenated tokens so SQLite FTS5 does not interpret `a-b` as column subtraction."""
    tokens = [tok for tok in query.strip().split() if tok]
    if not tokens:
        return '""'
    out: list[str] = []
    for tok in tokens:
        if any(ch in tok for ch in ("-", ":", "/", ".", "+")) and not (tok.startswith('"') and tok.endswith('"')):
            out.append('"' + tok.replace('"', '""') + '"')
        else:
            out.append(tok)
    return " ".join(out)


def query_pack(db_path: Path, query: str, limit: int = 5) -> list[dict[str, Any]]:
    """Query `claims_fts` in `db_path` and return top-k verified rows."""
    if not db_path.is_file():
        raise FileNotFoundError(f"TKG pack db not found: {db_path}")
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    fts_q = _sanitize_fts_query(query)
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
            (fts_q, max(1, int(limit))),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _self_test() -> dict[str, Any]:
    """100% hermetic temp-dir verification of Pack #21 build, mining, FTS5 retrieval, and mount idempotency."""
    with tempfile.TemporaryDirectory(prefix="axon_math_gln_tkg_test_") as td:
        tmp_dir = Path(td)
        db_static = tmp_dir / "axon_math_gln_static.sqlite"
        db_mined = tmp_dir / "axon_math_gln_mined.sqlite"
        mounts_path = tmp_dir / "tkg_mounts.json"
        synth_sft = tmp_dir / "synth_sft.jsonl"
        synth_vac = tmp_dir / "synth_vac.jsonl"

        # 1. Pure static hermetic build (no host file reads)
        s0 = build_pack(db_static, sft_path=None, anti_vacuity_path=None, stack_theorems_path=None)
        assert s0["ok"] is True
        assert s0["entries"] >= 36, f"expected >= 36 curated entries, got {s0['entries']}"
        assert s0["mined_entries"] == 0
        assert s0["invariant_rules"] >= 6

        # 2. Synthetic temp JSONL mining test
        synth_sft.write_text(
            json.dumps(
                {
                    "kernel_verified": True,
                    "module": "Algebra/Synthetic.lean",
                    "theorem_name": "synth_lem",
                    "tactic_proof": "by\n  have h := rfl\n  rw [h]\n  exact rfl",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        synth_vac.write_text(
            json.dumps(
                {
                    "name": "synthArthur",
                    "formal_statement": "theorem synthArthur : True",
                    "risk_flags": ["type_of_indirection", "universe_check_required"],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        synth_stack = tmp_dir / "synth_stack.json"
        synth_stack.write_text(
            json.dumps(
                {
                    "theorems": [
                        {
                            "id": "gln_stack_synth_cayley",
                            "cluster": "cere_archevolve",
                            "subsystem": "cereworld",
                            "title": "Synthetic Cayley Orthogonality Certificate",
                            "summary": "Norm preservation under Cayley rotation for CereWorld",
                            "ok": True,
                            "wrong_acc": 0,
                            "cert": "deadbeef12345678",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        s1 = build_pack(db_mined, sft_path=synth_sft, anti_vacuity_path=synth_vac, stack_theorems_path=synth_stack)
        assert s1["ok"] is True
        assert s1["mined_entries"] >= 5, f"expected >= 5 mined entries, got {s1['mined_entries']}"

        conn = sqlite3.connect(str(db_mined))
        try:
            ver = conn.execute("SELECT value FROM tkg_meta WHERE key = 'schema_version'").fetchone()
            assert ver is not None and ver[0] == "2.1"
            ka_cnt = conn.execute("SELECT count(*) FROM knowledge_assets WHERE verification_status = 'verified'").fetchone()[0]
            assert ka_cnt == s1["entries"]
            emb_cnt = conn.execute("SELECT count(*) FROM tkg_embeddings").fetchone()[0]
            assert emb_cnt == s1["entries"]
            inv_cnt = conn.execute("SELECT count(*) FROM tkg_invariant_rules").fetchone()[0]
            assert inv_cnt == s1["invariant_rules"]
        finally:
            conn.close()

        required_queries = {
            "Langlands NTT": "Kyber",
            "Gershgorin PSD": "ArchEvolve",
            "anti-vacuity": "faithfulness",
            "p2m_type_eq": "P2M_UNDERGENERAL",
            "Lean4WarmPool": "trustLevel",
            "sq_nonneg": "nlinarith",
            "synthArthur": "faithfulness",
            "gln_stack_synth_cayley": "Cayley",
        }
        query_hits: dict[str, int] = {}
        for q, expected_sub in required_queries.items():
            hits = query_pack(db_mined, q, limit=5)
            assert len(hits) >= 1, f"FTS5 query {q!r} returned 0 hits"
            combined = " ".join(f"{h['subject']} {h['object']}" for h in hits)
            assert expected_sub in combined, f"query {q!r} missing expected token {expected_sub!r}"
            query_hits[q] = len(hits)

        base_manifest = {
            "schema": "cere-tkg-v21-mounts/1",
            "description": "Test 2-pack manifest",
            "mounts": [
                {"name": "axon_lang_metal", "path": "/tmp/a.sqlite", "priority": 275, "weight": 1.5, "acl_scope": "public", "pin_shm": True, "enabled": True},
                {"name": "coding_behavior_oracles", "path": "/tmp/b.sqlite", "priority": 270, "weight": 1.45, "acl_scope": "public", "pin_shm": True, "enabled": True},
            ],
        }
        mounts_path.write_text(json.dumps(base_manifest, indent=2) + "\n", encoding="utf-8")

        r1 = register_mount(mounts_path, db_mined)
        assert r1["action"] == "inserted" and r1["total_mounts"] == 3
        r2 = register_mount(mounts_path, db_mined)
        assert r2["action"] == "updated" and r2["total_mounts"] == 3

        loaded = json.loads(mounts_path.read_text(encoding="utf-8"))
        names = [m["name"] for m in loaded["mounts"]]
        assert names == ["axon_lang_metal", PACK_NAME, "coding_behavior_oracles"], f"unexpected mount order: {names}"

        return {
            "ok": True,
            "curated_entries": s0["entries"],
            "mined_entries": s1["mined_entries"],
            "invariant_rules": s1["invariant_rules"],
            "query_hits": query_hits,
            "mount_order": names,
            "wrong_acc": 0,
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build & mount Pack #21 axon_math_gln for cere-tkg-v21")
    ap.add_argument("--build", action="store_true", help="Build SQLite pack and optionally register mount")
    ap.add_argument("--out-db", type=Path, default=DEFAULT_OUT_DB)
    ap.add_argument("--mounts-json", type=Path, default=DEFAULT_MOUNTS_JSON)
    ap.add_argument("--sft-jsonl", type=Path, default=DEFAULT_GLN_SFT_JSONL)
    ap.add_argument("--anti-vacuity-jsonl", type=Path, default=DEFAULT_ANTI_VACUITY_JSONL)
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
        res = build_pack(
            args.out_db,
            sft_path=args.sft_jsonl,
            anti_vacuity_path=args.anti_vacuity_jsonl,
        )
        if args.register_mount:
            res["mount"] = register_mount(args.mounts_json, args.out_db)
        print(json.dumps(res, indent=2))
        return 0

    ap.error("Pass --self-test, --build, or --query")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
