# CereGraph Specification (formerly CereVCS — `Option A + Option D`)

**Proof-Carrying 5-Ring Cognitive DAG & Evolutionary Branch-and-Smelt Merge Engine for ASI/RSI**

- **Canonical Name:** **CereGraph** (backwards-compatible schema `axon.cere_vcs.commit/1` and CLI alias `cere_vcs.py`)
- **Version:** `1.0` (`schema: axon.cere_vcs.commit/1`)
- **Reference Implementation:** [`tools/forge_inkling_eval/ceregraph.py`](../tools/forge_inkling_eval/ceregraph.py) / [`tools/forge_inkling_eval/cere_vcs.py`](../tools/forge_inkling_eval/cere_vcs.py)
- **Live Store:** `/var/lib/axon-forge/ceregraph/` → `/var/lib/axon-forge/cere_vcs/` (content-addressed blobs + immutable commits + atomic refs)
- **Coupled Runtime:** [`tools/forge_inkling_eval/cereworld_v4_unified_runtime.py`](../tools/forge_inkling_eval/cereworld_v4_unified_runtime.py) (`ring_version_manifest`)
- **Auto-Snapshot Hook:** [`tools/forge_inkling_eval/mom_niche_league_tournament.py`](../tools/forge_inkling_eval/mom_niche_league_tournament.py) (`_maybe_auto_snapshot_ceregraph` on strict Pareto HV gain)

---

## 1. Motivation: Why Git Alone Fails ASI/RSI

Git was engineered for human text lines. A recursively self-improving intelligence (`CereWorld-v4`) evolves **five coupled heterogeneous state spaces simultaneously**:

| Ring | State Modality | Live Tracked Artifacts | Failure Mode Under Plain Git |
|---|---|---|---|
| **Ring 0** | Compiled deterministic `.ax` router & safety shields | `cogevolve_champion_router.ax`, `cogevolve_trace_jit_state.json`, `guard.compiled_rust_nc06_plus_fsm` | Code rollback leaves Trace-JIT hit/de-opt state drifted |
| **Ring 1** | Shared neural reasoning core + distilled LoRAs | `mom.qwen--qwen4-35b-a3b.shared_core` | Binary blobs; Git cannot diff cosine drift, Elo, or refusal energy |
| **Ring 2** | Routed MoM organs, Chimeras & refusal surgery | `uncensored_consensus_chimera.safetensors`, `refusal_subspace_surgery_lora.safetensors` | `"Binary files differ"` hides spectral or refusal regressions |
| **Ring 3** | Multi-origin FTS5 TKG, Cognitive Catalog & Tier-2 DAGs | `tkg_frontier_dec2026.sqlite`, `UNIFIED_COGNITIVE_CATALOG.json`, `tier2_workflow_dags.json` | SQLite WAL files cannot 3-way text-merge or preserve provenance |
| **Ring 4** | System-2 verifiers, Dreamers, `Cross-Evolve Bus` & `EvolveBench` | `EVOLVEBENCH_REPORT.json`, `CROSS_EVOLVE_BUS.json`, `MOMEVOLVE_LEAGUE_LATEST.json` | No cryptographic proof binding `WrongAcc == 0` & Pareto non-regression to commits |

**Design Principle:** CereVCS **layers over Git** (never replacing Git for human/agent source code), sealing Git `HEAD` together with content-addressed Ring 0–4 blobs and verifiable benchmark proofs into one atomic commit DAG.

---

## 2. System Architecture (`Option A + Option D`)

```mermaid
flowchart LR
    subgraph Branches["Parallel *Evolve Branches"]
        B1["MoMEvolve Branch A (New Chimera)"]
        B2["CogEvolve Branch B (New Playbooks + Trace-JIT)"]
        B3["StratEvolve Branch C (New Dreamer + .ax Shield)"]
    end

    subgraph OptionD["Option D: Evolutionary PR Smelt Engine"]
        W["TIES Weight-Space Merge (float64)"]
        T["Multi-Origin TKG Provenance Union"]
        C["Kahn-Acyclic DAG + De-Opt Precedence"]
        G["Proof-Carrying Pareto Gate (WrongAcc == 0)"]
    end

    subgraph OptionA["Option A: 5-Ring Proof-Carrying Store"]
        S["Content-Addressed Blobs (SHA-256)"]
        D["Commit DAG (commits/*.json + refs/*)"]
        R["Atomic Rollback / Semantic Diff / Causal Bisect"]
    end

    B1 --> W
    B2 --> C
    B3 --> T
    W --> G
    T --> G
    C --> G
    G -- "APPROVE (0 regressions)" --> S
    G -- "REJECT (fail-closed)" --> B1
    S --> D --> R
```

---

## 3. Storage Layout & Commit Schema (`Option A`)

```text
/var/lib/axon-forge/cere_vcs/
├── blobs/
│   └── <sha256>                 # Immutable content-addressed artifact bytes
├── commits/
│   └── <commit_sha256>.json     # Immutable proof-carrying 5-ring commit object
├── refs/
│   ├── main                     # Atomic pointer to HEAD commit_sha256
│   └── evolve/<branch>          # Parallel *Evolve candidate branches
└── gc_pins.json                 # Protected release tags & active runtime pins
```

### Canonical `CereCommit` Object
```json
{
  "schema": "axon.cere_vcs.commit/1",
  "commit_sha256": "<sha256 over canonical JSON without commit_sha256>",
  "parent_sha256": "<parent commit_sha256 or null>",
  "merge_parents": ["<branch_a_sha>", "<branch_b_sha>"],
  "branch": "main",
  "ts_utc": "2026-12-28T04:25:00Z",
  "message": "Genesis 5-ring CereWorld-v4 snapshot",
  "git_head": "29055332e",
  "rings": {
    "ring0_ax_frontdoor": {
      "files": {
        "cogevolve_champion_router.ax": "<sha256>",
        "cogevolve_trace_jit_state.json": "<sha256>"
      }
    },
    "ring1_shared_core": {
      "registry_pin": "mom.qwen--qwen4-35b-a3b.shared_core",
      "sha256": "<sha256>"
    },
    "ring2_mom_chimera": {
      "files": {
        "uncensored_consensus_chimera.safetensors": "<sha256>",
        "refusal_subspace_surgery_lora.safetensors": "<sha256>"
      }
    },
    "ring3_memory_os": {
      "files": {
        "tkg_frontier_dec2026.sqlite": "<sha256>",
        "UNIFIED_COGNITIVE_CATALOG.json": "<sha256>",
        "tier2_workflow_dags.json": "<sha256>"
      }
    },
    "ring4_system2": {
      "files": {
        "EVOLVEBENCH_REPORT.json": "<sha256>",
        "CROSS_EVOLVE_BUS.json": "<sha256>"
      }
    }
  },
  "metrics": {
    "evolvebench_total_score": 1000.0,
    "pareto_hypervolume": 0.907979,
    "tkg_triples": 1238,
    "crystallized_diag_codes": 16,
    "max_refusal_residual_ratio": 2.6e-08
  },
  "proof_envelope": {
    "wrong_acc": 0,
    "dual_review_verdict": "APPROVE",
    "formal_gate_ok": true,
    "no_single_domain_regression": true,
    "cuda_allocated_bytes": 0
  }
}
```

### Hard Fail-Closed Invariants
Every write, merge, and restore MUST enforce:
1. **Zero Wrong Acceptance:** `proof_envelope.wrong_acc == 0` (rejects commits with any verification failure).
2. **Cryptographic Integrity:** Every blob read or restored is re-hashed and compared against its recorded SHA-256; **a single-byte mismatch aborts before mutating any live path**.
3. **Atomic Writes:** All blobs, commits, refs, and rollback restores write to `<path>.<pid>.tmp` and commit via `os.replace`.
4. **Pareto Non-Regression:** No protected domain metric may regress beyond `max_regression` (default `0.02`, or `0.0` for hard safety invariants like `wrong_acc` and `adversarial_trap_blocks`).

---

## 4. Core CLI & Semantic Operations (`Option A`)

| Command | Specification |
|---|---|
| `cere_vcs.py snapshot --branch <b\> -m "<msg>"` | Hashes all tracked Ring 0–4 artifacts into `blobs/`, captures `git_head` + live metrics + `proof_envelope`, writes `commits/<sha>.json`, atomically updates `refs/<b\>`. |
| `cere_vcs.py log --branch <b\> --limit N` | Walks parent chain from `refs/<b\>` emitting commit SHA, git SHA, timestamp, metrics, and merge parents. |
| `cere_vcs.py diff <revA> <revB>` | **Semantic & Tensor Diff:** reports changed files per ring, exact metric deltas (`ΔEvolveBench`, `ΔHypervolume`, `ΔTKG_triples`, `ΔCrystallized`), AND for any changed `.safetensors` pair computes **per-tensor cosine similarity and L2 drift** on CPU (`0` GPU bytes). |
| `cere_vcs.py rollback <commit_sha>` | Verifies SHA-256 of **every** referenced blob first (fail-closed on tamper), then atomically restores all Ring 0/2/3/4 files together so code, weights, TKG, and Trace-JIT state move in lockstep. |
| `cere_vcs.py bisect --branch <b\> --metric <m\> --floor <v\>` | Walks commit lineage to pinpoint the exact first regression commit where `metrics[m] < v` (or `> v` with `--ceiling` for upper-bounded metrics like `max_refusal_residual_ratio`). |

---

## 5. Evolutionary Branch-and-Smelt Native Pull Requests (`Option D`)

`cere_vcs.py pr-smelt --branch-a <shaA> --branch-b <shaB> [--base <sha0>] --target-branch main` replaces 3-way text merge with **modality-native neuro-symbolic smelting**:

### 5.1 Neural Weights & Chimeras — TIES-Sign Consensus Merge
Given common ancestor tensor $W_0$ (or zero base if absent) and branch tensors $(W_A, W_B)$:
1. Compute deltas $\Delta_A = W_A - W_0$, $\Delta_B = W_B - W_0$ (strictly non-mutating clones in `float32`/`float64`).
2. **Trim:** Zero out bottom-magnitude entries below threshold $\tau$ (default top-80% kept by $|\Delta|$).
3. **Elect Sign:** For each coordinate $i$, elect $\gamma_i = \operatorname{sign}(\Delta_{A,i} + \Delta_{B,i})$.
4. **Disjoint Mean:** Average only components whose sign agrees with $\gamma_i$:
   $$W_{\text{merged}} = W_0 + \operatorname{mean}_{\text{aligned}}(\tilde{\Delta}_A, \tilde{\Delta}_B)$$
5. **Post-Merge Gate:** Verify `torch.isfinite(W_merged).all()` and `refusal_residual_ratio <= 1e-5`.

### 5.2 Symbolic Knowledge Graph — Multi-Origin Provenance Union
Unions triples from both branches keyed by `(subject, predicate, object, origin_region)`, taking `max(confidence)`. Facts from `china_origin`, `western_origin`, `european_origin`, `open_science_us`, and `primary_source` coexist side-by-side without silent overwriting or censorship drops.

### 5.3 Cognitive Genome & Trace-JIT — Safety-First De-Opt Precedence
- **Catalog entries & Tier-2 DAGs:** SHA-256 deduplicated union; every merged Tier-2 DAG is re-verified acyclic via Kahn's algorithm.
- **Trace-JIT State (De-Opt Precedence Rule):** For every `diag_code`:
  - `hits_merged = max(hits_A, hits_B)`
  - `falsification_merged = falsification_A + falsification_B`
  - **Safety rule:** If `falsification_merged > 0` on **either** branch, the merged state **MUST** set `state = "DEOPTIMIZED_TO_TIER3"` and evict that shortcut from Tier-1 `.ax`!

### 5.4 Proof-Carrying Pareto Merge Gate
Before advancing `refs/main`, the PR Smelt engine checks every protected metric against both parents $(A, B)$:
- If `wrong_acc == 0` **and** no metric drops by more than `max_regression` relative to $\min(A, B)$ (and merged `evolvebench_total_score >= max(A, B) - tol`): commit is sealed with `merge_parents: [shaA, shaB]` and `status: "MERGED"`.
- Otherwise: returns `status: "REJECTED_REGRESSION"` with the exact offending metric(s) and **does not mutate `main`**.

---

## 6. Retention, Garbage Collection & Runtime Traceability
- **1:1 Runtime Binding:** Every `/v1/cereworld/infer` receipt stamps `ring_version_manifest.manifest_sha256`, linking production inference directly to its corresponding `CereCommit`.
- **NAS Blob GC Policy:** Keep all blobs reachable from: (1) last `30` commits on `main`, (2) all promoted `gc_pins.json` release tags, and (3) active `*Evolve` candidate branches; sweep unreferenced orphan blobs offline.
