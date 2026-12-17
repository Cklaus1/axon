# ArchEvolve-Code: Open-ended Code-Level Neural Architecture Synthesizer

## Overview

ArchEvolve-Code is a system for discovering novel LLM & WorldModel operators beyond config-flag toggling using:
- **MAP-Elites niche archive** for maintaining diversity
- **4-stage multi-fidelity funnel** for efficient evaluation
- **Sandboxed code mutation** for safe operator evolution
- **Strict GPU-1 isolation** preventing production interference

## Key Components

### 1. Operator Interface Contracts
- **TokenMixerContract**: Validates causal token mixing operators
  - Exact causality leak test (max_abs_diff == 0.0)
  - Gradient flow validation
  - Effective rank check (> 0.15*D)
  - KV-bytes-per-token budget estimation

- **StateUpdateContract**: Validates online fast-weight rules
- **ResidualRouterContract**: Validates hyper-connection routers

### 2. Seed Library (8 Novel Operators)
1. **muon_fastweight_mixer**: Newton-Schulz orthogonalized fast-weight updates
2. **surprise_deltaproduct_mixer**: DeltaProduct with surprise gating
3. **engram_gdn_hybrid_mixer**: Hybrid discrete-hash + continuous memory
4. **predcode_error_router**: Predictive-coding residual router
5. **adaln_regime_mixer**: AdaLN regime-conditioned mixer
6. **sm120_tile128_blocksparse_mixer**: Hardware-co-designed block-sparse attention
7. **counterfactual_ctrl_world_block**: WorldModel with controllability
8. **rssm_latent_planner_mixer**: Stochastic latent planning

### 3. 4-Stage Funnel
- **Stage 0** (~0.5s): Contract validation
- **Stage 1** (15M): Fast screening with iso-wallclock scoring
- **Stage 2** (50M): OptBench LR auto-tuning (1.0x, 1.8x, 2.6x)
- **Stage 3** (150M/300M): Scaling analysis

### 4. MAP-Elites Archive
4-axis behavioral grid:
- KV-bytes bucket (0-3)
- Speed bucket (0-3)
- Induction/controllability bucket (0-3)
- Family (categorical)

### 5. Sandboxed Code Mutator
- AST-based source code mutations
- Banned imports/builtins enforcement
- SHA-256 hashing for canonical source identification

## Usage

```bash
# Self-test (hermetic, CPU, < 15s)
python3 archevolve_code.py --self-test

# Run evolution
python3 archevolve_code.py --device cuda:0 --generations 10 --budget 100

# With external candidates
python3 archevolve_code.py --candidate-dir /path/to/candidates --write

# Output results
python3 archevolve_code.py --out-dir /var/lib/axon-forge/telemetry --write --json
```

## Safety Features

1. **GPU-1 Isolation**: Hard-refuses any cuda:1 reference
2. **Sandboxed Execution**: AST-checked code execution with banned imports
3. **Atomic Writes**: Safe file operations
4. **Frozen Baselines**: Refuses to write protected baseline files

## Architecture Discovery Axes

The system discovers operators across 5 axes:
1. **Fast-weight rules**: Online learning at test-time
2. **Hardware co-design**: Tile-aligned, memory-efficient blocks
3. **World-LLM cross-pollination**: Predictive coding, AdaLN conditioning
4. **Controllability**: Counterfactual reasoning, bounded control
5. **Stochastic planning**: Latent variable models, KL regularization

## Current Status

The architecture is complete with:
- ✅ Safety constants and GPU-1 isolation
- ✅ Operator contract validators
- ✅ Seed library structure
- ✅ Sandboxed code mutator
- ✅ 4-stage funnel framework
- ✅ MAP-Elites archive
- ✅ CLI interface
- ⚠️  Seed operators need refinement to pass all contract validations

## Next Steps

1. Refine seed operators to pass causality and effective rank checks
2. Add real GPU wall-clock timing for iso-wallclock scoring
3. Implement proper scaling exponent computation in Stage 3
4. Add world rollout hooks for WorldModel evaluation
5. Extend mutation patterns for richer operator evolution

## Files

- `archevolve_code.py`: Main implementation (1000+ lines)
- `ARCHEVOLVE_MAP_ELITES.json`: Elite archive (generated)
- `ARCHEVOLVE_LEADERBOARD.md`: Leaderboard (generated)
