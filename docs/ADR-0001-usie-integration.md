# ADR-0001: USIE (`STRATEGIC_INTELLIGENCE_SPEC.md`) Integration into Axon `MoM` & `MoMEvolve`

- **Date:** 2026-12-27
- **Status:** Accepted
- **Specs Reconciled:** `NEURAL_COMPILER_SPEC.md` (v0.1, 2026-12-26) and `STRATEGIC_INTELLIGENCE_SPEC.md` (v0.1, 2026-12-27)

## Context & Conflicts Resolved

1. **Unified `Environment` Interface:**
   - `NEURAL_COMPILER_SPEC.md §9` defines single-agent `step(action)`, `terminal()`, `rewards()`, `legal_actions(observation)`.
   - `STRATEGIC_INTELLIGENCE_SPEC.md §3` defines multi-agent `step(actions: dict[str, Any]) -> Step`, `legal_actions(agent_id)`, `snapshot()` / `restore()`, and strict private-state vs actor-observation separation.
   - **Decision:** Standardize on USIE §3 (`tools/usie/contracts.py`) as the canonical `Environment` Protocol (strict superset), exposing thin single-agent convenience wrappers where needed.

2. **Single Registry & Monorepo Placement:**
   - USIE §16 mandates reusing a single module registry and neural compiler rather than creating a duplicate registry.
   - **Decision:** Place USIE inside `/home/cklaus/projects/axon/tools/usie/` and register all game/strategy specialists directly into `/var/lib/axon-forge/telemetry/axon_module_registry.sqlite` (via `axon_module_composer.ModuleRegistry`) so `MoMEvolve` scores USIE game niches (`game_chess`, `game_connect4`, `game_tictactoe`) natively with Pareto selection and rollback.

3. **External GPL-3.0 Chess Engine Isolation:**
   - Stockfish 19 (`sf_19`, GPL-3.0) and Leela Chess Zero (`v0.32.1` + `BT4-1740.pb.gz`, GPL-3.0) are stored outside Git on `/mnt/nas/Models/usie-engines/` with SHA-256 manifests and invoked strictly via shell-free UCI subprocesses (`subprocess.Popen([...], shell=False)`), with independent `python-chess` FEN/legal-move/PV validation. Never statically linked into Axon crates.

4. **Hard Constraints & Reward Integrity:**
   - Objective hard constraints are evaluated lexicographically outside reward optimization; generated curricula are declarative manifests validated by independent scorers and never execute arbitrary generated code.

## 5. Canonical Branding: `CereStrat` & `StratEvolve`

- **`CereStrat`** is the canonical name for the strategic intelligence engine and specialist module suite (parallel to `CereWorld` and `CereBuild`), providing the unified multi-agent `Environment` contract, search primitives, `EnvironmentToGameCompiler`, and verified game-engine adapters (`SafeUCIEngine`, KataGo GTP, OpenSpiel CFR).
- **`StratEvolve`** is the evolutionary self-play, Bradley-Terry/Elo opponent-league, and adaptive curriculum RSI loop built on top of `CereStrat` (parallel to `ArchEvolve` and `MoMEvolve`), feeding verified strategic specialists into `MoMEvolve`.
- The canonical package lives at `tools/cerestrat/` (`tools.cerestrat.*`). The legacy `tools/usie/` directory is retained as a thin backwards-compatible re-export shim so existing `from tools.usie.*` callers and CLI invocations continue to work cleanly.

