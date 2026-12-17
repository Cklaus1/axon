# Axon RSI ROI-Driven UCB Meta-Scheduler

- **Generated (ET):** `2026-12-15 10:07:09 EST` (`2026-12-15T15:07:09Z`) | **Window:** `7d`
- **Host Swap Pressure:** `8191.6 / 8192.0 MB` (`99.99%`, saturated=`False`) | `max_gpu0_concurrency=2`
- **Boosted:** `none` | **Backed Off (Saturated):** `none`

| Rank | Loop | Runs (7d) | Gain | GPU kWh | ROI | UCB Priority | Zero Streak | Directive | Cadence (min) |
|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | `autoresearch_axon` | 0 | 0.00 | 0.0000 | 0.000 | **0.624** | 0 | `explore_cold_start` | 60 -> 60 |
| 2 | `autoresearch_micode` | 0 | 0.00 | 0.0000 | 0.000 | **0.624** | 0 | `explore_cold_start` | 60 -> 60 |
| 3 | `axon_archevolve` | 0 | 0.00 | 0.0000 | 0.000 | **0.624** | 0 | `explore_cold_start` | 120 -> 120 |
| 4 | `axon_gpu_superopt_worker` | 0 | 0.00 | 0.0000 | 0.000 | **0.624** | 0 | `explore_cold_start` | 1440 -> 1440 |
| 5 | `axon_looped_v5_rsi` | 0 | 0.00 | 0.0000 | 0.000 | **0.624** | 0 | `explore_cold_start` | 180 -> 180 |
| 6 | `axon_metal_rsi` | 0 | 0.00 | 0.0000 | 0.000 | **0.624** | 0 | `explore_cold_start` | 60 -> 60 |
| 7 | `axon_recipe_evolve` | 0 | 0.00 | 0.0000 | 0.000 | **0.624** | 0 | `explore_cold_start` | 360 -> 360 |
| 8 | `axon_superopt_pr_factory` | 0 | 0.00 | 0.0000 | 0.000 | **0.624** | 0 | `explore_cold_start` | 360 -> 360 |
| 9 | `axon_superopt_worker` | 0 | 0.00 | 0.0000 | 0.000 | **0.624** | 0 | `explore_cold_start` | 180 -> 180 |
| 10 | `cere_math_rsi` | 0 | 0.00 | 0.0000 | 0.000 | **0.624** | 0 | `explore_cold_start` | 180 -> 180 |
| 11 | `loopgate_rsi_fast` | 0 | 0.00 | 0.0000 | 0.000 | **0.624** | 0 | `explore_cold_start` | 30 -> 30 |
| 12 | `loopgate_rsi_nightly` | 0 | 0.00 | 0.0000 | 0.000 | **0.624** | 0 | `explore_cold_start` | 180 -> 180 |
| 13 | `on_policy_rlvr` | 0 | 0.00 | 0.0000 | 0.000 | **0.624** | 0 | `explore_cold_start` | 180 -> 180 |

## Attention Schema & Outer-Loop Triggers

- **Burst loops:** `none`
- **Saturated loops:** `none`
- **Attention concentration (HHI):** `0.0000`
- **VOI efficiency ratio:** `0.0000`

| Loop | Trigger Reason | Action | Recommended Papers |
|---|---|---|---|
| `autoresearch_axon` | explore_cold_start with 0 runs in 7d window | `synthesize_new_candidates_from_papers` | none |
| `autoresearch_micode` | explore_cold_start with 0 runs in 7d window | `synthesize_new_candidates_from_papers` | none |
| `axon_archevolve` | explore_cold_start with 0 runs in 7d window | `synthesize_new_candidates_from_papers` | none |
| `axon_gpu_superopt_worker` | explore_cold_start with 0 runs in 7d window | `synthesize_new_candidates_from_papers` | none |
| `axon_looped_v5_rsi` | explore_cold_start with 0 runs in 7d window | `synthesize_new_candidates_from_papers` | none |
| `axon_metal_rsi` | explore_cold_start with 0 runs in 7d window | `synthesize_new_candidates_from_papers` | none |
| `axon_recipe_evolve` | explore_cold_start with 0 runs in 7d window | `synthesize_new_candidates_from_papers` | none |
| `axon_superopt_pr_factory` | explore_cold_start with 0 runs in 7d window | `synthesize_new_candidates_from_papers` | none |
| `axon_superopt_worker` | explore_cold_start with 0 runs in 7d window | `synthesize_new_candidates_from_papers` | none |
| `cere_math_rsi` | explore_cold_start with 0 runs in 7d window | `synthesize_new_candidates_from_papers` | none |
| `loopgate_rsi_fast` | explore_cold_start with 0 runs in 7d window | `synthesize_new_candidates_from_papers` | none |
| `loopgate_rsi_nightly` | explore_cold_start with 0 runs in 7d window | `synthesize_new_candidates_from_papers` | none |
| `on_policy_rlvr` | explore_cold_start with 0 runs in 7d window | `synthesize_new_candidates_from_papers` | none |
