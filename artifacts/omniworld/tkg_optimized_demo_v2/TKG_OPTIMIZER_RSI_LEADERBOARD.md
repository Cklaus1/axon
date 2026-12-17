# TKG Optimizer RSI Leaderboard

- Schema: `cere_tkg_optimizer_rsi/1`
- Generated (UTC): 2026-12-10T06:54:34+00:00
- Device: `cpu` (GPU-1 isolated)

## Pass Comparison

| Pass | Facts | Recall@1 | MRR | p99 Latency (ms) | Size (MB) | Bytes/Fact |
|---|---|---|---|---|---|---|
| raw | 12 | 0.3333 | 0.6042 | 0.01 | 0.008 | 681 |
| dedup_authority_merged | 11 | 1.0000 | 1.0000 | 0.05 | 0.027 | 2602 |
| autoindex_evolved | 11 | 0.0000 | 0.0000 | 0.00 | 0.031 | 2974 | (Winning ops: identity)
| hot_engram_tiered | 2 | 1.0000 | 1.0000 | 0.02 | 0.027 | 14313 |

## WrongAcc Ledger

**WrongAcc == 0** (all gates pass).

## Artifacts

- `artifacts/omniworld/tkg_optimized_demo_v2/tkg_dedup_merged.sqlite`
- `artifacts/omniworld/tkg_optimized_demo_v2/tkg_autoindex_evolved.sqlite`
- `artifacts/omniworld/tkg_optimized_demo_v2/tiered/tkg_hot.sqlite`
- `artifacts/omniworld/tkg_optimized_demo_v2/tiered/engram_hot.json`
- `artifacts/omniworld/tkg_optimized_demo_v2/tiered/cold_tail.jsonl.zlib`
- `artifacts/omniworld/tkg_optimized_demo_v2/tiered/tier_manifest.json`