# Strategic Architect Report — 3-Level Meta-Process

## Changes
- `tools/forge_inkling_eval/dual_rsi_strategist.py`: added `_term_in_dossier()` (dotted-key segment matching), rewrote `build_strategist_prompt()` / `parse_strategic_diagnosis()` for strict JSON L1 patterns/options, L2 `proactive_sentinel`, L3 `fleet_meta_sweep`; added `score_diagnosis_specificity()` (0.25 × 4 criteria); wired specificity into `score_local_vs_neon()` and graduation gate (`local_specificity >= 0.75` when present).
- `tools/forge_inkling_eval/evolve_proactive_sentinels.py`: added `detect_strategic_sibling_sweep()` and wired into `run_all_proactive_sentinels()`.
- `STRATEGIC_SIBLING_PRIORITY_QUEUE.json`: L3 queue with `auto_queue_siblings: true`.

## Verification
Run: `python3 -m py_compile tools/forge_inkling_eval/dual_rsi_strategist.py tools/forge_inkling_eval/evolve_proactive_sentinels.py && python3 -c "import json; json.load(open('STRATEGIC_SIBLING_PRIORITY_QUEUE.json'))"`

## Notes
Dotted evidence keys (e.g. `governor_state.mode`) now match when all segments ≥3 chars appear in the dossier blob, fixing 0-recall false negatives.
