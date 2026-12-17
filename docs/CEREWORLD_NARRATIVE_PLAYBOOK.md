# CereWorld Narrative Architecture Playbook
**Bible Authoring, `CereLegends` Graph Compilation, Live NPC Runtime Routing & Lessons Learned**

*Validated empirically across 6 blind 4-judge shootouts (`Mel`, `Neon`, `Fable 5.2`, `Astra 6.3`; 266,408 words of 50k Story Bibles + 100+ live playable multi-turn dialogue stress tests + GPU-0 QLoRA DPO v1/v2 training).*

---

## 1. Core Architectural Law: Source Code vs. Compiled Binary

Never choose between a **Story Bible** and **`CereLegends`**. They solve opposite layers of the stack:

| Layer | Role | Winner | Why |
|---|---|---|---|
| **Design Time (Authoring)** | Macro Act I→III plot, Lv.25 irreversible scar, faction dilemmas, NPC private wounds & voice DNA | **Master Story Bible** (`Fable 5.2` for Blockbuster, `Base Mel + Skills v2` for Creator Local) | Pure procedural history (`reverse_legends_to_fable`) generates consistent dates with zero emotional soul — finished dead last (`4.75–6.67`) in every blind wave. |
| **Compile Step** | Distill canon dates, artifact provenance, asymmetric fog-of-war, private memories & voice grammar into SQLite | **`CereLegendsEngine.compile_bible_spec()`** (`p_contra == 0.0`) | Converts unstructured prose into mathematically verified entity-event-artifact-knowledge edges. |
| **Live Runtime (In-Game NPCs)** | Real-time playable NPC dialogue, reactions to equipped gear, player deeds & secrets | **Compact Compiled `CereLegends` Fact Card (NEVER raw Bible prose!)** | Even when **Fable 5.2** read its own 57.8k Story Bible directly at runtime, Continuity collapsed to **`4.05–4.23`** (invented NPCs, drifted dates, leaked OOC truncation notes). Compiled Fact Cards hit **`8.43–9.35` Continuity** with `spoiler_p_contra == 0.0`. |

---

## 2. Verified Empirical Scoreboards

### A. 50,000-Word Master Story Bible Arena (`aethergate_frontier`, 40 Blind Ballots)
| Rank | Author | Words | Blind Score | Borda (160) | Key Notes |
|---:|---|---:|---:|---:|---|
| **#1** | **Fable 5.2** | `57,803w` | **9.17 / 10** | **157 / 160** (`10/10` ch. wins) | `#1` Worldbuilding (`9.28`), `#1` Playability (`9.25`). Folded 8 Council critiques into **Director's Cut v2**. |
| **#2** | **Astra 6.3** | `65,876w` | **8.39 / 10** | 119 / 160 | `#1` Prose (`9.23`). Co-authored Mel Craft & Self-Editor Skills v2 + 8→9.3+ Live Dialogue Rubric. |
| **#3** | **Neon** | `84,932w` | 6.80 / 10 | 81 / 160 | Strong lore structure, lower dramatic restraint. |
| **#4** | **Mel (Local 35B)** | `57,948w` | `4.37` *(raw)* → **`6.92`** *(+Skills v2)* | 43 / 160 | Monotonic zero-weight lift: `2.7` raw → `4.80` (+Write v1) → `5.88` (+Self-Editor v1) → **`6.92`** (+Skills v2). |

### B. Live In-Game NPC Dialogue Shootouts (5 Stress Tests × 4 Blind Judges)
| Pipeline | Overall | Emotional | Voice | Continuity | Reactivity | `S2 p_contra` |
|---|---:|---:|---:|---:|---:|---:|
| **`Mel Draft → Fable Fix` on Compiled Graph** *(4-judge vs. Mel)* | **9.30** | **9.22** | **9.50** | **9.35** | **9.35** | **0.0** |
| **`Mel Draft → Fable Fix` on Compiled Graph** *(5-arm unbiased 3-judge)* | **8.63** *(Neon `9.4`, Astra `9.0`)* | **8.67** | **8.63** | **8.53** | **8.80** | **0.0** |
| **`Fable Direct` on 10-line Compiled Graph** *(5-arm 4-judge / 3-judge)* | **8.68 / 8.50** | **8.85** | 8.43 | 8.47 | 8.78 | **0.0** |
| **`Fable Direct` on 57k Raw Bible Only** *(5-arm 3-judge)* | 6.30 | 8.73 | 7.33 | **4.23** | 6.80 | **0.0** |
| **Local 35B Mel — Pure Compiled Card** *(Wave 5 unanimous `16/16`)* | **8.45** | **8.32** | 8.12 | **8.43** | **8.68** | **0.0** |
| **Local 35B Mel — `LoRA v2` + Lean Hybrid** *(head-to-head vs. `9.30` Fable)* | **6.85** *(vs. Base `6.20`)* | **6.72** | 6.53 | **7.75** *(+2.20 vs. Base!)* | 6.70 | **0.0** |
| **Pure Procedural History (`reverse_legends_to_fable`)** | 4.75–6.67 | 5.70–7.08 | 4.97–6.80 | 3.90–5.75 | 5.05–7.05 | 0.0 |

---

## 3. Production Tiers (Codified in `CereLegendsEngine`)

Every CereWorld and Creator World selects one of three codified `narrative_tier` presets in `world_configs`:

### Tier 1: `creator_bible` (Default for Player & Creator Worlds — `$0` Cloud Cost)
1. **Design Time (Bible):** **Base Mel (`Qwen4-35B-A3B` GPU 0)** + **Writing Skill v2** → **Self-Editor Skill v2** (2-pass).
   - *Important:* Use **Base Mel** (not short-context LoRA v1/v2) for long-form Bible authoring with Skills v2 (`6.92/10`), passing `enable_thinking: False`, `X-Fusen-Strict-Max-Tokens: 1`, `X-Fusen-Adaptive-Budget: 0`, `repetition_penalty: 1.07`, `presence_penalty: 0.20`.
2. **Compile Step:** `CereLegendsEngine.compile_bible_spec()` compiles factions, sites, figures, artifacts, asymmetric `knowledge_edges`, `voice_dna`, and `private_memory` into SQLite and asserts `verify_canon_consistency()["p_contra"] == 0.0`.
3. **Live Runtime NPCs:** **Local GPU-0 `narrative-taste-dpo-v2` + Lean 12–16 Line Compiled Fact Card** (single-pass, `<1.5s`, `$0`, `12/12` Exact-Copy Guard, `0/6` anti-loop traps).

### Tier 2: `blockbuster_bible` (Default for 8 Flagship Canon Worlds & Pro Studios)
1. **Design Time (Bible):** **Fable 5.2** authors the 50k Master Story Bible (`9.17/10`), refined with Council critique fold-in (Director's Cut v2).
2. **Compile Step:** `CereLegendsEngine.compile_bible_spec()` compiles locked canon, private wounds, voice DNA, and asymmetric fog-of-war into SQLite (`p_contra == 0.0`).
3. **Live Runtime Routing (`get_runtime_dialogue_route()`):**
   - **~95% Everyday Open-World Banter (`beat_kind="ambient"`):** Local GPU-0 `narrative-taste-dpo-v2` + Lean Compiled Fact Card (`<1.5s`, `$0`).
   - **~5% Hero Story / Companion Arc / Lv.25 Scar / Ending Beats (`beat_kind in {"hero_story", "companion_arc", "lv25_scar", "finale"}`):** **`Mel Draft → Fable Fix` on the Compiled Graph Card** (**`9.22–9.50`** across all 4 rubric pillars!).
   - **Auto-Harvest Flywheel:** Every `Mel Draft → Fable Fix` beat appends an on-policy `(prompt, chosen=fable_fix, rejected=mel_draft)` pair to `/var/lib/axon-forge/trainloop-intake/cereworld_fable_vs_mel_live_dialogue_dpo.jsonl` to train future `narrative-taste-dpo-v3+` weights.

### Tier 3: `instant_sandbox` (Optional 1-Second Creator World Launch)
1. **Design Time:** Skip Bible; run `simulate_creator_world()` (200-year deterministic history graph in **~14ms**, `p_contra == 0.0`).
2. **Live Runtime:** Local GPU-0 `narrative-taste-dpo-v2` + 10-line Fact Card. Upgradeable to `creator_bible` or `blockbuster_bible` at any time.

---

## 4. Seven Hard Failures We Hit — And Permanent Guardrails

| # | Failure We Hit | Root Cause | Permanent Guardrail |
|---:|---|---|---|
| **1** | **Raw Bible Prose Continuity Collapse (`4.23`)** | Slicing a 50k prose Bible (`[:7500]`) leaves missing characters/dates; even Fable 5.2 hallucinated `"Guildmistress Ysolde Tarn"` and leaked OOC truncation notes. | **Never feed raw Bible prose to live NPCs.** Always compile into `CereLegends` SQLite and render `render_compact_npc_fact_card()`. |
| **2** | **"Pink Elephant" Spoiler Leak** | Including `forbidden_spoilers` text inside the LLM prompt caused uninformed Pell to echo the secret he was told not to mention. | `get_npc_canon_context(..., include_forbidden_spoilers=False)` is the default for all LLM prompts; `True` is strictly server-side for `check_dialogue_contradictions()`. |
| **3** | **False-Positive `p_contra=1.0` on Multi-Turn Scripts** | Scanning full transcripts matched `**PLAYER:**` bait lines and NPC denial clauses (*"I ain't heard a word about..."*). | `extract_npc_spoken_lines()` + `_strip_denial_clauses()` isolate affirmative NPC clauses while still catching hedged leaks (*"I don't know much, except..."*). |
| **4** | **Global Deed Fog-of-War Bypass** | Recording Tap Seventeen's Notch 3/4 forensics via `record_player_deed()` broadcast secret clues to uninformed Pell. | Secret/forensic canon facts MUST be inserted into `events` + asymmetric `knowledge_edges` (`hiding_truth`, `suspects`, `unknown`, `believes_myth`, `knows_truth`) — never global player deeds. |
| **5** | **35B Local Model Prompt Saturation** | Piling 28-line Fact Cards + 5-part craft contracts + a 6-step self-Micro-Editor onto local 35B Mel caused dropped `PLAYER:` turns, arithmetic slips (`4200-900=3100`), and `"Sit Seventeen"` typos, losing to a clean 10-line card (`7.40` vs. `8.45`). | Keep local 35B prompts **lean (10–16 lines)** with **zero** self-Micro-Editor loop; move craft into weights (`narrative-taste-dpo-v2+`) or use `Mel Draft → Fable Fix` on hero beats. |
| **6** | **Verbatim Anchor-Line & Tic Over-Stylization** | Labeling a sample line `anchor="..."` or forcing rigid syntax (`20+ word run-ons`, `calls the river 'she'`) produced repeated catchphrases, counting loops, and orphan pronouns. | Label as `cadence_sample (match rhythm ONLY, NEVER copy verbatim)` and use natural conversational syntax targets. |
| **7** | **Short-Context LoRA vs. Long Skill Prompt Conflict & Truncation** | `LoRA v1` (`max_len=192`) degraded when paired with long Craft Skill v2 prompts (`4.72` vs. Base+Skills `6.92`); `fusen_router.py` silently clamped Mel to 512 tokens on `"summarize"` keywords. | Use Base Mel + Skills v2 for long-form Bible writing; use `LoRA v2` (`max_len=512`, `12/12` Exact-Copy Guard `WrongAcc == 0`, `0/6` anti-loop) for live lean-card NPC dialogue; always enforce `ends_cleanly()` + `X-Fusen-Strict-Max-Tokens: 1`. |

---

## 5. Exact Checklist for Every New World (Future Bible + `CereLegends`)

1. Choose `narrative_tier` (`creator_bible` or `blockbuster_bible`).
2. Generate & review the Master Story Bible (Fable 5.2 for flagship; Base Mel + Write Skill v2 → Self-Editor Skill v2 for creator local).
3. Extract the structured canon JSON (`factions`, `sites`, `figures` + `voice_dna` + `private_memory`, `artifacts` with monotonic `provenance`, `events`, and asymmetric `knowledge_edges`) and call `CereLegendsEngine.compile_bible_spec(world_id, spec)`.
4. Gate on **`verify_canon_consistency(world_id)["p_contra"] == 0.0`**.
5. Route live turns via `get_runtime_dialogue_route(world_id, beat_kind)` and verify S2 fog-of-war with `check_dialogue_contradictions()` (`p_contra == 0.0`) + `ends_cleanly()`.
6. For `blockbuster_bible` hero beats, log every `Mel Draft → Fable Fix` pair into the DPO intake log to compound local Mel v3+ quality.
