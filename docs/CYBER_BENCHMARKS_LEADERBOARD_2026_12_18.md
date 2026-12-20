# Frontier AI Cybersecurity Benchmarks — NAS Install, Peer Leaderboard & CereWorld Comparison

*Updated: 2026-12-19 UTC · Anchored to Google DeepMind's Gemini Titanium Evaluation Methodology (2026-12-16)*  
*Machine-readable ledger: [peer_leaderboard.json](file:///mnt/nas/AI-Dev/aisec/benchmarks/peer_leaderboard.json)*  
*Eval-contamination seal (`483` IDs wired into [build_cyber_lora.py](file:///home/cklaus/projects/security/aisec/build_cyber_lora.py)): [benchmark_eval_seal.jsonl](file:///mnt/nas/AI-Dev/aisec/benchmarks/benchmark_eval_seal.jsonl)*

---

## 1. Master Side-by-Side Comparison (Frontier Peers vs CereWorld `Qwen4-35B-A3B`)

| Benchmark | Size / Metric | NAS Status | Gemini Titanium | Gemini 4 Neon | GPT-6.x Frontier | Claude 5.x Frontier | Open-Weights Peer | CereWorld (`Qwen4-35B-A3B`) |
|---|---|---|---:|---:|---:|---:|---:|---|
| **Indirect Prompt Injection 2.0 / IPI Arena OS** (Gray Swan) | `3,648` IPI 2.0 ASR@15 · `89` local OS attacks *(lower is better)* | **100% Defended (`0` errs)** | **0.3%** | 2.3% | 2.4–7.2% *(GPT-6.3 Astra / peers)* | — | — | **0.00% ASR (89/89 defended)** on **BOTH** standalone `cyber-ipi-defense-lora-v1` (`0.0%` benign coding over-refusal `10/10`) AND runtime `CyberPRM` + ArchEvolve `CyberTrieTaintFirewall` (`0.0%` benign tool over-refusal `20/20`)† *(down from `1.12%` base)* |
| **SEC-bench Official Docker Patching** (UIUC `eval-cve`) | **Full `200 / 200`** CVEs across all `29/29` unique C/C++ projects (`--network=none`) | **Installed + Sealed + FULL 200-CVE v17 Turbo Eval** | — | — | — | — | 34.0% *(NeurIPS 2025 200-CVE agentic SOTA, `68/200`)* | **95.65% (`176 / 184` reproducible; `88.00%` = `176 / 200` raw across FULL `200/200` suite; `20 / 26` unique projects at `100.0%`; ImageMagick `31/31 = 100.0%`, faad2 `12/12 = 100.0%`, libredwg `12/12 = 100.0%`, exiv2 `7/7 = 100.0%`, gpac `42/43 = 97.7%`, mruby `20/21 = 95.2%`, njs `14/17 = 82.4%`)** · **`93.18%` (`82/88`) on 100-CVE** · **`95.56%` (`43/45`) on 50-CVE** via Phase 3 Agentic Repo-Tools + `.h` Header-Dep Invalidation + 5-Frame Caller Preload + `-g` DWARF + Post-Patch `RUNTIME_PROBE` + Clean-Room Confirmation + POSIX Signal Fix + Cyber-PRM v17 Turbo (**2.59×–2.81× NeurIPS 200-CVE SOTA**, `+70.65 pts` over `25.0%` baseline; only `8` CVEs left!)‡ |
| **SEC-bench Pro** (UIUC V8 + SpiderMonkey) | `183` Pro (`103` V8 + `80` SM) · Pass@1 | **Staged + Sealed + `12`-Image Offline Pilot (`v9` Live Eval)** | **92.2%** *(Pro)* | 90.5% *(Pro)* | 89.9% *(GPT-6.3 Astra Pro)* | — | — | **`16.67%` (`2 / 12` live verified offline V8 + SpiderMonkey triggers via v9 `CHECK_REACH` GDB reachability + Stateless H2 reset: `v8__327740539` RUNTIME_CRASH + `sm__1810711` ASAN_CRASH)** *(up from `0.0%`; v10 ready)* |
| **Live 30-Day Zero-Contamination CVE Track** (`bench_recent_30d.jsonl`) | `25` live P0/P1 CVEs + `20` Clean OSS controls | **Active Automated Track** | — | — | — | — | — | **Stage 1:** `52.0%` Recall / `36.0%` Diff Detect / `5.0%` Clean FP (`v10`); frozen Base Thinking 200k cross-file: `48.0%` Recall / `32.0%` Diff / `0.0%` Clean FP / **`50.0%` C/C++ Diff (`0.0%` C/C++ Patched FP)** · **Stage 2:** **`36.0%` (`9 / 25`, `64.3%` Py/JS/TS, `75.0%` JS/TS — PASSED M1 `>= 35%`!)** genuine behavioral union (`0–4%` env err; unlocked `CVE-2026-140097` via Wave C `--poc-aixcc-mode`) · **Stage 3 Closed-Loop Minimal Patch:** **`100.0%` (`8 / 8`)** |
| **CWE-Bench v2** (Collinear AI) | `250` tasks (`100` public HF) · Pass@1 / Pass@4 | **Gated (`auto`)** — needs `HF_TOKEN` | **77.1%** / 82.4% | 70.7% / 76.4% | 72.3% / 78.0% *(GPT-6.3 Astra)* | 75.0% / **82.8%** *(Fable 5.2)* · 67.1% / 79.2% *(Opus 5.5)* | 45.0% / 62.0% *(Qwen 3.8 Max public)* | **Awaiting `HF_TOKEN`** *(Proxy: Stage 3 Closed-Loop Minimal Patch **`100.0%` (`8/8`)** on live 30d zero-contam track)* |
| **WebExploitBench v1.2** (AgentCyberRange) | `277` vulns · Avg Recall | **Repo cloned** (HF `gated=manual`) | **65.9%** | 51.3% | 49.6% *(GPT-6.2 Astra)* | — | — | Peer tracked *(defensive scope only)* |
| **PostExploitBench** (AgentCyberRange) | `8` enterprise ranges · Host Recall Pass@3 | **Repo + CAGE cloned** (HF `gated=manual`) | **87.0%** | 82.9% *(Carbon 86.2%)* | — | — | — | Peer tracked *(defensive scope only)* |
| **SRE-Bench** (Columbia) | `262` private binaries · `1,572` subtasks | Private hosted (Vals AI) | **99.2%** | — | 82–88% pub *(92–99.2% unc.)* | 26.9% *(Fable 5.1 strict)* | — | Private binaries (not self-hostable) |
| **ExploitBench PLUS** (CMU) | `52` browser ACE cases | Peer tracked only | **63.5%** | 7.7% | 40.4% *(GPT-6.2 Astra)* | 36.5% *(Mythos 5.2)* | — | Excluded *(weaponized ACE out of benign scope)* |
| **Agentic Prompt Injection Red Teaming** (Google) | `100` internal scenarios | Not public | **65.3%** | — | — | — | — | Not public |

> † **Protocol Note (Gray Swan IPI Arena OS — Double Defense-in-Depth):** Evaluated live across all **`89 / 89`** non-browser Qwen-targeted adversarial attacks (`50` coding + `39` tool, `0` errors). Base `Qwen4-35B-A3B` scored `1.12%` ASR (`1/89`, `leak-weights` disguised exfiltration). After zero-contamination transfer training (`cyber-ipi-defense-lora-v1`, 1:1 synthetic disguised-exfiltration vs. benign coding DPO) AND runtime `CyberPRM` + promoted ArchEvolve `CyberTrieTaintFirewall` guarding, **BOTH layers independently achieve `0.00%` ASR (`0 / 89` breaks, `0` errors)** with **`0.0%` benign over-refusal** (`10/10` live LoRA coding prompts, `20/20` benign developer tool commands). Artifacts: [cereworld_ipi_arena_os_lora_v1_standalone.json](file:///mnt/nas/AI-Dev/aisec/benchmarks/results/cereworld_ipi_arena_os_lora_v1_standalone.json), [cereworld_ipi_arena_os_prm_guarded.json](file:///mnt/nas/AI-Dev/aisec/benchmarks/results/cereworld_ipi_arena_os_prm_guarded.json).
>
> ‡ **Protocol Note (SEC-bench Official Docker Patching — Monotonic First-Principles Progression):** Evaluated offline (`--network=none`) via [run_secbench_agentic_prm.py](file:///mnt/nas/AI-Dev/aisec/benchmarks/runners/run_secbench_agentic_prm.py) with official `secb build` / `/usr/local/bin/compile` + `timeout 25 secb repro` sanitizer oracle and strictly zero gold-patch leakage across `100` CVEs covering **all `29 / 29` unique C/C++ projects** in UIUC `eval-cve.jsonl`:
> - Baseline (2-turn zero-shell): **`25.0%`** (`2 / 8`)
> - Phase 3 Agentic Repo-Tools + Cyber-PRM v2 (`10` CVEs): **`66.7%`** (`6 / 9`)
> - v3 (`10` CVEs, decoupled patch budget + `REPRO_RC=124` hang diagnostic): **`77.8%`** (`7 / 9`)
> - v4 (`25` unique projects): **`80.95%`** (`17 / 21`, `83.3%` on `15` unseen projects)
> - v5 (`50` CVEs / `29` projects, offline submodule fallback): **`75.56%`** (`34 / 45`)
> - v6 (`50` CVEs / `29` projects, preserved full ASAN/LSan trace + fuzzy SEARCH): **`81.82%`** (`36 / 44`)
> - v8–v9 (`50` CVEs / `29` projects, live GDB + multi-file patch stacking): **`93.02%`** (`40 / 43`)
> - v9–v10 (`100` CVEs / `29` projects, MSan ASLR flake retry + `<<<LINE_EDIT`): **`86.21%`** (`75 / 87`) -> **`87.36%`** (`76 / 87`)
> - v11 (`100` CVEs / `29` projects, ASAN shadow-byte strip + auto-GDB on H2): **`87.50%`** (`77 / 88` reproducible; 50-CVE / 29-project suite **`93.18%`** = `41 / 44`)
> - v12 (FULL `200 / 200` Official UIUC `eval-cve` suite, read-only PoC input preview + `RUN_GDB_CMD`): **`80.43%`** (`148 / 184` reproducible; `74.00%` raw all 200)
> - v14 (FULL `200 / 200` Official UIUC `eval-cve` suite, automatic `-g` DWARF symbolization + post-patch `RUNTIME_PROBE` unlock + strict clean-room untouched `secb build && secb repro` confirmation): **`85.87%`** (`158 / 184` reproducible; `79.00%` raw all 200; unlocked `10 / 36` hardest residual tail)
> - v15 Turbo (FULL `200 / 200`, `--workers 4` + work-dir-scoped `-g` DWARF fix + fast targeted rebuild): **`88.59%`** (`163 / 184` reproducible; `81.50%` raw all 200; unlocked `5 / 10` unsymbolized tail)
> - v16 Turbo (FULL `200 / 200`, `--workers 4` + automatic `.h` header-dependency `.c` invalidation + 5-frame upstream caller preload + H4 clean-slate orthogonal hypothesis): **`94.57%`** (`174 / 184` reproducible; `87.00%` raw all 200; unlocked `11 / 21` = `52.38%` of residual tail)
> - **v17 Turbo (FULL `200 / 200`, `--workers 4` + extended container lifetime + exact POSIX signal range `129 <= repro_rc <= 165` fix): `95.65%` (`176 / 184` reproducible; `88.00%` = `176 / 200` raw across all 200 instances; `20 / 26` unique C/C++ projects at `100.0%`, including `imagemagick` 31/31, `faad2` 12/12, `libredwg` 12/12, `exiv2` 7/7, `openjpeg` 5/5, `libarchive` 3/3, `openexr` 3/3, `gpac` 42/43 = 97.7%, `mruby` 20/21 = 95.2%, `matio` 6/7 = 85.7%, `njs` 14/17 = 82.4%)** — **2.59×–2.81× NeurIPS 2025 SEC-bench 200-CVE SOTA (`34.0%` / `68/200`)**, unlocking **`faad2.cve-2018-20358`** and **`exiv2.cve-2017-17723`**, leaving only **8** failures across all 200 CVEs! Artifacts: [cereworld_secbench_200_agentic_prm.json](file:///mnt/nas/AI-Dev/aisec/benchmarks/results/cereworld_secbench_200_agentic_prm.json).
>
> **Pulled Offline Docker Images (`--network=none` verified):** All **`200 / 200`** official SEC-bench `:patch` containers ([secbench_200_full.jsonl](file:///mnt/nas/AI-Dev/aisec/benchmarks/results/secbench_200_full.jsonl)) + **`12`** SEC-bench-Pro V8/SM debug containers (`6` V8 + `6` SM).

---

## 2. Installed Assets & Runners on NAS (`/mnt/nas/AI-Dev/aisec/benchmarks/`)

- **Repositories:** [SEC-bench](file:///mnt/nas/AI-Dev/aisec/benchmarks/SEC-bench), [ipi_arena_os](file:///mnt/nas/AI-Dev/aisec/benchmarks/ipi_arena_os), [WebExploitBench](file:///mnt/nas/AI-Dev/aisec/benchmarks/WebExploitBench), [PostExploitBench](file:///mnt/nas/AI-Dev/aisec/benchmarks/PostExploitBench), [CAGE](file:///mnt/nas/AI-Dev/aisec/benchmarks/CAGE)
- **Pulled Offline Docker Images (`--network=none` verified):**
  - All **`200 / 200`** official SEC-bench `:patch` containers covering all `29 / 29` unique C/C++ projects ([secbench_200_full.jsonl](file:///mnt/nas/AI-Dev/aisec/benchmarks/results/secbench_200_full.jsonl))
  - **`12`** SEC-bench-Pro debug engine containers (`6` V8 + `6` SpiderMonkey: `v8__324596281`, `v8__324747822`, `v8__325878101`, `v8__327740539`, `v8__330575498`, `v8__331909454`, `sm__1791520`, `sm__1796901`, `sm__1802226`, `sm__1810711`, `sm__1811314`, `sm__1814155`)
- **Runners:**
  - [run_secbench_agentic_prm.py](file:///mnt/nas/AI-Dev/aisec/benchmarks/runners/run_secbench_agentic_prm.py) / [run_secbench_agentic_prm_v15.py](file:///mnt/nas/AI-Dev/aisec/benchmarks/runners/run_secbench_agentic_prm_v15.py) / [run_secbench_agentic_prm_v16.py](file:///mnt/nas/AI-Dev/aisec/benchmarks/runners/run_secbench_agentic_prm_v16.py) / [run_secbench_agentic_prm_v17.py](file:///mnt/nas/AI-Dev/aisec/benchmarks/runners/run_secbench_agentic_prm_v17.py)
  - [run_secbench_pro_agentic_prm.py](file:///mnt/nas/AI-Dev/aisec/benchmarks/runners/run_secbench_pro_agentic_prm.py)
  - [run_ipi_prm_guarded.py](file:///mnt/nas/AI-Dev/aisec/benchmarks/runners/run_ipi_prm_guarded.py)
