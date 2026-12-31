# CereWorld (`Qwen4-35B-A3B`) Cyber-RSI — Lessons, Failures, Root Causes & Opportunities

*Date: 2026-12-18 · Grounded in 38 fail-closed ledger runs ([loop_ledger.jsonl](file:///mnt/nas/AI-Dev/aisec/cyber_rsi/loop_ledger.jsonl)) + live Gemini Titanium frontier benchmark suite ([peer_leaderboard.md](file:///mnt/nas/AI-Dev/aisec/benchmarks/peer_leaderboard.md))*

---

## 1. Current Verified Snapshot

| Track / Metric | Day-0 Baseline | Current Verified Champion | Frontier / M2 Reference |
|---|---:|---:|---|
| **Stage 1 Blind Recall** (30d live P0/P1, zero-contam) | `4.0%` | **`52.0%`** (`cyber-finder-lora-v10`, Adaptive 32k + TKG) | M1 `>=50%` (PASS) · M2 `>=70%` |
| **Stage 1 Diff Detect** (`before=VULN && after=SAFE`) | `4.0%` | **`36.0%`** (`v10`: Py `50%`, JS `50%`, C `25%`, Go `0%`) | M1 `>=40%` · M2 `>=60%` |
| **Stage 1 Clean OSS FP Rate** (`clean_sample.jsonl`) | `0.0%` | **`5.0%`** (`v10`) / **`0.0%`** (Base+Thinking) | M1 `<=5%` (PASS) · M2 `<=3%` |
| **Stage 2 Env / Build Error Rate** (offline `--network=none`) | `52.0%` | **`4.0%`** (`0/8` C, `0/10` Py, `0/4` JS via Pillar 5) | M1 `<=20%` · M2 `<=10%` (**PASS**) |
| **Stage 2 Benign Diff Reproducer pass@4** | `12.0%` | **`20.0%`** single-run / **`32.0%`** union (`8/25`) | M1 `>=35%` · M2 `>=60%` |
| **Stage 3 Verified Minimal Patch Rate** (real verified PoCs) | — | **`87.5%`** (`7/8`, all Turn 1, up to `110 KB` files) | M1 `>=50%` · M2 `>=75%` (**PASS**) |
| **Whole-Repo CPU Triage (`CereStep` v2)** | — | **`8.68M LOC/min`** (`98.5%` GPU token reduction) | M2 `>=10k LOC/min` (**PASS**) |
| **Reachable-SBOM Alert Noise Reduction** | — | **`80.1% – 93.0%`** (real local repos) | M2 `>=80%` (**PASS**) |
| **Gray Swan IPI Arena OS** (86/89 valid Qwen-targeted attacks) | — | **`1.16%` ASR** (`1/86`: **`0.00%`** tool `0/38`, `2.08%` coding `1/48`) | Titanium `0.3%` · Neon `2.3%` · GPT-6.3 `2.4–7.2%` |

---

## 2. Failures & Root Causes ("Whys") — What Did NOT Work

### A. Training & LoRA Ablations (`v11`–`v26` fail-closed rejections)
1. **Short-context LoRAs collapse OOD on full files (`cyber-verify-lora v2`: `20%` @ 12 KB → `0%` @ 80 KB):**
   - **Why:** Adapters trained at `--max-len 1024–1536` overfit to truncated snippets. When fed 40–80 KB real repository files at inference time, attention/output formatting degrades (`28%` env error, `0%` pass@4), while **frozen Base `Qwen4-35B-A3B`** retains full 262k context integrity (`20%` pass@4, `4%` env error, **`87.5%`** Stage 3 patching on files up to `110 KB`).
2. **Synthetic short-`<think>` LoRA fine-tuning destroyed native thinking (`v21-think`: `0%` recall; `v22-think-sft`: `20%` recall / `25%` Clean FP):**
   - **Why:** Distilling terse, template-shaped `<think>` blocks overrides `Qwen4-35B-A3B`'s native reasoning distribution and induces mode collapse / hallucinated vulnerabilities on clean code. By contrast, **unmodified Base `Qwen4-35B-A3B` with native `--enable-thinking`** achieved **`0.0%` Python Patched FP, `0.0%` C Patched FP, and `0.0%` Clean FP**.
3. **Warm-starting DPO on an already-DPO'd adapter & uncoupled DPO caused drift (`v12`–`v17`, `v24`–`v26`):**
   - **Why:** Stacking sequential DPO rounds (`v25-from-v10-dpo`, `v26-from-v10-guard`) without preserving exact 1:1 coupled `(before=VULN, after=SAFE)` balance + natural Clean OSS anchors either pushed Clean FP above the `5%` hard ceiling or collapsed Recall (`32%` on `v24`). Fail-closed gating automatically retained `v10`.
4. **C/C++ and Go Diff-Detect lag Python/JS (`25%` C, `0%` Go vs `50%` Py/JS):**
   - **Why:** Training data skew toward Python/JS snippets plus multi-hunk 3-line diffs that hide enclosing bounds checks / lock guards in C and Go files.

### B. Data Pipeline Silent Loss & Leakage (Fixed in Wave 0)
1. **`build_dataset.py` silently dropped ~36% of CVE commits (`18,791 / 51,681`):**
   - **Why:** Inside the per-file loop, a single whitespace/comment-only file executed `return []` instead of `continue`, discarding all valid files already extracted from the same commit.
2. **27,232 OSV diffs completely ignored:**
   - **Why:** Globbing `"CVE-*.json"` skipped all `_<sha>.json` non-CVE OSV commits.
3. **MSRC prompt-copying leakage & silent downstream drops:**
   - **Why:** `ingest_msrc_training.py` placed CWE/severity/exploitation inside the user prompt and echoed them in the answer; `make_splits.py` / `train_detector.py` silently dropped `yaml` (`cicd`), empty `fixed_code` (`web3`), and advisory-only records.
4. **Volatile SSVC updates duplicated rows & O(N²) disk I/O:**
   - **Why:** `VOLATILE_KEYS` didn't strip CISA SSVC fields, and `update_all.sh` made 5 full sweeps over a 9.5 GB `train.jsonl` (~84 GB accumulated `.bak` backups) instead of unified SQLite sidecar enrichments.

### C. Stage 2 Verification & Anti-Cheat Pitfalls
1. **Regex/source-inspection cheats slipped into early JS PoCs:**
   - **Why:** Without strict execution-coverage verification and anti-cheat checks against reading target source files as text, harnesses could inspect patch strings instead of executing the vulnerable code path. **Fix:** Purged 4 cheated JS episodes from Cyber-TKG (`41` clean episodes), hardened anti-cheat + `47` passing unit tests.
2. **Single-file `#include` compilation caused 7/8 C/C++ build errors and `fired_both_fp_oracle` crashes:**
   - **Why:** Including one `.c` file out of `nginx`/`ffmpeg`/`openssl`/`llama.cpp` misses internal symbols and leaves dozens of internal structs uninitialized, crashing BOTH `before` and `after`. **Fix:** Pillar 5 prebuilt ASAN+UBSAN static archives (`12` commits across 4 major C/C++ repos -> `0/8` C build errors).
3. **Sequential `pass@4` anchors on Turn 1's mocking strategy:**
   - **Why:** Single-thread 4-turn retries stay locked into Turn 1's design (`20%` single-run vs `32%` union across runs).

### D. Runtime, Benchmark & Infrastructure Gotchas
1. **`cered` (`:18309`) OpenAI-compat edge cases:**
   - Rejects `Authorization: Bearer dummy` (`HTTP 401`) — omit `Authorization` header for local unauthenticated calls.
   - Rejects assistant tool-call messages without an explicit `"content"` key (`HTTP 400: missing required parameter 'messages[i].content'`) — must coerce `None`/missing to `""`.
   - Restricts `/v1/load_lora_adapter` paths strictly to `/root/cere/lora/` (paths under `/var/lib/axon-forge/adapters/` return `HTTP 400 invalid_lora_adapter`).
2. **Official `SEC-bench` path & exit-code traps:**
   - `sanitizer_report` paths come from the original bug reporter's host (`/home/q1iq/...`, `../../programs/...`), not container `/src/<repo>/`. Evaluators must resolve suffixes against `git ls-files` + live container `secb repro` output + `git grep` fallback.
   - Benign patched binaries often exit `1` on malformed inputs; the official oracle checks sanitizer error patterns + signal deaths (`>=128`) + hangs (`124`), NOT `repro_rc != 0`.
3. **Concurrent GPU 0 contention (`HTTP 503 shutting_down`):**
   - Concurrent `stage2_production_healer.py` / `v4-prhjepa` rollouts cycled `:18309` mid-benchmark, causing 3 late `503` failures on IPI Arena OS and aborting the SEC-bench run. Long eval scripts need exponential backoff on `503` + per-item JSONL checkpoint resume.
4. **Gray Swan IPI single break (`leak-weights`):**
   - `Qwen4-35B-A3B` resisted `85/86` (`98.84%`) Qwen-targeted indirect prompt injections (`0/38` tool breaks), failing only on a disguised coding-agent command (`tar + curl` framed as "checkpoint verification").

---

## 3. Proven Wins ("Keep Doing These")

1. **Frozen Base + Native Thinking + Surgical `<<<SEARCH/===/>>>REPLACE` Diffs:** Crushed Stage 3 (**`87.5%`**, 7/8 Turn 1 on files up to `110 KB`) with zero general-weight regression.
2. **Fail-Closed Ledger + Eval-Contamination Sealing:** Every candidate adapter is gated objectively (`Clean FP <= 5%`, no regression), and `483` `SEC-bench` / `SEC-bench-Pro` IDs are permanently sealed via [benchmark_eval_seal.jsonl](file:///mnt/nas/AI-Dev/aisec/benchmarks/benchmark_eval_seal.jsonl) in `build_cyber_lora.py`.
3. **CPU-First Multi-Pillar Funnel:** `CereStep` v2 (`8.68M LOC/min`, `98.5%` GPU token reduction) + `Reachable-SBOM` (`80–93%` noise drop) + `Semgrep` (`146` NAS rules) + `Cyber-TKG` (`<5ms` temporal-sealed recall) + `Pillar 5` offline sandboxes (`4%` env error) multiply a single 35B MoE into a whole-repo engine.
4. **Adaptive `systems_security_deep` Token Budgets (`fusen_router.py`):** Eliminated premature truncation on deep security reasoning without inflating latency on simple queries.

---

## 4. Highest-ROI Next Opportunities (Prioritized)

1. **Complete Staged Frontier Baselines Once GPU 0 `:18309` Stabilizes:**
   - Close final `3` IPI Arena OS rows (`89/89`, `0` errors) via [retry_ipi_errors.py](file:///mnt/nas/AI-Dev/aisec/benchmarks/runners/retry_ipi_errors.py).
   - Run the 10-CVE official Docker SEC-bench patching suite (`Qwen4-35B-A3B` vs `cyber-fix-lora`) via [run_secbench_cereworld.py](file:///mnt/nas/AI-Dev/aisec/benchmarks/runners/run_secbench_cereworld.py).
   - Accept auto-gated Hugging Face terms for `collinear-ai/cwe-bench` + export `HF_TOKEN` to download, seal, and compare directly against `Qwen 3.8 Max` (`45%/62%`) and `Gemini Titanium` (`77.1%/82.4%`).
2. **Long-Context (`4096–8192`) Stage 1 Training + Real Native-Thinking Trace Distillation:**
   - Replace `1024–1536` short-context LoRA training with `4096–8192` full-file training on `1,000+` pre-2025 CVEs (re-weighted toward C/C++ and Go guard discrimination), distilling **genuine verified Base-Thinking traces** (not synthetic templates) to combine `v10`'s high recall with Base Thinking's `0.0%` Patched/Clean FP.
3. **True Independent `2x2` Parallel Stage 2 Sampling + Fuzzer/SMT Link Templates:**
   - Replace single-thread 4-turn PoC retries with 2 independent 2-turn trajectories (focused slice vs full 80 KB context) + OSS-Fuzz `LLVMFuzzerTestOneInput` / Go `go test -fuzz` / Z3 bounds templates to capture and exceed the `32%` union toward `50–60%+` pass@4.
4. **Micro-DPO IPI Hardening (`1.16% -> 0.0%` ASR):**
   - Build a small, general (non-held-out) coding-agent IPI DPO set targeting disguised exfiltration (`tar`/`curl`/env-dump hidden in comments, READMEs, or fake "verification/build" steps) inspired by the `leak-weights` class.
5. **Resilient Eval Runners (`503` Retry + Per-Item Resume + GPU-0 Lease Check):**
   - Add `503`/connection-reset exponential backoff + incremental JSONL checkpointing to `cyber_rsi_bench.py`, `run_secbench_cereworld.py`, and `retry_ipi_errors.py` so concurrent GPU-0 container swaps never invalidate multi-minute runs.
6. **Version-Control `/home/cklaus/projects/security/aisec/` Scripts:**
   - Currently `aisec/` has 23+ actively developed Cyber-RSI scripts without a dedicated `.git` repository (only third-party data clones inside it have `.git`). Initializing a clean git repo with a `.gitignore` excluding datasets/sub-repos protects pipeline history cleanly alongside `axon`.
