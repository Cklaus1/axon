# `axon-selfbench`

Unified pure-CPU performance benchmark suite, frozen `v0` baseline recorder, and Stage 1 / Stage 2 self-superoptimization ABBA harness for Axon and its sibling ecosystem tools (`micode`, `trainloop`/`loopgate`, and `cere` host CPU sidecars).

## Safety Invariants
- **Pure CPU only**: never touches GPU 0 / GPU 1 or restarts `cere-t4.service` (`:18307`).
- **Zero prod-port interference**: `axon-loopgate-tee` runs exclusively against OS-assigned ephemeral loopback ports (`127.0.0.1:0`).
- **Hard correctness gate (`WrongAcc == 0`)**: every benchmark verifies golden stdout, differential fuzz vectors, or deterministic SHA-256 digests before recording speed.
- **Frozen baseline protection**: `--record-baseline` refuses to overwrite an existing `axon_tools_perf_baseline.json` unless `--force-baseline` is explicitly passed.

## Benchmark Tiers (13 Core Benchmarks + Stage 2 Gate)
- **`axon-vm`**: `axon_vm_core_programs` (`fib-recursive`, `mandelbrot`, `arr-sum`, `sieve`), `axon_compile_big` (`big-compile.ax`, 1,002 fns), `axon_aot_vs_vm`.
- **`axon-compiler`**: `axon_polyglot_python_vs_cpython`, `axon_polyglot_ts_vs_node`, `axon_superopt_vs_rustc_o3` (Stage 1 ABBA), `axon_meta_exec_dispatch`.
- **`axon-daemons`**: `axon_audio_mel_throughput`, `axon_fusen_fast_score`, `axon_loopgate_tee_health_parse`.
- **`ecosystem`**: `micode_cli_version_and_diff`, `trainloop_jsonl_mine_throughput`.
- **`cere-host`**: `cere_host_tokenizer_and_json`.
- **`--stage2-bootstrap-check`**: `stage2_bootstrap_compile_gate` (`big-compile.ax` check/run + `.ax` mini-lexer/IR pass).

## Usage

### 1. Dry-run (inspect binary/fixture resolution)
```bash
python3 /home/cklaus/projects/axon/tools/axon_selfbench/axon_selfbench.py --dry-run --suite all --stage2-bootstrap-check
```

### 2. Smoke run into a temporary directory
```bash
python3 /home/cklaus/projects/axon/tools/axon_selfbench/axon_selfbench.py \
  --smoke --suite all --stage2-bootstrap-check --out-dir /tmp/axon_selfbench_smoke
```

### 3. Record frozen `v0` baseline (run once on a quiet machine)
```bash
python3 /home/cklaus/projects/axon/tools/axon_selfbench/axon_selfbench.py \
  --record-baseline --suite all --stage2-bootstrap-check --cpu 6 --trials 5
```
Writes:
- `/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json`
- `/var/lib/axon-forge/telemetry/axon_tools_perf_history.jsonl`
- `/var/lib/axon-forge/telemetry/AXON_TOOLS_PERF_SCORECARD.md` (ET timestamps)
- `/var/lib/axon-forge/telemetry/superopt_wins_dapo.jsonl`

Use `--force-baseline` only if intentionally refreshing the frozen baseline.

### 4. Compare against frozen baseline
```bash
python3 /home/cklaus/projects/axon/tools/axon_selfbench/axon_selfbench.py \
  --compare --suite all --stage2-bootstrap-check --cpu 6 --trials 5
```
Verdict thresholds (on `wall_ms_median`):
- `WrongAcc != 0` or `correctness_ok == False` -> **`FAILED_CORRECTNESS`** (exit 1)
- `> +5.0%` slower -> **`REGRESSED`** (exit 1)
- `>= 1.10x` faster -> **`IMPROVED`** (exit 0)
- Otherwise -> **`PASS`** (exit 0)

### 5. Stage 1 Self-Superoptimization ABBA (`axon-superopt` vs `clang -O3` & `rustc -O3`)
```bash
python3 /home/cklaus/projects/axon/tools/axon_selfbench/axon_selfbench.py \
  --stage1-superopt --cpu 6 --out-dir /tmp/axon_stage1
```

### 6. Stage 2 Mini-Bootstrap Compile-Time Gate
```bash
python3 /home/cklaus/projects/axon/tools/axon_selfbench/axon_selfbench.py \
  --stage2-bootstrap-check --cpu 6 --out-dir /tmp/axon_stage2
```

### 7. Run unit tests
```bash
python3 -m unittest /home/cklaus/projects/axon/tools/axon_selfbench/tests_axon_selfbench.py -v
```
