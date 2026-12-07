# MetalBench — Cross-Silicon Bare-Metal Kernel & Dispatch Benchmark Suite

**MetalBench** benchmarks **Axon Metal** (zero-LLVM x86_64 ELF64, zero-ROCm AMD `gfx1151` RDNA 3.5 / KFD AQL, and zero-LLVM NVIDIA `sm_120` Blackwell PTX 8.7) head-to-head against mainstream metal-tier compilers and DSLs:

- **CPU Metal (`cpu_x86_64`)**: `axon-metal` vs `clang -O3 -march=native`, `gcc -O3 -march=native` (and future `vx` / `qbe` / `cranelift` adapters).
  - Kernels: `collatz-300k` (branchless `CMOVcc` + `lea 3*x+1`), `fib-32` (zero-frame leaf ABI + associative TRE), `magic-mod-20m` (Granlund–Montgomery signed 64-bit magic div/mod), `barrett-rt-20m` (preheader-hoisted runtime Barrett fastmod with `noinline` barrier), `ipsccp-inline-20m` (interprocedural const-arg specialization + inlining), `lcg-bitmix-30m` (register-pressure ALU).
- **CPU AVX2+FMA Pointer Kernels (`cpu_x86_64_avx2`)**: In-process shared-buffer `ctypes` execution of Axon Zero-LLVM machine code (`axon-polyglot zero-jit-dump` → RWX `mmap` page) vs `clang -O3 -march=native`, `clang -O3 -march=native -ffast-math`, and `gcc -O3 -march=native` on `dot_f64_1m`, `sum_f64_1m`, and `matmul_256`.
- **AMD RDNA 3.5 (`gpu_gfx1151` + `gpu_gfx1151_live` — Evo / Strix Halo)**: `axon-polyglot zero-rdna35` zero-ROCm compile latency, `.hsaco` + KFD raw code-object bytes, `llvm-objdump-21 --mcpu=gfx1151` instruction / `s_waitcnt` / `v_lshlrev_b32` MLP & CSE audit, plus live `/dev/kfd` timing (`probe`, `compile`, `open`, `create_queue`, and AQL dispatch via local `/dev/kfd` or `--evo-ssh evo`).
- **NVIDIA Blackwell (`gpu_sm120`)**: `axon-polyglot zero-ptx --sm sm_120` compile latency, PTX bytes, and pure-CPU `ptxas -v` register/spill/cubin verification (strictly GPU-1 isolated: never dispatches load to GPU 1 / `cere-t4.service`).

## Unified Metrics (`axon.metalbench.receipt/1`)

Every run emits a canonical JSON receipt containing:
- `compile_ms`: cold compiler wall latency
- `binary_bytes`: emitted ELF64 / `.hsaco` / PTX / `.cubin` size
- `run_median_ms`: warm median execution latency (CPU track)
- `cold_total_ms`: `compile_ms + run_median_ms`
- `parity_vs_clang_pct`: `(clang_run_ms / backend_run_ms) * 100`
- `wrong_acc`: count of bit-exact output mismatches (fail-closed exit code `1` if `wrong_acc > 0`)
- `competitor_probe`: availability inventory for `axon-metal`, `clang`, `gcc`, `ptxas`, `nvcc`, `hipcc`, `llvm-objdump-21`, `triton`, `tilelang`, `vx`

## Quick Usage

```bash
# Run all tracks (CPU live exec + gfx1151 & sm_120 static zero-LLVM verification)
python3 tools/metalbench/metalbench.py --track all

# Run CPU track only with custom iterations and save JSON receipt
python3 tools/metalbench/metalbench.py --track cpu_x86_64 --runs 7 --out-json /tmp/metalbench_receipt.json

# Emit machine-readable JSON to stdout
python3 tools/metalbench/metalbench.py --track all --json
```

## Safety Invariants

- **GPU 1 Isolation:** GPU tracks default to pure-CPU static codegen + disassembler/`ptxas` verification and **never** schedule kernels on GPU 1 (`cere-t4.service`).
- **Frozen Baselines:** MetalBench never modifies any frozen telemetry baselines in `/var/lib/axon-forge/telemetry/`.
