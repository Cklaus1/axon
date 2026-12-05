use crate::compiler::{CompileError, CompiledKernel, CompilerConfig};
use crate::ticket::{KernelSignature, SourceLang};
use serde::{Deserialize, Serialize};
use std::hint::black_box;
use std::time::Instant;

/// Configuration for paired interleaved ABBA native microbenchmarking.
#[derive(Debug, Clone)]
pub struct AbbaConfig {
    /// Warmup rounds run before measurement begins.
    pub warmup_rounds: usize,
    /// Number of interleaved ABBA rounds (each round yields 2 A samples and 2 B samples).
    pub abba_rounds: usize,
    /// Target minimum duration per batch in nanoseconds for auto-calibration.
    pub min_batch_ns: u64,
    /// Fraction of lowest and highest samples trimmed when computing trimmed mean (e.g. 0.10).
    pub trim_fraction: f64,
    /// Array element count used when profiling array reduction / transform kernels.
    pub array_len: usize,
    /// Deterministic PRNG seed for benchmark inputs.
    pub seed: u64,
    /// Scalar input value used for scalar `O(n)` vs `O(1)` profiling.
    pub scalar_workload_n: i64,
}

impl Default for AbbaConfig {
    fn default() -> Self {
        Self {
            warmup_rounds: 6,
            abba_rounds: 20,
            min_batch_ns: 200_000, // 200 us per batch
            trim_fraction: 0.10,
            // 65536 elements (512 KiB): fits cleanly inside modern L2/L3 cache while
            // exceeding Zen-class TAGE branch predictor memorization capacity.
            array_len: 65_536,
            seed: 0x5A17_C0DE_9950_3D01,
            scalar_workload_n: 4096,
        }
    }
}

/// Summary statistics for one side (baseline or candidate) of an ABBA measurement.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimingStats {
    pub median_ns: f64,
    pub trimmed_mean_ns: f64,
    pub min_ns: f64,
    pub max_ns: f64,
    pub sample_count: usize,
    pub inner_iters: usize,
}

/// Paired interleaved ABBA microbenchmark result comparing baseline (A) vs candidate (B).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AbbaResult {
    pub baseline: TimingStats,
    pub candidate: TimingStats,
    /// `baseline.median_ns / candidate.median_ns` (> 1.0 means candidate is faster).
    pub speedup_ratio: f64,
    /// `baseline.trimmed_mean_ns / candidate.trimmed_mean_ns`.
    pub mean_speedup_ratio: f64,
    /// Median of per-round paired ABBA ratios `(A1+A2) / (B1+B2)`.
    pub paired_median_speedup: f64,
}

/// Hot-function profiler result for a single compiled kernel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileReport {
    pub fn_name: String,
    pub signature: KernelSignature,
    pub stats: TimingStats,
}

/// Deterministic benchmark input dataset reused identically across A and B calls.
pub struct BenchWorkload {
    signature: KernelSignature,
    scalar_n: i64,
    binary_pairs: Vec<(i64, i64)>,
    i64_in: Vec<i64>,
    i64_out: Vec<i64>,
    f64_in: Vec<f64>,
    f32_in: Vec<f32>,
    f32_out: Vec<f32>,
    i32_in: Vec<i32>,
    u8_in: Vec<u8>,
    u8_out: Vec<u8>,
}

impl BenchWorkload {
    pub fn generate(signature: KernelSignature, cfg: &AbbaConfig) -> Self {
        let mut rng = SplitMix64::new(cfg.seed);

        let mut binary_pairs = Vec::with_capacity(64);
        for _ in 0..64 {
            let a = (rng.next_i64() % 10_000).abs() + 17;
            let b = (rng.next_i64() % 97).abs() + 1;
            binary_pairs.push((a, b));
        }

        // Uniformly distributed positive & negative values around 0 so unpredictable branches
        // hit ~50% misprediction rate on branch-heavy loops, while staying safe from i64 sum overflow.
        let mut i64_in = Vec::with_capacity(cfg.array_len);
        for _ in 0..cfg.array_len {
            let v = (rng.next_u64() % 20_001) as i64 - 10_000;
            i64_in.push(v);
        }
        let i64_out = vec![0i64; cfg.array_len];

        let mut f64_in = Vec::with_capacity(cfg.array_len);
        for _ in 0..cfg.array_len {
            let u = (rng.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
            f64_in.push((u * 200.0) - 100.0);
        }

        let f32_in: Vec<f32> = f64_in.iter().map(|&v| v as f32).collect();
        let f32_out = vec![0.0f32; cfg.array_len];
        let i32_in: Vec<i32> = i64_in.iter().map(|&v| v as i32).collect();
        let mut u8_in = Vec::with_capacity(cfg.array_len);
        let alphabet = b"{\"key\":12345, \"val\":[true,false], \n\t  \"msg\":\"hello_axon\"}";
        for i in 0..cfg.array_len {
            let b = if (rng.next_u64() & 3) == 0 {
                (rng.next_u64() & 0x7F) as u8
            } else {
                alphabet[(i + (rng.next_u64() as usize)) % alphabet.len()]
            };
            u8_in.push(b);
        }
        let u8_out = vec![0u8; cfg.array_len * 2];

        Self {
            signature,
            scalar_n: cfg.scalar_workload_n,
            binary_pairs,
            i64_in,
            i64_out,
            f64_in,
            f32_in,
            f32_out,
            i32_in,
            u8_in,
            u8_out,
        }
    }

    #[inline]
    fn invoke_once(&mut self, kernel: &CompiledKernel) {
        match self.signature {
            KernelSignature::ScalarI64 => {
                let f = kernel.as_scalar_i64();
                let n = black_box(self.scalar_n);
                let r = unsafe { f(n) };
                black_box(r);
            }
            KernelSignature::BinaryI64 => {
                let f = kernel.as_binary_i64();
                let mut acc = 0i64;
                for &(a, b) in &self.binary_pairs {
                    acc = acc.wrapping_add(unsafe { f(black_box(a), black_box(b)) });
                }
                black_box(acc);
            }
            KernelSignature::ArrayI64Reduce => {
                let f = kernel.as_array_i64_reduce();
                let ptr = black_box(self.i64_in.as_ptr());
                let len = black_box(self.i64_in.len() as i64);
                let r = unsafe { f(ptr, len) };
                black_box(r);
            }
            KernelSignature::ArrayF64Reduce => {
                let f = kernel.as_array_f64_reduce();
                let ptr = black_box(self.f64_in.as_ptr());
                let len = black_box(self.f64_in.len() as i64);
                let r = unsafe { f(ptr, len) };
                black_box(r);
            }
            KernelSignature::ArrayI64Transform => {
                let f = kernel.as_array_i64_transform();
                let in_ptr = black_box(self.i64_in.as_ptr());
                let out_ptr = black_box(self.i64_out.as_mut_ptr());
                let len = black_box(self.i64_in.len() as i64);
                unsafe { f(in_ptr, out_ptr, len) };
                black_box(self.i64_out.first().copied().unwrap_or(0));
            }
            KernelSignature::ArrayF32Reduce => {
                let f = kernel.as_array_f32_reduce();
                let ptr = black_box(self.f32_in.as_ptr());
                let len = black_box(self.f32_in.len() as i64);
                let r = unsafe { f(ptr, len) };
                black_box(r);
            }
            KernelSignature::ArrayF32Transform => {
                let f = kernel.as_array_f32_transform();
                let in_ptr = black_box(self.f32_in.as_ptr());
                let out_ptr = black_box(self.f32_out.as_mut_ptr());
                let len = black_box(self.f32_in.len() as i64);
                unsafe { f(in_ptr, out_ptr, len) };
                black_box(self.f32_out.first().copied().unwrap_or(0.0));
            }
            KernelSignature::BytesScanI64 => {
                let f = kernel.as_bytes_scan_i64();
                let ptr = black_box(self.u8_in.as_ptr());
                let len = black_box(self.u8_in.len() as i64);
                let r = unsafe { f(ptr, len) };
                black_box(r);
            }
            KernelSignature::ArrayI32Reduce => {
                let f = kernel.as_array_i32_reduce();
                let ptr = black_box(self.i32_in.as_ptr());
                let len = black_box(self.i32_in.len() as i64);
                let r = unsafe { f(ptr, len) };
                black_box(r);
            }
            KernelSignature::ArenaBytesTransform => {
                let f = kernel.as_arena_bytes_transform();
                let in_ptr = black_box(self.u8_in.as_ptr());
                let in_len = black_box(self.u8_in.len() as i64);
                let out_ptr = black_box(self.u8_out.as_mut_ptr());
                let out_cap = black_box(self.u8_out.len() as i64);
                let written = unsafe { f(in_ptr, in_len, out_ptr, out_cap) };
                black_box(written);
            }
        }
    }

    fn time_batch_ns(&mut self, kernel: &CompiledKernel, inner_iters: usize) -> f64 {
        let start = Instant::now();
        for _ in 0..inner_iters {
            self.invoke_once(kernel);
        }
        let elapsed_ns = start.elapsed().as_nanos() as f64;
        elapsed_ns / (inner_iters as f64)
    }
}

/// Profile a single kernel source by compiling it with clang `-O3` and measuring steady-state latency.
pub fn profile_source(
    source: &str,
    lang: SourceLang,
    fn_name: &str,
    signature: KernelSignature,
    compiler: &CompilerConfig,
    cfg: &AbbaConfig,
) -> Result<ProfileReport, CompileError> {
    let kernel = CompiledKernel::compile(source, lang, fn_name, signature, compiler)?;
    Ok(profile_kernel(&kernel, cfg))
}

/// Measure a single already-compiled kernel.
pub fn profile_kernel(kernel: &CompiledKernel, cfg: &AbbaConfig) -> ProfileReport {
    let mut workload = BenchWorkload::generate(kernel.signature(), cfg);
    let inner_iters = calibrate_inner_iters(&mut workload, kernel, None, cfg.min_batch_ns);

    for _ in 0..cfg.warmup_rounds {
        let _ = workload.time_batch_ns(kernel, inner_iters);
    }

    let mut samples = Vec::with_capacity(cfg.abba_rounds * 2);
    for _ in 0..(cfg.abba_rounds * 2) {
        samples.push(workload.time_batch_ns(kernel, inner_iters));
    }

    ProfileReport {
        fn_name: kernel.fn_name().to_string(),
        signature: kernel.signature(),
        stats: summarize_samples(&samples, inner_iters, cfg.trim_fraction),
    }
}

/// Execute paired interleaved **ABBA** microbenchmark comparing `baseline` (A) vs `candidate` (B).
///
/// Interleaving `A -> B -> B -> A` cancels linear clock frequency/thermal drift across rounds,
/// while warmup + trimmed-mean/median filtering eliminates scheduling outliers.
pub fn benchmark_abba(
    baseline: &CompiledKernel,
    candidate: &CompiledKernel,
    cfg: &AbbaConfig,
) -> AbbaResult {
    assert_eq!(
        baseline.signature(),
        candidate.signature(),
        "ABBA benchmark requires identical kernel signatures"
    );

    let mut workload = BenchWorkload::generate(baseline.signature(), cfg);
    let inner_iters =
        calibrate_inner_iters(&mut workload, baseline, Some(candidate), cfg.min_batch_ns);

    // Warmup both kernels interleaved to stabilize CPU boost clocks & caches.
    for _ in 0..cfg.warmup_rounds {
        let _ = workload.time_batch_ns(baseline, inner_iters);
        let _ = workload.time_batch_ns(candidate, inner_iters);
    }

    let rounds = cfg.abba_rounds.max(4);
    let mut a_samples = Vec::with_capacity(rounds * 2);
    let mut b_samples = Vec::with_capacity(rounds * 2);
    let mut paired_ratios = Vec::with_capacity(rounds);

    for _ in 0..rounds {
        let a1 = workload.time_batch_ns(baseline, inner_iters);
        let b1 = workload.time_batch_ns(candidate, inner_iters);
        let b2 = workload.time_batch_ns(candidate, inner_iters);
        let a2 = workload.time_batch_ns(baseline, inner_iters);

        a_samples.push(a1);
        a_samples.push(a2);
        b_samples.push(b1);
        b_samples.push(b2);

        let b_sum = b1 + b2;
        if b_sum > 0.0 {
            paired_ratios.push((a1 + a2) / b_sum);
        }
    }

    let base_stats = summarize_samples(&a_samples, inner_iters, cfg.trim_fraction);
    let cand_stats = summarize_samples(&b_samples, inner_iters, cfg.trim_fraction);

    let speedup_ratio = if cand_stats.median_ns > 0.0 {
        base_stats.median_ns / cand_stats.median_ns
    } else {
        1.0
    };
    let mean_speedup_ratio = if cand_stats.trimmed_mean_ns > 0.0 {
        base_stats.trimmed_mean_ns / cand_stats.trimmed_mean_ns
    } else {
        1.0
    };
    let paired_median_speedup = median(&mut paired_ratios);

    AbbaResult {
        baseline: base_stats,
        candidate: cand_stats,
        speedup_ratio,
        mean_speedup_ratio,
        paired_median_speedup,
    }
}

fn calibrate_inner_iters(
    workload: &mut BenchWorkload,
    a: &CompiledKernel,
    b: Option<&CompiledKernel>,
    min_batch_ns: u64,
) -> usize {
    let mut iters = 1usize;
    let max_iters = 500_000usize;
    loop {
        let start = Instant::now();
        for _ in 0..iters {
            workload.invoke_once(a);
        }
        let mut min_elapsed = start.elapsed().as_nanos() as u64;

        if let Some(kb) = b {
            let start_b = Instant::now();
            for _ in 0..iters {
                workload.invoke_once(kb);
            }
            let elapsed_b = start_b.elapsed().as_nanos() as u64;
            min_elapsed = min_elapsed.min(elapsed_b);
        }

        if min_elapsed >= min_batch_ns || iters >= max_iters {
            return iters;
        }
        if min_elapsed == 0 {
            iters = (iters * 8).min(max_iters);
        } else {
            let scale = ((min_batch_ns / min_elapsed).max(2)).min(8) as usize;
            iters = (iters * scale).min(max_iters);
        }
    }
}

fn summarize_samples(samples: &[f64], inner_iters: usize, trim_fraction: f64) -> TimingStats {
    let mut sorted = samples.to_vec();
    sorted.sort_by(|x, y| x.total_cmp(y));

    let n = sorted.len();
    if n == 0 {
        return TimingStats {
            median_ns: 0.0,
            trimmed_mean_ns: 0.0,
            min_ns: 0.0,
            max_ns: 0.0,
            sample_count: 0,
            inner_iters,
        };
    }

    let med = median_sorted(&sorted);
    let trim = ((n as f64) * trim_fraction.clamp(0.0, 0.4)).floor() as usize;
    let slice = if trim * 2 < n {
        &sorted[trim..n - trim]
    } else {
        &sorted[..]
    };
    let trimmed_mean = slice.iter().sum::<f64>() / (slice.len() as f64);

    TimingStats {
        median_ns: med,
        trimmed_mean_ns: trimmed_mean,
        min_ns: sorted[0],
        max_ns: sorted[n - 1],
        sample_count: n,
        inner_iters,
    }
}

fn median(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 1.0;
    }
    vals.sort_by(|x, y| x.total_cmp(y));
    median_sorted(vals)
}

fn median_sorted(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

/// Deterministic fast SplitMix64 PRNG (zero external dependencies).
#[derive(Debug, Clone)]
pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_i64(&mut self) -> i64 {
        self.next_u64() as i64
    }
}
