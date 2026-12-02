//! CLI & Benchmark runner for `axon-audio-mel` (#189).
//!
//! Run:
//!   cargo run --release -- --bench

use axon_audio_mel::AudioMelSidecar;
use std::env;
use std::f64::consts::PI;
use std::hint::black_box;
use std::time::Instant;

const PYTHON_BASELINE_5S_48K_STEREO_MS: f64 = 193.8;

struct BenchStats {
    min_ms: f64,
    p50_ms: f64,
    mean_ms: f64,
    p95_ms: f64,
}

fn summarize(mut samples_ms: Vec<f64>) -> BenchStats {
    samples_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = samples_ms.len();
    let min_ms = samples_ms[0];
    let mean_ms = samples_ms.iter().sum::<f64>() / (n as f64);
    let p50_ms = samples_ms[n / 2];
    let p95_idx = ((n as f64) * 0.95).ceil() as usize;
    let p95_ms = samples_ms[p95_idx.min(n - 1)];
    BenchStats {
        min_ms,
        p50_ms,
        mean_ms,
        p95_ms,
    }
}

fn synth_mono_16k(seconds: usize) -> Vec<f32> {
    let n = seconds * 16_000;
    (0..n)
        .map(|i| {
            let t = (i as f64) / 16_000.0;
            (0.45 * (2.0 * PI * 220.0 * t).sin()
                + 0.30 * (2.0 * PI * 660.0 * t).sin()
                + 0.15 * (2.0 * PI * 1760.0 * t).cos()) as f32
        })
        .collect()
}

fn synth_stereo_48k(seconds: usize) -> Vec<f32> {
    let n_frames = seconds * 48_000;
    let mut out = Vec::with_capacity(n_frames * 2);
    for i in 0..n_frames {
        let t = (i as f64) / 48_000.0;
        let l = (0.45 * (2.0 * PI * 261.63 * t).sin()
            + 0.25 * (2.0 * PI * 1046.5 * t).sin()
            + 0.10 * (2.0 * PI * 14_000.0 * t).sin()) as f32;
        let r = (0.45 * (2.0 * PI * 329.63 * t).sin()
            + 0.25 * (2.0 * PI * 1318.5 * t).cos()
            + 0.10 * (2.0 * PI * 15_000.0 * t).sin()) as f32;
        out.push(l);
        out.push(r);
    }
    out
}

fn run_bench(iters: usize) {
    let mut sidecar = AudioMelSidecar::new(64);

    let pcm_5s_16k = synth_mono_16k(5);
    let pcm_30s_16k = synth_mono_16k(30);
    let pcm_5s_48k_st = synth_stereo_48k(5);

    // Warmup
    let m5 = sidecar.extract_16k_mono(&pcm_5s_16k);
    assert_eq!(m5.shape(), (128, 500));
    let m30 = sidecar.extract_16k_mono(&pcm_30s_16k);
    assert_eq!(m30.shape(), (128, 3000));
    let m48 = sidecar.extract_48k_stereo(&pcm_5s_48k_st);
    assert_eq!(m48.shape(), (128, 500));

    // Benchmark 1: 5s 16 kHz mono -> [128, 500] log-mel
    let mut t_5s = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let res = sidecar.extract_16k_mono(black_box(&pcm_5s_16k));
        black_box(&res.data);
        t_5s.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let s_5s = summarize(t_5s);

    // Benchmark 2: 30s 16 kHz mono -> [128, 3000] log-mel
    let mut t_30s = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let res = sidecar.extract_16k_mono(black_box(&pcm_30s_16k));
        black_box(&res.data);
        t_30s.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let s_30s = summarize(t_30s);

    // Benchmark 3: 5s 48 kHz stereo -> 16 kHz mono resample + [128, 500] log-mel
    let mut t_48k = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let res = sidecar.extract_48k_stereo(black_box(&pcm_5s_48k_st));
        black_box(&res.data);
        t_48k.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let s_48k = summarize(t_48k);

    // Benchmark 4: SHA-256 LRU cache hit (full-hash + O(1) pre-hashed lookup)
    let (_, hit0) = sidecar.extract_cached(48_000, 2, &pcm_5s_48k_st);
    assert!(!hit0);
    let mut t_cache_hash = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let (res, hit) = sidecar.extract_cached(48_000, 2, black_box(&pcm_5s_48k_st));
        assert!(hit);
        black_box(&res.data);
        t_cache_hash.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let s_cache_hash = summarize(t_cache_hash);

    let key_48k = axon_audio_mel::cache::MelLruCache::audio_key(48_000, 2, &pcm_5s_48k_st);
    let mut t_cache_key = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let res = sidecar.cache_mut().get(black_box(&key_48k)).unwrap();
        black_box(&res.data);
        t_cache_key.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let s_cache_key = summarize(t_cache_key);

    let speedup_mean = PYTHON_BASELINE_5S_48K_STEREO_MS / s_48k.mean_ms;
    let speedup_p50 = PYTHON_BASELINE_5S_48K_STEREO_MS / s_48k.p50_ms;

    println!("==========================================================================");
    println!("  axon-audio-mel (#189) Native Rust SIMD-Friendly Mel-Spectrogram Bench");
    println!("  Zero external crates | Radix-2 FFT + 128 Slaney Mel + FP64 Sinc + SHA256");
    println!("  Iterations per benchmark: {iters}");
    println!("==========================================================================");
    println!(
        "1. 5s  16kHz mono   -> [128,  500] log-mel : min={:6.3} ms | p50={:6.3} ms | mean={:6.3} ms | p95={:6.3} ms ({:.0}x realtime)",
        s_5s.min_ms, s_5s.p50_ms, s_5s.mean_ms, s_5s.p95_ms, 5000.0 / s_5s.mean_ms
    );
    println!(
        "2. 30s 16kHz mono   -> [128, 3000] log-mel : min={:6.3} ms | p50={:6.3} ms | mean={:6.3} ms | p95={:6.3} ms ({:.0}x realtime)",
        s_30s.min_ms, s_30s.p50_ms, s_30s.mean_ms, s_30s.p95_ms, 30_000.0 / s_30s.mean_ms
    );
    println!(
        "3. 5s  48kHz stereo -> 16kHz + [128,  500] : min={:6.3} ms | p50={:6.3} ms | mean={:6.3} ms | p95={:6.3} ms ({:.0}x realtime)",
        s_48k.min_ms, s_48k.p50_ms, s_48k.mean_ms, s_48k.p95_ms, 5000.0 / s_48k.mean_ms
    );
    println!(
        "   vs Python baseline (193.8 ms)           : {:.2}x faster (p50) | {:.2}x faster (mean)",
        speedup_p50, speedup_mean
    );
    println!(
        "4a. SHA-256 LRU hit (hash 1.92MB + lookup) : min={:6.3} ms | p50={:6.3} ms | mean={:6.3} ms | p95={:6.3} ms",
        s_cache_hash.min_ms, s_cache_hash.p50_ms, s_cache_hash.mean_ms, s_cache_hash.p95_ms
    );
    println!(
        "4b. SHA-256 LRU hit (by precomputed digest): min={:6.5} ms | p50={:6.5} ms | mean={:6.5} ms",
        s_cache_key.min_ms, s_cache_key.p50_ms, s_cache_key.mean_ms
    );
    println!("==========================================================================");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut do_bench = false;
    let mut iters: usize = 30;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--bench" => do_bench = true,
            "--iters" => {
                if i + 1 < args.len() {
                    iters = args[i + 1].parse().unwrap_or(30).max(1);
                    i += 1;
                }
            }
            _ => {}
        }
        i += 1;
    }

    if do_bench {
        run_bench(iters);
    } else {
        println!("Usage: axon-audio-mel --bench [--iters N]");
    }
}
