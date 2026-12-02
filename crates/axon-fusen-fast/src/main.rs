//! CLI and microsecond benchmark suite for `axon-fusen-fast` (`#131`, `#137`, `#138`, `#179`).

use std::env;
use std::hint::black_box;
use std::net::{SocketAddr, TcpStream};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axon_fusen_fast::proxy::{
    http_roundtrip, FusenProxyServer, MockUpstreamServer, ProxyConfig, UpstreamAddr,
};
use axon_fusen_fast::semantic_index::{build_synthetic_qa_index, HnswSemanticIndex};
use axon_fusen_fast::tier0::Tier0Engine;
use axon_fusen_fast::wire::{
    read_frame_into, write_frame, FrameEncoder, FrameRef, JsonWireMessage, Opcode, Tag,
    WireUnixServer,
};

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        print_usage();
        return;
    }

    match args[0].as_str() {
        "--bench" | "bench" => run_benchmarks(),
        "--eval" | "eval" => {
            let prompt = args[1..].join(" ");
            let engine = Tier0Engine::new();
            let t0 = Instant::now();
            match engine.intercept(&prompt) {
                Some(res) => {
                    let us = t0.elapsed().as_secs_f64() * 1e6;
                    println!(
                        "{{\"hit\":true,\"kind\":\"{}\",\"output\":{},\"latency_us\":{:.2}}}",
                        res.kind.as_str(),
                        serde_json::to_string(&res.output).unwrap(),
                        us
                    );
                }
                None => {
                    let us = t0.elapsed().as_secs_f64() * 1e6;
                    println!("{{\"hit\":false,\"latency_us\":{:.2}}}", us);
                }
            }
        }
        "--serve" | "serve" => run_server(&args[1..]),
        other => {
            eprintln!("Unknown command: {other}");
            print_usage();
            std::process::exit(2);
        }
    }
}

fn print_usage() {
    println!(
        "axon-fusen-fast — Ultra-Low-Latency Rust Fusen Hot-Path Runtime\n\
         \n\
         USAGE:\n\
           axon-fusen-fast --bench                     Run microsecond benchmarks for #131, #137, #138, #179\n\
           axon-fusen-fast --eval <prompt>             Run one-shot Tier-0 deterministic intercept\n\
           axon-fusen-fast --serve [options]           Start HTTP/1.1 + AF_UNIX Fusen proxy\n\
         \n\
         SERVE OPTIONS:\n\
           --listen <host:port>            TCP listen address (default: 127.0.0.1:18490)\n\
           --unix-listen <path>            Optional AF_UNIX HTTP proxy socket\n\
           --wire-unix <path>              Optional AF_UNIX AXF1 binary daemon socket\n\
           --upstream-primary <host:port>  Primary upstream (default: 127.0.0.1:18496)\n\
           --upstream-secondary <host:port> Secondary upstream (default: 127.0.0.1:18485)\n\
           --upstream-sidecar <host:port>  Sidecar upstream (default: 127.0.0.1:3456)\n"
    );
}

fn run_server(args: &[String]) {
    let mut listen: SocketAddr = "127.0.0.1:18490".parse().unwrap();
    let mut unix_listen: Option<PathBuf> = None;
    let mut wire_unix: Option<PathBuf> = None;
    let mut cfg = ProxyConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--listen" if i + 1 < args.len() => {
                listen = args[i + 1].parse().expect("invalid --listen address");
                i += 2;
            }
            "--unix-listen" if i + 1 < args.len() => {
                unix_listen = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--wire-unix" if i + 1 < args.len() => {
                wire_unix = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--upstream-primary" if i + 1 < args.len() => {
                cfg.primary = UpstreamAddr::Tcp(args[i + 1].parse().expect("invalid primary addr"));
                i += 2;
            }
            "--upstream-secondary" if i + 1 < args.len() => {
                cfg.secondary =
                    UpstreamAddr::Tcp(args[i + 1].parse().expect("invalid secondary addr"));
                i += 2;
            }
            "--upstream-sidecar" if i + 1 < args.len() => {
                cfg.sidecar = UpstreamAddr::Tcp(args[i + 1].parse().expect("invalid sidecar addr"));
                i += 2;
            }
            other => {
                eprintln!("Unknown option: {other}");
                std::process::exit(2);
            }
        }
    }

    let tier0 = Arc::new(Tier0Engine::new());
    let semantic = Arc::new(HnswSemanticIndex::default());

    let tcp_server = FusenProxyServer::start_tcp(
        listen,
        cfg.clone(),
        Arc::clone(&tier0),
        Some(Arc::clone(&semantic)),
    )
    .expect("failed to bind TCP proxy");
    println!(
        "[axon-fusen-fast] TCP proxy listening on {}",
        tcp_server.local_addr().unwrap()
    );

    let _unix_server = unix_listen.map(|p| {
        let s = FusenProxyServer::start_unix(
            &p,
            cfg.clone(),
            Arc::clone(&tier0),
            Some(Arc::clone(&semantic)),
        )
        .expect("failed to bind AF_UNIX proxy");
        println!("[axon-fusen-fast] AF_UNIX HTTP proxy listening on {}", p.display());
        s
    });

    let _wire_server = wire_unix.map(|p| {
        let s = WireUnixServer::start(&p, Arc::clone(&tier0), Arc::clone(&semantic))
            .expect("failed to bind AXF1 wire daemon");
        println!("[axon-fusen-fast] AXF1 binary daemon listening on {}", p.display());
        s
    });

    println!(
        "[axon-fusen-fast] Upstreams: primary={:?} secondary={:?} sidecar={:?}",
        cfg.primary, cfg.secondary, cfg.sidecar
    );
    loop {
        std::thread::sleep(Duration::from_secs(3600));
    }
}

// ---------------------------------------------------------------------------
// Microsecond Benchmark Harness
// ---------------------------------------------------------------------------

struct LatencyStats {
    mean_us: f64,
    p50_us: f64,
    p95_us: f64,
    p99_us: f64,
}

fn summarize_us(samples_us: &mut [f64]) -> LatencyStats {
    samples_us.sort_by(|a, b| a.total_cmp(b));
    let n = samples_us.len().max(1);
    let sum: f64 = samples_us.iter().sum();
    let pct = |p: f64| -> f64 {
        let idx = (((n - 1) as f64) * p).round() as usize;
        samples_us[idx.min(n - 1)]
    };
    LatencyStats {
        mean_us: sum / (n as f64),
        p50_us: pct(0.50),
        p95_us: pct(0.95),
        p99_us: pct(0.99),
    }
}

fn run_benchmarks() {
    println!("==========================================================================");
    println!("  axon-fusen-fast — Microsecond Benchmark Suite (#131, #137, #138, #179)");
    println!("==========================================================================\n");

    bench_131_proxy();
    println!();
    bench_137_tier0();
    println!();
    bench_138_semantic_index();
    println!();
    bench_179_wire_protocol();
    println!("\n==========================================================================");
    println!("  All benchmarks complete.");
    println!("==========================================================================");
}

fn bench_131_proxy() {
    println!("[#131] Zero-Copy Rust Fusen Hot-Path Proxy (Loopback TCP + AF_UNIX)");
    let upstream = MockUpstreamServer::start("18496").expect("start mock upstream");
    let cfg = ProxyConfig {
        primary: UpstreamAddr::Tcp(upstream.addr()),
        ..ProxyConfig::default()
    };
    let tier0 = Arc::new(Tier0Engine::new());
    let proxy = FusenProxyServer::start_tcp(
        "127.0.0.1:0".parse().unwrap(),
        cfg.clone(),
        Arc::clone(&tier0),
        None,
    )
    .expect("start tcp proxy");

    let unix_sock = env::temp_dir().join(format!(
        "axon-fusen-bench-http-{}.sock",
        std::process::id()
    ));
    let unix_proxy =
        FusenProxyServer::start_unix(&unix_sock, cfg, Arc::clone(&tier0), None)
            .expect("start unix proxy");

    let mut direct_conn = TcpStream::connect(upstream.addr()).unwrap();
    direct_conn.set_nodelay(true).unwrap();
    let mut proxy_conn = TcpStream::connect(proxy.local_addr().unwrap()).unwrap();
    proxy_conn.set_nodelay(true).unwrap();
    let mut unix_conn = UnixStream::connect(unix_proxy.unix_path().unwrap()).unwrap();

    let fwd_req = b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 31\r\n\r\n{\"prompt\":\"hello world fusen!\"}";
    let tier0_req = b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 26\r\n\r\n{\"prompt\":\"(3/4) + (5/6)\"}";

    let mut rx = Vec::with_capacity(4096);

    // Warmup
    for _ in 0..50 {
        let _ = http_roundtrip(&mut direct_conn, fwd_req, &mut rx).unwrap();
        let _ = http_roundtrip(&mut proxy_conn, fwd_req, &mut rx).unwrap();
        let _ = http_roundtrip(&mut proxy_conn, tier0_req, &mut rx).unwrap();
        let _ = http_roundtrip(&mut unix_conn, fwd_req, &mut rx).unwrap();
    }

    const ITERS: usize = 500;
    let mut direct_us = Vec::with_capacity(ITERS);
    let mut proxied_us = Vec::with_capacity(ITERS);
    let mut tier0_http_us = Vec::with_capacity(ITERS);
    let mut unix_fwd_us = Vec::with_capacity(ITERS);

    for _ in 0..ITERS {
        let t = Instant::now();
        let r = http_roundtrip(&mut direct_conn, fwd_req, &mut rx).unwrap();
        direct_us.push(t.elapsed().as_secs_f64() * 1e6);
        black_box(r);
    }

    for _ in 0..ITERS {
        let t = Instant::now();
        let r = http_roundtrip(&mut proxy_conn, fwd_req, &mut rx).unwrap();
        proxied_us.push(t.elapsed().as_secs_f64() * 1e6);
        debug_assert!(r.contains("X-Axon-Trace-Id:"));
        black_box(r);
    }

    for _ in 0..ITERS {
        let t = Instant::now();
        let r = http_roundtrip(&mut proxy_conn, tier0_req, &mut rx).unwrap();
        tier0_http_us.push(t.elapsed().as_secs_f64() * 1e6);
        debug_assert!(r.contains("X-Axon-Tier0-Hit: 1"));
        black_box(r);
    }

    for _ in 0..ITERS {
        let t = Instant::now();
        let r = http_roundtrip(&mut unix_conn, fwd_req, &mut rx).unwrap();
        unix_fwd_us.push(t.elapsed().as_secs_f64() * 1e6);
        debug_assert!(r.contains("X-Axon-Trace-Id:"));
        black_box(r);
    }

    let d_stat = summarize_us(&mut direct_us);
    let p_stat = summarize_us(&mut proxied_us);
    let t0_stat = summarize_us(&mut tier0_http_us);
    let u_stat = summarize_us(&mut unix_fwd_us);
    let added_overhead_p50 = (p_stat.p50_us - d_stat.p50_us).max(0.0);
    let added_overhead_mean = (p_stat.mean_us - d_stat.mean_us).max(0.0);
    let reuses = proxy.metrics().pool_reuses.load(Ordering::Relaxed);
    let connects = proxy.metrics().pool_connects.load(Ordering::Relaxed);

    println!(
        "  Direct loopback upstream  (n={ITERS}): mean={:6.2} µs | p50={:6.2} µs | p95={:6.2} µs | p99={:6.2} µs",
        d_stat.mean_us, d_stat.p50_us, d_stat.p95_us, d_stat.p99_us
    );
    println!(
        "  Proxied TCP keep-alive    (n={ITERS}): mean={:6.2} µs | p50={:6.2} µs | p95={:6.2} µs | p99={:6.2} µs",
        p_stat.mean_us, p_stat.p50_us, p_stat.p95_us, p_stat.p99_us
    );
    println!(
        "  Proxied AF_UNIX -> TCP    (n={ITERS}): mean={:6.2} µs | p50={:6.2} µs | p95={:6.2} µs | p99={:6.2} µs",
        u_stat.mean_us, u_stat.p50_us, u_stat.p95_us, u_stat.p99_us
    );
    println!(
        "  Tier-0 HTTP short-circuit (n={ITERS}): mean={:6.2} µs | p50={:6.2} µs | p95={:6.2} µs | p99={:6.2} µs",
        t0_stat.mean_us, t0_stat.p50_us, t0_stat.p95_us, t0_stat.p99_us
    );
    println!(
        "  Proxy added overhead: p50={:.2} µs (mean={:.2} µs) | target <300.00 µs -> {}",
        added_overhead_p50,
        added_overhead_mean,
        if added_overhead_p50 < 300.0 && p_stat.p50_us < 300.0 {
            "PASS"
        } else {
            "CHECK"
        }
    );
    println!("  Keep-alive upstream pool: {reuses} reuses / {connects} connects");

    drop(direct_conn);
    drop(proxy_conn);
    drop(unix_conn);
    proxy.shutdown();
    unix_proxy.shutdown();
    upstream.shutdown();
}

fn bench_137_tier0() {
    println!("[#137] In-Process Zero-Lock Trie + Native Tier-0 Deterministic Intercept");
    let engine = Tier0Engine::new();
    let cases = [
        ("rational_math", "(7/12) + (5/18) * (3/5)"),
        ("semver_cmp", "semver compare 2.4.1-rc.2 2.4.1"),
        ("semver_bump", "semver bump minor 1.9.4-alpha.1"),
        ("bitmask_hex", "(0xdead_beef & 0x00ff_ff00) >> 8"),
        ("cron_human", "cron 30 9 * * 1-5"),
        ("unit_conv", "4096 KiB to MiB"),
        ("json_minify", "json minify { \"trace\": \"axf-1\", \"items\": [1, 2, 3], \"ok\": true }"),
        ("json_valid", "json validate { \"trace\": \"axf-1\", \"items\": [1, 2, 3], \"ok\": true }"),
    ];

    // Warmup
    for _ in 0..500 {
        for &(_, q) in &cases {
            black_box(engine.intercept(black_box(q)));
        }
    }

    const ITERS: usize = 5_000;
    let mut all_us = Vec::with_capacity(ITERS * cases.len());
    for &(label, query) in &cases {
        let mut samples = Vec::with_capacity(ITERS);
        for _ in 0..ITERS {
            let t = Instant::now();
            let res = engine.intercept(black_box(query)).expect("tier0 hit");
            let us = t.elapsed().as_secs_f64() * 1e6;
            samples.push(us);
            all_us.push(us);
            black_box(res);
        }
        let st = summarize_us(&mut samples);
        println!(
            "  {label:<14} (n={ITERS}): mean={:5.2} µs | p50={:5.2} µs | p95={:5.2} µs | p99={:5.2} µs",
            st.mean_us, st.p50_us, st.p95_us, st.p99_us
        );
    }

    let overall = summarize_us(&mut all_us);
    let baseline_subproc_us = 4_000.0; // 4 ms subprocess floor

    // Also empirically measure spawning forge-intel --help if present on disk.
    let forge_bin = "/home/cklaus/projects/axon/target/debug/forge-intel";
    let measured_subproc = if std::path::Path::new(forge_bin).exists() {
        let mut sub_us = Vec::new();
        for _ in 0..10 {
            let t = Instant::now();
            let _ = Command::new(forge_bin).arg("--help").output();
            sub_us.push(t.elapsed().as_secs_f64() * 1e6);
        }
        Some(summarize_us(&mut sub_us))
    } else {
        None
    };

    println!(
        "  Overall Tier-0 in-process: mean={:.2} µs | p50={:.2} µs | p99={:.2} µs | target <150.00 µs -> {}",
        overall.mean_us,
        overall.p50_us,
        overall.p99_us,
        if overall.p99_us < 150.0 { "PASS" } else { "CHECK" }
    );
    println!(
        "  Speedup vs 4,000 µs (4 ms) subprocess baseline: {:.0}× faster (mean)",
        baseline_subproc_us / overall.mean_us.max(0.01)
    );
    if let Some(sub) = measured_subproc {
        println!(
            "  Measured `forge-intel --help` subprocess: mean={:.1} µs | p50={:.1} µs -> {:.0}× faster in-process",
            sub.mean_us,
            sub.p50_us,
            sub.mean_us / overall.mean_us.max(0.01)
        );
    }
}

fn bench_138_semantic_index() {
    println!("[#138] SIMD-Friendly HNSW + Exact Cosine Semantic Memo Index (10,000 Q&A entries)");
    let t_build = Instant::now();
    let idx = build_synthetic_qa_index(10_000);
    let build_ms = t_build.elapsed().as_secs_f64() * 1e3;

    let probes = [
        "how to optimize avx2 simd dot product module_3 case_400",
        "debug latency in http keepalive pooling module_12 case_1600",
        "configure timeout for unix domain socket framing module_25 case_3200",
        "benchmark throughput of hnsw graph traversal module_40 case_5200",
        "fix edge cases in semver precedence rules module_65 case_8400",
        "troubleshoot errors in vllm prefix caching module_75 case_9700",
    ];

    // Warmup
    for _ in 0..20 {
        for &q in &probes {
            black_box(idx.search_hnsw(q, 1, 0.0));
            black_box(idx.search_exact(q, 1, 0.0));
        }
    }

    const ROUNDS: usize = 100;
    let mut hnsw_us = Vec::with_capacity(ROUNDS * probes.len());
    let mut exact_us = Vec::with_capacity(ROUNDS * probes.len());
    let mut hnsw_matches = 0usize;

    for _ in 0..ROUNDS {
        for &q in &probes {
            let t = Instant::now();
            let h = idx.search_hnsw(black_box(q), 1, 0.0);
            hnsw_us.push(t.elapsed().as_secs_f64() * 1e6);

            let t2 = Instant::now();
            let e = idx.search_exact(black_box(q), 1, 0.0);
            exact_us.push(t2.elapsed().as_secs_f64() * 1e6);

            if !h.is_empty() && !e.is_empty() && h[0].score >= e[0].score - 0.08 {
                hnsw_matches += 1;
            }
            black_box((h, e));
        }
    }

    let h_stat = summarize_us(&mut hnsw_us);
    let e_stat = summarize_us(&mut exact_us);
    let total_q = ROUNDS * probes.len();
    let recall_pct = (hnsw_matches as f64) * 100.0 / (total_q as f64);

    println!(
        "  Corpus: {} entries × 128-dim L2-norm f32 (max_level={}) | build={:.1} ms",
        idx.len(),
        idx.max_level(),
        build_ms
    );
    println!(
        "  HNSW ANN lookup   (10K, n={total_q}): mean={:6.2} µs | p50={:6.2} µs | p95={:6.2} µs | p99={:6.2} µs | target <1000 µs -> {}",
        h_stat.mean_us,
        h_stat.p50_us,
        h_stat.p95_us,
        h_stat.p99_us,
        if h_stat.p99_us < 1000.0 { "PASS" } else { "CHECK" }
    );
    println!(
        "  Exact SIMD scan   (10K, n={total_q}): mean={:6.2} µs | p50={:6.2} µs | p95={:6.2} µs | p99={:6.2} µs | target <1000 µs -> {}",
        e_stat.mean_us,
        e_stat.p50_us,
        e_stat.p95_us,
        e_stat.p99_us,
        if e_stat.p99_us < 1000.0 { "PASS" } else { "CHECK" }
    );
    println!("  HNSW near-exact top-1 quality: {recall_pct:.1}%");
}

fn bench_179_wire_protocol() {
    println!("[#179] Binary TLV Wire Protocol (AXF1) vs JSON (serde_json)");

    let sample_json = JsonWireMessage {
        magic: "AXF1".to_string(),
        version: 1,
        opcode: "Tier0Result".to_string(),
        request_id: 987_654_321,
        trace_id: "axf-deadbeef-42a".to_string(),
        prompt: "convert 4096 KiB to MiB".to_string(),
        model: "fusen-tier0-native".to_string(),
        tier_kind: "unit_convert".to_string(),
        result_text: "4 MiB".to_string(),
        score: 1.0,
        latency_us: 2,
        hit: true,
    };

    // Compare wire byte sizes
    let json_sample_bytes = serde_json::to_vec(&sample_json).unwrap();
    let mut tlv_buf = Vec::with_capacity(256);
    {
        let mut enc = FrameEncoder::begin(&mut tlv_buf, Opcode::Tier0Result, sample_json.request_id, 0);
        enc.push_str(Tag::TraceId, &sample_json.trace_id)
            .push_str(Tag::Prompt, &sample_json.prompt)
            .push_str(Tag::Model, &sample_json.model)
            .push_str(Tag::TierKind, &sample_json.tier_kind)
            .push_str(Tag::ResultText, &sample_json.result_text)
            .push_f32(Tag::ScoreF32, sample_json.score)
            .push_u64(Tag::LatencyUs, sample_json.latency_us)
            .push_bool(Tag::HitFlag, sample_json.hit);
        let _ = enc.finish();
    }
    let tlv_size = tlv_buf.len();
    let json_size = json_sample_bytes.len();

    const ITERS: usize = 50_000;

    // Warmup
    for _ in 0..2_000 {
        let jb = serde_json::to_vec(black_box(&sample_json)).unwrap();
        let jd: JsonWireMessage = serde_json::from_slice(black_box(&jb)).unwrap();
        black_box(jd);

        tlv_buf.clear();
        let mut enc = FrameEncoder::begin(&mut tlv_buf, Opcode::Tier0Result, sample_json.request_id, 0);
        enc.push_str(Tag::TraceId, &sample_json.trace_id)
            .push_str(Tag::Prompt, &sample_json.prompt)
            .push_str(Tag::Model, &sample_json.model)
            .push_str(Tag::TierKind, &sample_json.tier_kind)
            .push_str(Tag::ResultText, &sample_json.result_text)
            .push_f32(Tag::ScoreF32, sample_json.score)
            .push_u64(Tag::LatencyUs, sample_json.latency_us)
            .push_bool(Tag::HitFlag, sample_json.hit);
        let raw = enc.finish();
        let (frame, _) = FrameRef::decode(black_box(raw)).unwrap();
        black_box(frame.find_str(Tag::ResultText));
    }

    // Benchmark JSON encode + decode
    let t_json = Instant::now();
    for _ in 0..ITERS {
        let jb = serde_json::to_vec(black_box(&sample_json)).unwrap();
        let jd: JsonWireMessage = serde_json::from_slice(black_box(&jb)).unwrap();
        black_box(jd);
    }
    let json_total_us = t_json.elapsed().as_secs_f64() * 1e6;
    let json_per_op_us = json_total_us / (ITERS as f64);

    // Benchmark AXF1 TLV encode + zero-copy decode (reading every field)
    let t_tlv = Instant::now();
    for _ in 0..ITERS {
        tlv_buf.clear();
        let mut enc = FrameEncoder::begin(&mut tlv_buf, Opcode::Tier0Result, sample_json.request_id, 0);
        enc.push_str(Tag::TraceId, &sample_json.trace_id)
            .push_str(Tag::Prompt, &sample_json.prompt)
            .push_str(Tag::Model, &sample_json.model)
            .push_str(Tag::TierKind, &sample_json.tier_kind)
            .push_str(Tag::ResultText, &sample_json.result_text)
            .push_f32(Tag::ScoreF32, sample_json.score)
            .push_u64(Tag::LatencyUs, sample_json.latency_us)
            .push_bool(Tag::HitFlag, sample_json.hit);
        let raw = enc.finish();
        let (frame, _) = FrameRef::decode(black_box(raw)).unwrap();
        let mut field_bytes = 0usize;
        for item in frame.tlvs() {
            let tlv = item.unwrap();
            field_bytes += tlv.value.len();
        }
        black_box((frame.request_id, field_bytes));
    }
    let tlv_total_us = t_tlv.elapsed().as_secs_f64() * 1e6;
    let tlv_per_op_us = tlv_total_us / (ITERS as f64);
    let speedup = json_per_op_us / tlv_per_op_us.max(1e-6);

    // Also benchmark live AF_UNIX daemon roundtrip over AXF1 binary protocol
    let sock = env::temp_dir().join(format!(
        "axon-fusen-bench-wire-{}.sock",
        std::process::id()
    ));
    let server = WireUnixServer::start(
        &sock,
        Arc::new(Tier0Engine::new()),
        Arc::new(HnswSemanticIndex::default()),
    )
    .expect("start wire daemon");
    let mut client = UnixStream::connect(server.socket_path()).unwrap();
    let mut tx = Vec::with_capacity(256);
    let mut rx = Vec::with_capacity(256);

    for _ in 0..50 {
        tx.clear();
        let mut enc = FrameEncoder::begin(&mut tx, Opcode::Tier0Eval, 1, 0);
        enc.push_str(Tag::TraceId, "axf-bench-1")
            .push_str(Tag::Prompt, "(3/4) + (5/6)");
        write_frame(&mut client, enc.finish()).unwrap();
        let _ = read_frame_into(&mut client, &mut rx).unwrap().unwrap();
    }

    let mut ipc_us = Vec::with_capacity(500);
    for i in 0..500u64 {
        let t = Instant::now();
        tx.clear();
        let mut enc = FrameEncoder::begin(&mut tx, Opcode::Tier0Eval, i, 0);
        enc.push_str(Tag::TraceId, "axf-bench-1")
            .push_str(Tag::Prompt, "(3/4) + (5/6)");
        write_frame(&mut client, enc.finish()).unwrap();
        let resp = read_frame_into(&mut client, &mut rx).unwrap().unwrap();
        ipc_us.push(t.elapsed().as_secs_f64() * 1e6);
        debug_assert_eq!(resp.find_str(Tag::ResultText), Some("19/12"));
        black_box(resp.request_id);
    }
    let ipc_stat = summarize_us(&mut ipc_us);
    drop(client);
    server.shutdown();

    println!(
        "  JSON (serde_json) enc+dec (n={ITERS}): {:.3} µs/op ({:.1} ns/op) | wire={json_size} B",
        json_per_op_us,
        json_per_op_us * 1_000.0
    );
    println!(
        "  AXF1 binary TLV   enc+dec (n={ITERS}): {:.3} µs/op ({:.1} ns/op) | wire={tlv_size} B ({:.1}% smaller)",
        tlv_per_op_us,
        tlv_per_op_us * 1_000.0,
        (1.0 - (tlv_size as f64 / json_size as f64)) * 100.0
    );
    println!(
        "  Binary TLV speedup vs JSON: {:.2}× | target >=2.0× -> {}",
        speedup,
        if speedup >= 2.0 { "PASS" } else { "CHECK" }
    );
    println!(
        "  Live AF_UNIX AXF1 daemon Tier-0 IPC (n=500): mean={:5.2} µs | p50={:5.2} µs | p95={:5.2} µs | p99={:5.2} µs",
        ipc_stat.mean_us, ipc_stat.p50_us, ipc_stat.p95_us, ipc_stat.p99_us
    );
}
