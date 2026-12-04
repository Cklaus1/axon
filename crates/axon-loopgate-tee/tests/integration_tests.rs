use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axon_loopgate_tee::sse::reassemble_sse_chunks;
use axon_loopgate_tee::{
    start_proxy, start_proxy_with_custom_tap, Config, DirectCeredConfig, FailoverConfig,
    HealthSnapshot, ProxyStats, ServerConfig, StatsSnapshot, TapConfig, TapEvent, TapMode,
    TapSender, TrajectoryRecord, UpstreamConfig,
};
use bytes::Bytes;
use http::{Request, Response, StatusCode};
use http_body::{Body, Frame};
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::{TokioExecutor, TokioIo};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, watch};

/// A simple streaming HTTP body backed by an mpsc receiver of `Bytes` chunks.
struct ChannelBody {
    rx: mpsc::Receiver<Bytes>,
}

impl Body for ChannelBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        match self.rx.poll_recv(cx) {
            std::task::Poll::Ready(Some(b)) => std::task::Poll::Ready(Some(Ok(Frame::data(b)))),
            std::task::Poll::Ready(None) => std::task::Poll::Ready(None),
            std::task::Poll::Pending => std::task::Poll::Pending,
        }
    }
}

struct MockServer {
    addr: SocketAddr,
    shutdown_tx: watch::Sender<bool>,
    task: tokio::task::JoinHandle<()>,
}

impl MockServer {
    async fn start<F, Fut>(handler: F) -> Self
    where
        F: Fn(Request<Incoming>) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = Response<ChannelBody>> + Send + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
        let handler = Arc::new(handler);

        let task = tokio::spawn(async move {
            loop {
                tokio::select! {
                    res = listener.accept() => {
                        if let Ok((stream, _)) = res {
                            let _ = stream.set_nodelay(true);
                            let io = TokioIo::new(stream);
                            let h = Arc::clone(&handler);
                            tokio::spawn(async move {
                                let svc = service_fn(move |req| {
                                    let h = Arc::clone(&h);
                                    async move { Ok::<_, Infallible>(h(req).await) }
                                });
                                let _ = http1::Builder::new()
                                    .keep_alive(true)
                                    .serve_connection(io, svc)
                                    .await;
                            });
                        }
                    }
                    changed = shutdown_rx.changed() => {
                        if changed.is_err() || *shutdown_rx.borrow() {
                            break;
                        }
                    }
                }
            }
        });

        Self {
            addr,
            shutdown_tx,
            task,
        }
    }

    async fn shutdown(self) {
        let _ = self.shutdown_tx.send(true);
        let _ = self.task.await;
    }
}

fn channel_body_from_chunks(chunks: Vec<Bytes>) -> ChannelBody {
    let (tx, rx) = mpsc::channel(chunks.len().max(1));
    tokio::spawn(async move {
        for c in chunks {
            if tx.send(c).await.is_err() {
                break;
            }
        }
    });
    ChannelBody { rx }
}

fn build_test_client() -> Client<HttpConnector, Full<Bytes>> {
    let mut connector = HttpConnector::new();
    connector.set_nodelay(true);
    Client::builder(TokioExecutor::new()).build(connector)
}

fn generate_50_sse_chunks() -> (Vec<Bytes>, String, String) {
    let mut chunks = Vec::with_capacity(51);
    let mut expected_reasoning = String::new();
    let mut expected_content = String::new();

    // 10 reasoning chunks
    for i in 0..10 {
        let tok = format!("think_{} ", i);
        expected_reasoning.push_str(&tok);
        let line = format!(
            "data: {{\"id\":\"chatcmpl-test-50\",\"object\":\"chat.completion.chunk\",\"model\":\"qwen3-coder\",\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
            tok
        );
        chunks.push(Bytes::from(line));
    }

    // 39 content chunks
    for i in 0..39 {
        let tok = format!("tok_{} ", i);
        expected_content.push_str(&tok);
        let line = format!(
            "data: {{\"id\":\"chatcmpl-test-50\",\"object\":\"chat.completion.chunk\",\"model\":\"qwen3-coder\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
            tok
        );
        chunks.push(Bytes::from(line));
    }

    // 50th chunk: final content token + finish_reason + usage
    let last_tok = "done!";
    expected_content.push_str(last_tok);
    let final_chunk = format!(
        "data: {{\"id\":\"chatcmpl-test-50\",\"object\":\"chat.completion.chunk\",\"model\":\"qwen3-coder\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":14,\"completion_tokens\":50,\"total_tokens\":64}}}}\n\n",
        last_tok
    );
    chunks.push(Bytes::from(final_chunk));

    // [DONE] sentinel
    chunks.push(Bytes::from_static(b"data: [DONE]\n\n"));

    (chunks, expected_reasoning, expected_content)
}

fn repo_configs_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("configs")
        .join("loopgate-tee")
}

#[test]
fn test_config_templates_parse_and_validate() {
    let dir = repo_configs_dir();

    // 1. Option 2: zero-copy-proxy.toml
    let opt2 = Config::from_file(dir.join("zero-copy-proxy.toml"))
        .expect("zero-copy-proxy.toml should parse and validate");
    assert_eq!(opt2.server.bind, "0.0.0.0:3456");
    assert!(opt2.server.tcp_nodelay);
    assert_eq!(opt2.tap.mode, TapMode::Jsonl);
    assert!(opt2.tap.parse_sse_async);
    assert_eq!(opt2.upstreams.len(), 2);
    assert_eq!(opt2.upstreams[0].url, "http://127.0.0.1:18307");
    assert!(opt2.upstreams[0].enabled);

    // 2. Option 1: direct-cered-tap.toml
    let opt1 = DirectCeredConfig::from_file(dir.join("direct-cered-tap.toml"))
        .expect("direct-cered-tap.toml should parse and validate");
    assert!(opt1.telemetry.tap.enabled);
    assert_eq!(opt1.telemetry.tap.mode, TapMode::Jsonl);
    assert!(opt1.telemetry.tap.parse_sse_async);
    assert!(opt1.telemetry.tap.drop_on_full);
    assert_eq!(
        opt1.telemetry.tap.spool_path,
        "/var/lib/loopgate/tap/trajectories.jsonl"
    );

    // 3. Hybrid mode: hybrid-router.toml
    let hybrid = Config::from_file(dir.join("hybrid-router.toml"))
        .expect("hybrid-router.toml should parse and validate");
    assert_eq!(hybrid.server.bind, "0.0.0.0:3456");
    assert_eq!(hybrid.tap.mode, TapMode::Off);
    assert!(hybrid.failover.enabled);
    assert!(hybrid.failover.retry_on_connect_error);
    assert_eq!(hybrid.upstreams.len(), 2);
    assert_eq!(hybrid.upstreams[0].url, "http://127.0.0.1:18307");
    assert!(hybrid.upstreams[0].enabled);
    assert_eq!(hybrid.upstreams[1].url, "http://127.0.0.1:18317");
    assert!(hybrid.upstreams[1].enabled);

    // 4. Negative validation tests
    let bad_no_upstreams = r#"
[server]
bind = "127.0.0.1:3456"
[tap]
mode = "off"
"#;
    assert!(Config::from_toml_str(bad_no_upstreams).is_err());

    let bad_unix_dgram = r#"
[[upstreams]]
name = "u1"
url = "http://127.0.0.1:18307"
[tap]
mode = "unix_dgram"
unix_dgram_path = ""
"#;
    assert!(Config::from_toml_str(bad_unix_dgram).is_err());

    let bad_scheme = r#"
[[upstreams]]
name = "u1"
url = "ftp://127.0.0.1:18307"
"#;
    assert!(Config::from_toml_str(bad_scheme).is_err());
}

#[test]
fn test_sse_reassembly_split_chunks_and_anthropic() {
    // Split a multi-byte UTF-8 JSON SSE payload across arbitrary chunk boundaries
    let full = concat!(
        "data: {\"id\":\"id-1\",\"model\":\"m1\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"step1 \",\"content\":\"Hel\"}}]}\n\n",
        "data: {\"id\":\"id-1\",\"model\":\"m1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo 🌍\",\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"p\\\":\"}}]},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"id-1\",\"model\":\"m1\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"a\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":7,\"total_tokens\":12}}\n\n",
        "data: [DONE]\n\n"
    );
    let raw = full.as_bytes();
    // Slice every 7 bytes to force mid-JSON and mid-UTF-8 splits!
    let split_chunks: Vec<Bytes> = raw.chunks(7).map(Bytes::copy_from_slice).collect();
    let res = reassemble_sse_chunks(&split_chunks);
    assert_eq!(res.sse_events, 3);
    assert!(res.sse_done);
    assert_eq!(res.parse_errors, 0);
    assert_eq!(res.id.as_deref(), Some("id-1"));
    assert_eq!(res.model.as_deref(), Some("m1"));
    assert_eq!(res.reasoning_content, "step1 ");
    assert_eq!(res.content, "Hello 🌍");
    assert_eq!(res.finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(res.tool_calls.len(), 1);
    assert_eq!(res.tool_calls[0].name.as_deref(), Some("read"));
    assert_eq!(res.tool_calls[0].arguments, "{\"p\":\"a\"}");
    assert_eq!(res.usage.as_ref().unwrap()["total_tokens"], 12);

    // Anthropic streaming format
    let anthropic = Bytes::from_static(
        concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-test\",\"usage\":{\"input_tokens\":10}}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"hmm\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"answer\"}}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":4}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n"
        )
        .as_bytes(),
    );
    let a = reassemble_sse_chunks(&[anthropic]);
    assert!(a.sse_done);
    assert_eq!(a.id.as_deref(), Some("msg_1"));
    assert_eq!(a.model.as_deref(), Some("claude-test"));
    assert_eq!(a.reasoning_content, "hmm");
    assert_eq!(a.content, "answer");
    assert_eq!(a.finish_reason.as_deref(), Some("end_turn"));
}

#[tokio::test]
async fn test_e2e_streaming_sse_50_chunks_exact_bytes_and_async_jsonl_tap() {
    let (sse_chunks, expected_reasoning, expected_content) = generate_50_sse_chunks();
    let expected_raw: Vec<u8> = sse_chunks.iter().flat_map(|c| c.iter().copied()).collect();
    let upstream_chunks = Arc::new(sse_chunks);

    let mock = MockServer::start(move |req| {
        let chunks = Arc::clone(&upstream_chunks);
        async move {
            let path = req.uri().path().to_string();
            // Drain incoming request body
            let _ = req.into_body().collect().await;
            if path == "/readyz" {
                return Response::builder()
                    .status(StatusCode::OK)
                    .body(channel_body_from_chunks(vec![Bytes::from_static(b"ok")]))
                    .unwrap();
            }
            Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/event-stream; charset=utf-8")
                .header("cache-control", "no-cache")
                .body(channel_body_from_chunks((*chunks).clone()))
                .unwrap()
        }
    })
    .await;

    let tmp = tempfile::tempdir().unwrap();
    let spool_path = tmp.path().join("tap").join("trajectories.jsonl");

    let cfg = Config {
        server: ServerConfig {
            bind: "127.0.0.1:0".to_string(),
            connect_timeout_ms: 2000,
            request_timeout_ms: 30_000,
            tcp_nodelay: true,
        },
        upstreams: vec![UpstreamConfig {
            name: "mock-cere".to_string(),
            url: format!("http://{}", mock.addr),
            priority: 10,
            health_path: "/readyz".to_string(),
            enabled: true,
        }],
        failover: FailoverConfig {
            enabled: true,
            health_interval_ms: 60_000,
            unhealthy_after: 3,
            healthy_after: 2,
            retry_on_connect_error: true,
        },
        tap: TapConfig {
            mode: TapMode::Jsonl,
            spool_path: spool_path.to_string_lossy().into_owned(),
            unix_dgram_path: String::new(),
            queue_capacity: 256,
            max_body_bytes: 262_144,
            parse_sse_async: true,
        },
    };

    let proxy = start_proxy(cfg).await.unwrap();
    let client = build_test_client();

    let req_json = serde_json::json!({
        "model": "qwen3-coder",
        "stream": true,
        "messages": [{"role": "user", "content": "Say hello in 50 tokens"}]
    });
    let req_bytes = Bytes::from(serde_json::to_vec(&req_json).unwrap());

    let req = Request::builder()
        .method("POST")
        .uri(format!("http://{}/v1/chat/completions", proxy.local_addr))
        .header("content-type", "application/json")
        .body(Full::new(req_bytes.clone()))
        .unwrap();

    let resp = client.request(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("x-loopgate-upstream")
            .and_then(|v| v.to_str().ok()),
        Some("mock-cere")
    );
    let actual_raw = resp.into_body().collect().await.unwrap().to_bytes();

    // Client MUST receive exact raw bytes untouched!
    assert_eq!(
        actual_raw.as_ref(),
        expected_raw.as_slice(),
        "client response bytes must match upstream SSE byte-for-byte"
    );

    // Check /tee/health and /tee/stats
    let health_resp = client
        .request(
            Request::builder()
                .method("GET")
                .uri(format!("http://{}/tee/health", proxy.local_addr))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(health_resp.status(), StatusCode::OK);
    let health: HealthSnapshot =
        serde_json::from_slice(&health_resp.into_body().collect().await.unwrap().to_bytes())
            .unwrap();
    assert_eq!(health.status, "ok");
    assert_eq!(health.healthy_upstreams, 1);

    // Shutdown proxy cleanly so tap worker flushes all buffered JSONL lines
    let stats_arc = Arc::clone(&proxy.stats);
    proxy.shutdown().await;
    mock.shutdown().await;

    assert_eq!(stats_arc.tap_emitted_total.load(Ordering::Relaxed), 1);
    assert_eq!(stats_arc.tap_dropped_total.load(Ordering::Relaxed), 0);

    // Verify complete reassembled trajectory JSONL record
    let content = std::fs::read_to_string(&spool_path).expect("spool JSONL should exist");
    let lines: Vec<&str> = content.lines().collect();
    assert_eq!(lines.len(), 1, "expected exactly 1 JSONL trajectory record");

    let rec: TrajectoryRecord = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(rec.method, "POST");
    assert_eq!(rec.path, "/v1/chat/completions");
    assert_eq!(rec.upstream, "mock-cere");
    assert!(!rec.failover_used);
    assert_eq!(rec.status, 200);
    assert!(rec.stream_complete);
    assert!(!rec.req_truncated);
    assert!(!rec.resp_truncated);
    assert_eq!(rec.req_bytes, req_bytes.len() as u64);
    assert_eq!(rec.resp_bytes, expected_raw.len() as u64);
    assert_eq!(rec.model.as_deref(), Some("qwen3-coder"));

    let sse = rec.response_sse.expect("response_sse should be populated");
    assert_eq!(sse.sse_events, 50);
    assert!(sse.sse_done);
    assert_eq!(sse.parse_errors, 0);
    assert_eq!(sse.reasoning_content, expected_reasoning);
    assert_eq!(sse.content, expected_content);
    assert_eq!(sse.finish_reason.as_deref(), Some("stop"));
    assert_eq!(sse.usage.as_ref().unwrap()["total_tokens"], 64);
}

#[tokio::test]
async fn test_nonblocking_backpressure_full_tap_queue_never_stalls_client() {
    let payload = Bytes::from_static(b"data: {\"choices\":[{\"delta\":{\"content\":\"fast\"}}]}\n\ndata: [DONE]\n\n");
    let payload_clone = payload.clone();

    let mock = MockServer::start(move |req| {
        let body_bytes = payload_clone.clone();
        async move {
            let _ = req.into_body().collect().await;
            Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/event-stream")
                .body(channel_body_from_chunks(vec![body_bytes]))
                .unwrap()
        }
    })
    .await;

    let cfg = Config {
        server: ServerConfig {
            bind: "127.0.0.1:0".to_string(),
            connect_timeout_ms: 2000,
            request_timeout_ms: 10_000,
            tcp_nodelay: true,
        },
        upstreams: vec![UpstreamConfig {
            name: "mock-fast".to_string(),
            url: format!("http://{}", mock.addr),
            priority: 10,
            health_path: "/readyz".to_string(),
            enabled: true,
        }],
        failover: FailoverConfig {
            enabled: false,
            ..Default::default()
        },
        tap: TapConfig {
            mode: TapMode::Jsonl,
            spool_path: "/tmp/unused-custom-tap.jsonl".to_string(),
            unix_dgram_path: String::new(),
            queue_capacity: 1,
            max_body_bytes: 65_536,
            parse_sse_async: true,
        },
    };

    // Create a 1-slot channel and keep `_stalled_rx` alive without ever reading it!
    let stats = Arc::new(ProxyStats::new());
    let (tx, _stalled_rx) = mpsc::channel::<TapEvent>(1);
    let sender = TapSender::from_parts(tx, Arc::clone(&stats), 65_536);

    // Pre-fill the 1-slot queue so it is 100% FULL before any client request arrives.
    assert!(sender.try_emit(TapEvent {
        ts_ms: 0,
        method: "GET".into(),
        path: "/prefill".into(),
        query: None,
        upstream: "prefill".into(),
        failover_used: false,
        status: 200,
        ttfb_ms: Some(0),
        duration_ms: 0,
        req_content_type: None,
        resp_content_type: None,
        req_chunks: Vec::new(),
        resp_chunks: Vec::new(),
        req_bytes: 0,
        resp_bytes: 0,
        req_truncated: false,
        resp_truncated: false,
        stream_complete: true,
    }));

    let proxy = start_proxy_with_custom_tap(cfg, Arc::clone(&stats), Some(sender))
        .await
        .unwrap();
    let client = build_test_client();

    // All 5 requests must finish quickly without stalling even though tap queue is 100% full!
    let started = Instant::now();
    for _ in 0..5 {
        let req = Request::builder()
            .method("POST")
            .uri(format!("http://{}/v1/chat/completions", proxy.local_addr))
            .body(Full::new(Bytes::from_static(b"{\"messages\":[]}")))
            .unwrap();
        let resp = tokio::time::timeout(Duration::from_secs(2), client.request(req))
            .await
            .expect("client request must NOT stall when tap queue is full")
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let got = resp.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(got, payload);
    }
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "5 requests should complete immediately without backpressure stall"
    );

    assert_eq!(
        stats.tap_dropped_total.load(Ordering::Relaxed),
        5,
        "every event emitted while queue is full must be dropped cleanly and counted"
    );

    proxy.shutdown().await;
    mock.shutdown().await;
}

#[tokio::test]
async fn test_automatic_upstream_failover_dead_primary_to_healthy_secondary() {
    // Obtain a guaranteed-closed loopback port by binding then dropping listener.
    let dead_addr = {
        let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
        l.local_addr().unwrap()
    };

    let secondary_body = Bytes::from_static(b"{\"id\":\"from-secondary\",\"choices\":[{\"message\":{\"content\":\"failover ok\"}}]}");
    let secondary_body_clone = secondary_body.clone();

    let secondary = MockServer::start(move |req| {
        let body = secondary_body_clone.clone();
        async move {
            let path = req.uri().path().to_string();
            let req_bytes = req.into_body().collect().await.unwrap().to_bytes();
            if path == "/readyz" {
                return Response::builder()
                    .status(StatusCode::OK)
                    .body(channel_body_from_chunks(vec![Bytes::from_static(b"ready")]))
                    .unwrap();
            }
            // Verify the replayed POST body actually arrived intact on the secondary!
            assert!(!req_bytes.is_empty(), "replayed request body must be non-empty");
            Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "application/json")
                .body(channel_body_from_chunks(vec![body]))
                .unwrap()
        }
    })
    .await;

    let cfg = Config {
        server: ServerConfig {
            bind: "127.0.0.1:0".to_string(),
            connect_timeout_ms: 1000,
            request_timeout_ms: 10_000,
            tcp_nodelay: true,
        },
        upstreams: vec![
            UpstreamConfig {
                name: "dead-primary".to_string(),
                url: format!("http://{}", dead_addr),
                priority: 10,
                health_path: "/readyz".to_string(),
                enabled: true,
            },
            UpstreamConfig {
                name: "healthy-secondary".to_string(),
                url: format!("http://{}", secondary.addr),
                priority: 20,
                health_path: "/readyz".to_string(),
                enabled: true,
            },
        ],
        failover: FailoverConfig {
            enabled: true,
            health_interval_ms: 60_000,
            unhealthy_after: 1,
            healthy_after: 2,
            retry_on_connect_error: true,
        },
        tap: TapConfig {
            mode: TapMode::Off,
            ..Default::default()
        },
    };

    let proxy = start_proxy(cfg).await.unwrap();
    let client = build_test_client();

    // First request hits dead primary -> automatically fails over to healthy secondary!
    let req1 = Request::builder()
        .method("POST")
        .uri(format!("http://{}/v1/chat/completions", proxy.local_addr))
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from_static(b"{\"model\":\"qwen3\",\"stream\":false}")))
        .unwrap();
    let resp1 = client.request(req1).await.unwrap();
    assert_eq!(resp1.status(), StatusCode::OK);
    assert_eq!(
        resp1
            .headers()
            .get("x-loopgate-upstream")
            .and_then(|v| v.to_str().ok()),
        Some("healthy-secondary")
    );
    let body1 = resp1.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(body1, secondary_body);

    // Check /tee/stats shows failover_count >= 1 and dead-primary marked unhealthy
    let stats_resp = client
        .request(
            Request::builder()
                .method("GET")
                .uri(format!("http://{}/tee/stats", proxy.local_addr))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(stats_resp.status(), StatusCode::OK);
    let snap: StatsSnapshot =
        serde_json::from_slice(&stats_resp.into_body().collect().await.unwrap().to_bytes())
            .unwrap();
    assert_eq!(snap.requests, 1);
    assert_eq!(snap.failover_count, 1);
    let primary_snap = snap
        .upstreams
        .iter()
        .find(|u| u.name == "dead-primary")
        .unwrap();
    let secondary_snap = snap
        .upstreams
        .iter()
        .find(|u| u.name == "healthy-secondary")
        .unwrap();
    assert!(!primary_snap.healthy);
    assert_eq!(primary_snap.connect_errors, 1);
    assert!(secondary_snap.healthy);
    assert_eq!(secondary_snap.requests_routed, 1);

    // Second request should route directly to healthy secondary (no extra failover!)
    let req2 = Request::builder()
        .method("POST")
        .uri(format!("http://{}/v1/chat/completions", proxy.local_addr))
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from_static(b"{\"model\":\"qwen3\",\"stream\":false}")))
        .unwrap();
    let resp2 = client.request(req2).await.unwrap();
    assert_eq!(resp2.status(), StatusCode::OK);
    let _ = resp2.into_body().collect().await.unwrap();
    assert_eq!(
        proxy.stats.failover_count.load(Ordering::Relaxed),
        1,
        "second request should go straight to healthy secondary without re-failing on dead primary"
    );

    // /tee/health reports 1 healthy / 2 total enabled
    let health_resp = client
        .request(
            Request::builder()
                .method("GET")
                .uri(format!("http://{}/tee/health", proxy.local_addr))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(health_resp.status(), StatusCode::OK);
    let health: HealthSnapshot =
        serde_json::from_slice(&health_resp.into_body().collect().await.unwrap().to_bytes())
            .unwrap();
    assert_eq!(health.healthy_upstreams, 1);
    assert_eq!(health.total_enabled_upstreams, 2);

    proxy.shutdown().await;
    secondary.shutdown().await;
}

#[tokio::test]
async fn test_hybrid_mode_tap_off_zero_spool_writes_and_full_passthrough() {
    let (sse_chunks, _, _) = generate_50_sse_chunks();
    let expected_raw: Vec<u8> = sse_chunks.iter().flat_map(|c| c.iter().copied()).collect();
    let upstream_chunks = Arc::new(sse_chunks);

    let mock = MockServer::start(move |req| {
        let chunks = Arc::clone(&upstream_chunks);
        async move {
            let _ = req.into_body().collect().await;
            Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/event-stream")
                .body(channel_body_from_chunks((*chunks).clone()))
                .unwrap()
        }
    })
    .await;

    let tmp = tempfile::tempdir().unwrap();
    let unused_spool = tmp.path().join("must-not-be-created").join("trajectories.jsonl");

    let cfg = Config {
        server: ServerConfig {
            bind: "127.0.0.1:0".to_string(),
            connect_timeout_ms: 2000,
            request_timeout_ms: 30_000,
            tcp_nodelay: true,
        },
        upstreams: vec![UpstreamConfig {
            name: "cered-primary".to_string(),
            url: format!("http://{}", mock.addr),
            priority: 10,
            health_path: "/readyz".to_string(),
            enabled: true,
        }],
        failover: FailoverConfig {
            enabled: true,
            health_interval_ms: 60_000,
            unhealthy_after: 3,
            healthy_after: 2,
            retry_on_connect_error: true,
        },
        tap: TapConfig {
            mode: TapMode::Off,
            spool_path: unused_spool.to_string_lossy().into_owned(),
            unix_dgram_path: String::new(),
            queue_capacity: 4096,
            max_body_bytes: 262_144,
            parse_sse_async: true,
        },
    };

    let proxy = start_proxy(cfg).await.unwrap();
    let client = build_test_client();

    let req = Request::builder()
        .method("POST")
        .uri(format!("http://{}/v1/chat/completions", proxy.local_addr))
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from_static(
            b"{\"model\":\"qwen3-coder\",\"stream\":true,\"messages\":[]}",
        )))
        .unwrap();

    let resp = client.request(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let actual_raw = resp.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(
        actual_raw.as_ref(),
        expected_raw.as_slice(),
        "hybrid mode passthrough must preserve raw SSE bytes untouched"
    );

    // Query /tee/stats over HTTP
    let stats_resp = client
        .request(
            Request::builder()
                .method("GET")
                .uri(format!("http://{}/tee/stats", proxy.local_addr))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(stats_resp.status(), StatusCode::OK);
    let snap: StatsSnapshot =
        serde_json::from_slice(&stats_resp.into_body().collect().await.unwrap().to_bytes())
            .unwrap();
    assert_eq!(snap.tap_mode, "off");
    assert_eq!(snap.tap_emitted, 0);
    assert_eq!(snap.tap_dropped, 0);
    assert_eq!(snap.requests, 1);
    assert!(snap.bytes_proxied_resp >= expected_raw.len() as u64);

    proxy.shutdown().await;
    mock.shutdown().await;

    assert!(
        !unused_spool.exists(),
        "Hybrid mode (tap.mode = off) must perform ZERO spool file writes"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn test_unix_dgram_tap_mode() {
    let tmp = tempfile::tempdir().unwrap();
    let sock_path = tmp.path().join("tap.sock");
    let rx_sock = tokio::net::UnixDatagram::bind(&sock_path).unwrap();

    let mock = MockServer::start(move |req| async move {
        let _ = req.into_body().collect().await;
        Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "application/json")
            .body(channel_body_from_chunks(vec![Bytes::from_static(
                b"{\"id\":\"cmpl-dgram\",\"model\":\"m-dgram\"}",
            )]))
            .unwrap()
    })
    .await;

    let cfg = Config {
        server: ServerConfig {
            bind: "127.0.0.1:0".to_string(),
            connect_timeout_ms: 2000,
            request_timeout_ms: 10_000,
            tcp_nodelay: true,
        },
        upstreams: vec![UpstreamConfig {
            name: "dgram-up".to_string(),
            url: format!("http://{}", mock.addr),
            priority: 10,
            health_path: "/readyz".to_string(),
            enabled: true,
        }],
        failover: FailoverConfig {
            enabled: false,
            ..Default::default()
        },
        tap: TapConfig {
            mode: TapMode::UnixDgram,
            spool_path: String::new(),
            unix_dgram_path: sock_path.to_string_lossy().into_owned(),
            queue_capacity: 64,
            max_body_bytes: 65_536,
            parse_sse_async: true,
        },
    };

    let proxy = start_proxy(cfg).await.unwrap();
    let client = build_test_client();

    let resp = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("http://{}/v1/completions", proxy.local_addr))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from_static(
                    b"{\"model\":\"m-dgram\",\"prompt\":\"hi\"}",
                )))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let _ = resp.into_body().collect().await.unwrap();

    let mut buf = vec![0u8; 16_384];
    let n = tokio::time::timeout(Duration::from_secs(2), rx_sock.recv(&mut buf))
        .await
        .expect("should receive unix datagram trajectory")
        .unwrap();
    let rec: TrajectoryRecord = serde_json::from_slice(&buf[..n]).unwrap();
    assert_eq!(rec.method, "POST");
    assert_eq!(rec.path, "/v1/completions");
    assert_eq!(rec.status, 200);
    assert_eq!(rec.model.as_deref(), Some("m-dgram"));

    proxy.shutdown().await;
    mock.shutdown().await;
}

#[tokio::test]
async fn test_probe_paths_and_get_requests_are_not_tapped() {
    let tmp = tempfile::tempdir().unwrap();
    let spool = tmp.path().join("filtered_trajectories.jsonl");

    let mock = MockServer::start(move |req| async move {
        let _ = req.into_body().collect().await;
        Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "application/json")
            .body(channel_body_from_chunks(vec![Bytes::from_static(
                b"{\"status\":\"ok\",\"model\":\"qwen-t4\"}",
            )]))
            .unwrap()
    })
    .await;

    let cfg = Config {
        server: ServerConfig {
            bind: "127.0.0.1:0".to_string(),
            connect_timeout_ms: 2000,
            request_timeout_ms: 10_000,
            tcp_nodelay: true,
        },
        upstreams: vec![UpstreamConfig {
            name: "probe-up".to_string(),
            url: format!("http://{}", mock.addr),
            priority: 10,
            health_path: "/readyz".to_string(),
            enabled: true,
        }],
        failover: FailoverConfig {
            enabled: false,
            ..Default::default()
        },
        tap: TapConfig {
            mode: TapMode::Jsonl,
            spool_path: spool.to_string_lossy().into_owned(),
            unix_dgram_path: String::new(),
            queue_capacity: 64,
            max_body_bytes: 65_536,
            parse_sse_async: true,
        },
    };

    let proxy = start_proxy(cfg).await.unwrap();
    let client = build_test_client();

    for (method, path) in [
        ("GET", "/healthz"),
        ("GET", "/readyz"),
        ("GET", "/metrics"),
        ("GET", "/health"),
        ("GET", "/status"),
        ("GET", "/v1/models"),
        ("POST", "/healthz"),
    ] {
        let resp = client
            .request(
                Request::builder()
                    .method(method)
                    .uri(format!("http://{}{}", proxy.local_addr, path))
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let _ = resp.into_body().collect().await.unwrap();
    }

    let resp = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("http://{}/v1/chat/completions", proxy.local_addr))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from_static(
                    b"{\"model\":\"qwen-t4\",\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}]}",
                )))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let _ = resp.into_body().collect().await.unwrap();

    proxy.shutdown().await;
    mock.shutdown().await;

    let raw = std::fs::read_to_string(&spool).unwrap();
    let lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 1, "only POST /v1/* should be tapped, got: {}", raw);
    let rec: TrajectoryRecord = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(rec.method, "POST");
    assert_eq!(rec.path, "/v1/chat/completions");
    assert_eq!(rec.model.as_deref(), Some("qwen-t4"));
}

#[tokio::test]
async fn test_loopback_streaming_microbenchmark() {
    // 64 chunks * 4 KiB = 256 KiB per streaming response; 32 requests = 8 MiB total per mode
    let chunk = Bytes::from(vec![b'a'; 4096]);
    let chunks_per_resp = 64usize;
    let iterations = 32usize;
    let total_bytes = (chunk.len() * chunks_per_resp * iterations) as f64;
    let total_mb = total_bytes / (1024.0 * 1024.0);

    let chunk_ref = chunk.clone();
    let mock = MockServer::start(move |req| {
        let c = chunk_ref.clone();
        async move {
            let _ = req.into_body().collect().await;
            let (tx, rx) = mpsc::channel(16);
            tokio::spawn(async move {
                for _ in 0..chunks_per_resp {
                    if tx.send(c.clone()).await.is_err() {
                        break;
                    }
                }
            });
            Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "application/octet-stream")
                .body(ChannelBody { rx })
                .unwrap()
        }
    })
    .await;

    let client = build_test_client();

    // Warmup + measure direct loopback
    let direct_url = format!("http://{}/bench", mock.addr);
    for _ in 0..2 {
        let r = client
            .request(
                Request::builder()
                    .uri(&direct_url)
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let _ = r.into_body().collect().await.unwrap();
    }
    let t0 = Instant::now();
    for _ in 0..iterations {
        let r = client
            .request(
                Request::builder()
                    .uri(&direct_url)
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let b = r.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(b.len(), chunk.len() * chunks_per_resp);
    }
    let direct_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let direct_mbs = total_mb / (direct_ms / 1000.0);

    // Measure Hybrid mode (tap.mode = "off")
    let hybrid_cfg = Config {
        server: ServerConfig {
            bind: "127.0.0.1:0".to_string(),
            connect_timeout_ms: 2000,
            request_timeout_ms: 30_000,
            tcp_nodelay: true,
        },
        upstreams: vec![UpstreamConfig {
            name: "bench-up".to_string(),
            url: format!("http://{}", mock.addr),
            priority: 10,
            health_path: "/readyz".to_string(),
            enabled: true,
        }],
        failover: FailoverConfig {
            enabled: false,
            ..Default::default()
        },
        tap: TapConfig {
            mode: TapMode::Off,
            ..Default::default()
        },
    };
    let hybrid_proxy = start_proxy(hybrid_cfg).await.unwrap();
    let hybrid_url = format!("http://{}/bench", hybrid_proxy.local_addr);
    for _ in 0..2 {
        let r = client
            .request(
                Request::builder()
                    .uri(&hybrid_url)
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let _ = r.into_body().collect().await.unwrap();
    }
    let t1 = Instant::now();
    for _ in 0..iterations {
        let r = client
            .request(
                Request::builder()
                    .uri(&hybrid_url)
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let b = r.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(b.len(), chunk.len() * chunks_per_resp);
    }
    let hybrid_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let hybrid_mbs = total_mb / (hybrid_ms / 1000.0);
    hybrid_proxy.shutdown().await;

    // Measure Option 2 Tee JSONL mode
    let tmp = tempfile::tempdir().unwrap();
    let tee_cfg = Config {
        server: ServerConfig {
            bind: "127.0.0.1:0".to_string(),
            connect_timeout_ms: 2000,
            request_timeout_ms: 30_000,
            tcp_nodelay: true,
        },
        upstreams: vec![UpstreamConfig {
            name: "bench-up".to_string(),
            url: format!("http://{}", mock.addr),
            priority: 10,
            health_path: "/readyz".to_string(),
            enabled: true,
        }],
        failover: FailoverConfig {
            enabled: false,
            ..Default::default()
        },
        tap: TapConfig {
            mode: TapMode::Jsonl,
            spool_path: tmp.path().join("bench.jsonl").to_string_lossy().into_owned(),
            unix_dgram_path: String::new(),
            queue_capacity: 1024,
            max_body_bytes: 262_144,
            parse_sse_async: true,
        },
    };
    let tee_proxy = start_proxy(tee_cfg).await.unwrap();
    let tee_url = format!("http://{}/bench", tee_proxy.local_addr);
    for _ in 0..2 {
        let r = client
            .request(
                Request::builder()
                    .uri(&tee_url)
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let _ = r.into_body().collect().await.unwrap();
    }
    let t2 = Instant::now();
    for _ in 0..iterations {
        let r = client
            .request(
                Request::builder()
                    .uri(&tee_url)
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let b = r.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(b.len(), chunk.len() * chunks_per_resp);
    }
    let tee_ms = t2.elapsed().as_secs_f64() * 1000.0;
    let tee_mbs = total_mb / (tee_ms / 1000.0);
    tee_proxy.shutdown().await;
    mock.shutdown().await;

    eprintln!(
        "[microbench {:.1} MiB / {} streamed reqs] direct={:.2}ms ({:.1} MB/s) | hybrid(tap=off)={:.2}ms ({:.1} MB/s, +{:.2}ms/req) | tee(jsonl)={:.2}ms ({:.1} MB/s, +{:.2}ms/req)",
        total_mb,
        iterations,
        direct_ms,
        direct_mbs,
        hybrid_ms,
        hybrid_mbs,
        (hybrid_ms - direct_ms) / iterations as f64,
        tee_ms,
        tee_mbs,
        (tee_ms - direct_ms) / iterations as f64,
    );
}
