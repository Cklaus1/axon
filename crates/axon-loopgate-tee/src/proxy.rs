use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use http::header::{HeaderName, HeaderValue, CONNECTION, CONTENT_LENGTH, CONTENT_TYPE, HOST};
use http::{HeaderMap, Request, Response, StatusCode};
use http_body::Body;
use http_body_util::BodyExt;
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::{TokioExecutor, TokioIo};
use tokio::net::TcpListener;
use tokio::sync::watch;

use crate::config::{Config, TapMode};
use crate::stats::{HealthSnapshot, ProxyStats};
use crate::tap::{now_unix_ms, TapPipeline, TapSender, TapWorkerHandle};
use crate::tee_body::{InFlightGuard, ProxyRespBody, ResponseTapCapture, TeeBody, UpstreamReqBody};
use crate::upstream::{spawn_health_checker, UpstreamPool};

const HEADER_LOOPGATE_UPSTREAM: &str = "x-loopgate-upstream";
pub const HEADER_LOOPGATE_INNER_HOP: &str = "x-loopgate-inner-hop";

type HttpClient = Client<HttpConnector, UpstreamReqBody>;

pub struct ProxyState {
    pub config: Config,
    pub pool: Arc<UpstreamPool>,
    pub stats: Arc<ProxyStats>,
    pub client: HttpClient,
    pub tap_sender: Option<TapSender>,
    pub tap_mode_str: &'static str,
    pub request_timeout: Duration,
    pub connect_timeout: Duration,
}

pub struct RunningProxy {
    pub local_addr: SocketAddr,
    pub stats: Arc<ProxyStats>,
    pub pool: Arc<UpstreamPool>,
    shutdown_tx: watch::Sender<bool>,
    accept_task: Option<tokio::task::JoinHandle<()>>,
    health_task: Option<tokio::task::JoinHandle<()>>,
    tap_worker: Option<TapWorkerHandle>,
}

impl RunningProxy {
    pub async fn shutdown(mut self) {
        let _ = self.shutdown_tx.send(true);
        if let Some(h) = self.accept_task.take() {
            let _ = h.await;
        }
        if let Some(h) = self.health_task.take() {
            let _ = h.await;
        }
        if let Some(h) = self.tap_worker.take() {
            h.join().await;
        }
    }
}

pub async fn start_proxy(config: Config) -> Result<RunningProxy, Box<dyn std::error::Error + Send + Sync>> {
    config.validate()?;
    let stats = Arc::new(ProxyStats::new());
    let tap = TapPipeline::start(&config.tap, Arc::clone(&stats));
    start_proxy_with_parts(config, stats, tap.sender, tap.worker).await
}

/// Starts the proxy with an externally provided `TapSender` (useful for deterministic
/// backpressure tests where the test controls the tap channel receiver directly).
pub async fn start_proxy_with_custom_tap(
    config: Config,
    stats: Arc<ProxyStats>,
    tap_sender: Option<TapSender>,
) -> Result<RunningProxy, Box<dyn std::error::Error + Send + Sync>> {
    config.validate()?;
    start_proxy_with_parts(config, stats, tap_sender, None).await
}

async fn start_proxy_with_parts(
    config: Config,
    stats: Arc<ProxyStats>,
    tap_sender: Option<TapSender>,
    tap_worker: Option<TapWorkerHandle>,
) -> Result<RunningProxy, Box<dyn std::error::Error + Send + Sync>> {
    let bind_addr = config.bind_addr()?;
    let listener = TcpListener::bind(bind_addr).await?;
    let local_addr = listener.local_addr()?;

    let pool = Arc::new(UpstreamPool::from_config(&config).map_err(|e| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, e)
    })?);

    let connect_timeout = Duration::from_millis(config.server.connect_timeout_ms);
    let request_timeout = Duration::from_millis(config.server.request_timeout_ms);
    let tcp_nodelay = config.server.tcp_nodelay;

    let mut connector = HttpConnector::new();
    connector.set_nodelay(tcp_nodelay);
    connector.set_connect_timeout(Some(connect_timeout));
    connector.enforce_http(true);

    let client: HttpClient = Client::builder(TokioExecutor::new())
        .pool_idle_timeout(Duration::from_secs(90))
        .pool_max_idle_per_host(64)
        .http1_title_case_headers(false)
        .build(connector);

    let tap_mode_str = match config.tap.mode {
        TapMode::Jsonl => "jsonl",
        TapMode::UnixDgram => "unix_dgram",
        TapMode::Off => "off",
    };

    let state = Arc::new(ProxyState {
        config,
        pool: Arc::clone(&pool),
        stats: Arc::clone(&stats),
        client,
        tap_sender,
        tap_mode_str,
        request_timeout,
        connect_timeout,
    });

    let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
    let health_task = spawn_health_checker(
        Arc::clone(&pool),
        connect_timeout,
        tcp_nodelay,
        shutdown_tx.subscribe(),
    );

    let accept_state = Arc::clone(&state);
    let accept_task = tokio::spawn(async move {
        let mut conn_handles: Vec<tokio::task::JoinHandle<()>> = Vec::new();
        loop {
            tokio::select! {
                res = listener.accept() => {
                    match res {
                        Ok((stream, _peer)) => {
                            let _ = stream.set_nodelay(tcp_nodelay);
                            let io = TokioIo::new(stream);
                            let svc_state = Arc::clone(&accept_state);
                            let mut conn_shutdown = shutdown_rx.clone();

                            // Periodically prune finished connection handles so Vec never grows unbounded.
                            if conn_handles.len() >= 128 {
                                conn_handles.retain(|h| !h.is_finished());
                            }

                            let handle = tokio::spawn(async move {
                                let service = service_fn(move |req: Request<Incoming>| {
                                    let st = Arc::clone(&svc_state);
                                    async move { Ok::<_, Infallible>(handle_request(st, req).await) }
                                });
                                let conn = http1::Builder::new()
                                    .keep_alive(true)
                                    .serve_connection(io, service);
                                tokio::pin!(conn);

                                tokio::select! {
                                    res = conn.as_mut() => {
                                        if let Err(err) = res {
                                            if !err.is_incomplete_message() && !err.is_closed() {
                                                eprintln!("[axon-loopgate-tee] connection error: {}", err);
                                            }
                                        }
                                    }
                                    changed = conn_shutdown.changed() => {
                                        if changed.is_ok() && *conn_shutdown.borrow() {
                                            conn.as_mut().graceful_shutdown();
                                            let _ = conn.await;
                                        }
                                    }
                                }
                            });
                            conn_handles.push(handle);
                        }
                        Err(e) => {
                            eprintln!("[axon-loopgate-tee] accept error: {}", e);
                        }
                    }
                }
                changed = shutdown_rx.changed() => {
                    if changed.is_err() || *shutdown_rx.borrow() {
                        break;
                    }
                }
            }
        }
        // Await active connections to finish gracefully so all TeeBody drops emit their tap events
        // before accept_state (and its TapSender) is dropped.
        for h in conn_handles {
            let _ = h.await;
        }
        drop(accept_state);
    });

    // Drop local state clone so only accept_task holds the TapSender.
    // Once accept_task finishes on shutdown, TapSender drops and tap_worker drains & exits!
    drop(state);

    Ok(RunningProxy {
        local_addr,
        stats,
        pool,
        shutdown_tx,
        accept_task: Some(accept_task),
        health_task,
        tap_worker,
    })
}

async fn handle_request(state: Arc<ProxyState>, req: Request<Incoming>) -> Response<ProxyRespBody> {
    let path = req.uri().path();
    if req.method() == http::Method::GET {
        if path == "/tee/health" {
            return handle_tee_health(&state);
        }
        if path == "/tee/stats" {
            return handle_tee_stats(&state);
        }
    }

    proxy_request(state, req).await
}

fn handle_tee_health(state: &ProxyState) -> Response<ProxyRespBody> {
    let healthy = state.pool.healthy_count();
    let total = state.pool.enabled_count();
    let status = if healthy > 0 {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    let payload = HealthSnapshot {
        status: if healthy > 0 {
            "ok".to_string()
        } else {
            "degraded".to_string()
        },
        healthy_upstreams: healthy,
        total_enabled_upstreams: total,
        upstreams: state.pool.snapshots(),
    };
    json_response(status, &payload)
}

fn handle_tee_stats(state: &ProxyState) -> Response<ProxyRespBody> {
    let snap = state
        .stats
        .snapshot(state.pool.snapshots(), state.tap_mode_str);
    json_response(StatusCode::OK, &snap)
}

fn json_response<T: serde::Serialize>(status: StatusCode, body: &T) -> Response<ProxyRespBody> {
    let bytes = serde_json::to_vec(body)
        .map(Bytes::from)
        .unwrap_or_else(|_| Bytes::from_static(b"{}"));
    Response::builder()
        .status(status)
        .header(CONTENT_TYPE, "application/json")
        .header(CONTENT_LENGTH, bytes.len())
        .body(ProxyRespBody::full(bytes))
        .unwrap()
}

enum PreparedReqBody {
    /// Complete request body held as zero-copy `Vec<Bytes>` (reusable across failover retries).
    Buffered {
        chunks: Vec<Bytes>,
        total_bytes: u64,
        truncated_for_tap: bool,
    },
    /// Oversized or direct-streamed request body (cannot be replayed after first send).
    Streamed {
        prefix: Vec<Bytes>,
        tail: Incoming,
        prefix_bytes: u64,
        captured_for_tap: Vec<Bytes>,
        truncated_for_tap: bool,
    },
}

/// Only tap `POST /v1/*` inference endpoints; never tap probes (`/healthz`, `/readyz`,
/// `/metrics`, `/health`, `/status`) or any `GET` requests.
#[inline]
pub fn should_tap_request(method: &http::Method, path: &str) -> bool {
    method == http::Method::POST && path.starts_with("/v1/")
}

#[inline]
pub fn is_inner_hop_request(headers: &HeaderMap) -> bool {
    headers
        .get(HEADER_LOOPGATE_INNER_HOP)
        .and_then(|v| v.to_str().ok())
        .map(|s| {
            let t = s.trim().to_ascii_lowercase();
            t == "1" || t == "true"
        })
        .unwrap_or(false)
}

#[inline]
pub fn should_tap_request_with_headers(
    method: &http::Method,
    path: &str,
    headers: &HeaderMap,
) -> bool {
    should_tap_request(method, path) && !is_inner_hop_request(headers)
}

async fn prepare_request_body(
    mut incoming: Incoming,
    content_length: Option<u64>,
    state: &ProxyState,
    tap_this_req: bool,
) -> Result<PreparedReqBody, hyper::Error> {
    let tap_enabled = tap_this_req && state.tap_sender.is_some();
    let tap_cap = state.config.tap.max_body_bytes;
    let can_failover =
        state.config.failover.enabled && state.config.failover.retry_on_connect_error;

    // If neither tap nor failover retry needs a replayable copy, stream straight through with ZERO buffering!
    if !tap_enabled && !can_failover {
        return Ok(PreparedReqBody::Streamed {
            prefix: Vec::new(),
            tail: incoming,
            prefix_bytes: 0,
            captured_for_tap: Vec::new(),
            truncated_for_tap: false,
        });
    }

    // Maximum bytes we will hold in memory for replay/tap before switching to direct streaming.
    let buffer_limit = if tap_enabled {
        tap_cap.max(64 * 1024)
    } else {
        // Hybrid router mode (tap off) with retry_on_connect_error: replay small JSON bodies up to 256 KiB,
        // stream huge uploads directly without buffering!
        tap_cap.max(262_144)
    };

    if let Some(cl) = content_length {
        if cl as usize > buffer_limit {
            return Ok(PreparedReqBody::Streamed {
                prefix: Vec::new(),
                tail: incoming,
                prefix_bytes: 0,
                captured_for_tap: Vec::new(),
                truncated_for_tap: tap_enabled && cl > 0,
            });
        }
    }

    if incoming.is_end_stream() {
        return Ok(PreparedReqBody::Buffered {
            chunks: Vec::new(),
            total_bytes: 0,
            truncated_for_tap: false,
        });
    }

    let mut chunks = Vec::new();
    let mut total_bytes = 0usize;

    while let Some(frame_res) = incoming.frame().await {
        let frame = frame_res?;
        if let Ok(data) = frame.into_data() {
            if data.is_empty() {
                continue;
            }
            state
                .stats
                .bytes_proxied_req
                .fetch_add(data.len() as u64, Ordering::Relaxed);
            total_bytes = total_bytes.saturating_add(data.len());
            chunks.push(data);
            if total_bytes > buffer_limit {
                let (captured_for_tap, truncated_for_tap) = if tap_enabled {
                    slice_for_tap(&chunks, tap_cap)
                } else {
                    (Vec::new(), false)
                };
                return Ok(PreparedReqBody::Streamed {
                    prefix: chunks,
                    tail: incoming,
                    prefix_bytes: total_bytes as u64,
                    captured_for_tap,
                    truncated_for_tap: truncated_for_tap || tap_enabled,
                });
            }
        }
    }

    let truncated_for_tap = tap_enabled && total_bytes > tap_cap;
    Ok(PreparedReqBody::Buffered {
        chunks,
        total_bytes: total_bytes as u64,
        truncated_for_tap,
    })
}

fn slice_for_tap(chunks: &[Bytes], cap: usize) -> (Vec<Bytes>, bool) {
    if cap == 0 {
        let non_empty = chunks.iter().any(|c| !c.is_empty());
        return (Vec::new(), non_empty);
    }
    let mut out = Vec::with_capacity(chunks.len());
    let mut taken = 0usize;
    let mut truncated = false;
    for c in chunks {
        if taken >= cap {
            if !c.is_empty() {
                truncated = true;
            }
            break;
        }
        let rem = cap - taken;
        if c.len() <= rem {
            out.push(c.clone()); // O(1) refcount bump
            taken += c.len();
        } else {
            out.push(c.slice(0..rem)); // O(1) refcount bump + slice
            truncated = true;
            break;
        }
    }
    (out, truncated)
}

async fn proxy_request(
    state: Arc<ProxyState>,
    req: Request<Incoming>,
) -> Response<ProxyRespBody> {
    state.stats.requests_total.fetch_add(1, Ordering::Relaxed);
    let in_flight = InFlightGuard::enter(Arc::clone(&state.stats));
    let started = Instant::now();
    let ts_ms = if state.tap_sender.is_some() {
        now_unix_ms()
    } else {
        0
    };

    let (parts, incoming_body) = req.into_parts();
    let method = parts.method.clone();
    let path_and_query = parts.uri.path_and_query().cloned();
    let path_str = parts.uri.path().to_string();
    let query_str = parts.uri.query().map(String::from);
    let req_content_type = parts
        .headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(String::from);
    let content_length = parts
        .headers
        .get(CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok());
    let tap_this_req = state.tap_sender.is_some() && should_tap_request_with_headers(&method, &path_str, &parts.headers);

    let prepared = match prepare_request_body(incoming_body, content_length, &state, tap_this_req).await {
        Ok(p) => p,
        Err(e) => {
            state.stats.requests_errors.fetch_add(1, Ordering::Relaxed);
            drop(in_flight);
            return json_response(
                StatusCode::BAD_REQUEST,
                &serde_json::json!({
                    "error": "failed to read client request body",
                    "detail": e.to_string(),
                }),
            );
        }
    };

    let candidates = state.pool.candidates();
    if candidates.is_empty() {
        state.stats.requests_errors.fetch_add(1, Ordering::Relaxed);
        drop(in_flight);
        return json_response(
            StatusCode::BAD_GATEWAY,
            &serde_json::json!({ "error": "no enabled upstreams configured" }),
        );
    }

    let failover = state.pool.failover_config();
    let mut streamed_opt = match prepared {
        PreparedReqBody::Buffered {
            chunks,
            total_bytes,
            truncated_for_tap,
        } => LeftOrRight::Buffered {
            chunks,
            total_bytes,
            truncated_for_tap,
        },
        PreparedReqBody::Streamed {
            prefix,
            tail,
            prefix_bytes,
            captured_for_tap,
            truncated_for_tap,
        } => LeftOrRight::Streamed(Some(StreamedBodyParts {
            prefix,
            tail,
            prefix_bytes,
            captured_for_tap,
            truncated_for_tap,
        })),
    };

    let mut last_error = String::new();
    let mut failover_used = false;
    let mut streamed_tap_meta: Option<(Vec<Bytes>, u64, bool)> = None;

    for (idx, upstream) in candidates.iter().enumerate() {
        let up_uri = match upstream.build_uri(path_and_query.as_ref()) {
            Ok(u) => u,
            Err(e) => {
                last_error = format!("failed to build upstream URI: {}", e);
                continue;
            }
        };

        let (up_body, can_retry) = match &mut streamed_opt {
            LeftOrRight::Buffered { chunks, .. } => (UpstreamReqBody::from_chunks(chunks), true),
            LeftOrRight::Streamed(slot) => match slot.take() {
                Some(s) => {
                    streamed_tap_meta =
                        Some((s.captured_for_tap, s.prefix_bytes, s.truncated_for_tap));
                    (
                        UpstreamReqBody::streamed(s.prefix, s.tail, Arc::clone(&state.stats)),
                        false,
                    )
                }
                None => break,
            },
        };

        let mut up_req_builder = Request::builder().method(method.clone()).uri(up_uri);
        if let Some(hdrs) = up_req_builder.headers_mut() {
            copy_headers_strip_hop_by_hop(&parts.headers, hdrs, true);
            if tap_this_req && !hdrs.contains_key(HEADER_LOOPGATE_INNER_HOP) {
                hdrs.insert(
                    HeaderName::from_static(HEADER_LOOPGATE_INNER_HOP),
                    HeaderValue::from_static("1"),
                );
            }
            if let Ok(host_val) = HeaderValue::from_str(upstream.authority.as_str()) {
                hdrs.insert(HOST, host_val);
            }
        }
        let up_req = match up_req_builder.body(up_body) {
            Ok(r) => r,
            Err(e) => {
                last_error = format!("failed to construct upstream request: {}", e);
                break;
            }
        };

        let send_fut = state.client.request(up_req);
        match tokio::time::timeout(state.request_timeout, send_fut).await {
            Ok(Ok(up_resp)) => {
                upstream.requests_routed.fetch_add(1, Ordering::Relaxed);
                upstream.record_traffic_success(failover);

                let status = up_resp.status();
                let resp_content_type = up_resp
                    .headers()
                    .get(CONTENT_TYPE)
                    .and_then(|v| v.to_str().ok())
                    .map(String::from);

                let (resp_parts, up_body) = up_resp.into_parts();

                let capture = if tap_this_req {
                    state.tap_sender.as_ref().map(|sender| {
                        let (req_chunks, req_bytes, req_truncated) = match &streamed_opt {
                            LeftOrRight::Buffered {
                                chunks,
                                total_bytes,
                                truncated_for_tap,
                            } => {
                                let (sliced, trunc) = slice_for_tap(chunks, sender.max_body_bytes());
                                (sliced, *total_bytes, *truncated_for_tap || trunc)
                            }
                            LeftOrRight::Streamed(_) => streamed_tap_meta
                                .take()
                                .unwrap_or_else(|| (Vec::new(), 0, true)),
                        };

                        ResponseTapCapture {
                            sender: sender.clone(),
                            started,
                            ts_ms,
                            method: method.as_str().to_string(),
                            path: path_str,
                            query: query_str,
                            upstream: upstream.name.clone(),
                            failover_used,
                            status: status.as_u16(),
                            req_content_type,
                            resp_content_type,
                            req_chunks,
                            req_bytes,
                            req_truncated,
                            resp_chunks: Vec::new(),
                            resp_bytes: 0,
                            captured_resp_bytes: 0,
                            resp_truncated: false,
                            ttfb_ms: None,
                        }
                    })
                } else {
                    None
                };

                let tee_body = TeeBody::new(up_body, Arc::clone(&state.stats), capture, in_flight);

                let mut client_resp = Response::builder().status(status);
                if let Some(hdrs) = client_resp.headers_mut() {
                    copy_headers_strip_hop_by_hop(&resp_parts.headers, hdrs, false);
                    if let Ok(val) = HeaderValue::from_str(&upstream.name) {
                        hdrs.insert(HeaderName::from_static(HEADER_LOOPGATE_UPSTREAM), val);
                    }
                }
                return client_resp
                    .body(ProxyRespBody::stream(tee_body))
                    .unwrap_or_else(|_| {
                        json_response(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            &serde_json::json!({"error": "failed to build proxy response"}),
                        )
                    });
            }
            Ok(Err(err)) => {
                let is_connect = err.is_connect();
                last_error = format!("upstream '{}' error: {}", upstream.name, err);
                if is_connect {
                    upstream.record_connect_error(failover);
                    if failover.enabled
                        && failover.retry_on_connect_error
                        && can_retry
                        && idx + 1 < candidates.len()
                    {
                        state.stats.failover_count.fetch_add(1, Ordering::Relaxed);
                        failover_used = true;
                        continue;
                    }
                }
                break;
            }
            Err(_) => {
                last_error = format!(
                    "upstream '{}' timed out after {}ms",
                    upstream.name, state.config.server.request_timeout_ms
                );
                upstream.record_connect_error(failover);
                if failover.enabled
                    && failover.retry_on_connect_error
                    && can_retry
                    && idx + 1 < candidates.len()
                {
                    state.stats.failover_count.fetch_add(1, Ordering::Relaxed);
                    failover_used = true;
                    continue;
                }
                break;
            }
        }
    }

    state.stats.requests_errors.fetch_add(1, Ordering::Relaxed);
    drop(in_flight);
    json_response(
        StatusCode::BAD_GATEWAY,
        &serde_json::json!({
            "error": "upstream_unavailable",
            "detail": last_error,
        }),
    )
}

enum LeftOrRight {
    Buffered {
        chunks: Vec<Bytes>,
        total_bytes: u64,
        truncated_for_tap: bool,
    },
    Streamed(Option<StreamedBodyParts>),
}

#[allow(dead_code)]
struct StreamedBodyParts {
    prefix: Vec<Bytes>,
    tail: Incoming,
    prefix_bytes: u64,
    captured_for_tap: Vec<Bytes>,
    truncated_for_tap: bool,
}

fn copy_headers_strip_hop_by_hop(src: &HeaderMap, dst: &mut HeaderMap, strip_host: bool) {
    // Collect any custom header names listed in `Connection:`
    let mut connection_tokens: Vec<String> = Vec::new();
    for val in src.get_all(CONNECTION) {
        if let Ok(s) = val.to_str() {
            for tok in s.split(',') {
                let t = tok.trim();
                if !t.is_empty() {
                    connection_tokens.push(t.to_ascii_lowercase());
                }
            }
        }
    }

    for (name, value) in src.iter() {
        let lower = name.as_str();
        if strip_host && lower == "host" {
            continue;
        }
        if is_hop_by_hop(lower) {
            continue;
        }
        if !connection_tokens.is_empty() && connection_tokens.iter().any(|t| t == lower) {
            continue;
        }
        dst.append(name.clone(), value.clone());
    }
}

#[inline]
fn is_hop_by_hop(name_lower: &str) -> bool {
    matches!(
        name_lower,
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailers"
            | "transfer-encoding"
            | "upgrade"
    )
}

#[cfg(test)]
mod inner_hop_tests {
    use super::*;

    fn headers_with(value: Option<&str>) -> HeaderMap {
        let mut h = HeaderMap::new();
        if let Some(v) = value {
            h.insert(
                HeaderName::from_static(HEADER_LOOPGATE_INNER_HOP),
                HeaderValue::from_str(v).unwrap(),
            );
        }
        h
    }

    #[test]
    fn is_inner_hop_request_matches_only_truthy() {
        assert!(!is_inner_hop_request(&headers_with(None)));
        assert!(!is_inner_hop_request(&headers_with(Some("0"))));
        assert!(!is_inner_hop_request(&headers_with(Some("false"))));
        assert!(is_inner_hop_request(&headers_with(Some("1"))));
        assert!(is_inner_hop_request(&headers_with(Some(" 1 "))));
        assert!(is_inner_hop_request(&headers_with(Some("true"))));
        assert!(is_inner_hop_request(&headers_with(Some("TRUE"))));
    }

    #[test]
    fn tap_skipped_for_inner_hop_post_v1() {
        let path = "/v1/chat/completions";
        assert!(!should_tap_request_with_headers(
            &http::Method::POST,
            path,
            &headers_with(Some("1"))
        ));
        assert!(should_tap_request_with_headers(
            &http::Method::POST,
            path,
            &headers_with(None)
        ));
        assert!(should_tap_request_with_headers(
            &http::Method::POST,
            path,
            &headers_with(Some("0"))
        ));
    }
}
