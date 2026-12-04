use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use http::uri::{Authority, PathAndQuery, Scheme};
use http::{Request, Uri};
use http_body_util::{BodyExt, Empty};
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use serde::{Deserialize, Serialize};
use tokio::sync::watch;

use crate::config::{Config, FailoverConfig, UpstreamConfig};

#[derive(Debug)]
pub struct UpstreamEntry {
    pub name: String,
    pub url: String,
    pub scheme: Scheme,
    pub authority: Authority,
    pub priority: u32,
    pub health_path: String,
    pub enabled: bool,
    pub healthy: AtomicBool,
    pub consecutive_failures: AtomicU32,
    pub consecutive_successes: AtomicU32,
    pub requests_routed: AtomicU64,
    pub connect_errors: AtomicU64,
    pub last_health_status: AtomicU16,
    pub last_health_latency_ms: AtomicU64,
}

impl UpstreamEntry {
    pub fn from_config(cfg: &UpstreamConfig) -> Result<Self, String> {
        let uri: Uri = cfg
            .url
            .parse()
            .map_err(|e| format!("invalid upstream url '{}': {}", cfg.url, e))?;
        let scheme = uri
            .scheme()
            .cloned()
            .ok_or_else(|| format!("missing scheme in '{}'", cfg.url))?;
        let authority = uri
            .authority()
            .cloned()
            .ok_or_else(|| format!("missing authority in '{}'", cfg.url))?;

        Ok(Self {
            name: cfg.name.clone(),
            url: cfg.url.clone(),
            scheme,
            authority,
            priority: cfg.priority,
            health_path: cfg.health_path.clone(),
            enabled: cfg.enabled,
            healthy: AtomicBool::new(cfg.enabled),
            consecutive_failures: AtomicU32::new(0),
            consecutive_successes: AtomicU32::new(0),
            requests_routed: AtomicU64::new(0),
            connect_errors: AtomicU64::new(0),
            last_health_status: AtomicU16::new(0),
            last_health_latency_ms: AtomicU64::new(0),
        })
    }

    pub fn build_uri(&self, path_and_query: Option<&PathAndQuery>) -> Result<Uri, http::Error> {
        let pq = path_and_query
            .cloned()
            .unwrap_or_else(|| PathAndQuery::from_static("/"));
        Uri::builder()
            .scheme(self.scheme.clone())
            .authority(self.authority.clone())
            .path_and_query(pq)
            .build()
    }

    pub fn health_uri(&self) -> Result<Uri, http::Error> {
        let pq: PathAndQuery = self
            .health_path
            .parse()
            .unwrap_or_else(|_| PathAndQuery::from_static("/readyz"));
        Uri::builder()
            .scheme(self.scheme.clone())
            .authority(self.authority.clone())
            .path_and_query(pq)
            .build()
    }

    pub fn is_healthy(&self) -> bool {
        self.enabled && self.healthy.load(Ordering::Acquire)
    }

    pub fn record_probe_success(&self, status: u16, latency_ms: u64, failover: &FailoverConfig) {
        self.last_health_status.store(status, Ordering::Relaxed);
        self.last_health_latency_ms
            .store(latency_ms, Ordering::Relaxed);
        self.consecutive_failures.store(0, Ordering::Relaxed);
        let succ = self.consecutive_successes.fetch_add(1, Ordering::Relaxed) + 1;
        if !self.healthy.load(Ordering::Acquire) && succ >= failover.healthy_after {
            self.healthy.store(true, Ordering::Release);
        }
    }

    pub fn record_probe_failure(&self, status: u16, latency_ms: u64, failover: &FailoverConfig) {
        self.last_health_status.store(status, Ordering::Relaxed);
        self.last_health_latency_ms
            .store(latency_ms, Ordering::Relaxed);
        self.consecutive_successes.store(0, Ordering::Relaxed);
        let fails = self.consecutive_failures.fetch_add(1, Ordering::Relaxed) + 1;
        if failover.enabled && fails >= failover.unhealthy_after {
            self.healthy.store(false, Ordering::Release);
        }
    }

    pub fn record_connect_error(&self, failover: &FailoverConfig) {
        self.connect_errors.fetch_add(1, Ordering::Relaxed);
        self.consecutive_successes.store(0, Ordering::Relaxed);
        let fails = self.consecutive_failures.fetch_add(1, Ordering::Relaxed) + 1;
        if failover.enabled && fails >= failover.unhealthy_after {
            self.healthy.store(false, Ordering::Release);
        }
    }

    pub fn record_traffic_success(&self, failover: &FailoverConfig) {
        self.consecutive_failures.store(0, Ordering::Relaxed);
        let succ = self.consecutive_successes.fetch_add(1, Ordering::Relaxed) + 1;
        if !self.healthy.load(Ordering::Acquire) && succ >= failover.healthy_after {
            self.healthy.store(true, Ordering::Release);
        }
    }

    pub fn snapshot(&self) -> UpstreamSnapshot {
        UpstreamSnapshot {
            name: self.name.clone(),
            url: self.url.clone(),
            priority: self.priority,
            enabled: self.enabled,
            healthy: self.is_healthy(),
            consecutive_failures: self.consecutive_failures.load(Ordering::Relaxed),
            consecutive_successes: self.consecutive_successes.load(Ordering::Relaxed),
            requests_routed: self.requests_routed.load(Ordering::Relaxed),
            connect_errors: self.connect_errors.load(Ordering::Relaxed),
            last_health_status: self.last_health_status.load(Ordering::Relaxed),
            last_health_latency_ms: self.last_health_latency_ms.load(Ordering::Relaxed),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpstreamSnapshot {
    pub name: String,
    pub url: String,
    pub priority: u32,
    pub enabled: bool,
    pub healthy: bool,
    pub consecutive_failures: u32,
    pub consecutive_successes: u32,
    pub requests_routed: u64,
    pub connect_errors: u64,
    pub last_health_status: u16,
    pub last_health_latency_ms: u64,
}

#[derive(Debug)]
pub struct UpstreamPool {
    entries: Vec<Arc<UpstreamEntry>>,
    failover: FailoverConfig,
}

impl UpstreamPool {
    pub fn from_config(cfg: &Config) -> Result<Self, String> {
        let mut entries = Vec::with_capacity(cfg.upstreams.len());
        for u in &cfg.upstreams {
            entries.push(Arc::new(UpstreamEntry::from_config(u)?));
        }
        entries.sort_by_key(|u| u.priority);
        Ok(Self {
            entries,
            failover: cfg.failover.clone(),
        })
    }

    pub fn failover_config(&self) -> &FailoverConfig {
        &self.failover
    }

    /// Returns candidate upstreams in priority order.
    /// Prefers enabled + healthy upstreams; if all enabled upstreams are marked unhealthy,
    /// falls back to trying all enabled upstreams in priority order.
    pub fn candidates(&self) -> Vec<Arc<UpstreamEntry>> {
        let mut healthy: Vec<Arc<UpstreamEntry>> = self
            .entries
            .iter()
            .filter(|u| u.enabled && u.healthy.load(Ordering::Acquire))
            .cloned()
            .collect();

        if !healthy.is_empty() {
            // Also append enabled-but-unhealthy entries at the tail only if failover retry is enabled,
            // so if every healthy upstream fails on connect, we can still recover through another backend.
            if self.failover.enabled && self.failover.retry_on_connect_error {
                for u in &self.entries {
                    if u.enabled && !u.healthy.load(Ordering::Acquire) {
                        healthy.push(Arc::clone(u));
                    }
                }
            }
            return healthy;
        }

        // All enabled upstreams marked unhealthy: fail-open in priority order.
        self.entries
            .iter()
            .filter(|u| u.enabled)
            .cloned()
            .collect()
    }

    pub fn enabled_entries(&self) -> Vec<Arc<UpstreamEntry>> {
        self.entries
            .iter()
            .filter(|u| u.enabled)
            .cloned()
            .collect()
    }

    pub fn snapshots(&self) -> Vec<UpstreamSnapshot> {
        self.entries.iter().map(|u| u.snapshot()).collect()
    }

    pub fn healthy_count(&self) -> usize {
        self.entries.iter().filter(|u| u.is_healthy()).count()
    }

    pub fn enabled_count(&self) -> usize {
        self.entries.iter().filter(|u| u.enabled).count()
    }
}

pub fn spawn_health_checker(
    pool: Arc<UpstreamPool>,
    connect_timeout: Duration,
    tcp_nodelay: bool,
    mut shutdown: watch::Receiver<bool>,
) -> Option<tokio::task::JoinHandle<()>> {
    let failover = pool.failover_config().clone();
    if !failover.enabled || failover.health_interval_ms == 0 {
        return None;
    }

    let interval_dur = Duration::from_millis(failover.health_interval_ms);
    let mut connector = HttpConnector::new();
    connector.set_nodelay(tcp_nodelay);
    connector.set_connect_timeout(Some(connect_timeout));
    connector.enforce_http(true);

    let client: Client<HttpConnector, Empty<Bytes>> =
        Client::builder(TokioExecutor::new())
            .pool_idle_timeout(Duration::from_secs(30))
            .build(connector);

    Some(tokio::spawn(async move {
        let mut ticker = tokio::time::interval(interval_dur);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        // Skip immediate first tick? Running an early probe quickly detects dead upstreams.
        loop {
            tokio::select! {
                _ = ticker.tick() => {
                    let entries = pool.enabled_entries();
                    for upstream in entries {
                        probe_once(&client, &upstream, connect_timeout, &failover).await;
                    }
                }
                changed = shutdown.changed() => {
                    if changed.is_err() || *shutdown.borrow() {
                        break;
                    }
                }
            }
        }
    }))
}

async fn probe_once(
    client: &Client<HttpConnector, Empty<Bytes>>,
    upstream: &UpstreamEntry,
    timeout: Duration,
    failover: &FailoverConfig,
) {
    let uri = match upstream.health_uri() {
        Ok(u) => u,
        Err(_) => return,
    };
    let req = match Request::builder()
        .method("GET")
        .uri(uri)
        .header(http::header::HOST, upstream.authority.as_str())
        .body(Empty::<Bytes>::new())
    {
        Ok(r) => r,
        Err(_) => return,
    };

    let started = Instant::now();
    match tokio::time::timeout(timeout, client.request(req)).await {
        Ok(Ok(resp)) => {
            let status = resp.status().as_u16();
            // Drain small health body so connection can be reused by keep-alive pool
            let _ = tokio::time::timeout(timeout, resp.into_body().collect()).await;
            let latency_ms = started.elapsed().as_millis() as u64;
            if (200..300).contains(&status) {
                upstream.record_probe_success(status, latency_ms, failover);
            } else {
                upstream.record_probe_failure(status, latency_ms, failover);
            }
        }
        Ok(Err(_)) | Err(_) => {
            let latency_ms = started.elapsed().as_millis() as u64;
            upstream.record_probe_failure(0, latency_ms, failover);
        }
    }
}
