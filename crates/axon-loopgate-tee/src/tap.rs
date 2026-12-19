use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::mpsc;
use tokio::sync::mpsc::error::TrySendError;

use crate::config::{TapConfig, TapMode};
use crate::sse::{looks_like_sse, reassemble_sse_chunks, ReassembledSse};
use crate::stats::ProxyStats;

#[derive(Debug)]
pub struct TapEvent {
    pub ts_ms: u64,
    pub method: String,
    pub path: String,
    pub query: Option<String>,
    pub upstream: String,
    pub failover_used: bool,
    pub status: u16,
    pub ttfb_ms: Option<u64>,
    pub duration_ms: u64,
    pub req_content_type: Option<String>,
    pub resp_content_type: Option<String>,
    pub req_chunks: Vec<Bytes>,
    pub resp_chunks: Vec<Bytes>,
    pub req_bytes: u64,
    pub resp_bytes: u64,
    pub req_truncated: bool,
    pub resp_truncated: bool,
    pub stream_complete: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryRecord {
    pub ts_ms: u64,
    pub method: String,
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query: Option<String>,
    pub upstream: String,
    pub failover_used: bool,
    pub status: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttfb_ms: Option<u64>,
    pub duration_ms: u64,
    pub req_bytes: u64,
    pub resp_bytes: u64,
    pub req_truncated: bool,
    pub resp_truncated: bool,
    pub stream_complete: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_sse: Option<ReassembledSse>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response: Option<Value>,
}

#[derive(Clone)]
pub struct TapSender {
    tx: mpsc::Sender<TapEvent>,
    stats: Arc<ProxyStats>,
    max_body_bytes: usize,
}

impl TapSender {
    pub fn from_parts(
        tx: mpsc::Sender<TapEvent>,
        stats: Arc<ProxyStats>,
        max_body_bytes: usize,
    ) -> Self {
        Self {
            tx,
            stats,
            max_body_bytes,
        }
    }

    pub fn max_body_bytes(&self) -> usize {
        self.max_body_bytes
    }

    /// Strictly non-blocking enqueue onto the background tap worker queue.
    /// If the queue is full (or closed), drops the event cleanly and increments
    /// `tap_dropped_total` — NEVER stalls or blocks the client stream.
    #[inline]
    pub fn try_emit(&self, event: TapEvent) -> bool {
        match self.tx.try_send(event) {
            Ok(()) => true,
            Err(TrySendError::Full(_)) | Err(TrySendError::Closed(_)) => {
                self.stats.tap_dropped_total.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }
}

pub struct TapWorkerHandle {
    thread: std::thread::JoinHandle<()>,
}

impl TapWorkerHandle {
    pub async fn join(self) {
        let _ = tokio::task::spawn_blocking(move || {
            let _ = self.thread.join();
        })
        .await;
    }
}

pub struct TapPipeline {
    pub sender: Option<TapSender>,
    pub worker: Option<TapWorkerHandle>,
}

impl TapPipeline {
    pub fn start(cfg: &TapConfig, stats: Arc<ProxyStats>) -> Self {
        if cfg.mode == TapMode::Off {
            return Self {
                sender: None,
                worker: None,
            };
        }

        let (tx, rx) = mpsc::channel(cfg.queue_capacity.max(1));
        let sender = TapSender::from_parts(tx, Arc::clone(&stats), cfg.max_body_bytes);
        let cfg_owned = cfg.clone();

        // Dedicated OS thread isolates SSE reassembly, JSON serialization, and disk I/O
        // completely from the Tokio HTTP/1.1 network reactor threads.
        let thread = std::thread::Builder::new()
            .name("loopgate-tap".to_string())
            .spawn(move || {
                run_tap_worker(cfg_owned, rx, stats);
            })
            .expect("failed to spawn loopgate-tap worker thread");

        Self {
            sender: Some(sender),
            worker: Some(TapWorkerHandle { thread }),
        }
    }
}

pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub fn build_trajectory_record(event: TapEvent, parse_sse_async: bool) -> TrajectoryRecord {
    let request = decode_body_value(&event.req_chunks, event.req_content_type.as_deref());
    let mut model = request
        .as_ref()
        .and_then(|v| v.get("model"))
        .and_then(Value::as_str)
        .map(String::from);

    let is_sse = parse_sse_async
        && looks_like_sse(event.resp_content_type.as_deref(), &event.resp_chunks);

    let (response_sse, response) = if is_sse {
        let reassembled = reassemble_sse_chunks(&event.resp_chunks);
        if model.is_none() {
            model = reassembled.model.clone();
        }
        (Some(reassembled), None)
    } else {
        let val = decode_body_value(&event.resp_chunks, event.resp_content_type.as_deref());
        if model.is_none() {
            model = val
                .as_ref()
                .and_then(|v| v.get("model"))
                .and_then(Value::as_str)
                .map(String::from);
        }
        (None, val)
    };

    let upstream_model = model.clone().or_else(|| {
        let u = event.upstream.trim();
        if u.is_empty() {
            None
        } else {
            Some(u.to_string())
        }
    });

    TrajectoryRecord {
        ts_ms: event.ts_ms,
        method: event.method,
        path: event.path,
        query: event.query,
        upstream: event.upstream,
        failover_used: event.failover_used,
        status: event.status,
        ttfb_ms: event.ttfb_ms,
        duration_ms: event.duration_ms,
        req_bytes: event.req_bytes,
        resp_bytes: event.resp_bytes,
        req_truncated: event.req_truncated,
        resp_truncated: event.resp_truncated,
        stream_complete: event.stream_complete,
        model,
        upstream_model,
        request,
        response_sse,
        response,
    }
}

fn decode_body_value(chunks: &[Bytes], content_type: Option<&str>) -> Option<Value> {
    let total_len: usize = chunks.iter().map(|c| c.len()).sum();
    if total_len == 0 {
        return None;
    }
    let mut buf = Vec::with_capacity(total_len);
    for c in chunks {
        buf.extend_from_slice(c);
    }

    let try_json = content_type
        .map(|ct| ct.to_ascii_lowercase().contains("json"))
        .unwrap_or(false)
        || buf
            .iter()
            .copied()
            .find(|b| !b.is_ascii_whitespace())
            .map(|b| b == b'{' || b == b'[')
            .unwrap_or(false);

    if try_json {
        if let Ok(v) = serde_json::from_slice::<Value>(&buf) {
            return Some(v);
        }
    }

    Some(Value::String(String::from_utf8_lossy(&buf).into_owned()))
}

fn run_tap_worker(cfg: TapConfig, mut rx: mpsc::Receiver<TapEvent>, stats: Arc<ProxyStats>) {
    match cfg.mode {
        TapMode::Off => {}
        TapMode::Jsonl => {
            run_jsonl_worker(&cfg, &mut rx, &stats);
        }
        TapMode::UnixDgram => {
            run_unix_dgram_worker(&cfg, &mut rx, &stats);
        }
    }
}

fn run_jsonl_worker(
    cfg: &TapConfig,
    rx: &mut mpsc::Receiver<TapEvent>,
    stats: &Arc<ProxyStats>,
) {
    let spool_path = Path::new(&cfg.spool_path);
    if let Some(parent) = spool_path.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = std::fs::create_dir_all(parent) {
                eprintln!(
                    "[axon-loopgate-tee] tap failed to create parent dir {}: {}",
                    parent.display(),
                    e
                );
                stats.tap_write_errors.fetch_add(1, Ordering::Relaxed);
                while rx.blocking_recv().is_some() {
                    stats.tap_dropped_total.fetch_add(1, Ordering::Relaxed);
                }
                return;
            }
        }
    }

    let file = match OpenOptions::new()
        .create(true)
        .append(true)
        .open(spool_path)
    {
        Ok(f) => f,
        Err(e) => {
            eprintln!(
                "[axon-loopgate-tee] tap failed to open spool {}: {}",
                spool_path.display(),
                e
            );
            stats.tap_write_errors.fetch_add(1, Ordering::Relaxed);
            while rx.blocking_recv().is_some() {
                stats.tap_dropped_total.fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
    };

    let mut writer = BufWriter::with_capacity(64 * 1024, file);
    let mut line_buf = Vec::with_capacity(4096);

    while let Some(first) = rx.blocking_recv() {
        write_jsonl_event(first, cfg.parse_sse_async, &mut writer, &mut line_buf, stats);

        let mut batch = 1usize;
        while batch < 64 {
            match rx.try_recv() {
                Ok(ev) => {
                    write_jsonl_event(ev, cfg.parse_sse_async, &mut writer, &mut line_buf, stats);
                    batch += 1;
                }
                Err(_) => break,
            }
        }

        if let Err(e) = writer.flush() {
            eprintln!("[axon-loopgate-tee] tap flush error: {}", e);
            stats.tap_write_errors.fetch_add(1, Ordering::Relaxed);
        }
    }

    let _ = writer.flush();
}

fn write_jsonl_event(
    event: TapEvent,
    parse_sse_async: bool,
    writer: &mut BufWriter<std::fs::File>,
    line_buf: &mut Vec<u8>,
    stats: &Arc<ProxyStats>,
) {
    // Defense-in-depth: never persist non-POST or non-/v1/* probe traffic into the trajectory spool.
    if event.method != "POST" || !event.path.starts_with("/v1/") {
        return;
    }
    let record = build_trajectory_record(event, parse_sse_async);
    line_buf.clear();
    if let Err(e) = serde_json::to_writer(&mut *line_buf, &record) {
        eprintln!("[axon-loopgate-tee] tap serialize error: {}", e);
        stats.tap_write_errors.fetch_add(1, Ordering::Relaxed);
        return;
    }
    line_buf.push(b'\n');

    if let Err(e) = writer.write_all(line_buf) {
        eprintln!("[axon-loopgate-tee] tap write error: {}", e);
        stats.tap_write_errors.fetch_add(1, Ordering::Relaxed);
    } else {
        let trimmed = line_buf.strip_suffix(b"\n").unwrap_or(line_buf);
        stats.record_merkle_receipt(trimmed);
        stats.tap_emitted_total.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(unix)]
fn run_unix_dgram_worker(
    cfg: &TapConfig,
    rx: &mut mpsc::Receiver<TapEvent>,
    stats: &Arc<ProxyStats>,
) {
    let sock = match std::os::unix::net::UnixDatagram::unbound() {
        Ok(s) => {
            let _ = s.set_nonblocking(true);
            s
        }
        Err(e) => {
            eprintln!("[axon-loopgate-tee] tap unix_dgram bind error: {}", e);
            stats.tap_write_errors.fetch_add(1, Ordering::Relaxed);
            while rx.blocking_recv().is_some() {
                stats.tap_dropped_total.fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
    };

    let target = Path::new(&cfg.unix_dgram_path);
    let mut payload_buf = Vec::with_capacity(4096);

    while let Some(ev) = rx.blocking_recv() {
        let record = build_trajectory_record(ev, cfg.parse_sse_async);
        payload_buf.clear();
        if serde_json::to_writer(&mut payload_buf, &record).is_err() {
            stats.tap_write_errors.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        match sock.send_to(&payload_buf, target) {
            Ok(_) => {
                stats.record_merkle_receipt(&payload_buf);
                stats.tap_emitted_total.fetch_add(1, Ordering::Relaxed);
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                stats.tap_dropped_total.fetch_add(1, Ordering::Relaxed);
            }
            Err(_) => {
                stats.tap_write_errors.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

#[cfg(not(unix))]
fn run_unix_dgram_worker(
    _cfg: &TapConfig,
    rx: &mut mpsc::Receiver<TapEvent>,
    stats: &Arc<ProxyStats>,
) {
    eprintln!("[axon-loopgate-tee] unix_dgram tap mode is only supported on Unix platforms");
    while rx.blocking_recv().is_some() {
        stats.tap_dropped_total.fetch_add(1, Ordering::Relaxed);
    }
}
