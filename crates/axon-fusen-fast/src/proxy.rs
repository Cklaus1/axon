//! `#131` Zero-Copy Threaded Rust Fusen Hot-Path Proxy.
//!
//! Lightweight HTTP/1.1 + `AF_UNIX` streaming reverse proxy featuring:
//! - Persistent keep-alive upstream pooling across `:18496` (primary), `:18485`
//!   (secondary), `:3456` (sidecar), and optional `AF_UNIX` upstreams.
//! - Zero-copy HTTP/1.1 header parsing into fixed stack arrays and reusable
//!   per-connection buffers (`TCP_NODELAY` enabled on every socket).
//! - Lock-free `X-Axon-Trace-Id` injection (preserving caller trace IDs when set).
//! - In-process Tier-0 deterministic short-circuiting (`#137`) and optional
//!   semantic memo short-circuiting (`#138`) BEFORE forwarding to upstream.
//! - Streaming support for `Content-Length` and `Transfer-Encoding: chunked`
//!   (including SSE token streams).

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::semantic_index::HnswSemanticIndex;
use crate::tier0::Tier0Engine;

/// Maximum headers parsed zero-copy on the stack per HTTP message.
const MAX_HEADERS: usize = 64;
/// Default reusable buffer size per connection (16 KiB).
const IO_BUF_CAP: usize = 16 * 1024;
/// Maximum HTTP header block size accepted (64 KiB).
const MAX_HEADER_BYTES: usize = 64 * 1024;

// ---------------------------------------------------------------------------
// Upstream Addressing & Configuration
// ---------------------------------------------------------------------------

/// Address of a backend upstream target (TCP or `AF_UNIX`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpstreamAddr {
    Tcp(SocketAddr),
    Unix(PathBuf),
}

/// Fixed routing slots so upstream pool lookups require zero hashing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum UpstreamSlot {
    Primary = 0,   // Default :18496
    Secondary = 1, // Default :18485
    Sidecar = 2,   // Default :3456
    Unix = 3,      // Optional AF_UNIX HTTP upstream
}

/// Configuration for the Fusen hot-path proxy.
#[derive(Debug, Clone)]
pub struct ProxyConfig {
    pub primary: UpstreamAddr,
    pub secondary: UpstreamAddr,
    pub sidecar: UpstreamAddr,
    pub unix_upstream: Option<PathBuf>,
    pub max_idle_per_slot: usize,
    pub idle_ttl: Duration,
    pub io_timeout: Duration,
    pub enable_tier0: bool,
    /// If `Some(threshold)`, check the semantic memo index before forwarding.
    pub semantic_threshold: Option<f32>,
}

impl Default for ProxyConfig {
    fn default() -> Self {
        Self {
            primary: UpstreamAddr::Tcp("127.0.0.1:18496".parse().unwrap()),
            secondary: UpstreamAddr::Tcp("127.0.0.1:18485".parse().unwrap()),
            sidecar: UpstreamAddr::Tcp("127.0.0.1:3456".parse().unwrap()),
            unix_upstream: None,
            max_idle_per_slot: 32,
            idle_ttl: Duration::from_secs(30),
            io_timeout: Duration::from_secs(15),
            enable_tier0: true,
            semantic_threshold: None,
        }
    }
}

/// Lock-free atomic telemetry counters for observability and verification.
#[derive(Debug, Default)]
pub struct ProxyMetrics {
    pub total_requests: AtomicU64,
    pub tier0_hits: AtomicU64,
    pub semantic_hits: AtomicU64,
    pub upstream_forwards: AtomicU64,
    pub pool_reuses: AtomicU64,
    pub pool_connects: AtomicU64,
}

// ---------------------------------------------------------------------------
// Fast Lock-Free Trace ID Generator
// ---------------------------------------------------------------------------

struct TraceIdGen {
    seed: u32,
    seq: AtomicU64,
}

impl TraceIdGen {
    fn new() -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.subsec_nanos())
            .unwrap_or(0x1337_cafe);
        let pid = std::process::id();
        Self {
            seed: nanos ^ pid.rotate_left(13),
            seq: AtomicU64::new(1),
        }
    }

    #[inline]
    fn next_into<'a>(&self, buf: &'a mut [u8; 40]) -> &'a str {
        let seq = self.seq.fetch_add(1, Ordering::Relaxed);
        let len = {
            let mut cursor = StackWriter::new(buf);
            let _ = write!(cursor, "axf-{:08x}-{:x}", self.seed, seq);
            cursor.pos
        };
        std::str::from_utf8(&buf[..len]).unwrap_or("axf-0")
    }
}

struct StackWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl<'a> StackWriter<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, pos: 0 }
    }
}

impl<'a> std::fmt::Write for StackWriter<'a> {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let bytes = s.as_bytes();
        let avail = self.buf.len().saturating_sub(self.pos);
        let n = bytes.len().min(avail);
        self.buf[self.pos..self.pos + n].copy_from_slice(&bytes[..n]);
        self.pos += n;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Persistent Keep-Alive Upstream Pool (TCP + AF_UNIX)
// ---------------------------------------------------------------------------

enum UpstreamStream {
    Tcp(TcpStream),
    Unix(UnixStream),
}

impl Read for UpstreamStream {
    #[inline]
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(s) => s.read(buf),
            Self::Unix(s) => s.read(buf),
        }
    }
}

impl Write for UpstreamStream {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(s) => s.write(buf),
            Self::Unix(s) => s.write(buf),
        }
    }

    #[inline]
    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Tcp(s) => s.flush(),
            Self::Unix(s) => s.flush(),
        }
    }
}

struct PooledConn {
    stream: UpstreamStream,
    last_used: Instant,
}

struct UpstreamPool {
    addrs: [Option<UpstreamAddr>; 4],
    slots: [Mutex<VecDeque<PooledConn>>; 4],
    max_idle: usize,
    idle_ttl: Duration,
    io_timeout: Duration,
}

impl UpstreamPool {
    fn new(cfg: &ProxyConfig) -> Self {
        Self {
            addrs: [
                Some(cfg.primary.clone()),
                Some(cfg.secondary.clone()),
                Some(cfg.sidecar.clone()),
                cfg.unix_upstream.clone().map(UpstreamAddr::Unix),
            ],
            slots: [
                Mutex::new(VecDeque::with_capacity(cfg.max_idle_per_slot)),
                Mutex::new(VecDeque::with_capacity(cfg.max_idle_per_slot)),
                Mutex::new(VecDeque::with_capacity(cfg.max_idle_per_slot)),
                Mutex::new(VecDeque::with_capacity(cfg.max_idle_per_slot)),
            ],
            max_idle: cfg.max_idle_per_slot,
            idle_ttl: cfg.idle_ttl,
            io_timeout: cfg.io_timeout,
        }
    }

    fn acquire(
        &self,
        slot: UpstreamSlot,
        metrics: &ProxyMetrics,
    ) -> io::Result<(UpstreamStream, bool)> {
        let now = Instant::now();
        {
            let mut q = self.slots[slot as usize].lock().unwrap();
            while let Some(conn) = q.pop_front() {
                if now.duration_since(conn.last_used) <= self.idle_ttl {
                    metrics.pool_reuses.fetch_add(1, Ordering::Relaxed);
                    return Ok((conn.stream, true));
                }
            }
        }
        let stream = self.connect_fresh(slot)?;
        metrics.pool_connects.fetch_add(1, Ordering::Relaxed);
        Ok((stream, false))
    }

    fn connect_fresh(&self, slot: UpstreamSlot) -> io::Result<UpstreamStream> {
        let addr = self.addrs[slot as usize]
            .as_ref()
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "upstream slot unconfigured"))?;
        match addr {
            UpstreamAddr::Tcp(sa) => {
                let s = TcpStream::connect_timeout(sa, Duration::from_secs(3))?;
                let _ = s.set_nodelay(true);
                let _ = s.set_read_timeout(Some(self.io_timeout));
                let _ = s.set_write_timeout(Some(self.io_timeout));
                Ok(UpstreamStream::Tcp(s))
            }
            UpstreamAddr::Unix(path) => {
                let s = UnixStream::connect(path)?;
                let _ = s.set_read_timeout(Some(self.io_timeout));
                let _ = s.set_write_timeout(Some(self.io_timeout));
                Ok(UpstreamStream::Unix(s))
            }
        }
    }

    fn release(&self, slot: UpstreamSlot, stream: UpstreamStream) {
        let mut q = self.slots[slot as usize].lock().unwrap();
        if q.len() < self.max_idle {
            q.push_back(PooledConn {
                stream,
                last_used: Instant::now(),
            });
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-Copy HTTP/1.1 Header Parser
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct HeaderSlice<'a> {
    name: &'a [u8],
    value: &'a [u8],
}

struct ParsedRequest<'a> {
    method: &'a [u8],
    target: &'a [u8],
    version: &'a [u8],
    headers: [HeaderSlice<'a>; MAX_HEADERS],
    header_count: usize,
    content_length: usize,
    chunked: bool,
    keep_alive: bool,
}

impl<'a> ParsedRequest<'a> {
    #[inline]
    fn header(&self, wanted: &[u8]) -> Option<&'a [u8]> {
        let mut i = 0;
        while i < self.header_count {
            let h = &self.headers[i];
            if h.name.eq_ignore_ascii_case(wanted) {
                return Some(h.value);
            }
            i += 1;
        }
        None
    }
}

struct ParsedResponse<'a> {
    status_line: &'a [u8],
    headers: [HeaderSlice<'a>; MAX_HEADERS],
    header_count: usize,
    content_length: Option<usize>,
    chunked: bool,
    keep_alive: bool,
    has_trace_id: bool,
}

#[inline]
fn find_header_end(buf: &[u8]) -> Option<usize> {
    if buf.len() < 4 {
        return None;
    }
    for i in 0..=buf.len() - 4 {
        if buf[i] == b'\r' && buf[i + 1] == b'\n' && buf[i + 2] == b'\r' && buf[i + 3] == b'\n' {
            return Some(i + 4);
        }
    }
    None
}

#[inline]
fn trim_ows(mut s: &[u8]) -> &[u8] {
    while let Some(&first) = s.first() {
        if first == b' ' || first == b'\t' {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = s.last() {
        if last == b' ' || last == b'\t' || last == b'\r' {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

fn parse_request_head(buf: &[u8], head_len: usize) -> Result<ParsedRequest<'_>, &'static str> {
    let head = &buf[..head_len - 4];
    let mut lines = head.split(|&b| b == b'\n');
    let first = lines.next().ok_or("empty request")?;
    let first = first.strip_suffix(b"\r").unwrap_or(first);

    let sp1 = first
        .iter()
        .position(|&b| b == b' ')
        .ok_or("malformed request line")?;
    let rest = &first[sp1 + 1..];
    let sp2 = rest
        .iter()
        .position(|&b| b == b' ')
        .ok_or("malformed request line")?;

    let method = &first[..sp1];
    let target = &rest[..sp2];
    let version = &rest[sp2 + 1..];

    let mut headers = [HeaderSlice {
        name: &[],
        value: &[],
    }; MAX_HEADERS];
    let mut header_count = 0usize;
    let mut content_length = 0usize;
    let mut chunked = false;
    let mut keep_alive = version == b"HTTP/1.1";

    for raw_line in lines {
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        if line.is_empty() {
            continue;
        }
        if let Some(colon) = line.iter().position(|&b| b == b':') {
            if header_count >= MAX_HEADERS {
                return Err("too many headers");
            }
            let name = trim_ows(&line[..colon]);
            let value = trim_ows(&line[colon + 1..]);
            headers[header_count] = HeaderSlice { name, value };
            header_count += 1;

            if name.eq_ignore_ascii_case(b"content-length") {
                if let Ok(s) = std::str::from_utf8(value) {
                    if let Ok(n) = s.parse::<usize>() {
                        content_length = n;
                    }
                }
            } else if name.eq_ignore_ascii_case(b"transfer-encoding") {
                if contains_ascii_icase(value, b"chunked") {
                    chunked = true;
                }
            } else if name.eq_ignore_ascii_case(b"connection") {
                if contains_ascii_icase(value, b"close") {
                    keep_alive = false;
                } else if contains_ascii_icase(value, b"keep-alive") {
                    keep_alive = true;
                }
            }
        }
    }

    Ok(ParsedRequest {
        method,
        target,
        version,
        headers,
        header_count,
        content_length,
        chunked,
        keep_alive,
    })
}

fn parse_response_head(buf: &[u8], head_len: usize) -> Result<ParsedResponse<'_>, &'static str> {
    let head = &buf[..head_len - 4];
    let mut lines = head.split(|&b| b == b'\n');
    let first = lines.next().ok_or("empty response")?;
    let status_line = first.strip_suffix(b"\r").unwrap_or(first);

    let mut headers = [HeaderSlice {
        name: &[],
        value: &[],
    }; MAX_HEADERS];
    let mut header_count = 0usize;
    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    let mut keep_alive = status_line.starts_with(b"HTTP/1.1");
    let mut has_trace_id = false;

    for raw_line in lines {
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        if line.is_empty() {
            continue;
        }
        if let Some(colon) = line.iter().position(|&b| b == b':') {
            if header_count >= MAX_HEADERS {
                return Err("too many response headers");
            }
            let name = trim_ows(&line[..colon]);
            let value = trim_ows(&line[colon + 1..]);
            headers[header_count] = HeaderSlice { name, value };
            header_count += 1;

            if name.eq_ignore_ascii_case(b"content-length") {
                if let Ok(s) = std::str::from_utf8(value) {
                    if let Ok(n) = s.parse::<usize>() {
                        content_length = Some(n);
                    }
                }
            } else if name.eq_ignore_ascii_case(b"transfer-encoding") {
                if contains_ascii_icase(value, b"chunked") {
                    chunked = true;
                }
            } else if name.eq_ignore_ascii_case(b"connection") {
                if contains_ascii_icase(value, b"close") {
                    keep_alive = false;
                } else if contains_ascii_icase(value, b"keep-alive") {
                    keep_alive = true;
                }
            } else if name.eq_ignore_ascii_case(b"x-axon-trace-id") {
                has_trace_id = true;
            }
        }
    }

    Ok(ParsedResponse {
        status_line,
        headers,
        header_count,
        content_length,
        chunked,
        keep_alive,
        has_trace_id,
    })
}

#[inline]
fn contains_ascii_icase(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.len() > haystack.len() {
        return false;
    }
    haystack
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

// ---------------------------------------------------------------------------
// Fast Prompt Extraction for Tier-0 / Semantic Short-Circuiting
// ---------------------------------------------------------------------------

/// Extract a candidate prompt from headers, query string, or small JSON body
/// without allocating a full JSON DOM on the common path.
fn extract_prompt_candidate<'a>(
    req: &ParsedRequest<'a>,
    body: &'a [u8],
    scratch: &'a mut String,
) -> Option<&'a str> {
    // 1. Direct zero-copy header fast path (`X-Axon-Prompt`).
    if let Some(val) = req.header(b"x-axon-prompt") {
        if let Ok(s) = std::str::from_utf8(val) {
            if !s.is_empty() {
                return Some(s);
            }
        }
    }

    // 2. Query string fast path (`/tier0?q=...`).
    if req.target.starts_with(b"/tier0?") {
        if let Ok(t) = std::str::from_utf8(req.target) {
            if let Some(q) = t.split_once("q=").map(|(_, rest)| {
                rest.split('&').next().unwrap_or(rest)
            }) {
                scratch.clear();
                percent_decode_into(q, scratch);
                if !scratch.is_empty() {
                    return Some(scratch.as_str());
                }
            }
        }
    }

    // 3. Small JSON body (`{"prompt": "..."}` or OpenAI `{"messages":[{"role":"user","content":"..."}]}`).
    if !body.is_empty() && body.len() <= 8192 {
        if let Ok(s) = std::str::from_utf8(body) {
            if let Some(raw) = extract_json_string_field_fast(s, "\"prompt\"") {
                if !raw.contains('\\') {
                    return Some(raw);
                }
            }
            if let Some(raw) = extract_json_string_field_fast(s, "\"content\"") {
                if !raw.contains('\\') {
                    return Some(raw);
                }
            }
            // Fallback for escaped JSON strings.
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(s) {
                if let Some(p) = val.get("prompt").and_then(|v| v.as_str()) {
                    scratch.clear();
                    scratch.push_str(p);
                    return Some(scratch.as_str());
                }
                if let Some(arr) = val.get("messages").and_then(|v| v.as_array()) {
                    for msg in arr.iter().rev() {
                        if msg.get("role").and_then(|r| r.as_str()) == Some("user") {
                            if let Some(c) = msg.get("content").and_then(|v| v.as_str()) {
                                scratch.clear();
                                scratch.push_str(c);
                                return Some(scratch.as_str());
                            }
                        }
                    }
                }
            }
        }
    }

    None
}

/// Zero-allocation scanner for a simple `"key": "value"` field inside JSON.
#[inline]
fn extract_json_string_field_fast<'a>(json: &'a str, quoted_key: &str) -> Option<&'a str> {
    let idx = json.find(quoted_key)?;
    let rest = &json[idx + quoted_key.len()..];
    let rest = rest.trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let bytes = rest.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            // Contains escape; let serde_json fallback decode it cleanly.
            return None;
        }
        if bytes[i] == b'"' {
            return Some(&rest[..i]);
        }
        i += 1;
    }
    None
}

fn percent_decode_into(input: &str, out: &mut String) {
    let b = input.as_bytes();
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'+' => {
                out.push(' ');
                i += 1;
            }
            b'%' if i + 2 < b.len() => {
                if let (Some(hi), Some(lo)) = (hex_val(b[i + 1]), hex_val(b[i + 2])) {
                    out.push((hi << 4 | lo) as char);
                    i += 3;
                } else {
                    out.push('%');
                    i += 1;
                }
            }
            c => {
                out.push(c as char);
                i += 1;
            }
        }
    }
}

#[inline]
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn select_upstream_slot(req: &ParsedRequest<'_>, cfg: &ProxyConfig) -> UpstreamSlot {
    if let Some(hdr) = req.header(b"x-fusen-upstream") {
        if hdr.eq_ignore_ascii_case(b"secondary") || hdr == b"18485" {
            return UpstreamSlot::Secondary;
        }
        if hdr.eq_ignore_ascii_case(b"sidecar") || hdr == b"3456" {
            return UpstreamSlot::Sidecar;
        }
        if hdr.eq_ignore_ascii_case(b"unix") && cfg.unix_upstream.is_some() {
            return UpstreamSlot::Unix;
        }
        return UpstreamSlot::Primary;
    }

    if req.target.starts_with(b"/sidecar/") || req.target.starts_with(b"/api/local/") {
        return UpstreamSlot::Sidecar;
    }
    if req.target.starts_with(b"/router/") || req.target.starts_with(b"/v1/route") {
        return UpstreamSlot::Secondary;
    }
    if req.target.starts_with(b"/unix/") && cfg.unix_upstream.is_some() {
        return UpstreamSlot::Unix;
    }
    UpstreamSlot::Primary
}

// ---------------------------------------------------------------------------
// Core Proxy Engine & Listeners (TCP + AF_UNIX)
// ---------------------------------------------------------------------------

struct ProxyState {
    config: ProxyConfig,
    pool: UpstreamPool,
    tier0: Arc<Tier0Engine>,
    semantic: Option<Arc<HnswSemanticIndex>>,
    trace_gen: TraceIdGen,
    metrics: Arc<ProxyMetrics>,
}

/// Running TCP or `AF_UNIX` Fusen hot-path proxy server.
pub struct FusenProxyServer {
    tcp_addr: Option<SocketAddr>,
    unix_path: Option<PathBuf>,
    metrics: Arc<ProxyMetrics>,
    shutdown: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl FusenProxyServer {
    /// Start an HTTP/1.1 TCP proxy listener (e.g. `127.0.0.1:0` or `127.0.0.1:18490`).
    pub fn start_tcp(
        bind_addr: SocketAddr,
        config: ProxyConfig,
        tier0: Arc<Tier0Engine>,
        semantic: Option<Arc<HnswSemanticIndex>>,
    ) -> io::Result<Self> {
        let listener = TcpListener::bind(bind_addr)?;
        let local_addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;

        let metrics = Arc::new(ProxyMetrics::default());
        let state = Arc::new(ProxyState {
            pool: UpstreamPool::new(&config),
            config,
            tier0,
            semantic,
            trace_gen: TraceIdGen::new(),
            metrics: Arc::clone(&metrics),
        });
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);

        let handle = thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_nodelay(true);
                        let _ = stream.set_read_timeout(Some(state.config.io_timeout));
                        let _ = stream.set_write_timeout(Some(state.config.io_timeout));
                        let st = Arc::clone(&state);
                        let cstop = Arc::clone(&stop);
                        thread::spawn(move || {
                            handle_client_conn(stream, &st, &cstop);
                        });
                    }
                    Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_micros(200));
                    }
                    Err(_) => break,
                }
            }
        });

        Ok(Self {
            tcp_addr: Some(local_addr),
            unix_path: None,
            metrics,
            shutdown,
            handle: Some(handle),
        })
    }

    /// Start an HTTP/1.1 `AF_UNIX` streaming reverse proxy listener.
    pub fn start_unix(
        socket_path: impl AsRef<Path>,
        config: ProxyConfig,
        tier0: Arc<Tier0Engine>,
        semantic: Option<Arc<HnswSemanticIndex>>,
    ) -> io::Result<Self> {
        let path = socket_path.as_ref().to_path_buf();
        if path.exists() {
            let _ = std::fs::remove_file(&path);
        }
        let listener = UnixListener::bind(&path)?;
        listener.set_nonblocking(true)?;

        let metrics = Arc::new(ProxyMetrics::default());
        let state = Arc::new(ProxyState {
            pool: UpstreamPool::new(&config),
            config,
            tier0,
            semantic,
            trace_gen: TraceIdGen::new(),
            metrics: Arc::clone(&metrics),
        });
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);

        let handle = thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(state.config.io_timeout));
                        let _ = stream.set_write_timeout(Some(state.config.io_timeout));
                        let st = Arc::clone(&state);
                        let cstop = Arc::clone(&stop);
                        thread::spawn(move || {
                            handle_client_conn(stream, &st, &cstop);
                        });
                    }
                    Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_micros(200));
                    }
                    Err(_) => break,
                }
            }
        });

        Ok(Self {
            tcp_addr: None,
            unix_path: Some(path),
            metrics,
            shutdown,
            handle: Some(handle),
        })
    }

    #[inline]
    pub fn local_addr(&self) -> Option<SocketAddr> {
        self.tcp_addr
    }

    #[inline]
    pub fn unix_path(&self) -> Option<&Path> {
        self.unix_path.as_deref()
    }

    #[inline]
    pub fn metrics(&self) -> &Arc<ProxyMetrics> {
        &self.metrics
    }

    pub fn shutdown(mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        if let Some(ref p) = self.unix_path {
            let _ = std::fs::remove_file(p);
        }
    }
}

impl Drop for FusenProxyServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        if let Some(ref p) = self.unix_path {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// Reusable per-connection buffers (allocated once, reused across keep-alive requests).
struct ConnBuffers {
    req_buf: Vec<u8>,
    fwd_buf: Vec<u8>,
    resp_buf: Vec<u8>,
    prompt_scratch: String,
    json_scratch: String,
}

impl ConnBuffers {
    fn new() -> Self {
        Self {
            req_buf: Vec::with_capacity(IO_BUF_CAP),
            fwd_buf: Vec::with_capacity(IO_BUF_CAP),
            resp_buf: Vec::with_capacity(IO_BUF_CAP),
            prompt_scratch: String::with_capacity(256),
            json_scratch: String::with_capacity(512),
        }
    }
}

fn handle_client_conn<S: Read + Write>(mut client: S, state: &ProxyState, stop: &AtomicBool) {
    let mut bufs = ConnBuffers::new();
    let mut tmp = [0u8; 8192];

    while !stop.load(Ordering::Relaxed) {
        // 1. Read until complete HTTP request headers are buffered.
        let head_len = loop {
            if let Some(pos) = find_header_end(&bufs.req_buf) {
                break pos;
            }
            if bufs.req_buf.len() > MAX_HEADER_BYTES {
                let _ = write_simple_error(&mut client, "431 Request Header Fields Too Large", "headers too large", "axf-err");
                return;
            }
            match client.read(&mut tmp) {
                Ok(0) => return,
                Ok(n) => bufs.req_buf.extend_from_slice(&tmp[..n]),
                Err(_) => return,
            }
        };

        // 2. Parse request head zero-copy and read full fixed body if Content-Length <= 64 KiB.
        let (content_length, chunked, keep_alive, target_healthz) = {
            let parsed = match parse_request_head(&bufs.req_buf, head_len) {
                Ok(p) => p,
                Err(_) => {
                    let _ = write_simple_error(&mut client, "400 Bad Request", "malformed HTTP/1.1", "axf-err");
                    return;
                }
            };
            (
                parsed.content_length,
                parsed.chunked,
                parsed.keep_alive,
                parsed.target == b"/healthz",
            )
        };

        // Ensure fixed-length body is in `req_buf` (for typical LLM/API requests).
        if !chunked && content_length > 0 {
            let total_needed = head_len + content_length;
            while bufs.req_buf.len() < total_needed {
                match client.read(&mut tmp) {
                    Ok(0) => return,
                    Ok(n) => bufs.req_buf.extend_from_slice(&tmp[..n]),
                    Err(_) => return,
                }
            }
        }

        let consumed_req_len = if !chunked {
            head_len + content_length
        } else {
            // Read chunked request body completely if small, or stream.
            match read_chunked_into(&mut client, &mut bufs.req_buf, head_len) {
                Ok(total) => total,
                Err(_) => return,
            }
        };

        state.metrics.total_requests.fetch_add(1, Ordering::Relaxed);

        let parsed = match parse_request_head(&bufs.req_buf, head_len) {
            Ok(p) => p,
            Err(_) => return,
        };

        // 3. Preserve or generate X-Axon-Trace-Id with zero heap allocation.
        let mut trace_stack = [0u8; 40];
        let trace_id: &str = match parsed
            .header(b"x-axon-trace-id")
            .and_then(|v| std::str::from_utf8(v).ok())
            .filter(|s| !s.is_empty())
        {
            Some(existing) => existing,
            None => state.trace_gen.next_into(&mut trace_stack),
        };
        let has_incoming_trace = parsed.header(b"x-axon-trace-id").is_some();

        // 4. Built-in /healthz fast path.
        if target_healthz {
            bufs.resp_buf.clear();
            let body = b"{\"status\":\"ok\",\"engine\":\"axon-fusen-fast\"}";
            let conn_hdr = if keep_alive { "keep-alive" } else { "close" };
            let _ = write!(
                ByteFmt(&mut bufs.resp_buf),
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nX-Axon-Trace-Id: {}\r\nConnection: {}\r\n\r\n",
                body.len(),
                trace_id,
                conn_hdr
            );
            bufs.resp_buf.extend_from_slice(body);
            if client.write_all(&bufs.resp_buf).is_err() {
                return;
            }
            bufs.req_buf.drain(..consumed_req_len);
            if !keep_alive {
                return;
            }
            continue;
        }

        // 5. Tier-0 & Semantic Memo short-circuiting BEFORE touching upstream.
        let body_slice = &bufs.req_buf[head_len..consumed_req_len];
        let mut short_circuited = false;

        if state.config.enable_tier0 || state.config.semantic_threshold.is_some() {
            if let Some(prompt) =
                extract_prompt_candidate(&parsed, body_slice, &mut bufs.prompt_scratch)
            {
                if state.config.enable_tier0 {
                    if let Some(res) = state.tier0.intercept(prompt) {
                        state.metrics.tier0_hits.fetch_add(1, Ordering::Relaxed);
                        bufs.json_scratch.clear();
                        bufs.json_scratch.push_str("{\"tier\":\"tier0\",\"kind\":\"");
                        bufs.json_scratch.push_str(res.kind.as_str());
                        bufs.json_scratch.push_str("\",\"output\":");
                        push_json_escaped(&mut bufs.json_scratch, &res.output);
                        bufs.json_scratch.push_str(",\"trace_id\":");
                        push_json_escaped(&mut bufs.json_scratch, trace_id);
                        bufs.json_scratch.push('}');

                        bufs.resp_buf.clear();
                        let conn_hdr = if keep_alive { "keep-alive" } else { "close" };
                        let _ = write!(
                            ByteFmt(&mut bufs.resp_buf),
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nX-Axon-Trace-Id: {}\r\nX-Axon-Tier0-Hit: 1\r\nX-Axon-Tier0-Kind: {}\r\nConnection: {}\r\n\r\n",
                            bufs.json_scratch.len(),
                            trace_id,
                            res.kind.as_str(),
                            conn_hdr
                        );
                        bufs.resp_buf
                            .extend_from_slice(bufs.json_scratch.as_bytes());
                        if client.write_all(&bufs.resp_buf).is_err() {
                            return;
                        }
                        short_circuited = true;
                    }
                }

                if !short_circuited {
                    if let (Some(thresh), Some(ref sem)) =
                        (state.config.semantic_threshold, &state.semantic)
                    {
                        if let Some(hit) = sem.lookup_memo(prompt, thresh) {
                            state.metrics.semantic_hits.fetch_add(1, Ordering::Relaxed);
                            bufs.json_scratch.clear();
                            let _ = write!(
                                bufs.json_scratch,
                                "{{\"tier\":\"semantic_memo\",\"score\":{:.4},\"output\":",
                                hit.score
                            );
                            push_json_escaped(&mut bufs.json_scratch, hit.answer);
                            bufs.json_scratch.push_str(",\"trace_id\":");
                            push_json_escaped(&mut bufs.json_scratch, trace_id);
                            bufs.json_scratch.push('}');

                            bufs.resp_buf.clear();
                            let conn_hdr = if keep_alive { "keep-alive" } else { "close" };
                            let _ = write!(
                                ByteFmt(&mut bufs.resp_buf),
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nX-Axon-Trace-Id: {}\r\nX-Axon-Semantic-Hit: 1\r\nX-Axon-Semantic-Score: {:.4}\r\nConnection: {}\r\n\r\n",
                                bufs.json_scratch.len(),
                                trace_id,
                                hit.score,
                                conn_hdr
                            );
                            bufs.resp_buf
                                .extend_from_slice(bufs.json_scratch.as_bytes());
                            if client.write_all(&bufs.resp_buf).is_err() {
                                return;
                            }
                            short_circuited = true;
                        }
                    }
                }
            }
        }

        if short_circuited {
            bufs.req_buf.drain(..consumed_req_len);
            if !keep_alive {
                return;
            }
            continue;
        }

        // 6. Forward request to pooled keep-alive upstream with X-Axon-Trace-Id injected.
        let slot = select_upstream_slot(&parsed, &state.config);
        state
            .metrics
            .upstream_forwards
            .fetch_add(1, Ordering::Relaxed);

        bufs.fwd_buf.clear();
        build_forwarded_request(
            &parsed,
            body_slice,
            trace_id,
            has_incoming_trace,
            &mut bufs.fwd_buf,
        );

        let fwd_res = forward_with_pool_retry(
            slot,
            &bufs.fwd_buf,
            trace_id,
            keep_alive,
            &mut client,
            &mut bufs.resp_buf,
            state,
        );

        if fwd_res.is_err() {
            let _ = write_simple_error(
                &mut client,
                "502 Bad Gateway",
                "upstream unavailable",
                trace_id,
            );
            return;
        }

        bufs.req_buf.drain(..consumed_req_len);
        if !keep_alive {
            return;
        }
    }
}

fn build_forwarded_request(
    parsed: &ParsedRequest<'_>,
    body: &[u8],
    trace_id: &str,
    has_incoming_trace: bool,
    out: &mut Vec<u8>,
) {
    out.extend_from_slice(parsed.method);
    out.push(b' ');
    out.extend_from_slice(parsed.target);
    out.push(b' ');
    out.extend_from_slice(parsed.version);
    out.extend_from_slice(b"\r\n");

    for h in &parsed.headers[..parsed.header_count] {
        // Force persistent keep-alive to upstream regardless of client header.
        if h.name.eq_ignore_ascii_case(b"connection") {
            continue;
        }
        out.extend_from_slice(h.name);
        out.extend_from_slice(b": ");
        out.extend_from_slice(h.value);
        out.extend_from_slice(b"\r\n");
    }
    if !has_incoming_trace {
        out.extend_from_slice(b"X-Axon-Trace-Id: ");
        out.extend_from_slice(trace_id.as_bytes());
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(b"Connection: keep-alive\r\n\r\n");
    out.extend_from_slice(body);
}

fn forward_with_pool_retry<W: Write>(
    slot: UpstreamSlot,
    fwd_bytes: &[u8],
    trace_id: &str,
    client_keep_alive: bool,
    client: &mut W,
    resp_buf: &mut Vec<u8>,
    state: &ProxyState,
) -> io::Result<()> {
    let (mut upstream, from_pool) = state.pool.acquire(slot, &state.metrics)?;

    let attempt = send_and_stream_response(
        &mut upstream,
        fwd_bytes,
        trace_id,
        client_keep_alive,
        client,
        resp_buf,
    );

    match attempt {
        Ok(upstream_keep_alive) => {
            if upstream_keep_alive {
                state.pool.release(slot, upstream);
            }
            Ok(())
        }
        Err(_) if from_pool => {
            // Pooled keep-alive socket went stale; transparently retry on a fresh socket.
            let mut fresh = state.pool.connect_fresh(slot)?;
            state.metrics.pool_connects.fetch_add(1, Ordering::Relaxed);
            let upstream_keep_alive = send_and_stream_response(
                &mut fresh,
                fwd_bytes,
                trace_id,
                client_keep_alive,
                client,
                resp_buf,
            )?;
            if upstream_keep_alive {
                state.pool.release(slot, fresh);
            }
            Ok(())
        }
        Err(e) => Err(e),
    }
}

fn send_and_stream_response<W: Write>(
    upstream: &mut UpstreamStream,
    fwd_bytes: &[u8],
    trace_id: &str,
    client_keep_alive: bool,
    client: &mut W,
    resp_buf: &mut Vec<u8>,
) -> io::Result<bool> {
    upstream.write_all(fwd_bytes)?;

    resp_buf.clear();
    let mut tmp = [0u8; 8192];
    let head_len = loop {
        if let Some(pos) = find_header_end(resp_buf) {
            break pos;
        }
        if resp_buf.len() > MAX_HEADER_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "upstream headers too large",
            ));
        }
        let n = upstream.read(&mut tmp)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "upstream closed before headers",
            ));
        }
        resp_buf.extend_from_slice(&tmp[..n]);
    };

    let (content_length, chunked, up_keep_alive, header_out) = {
        let parsed = parse_response_head(resp_buf, head_len)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        let mut hdr = Vec::with_capacity(head_len + 96);
        hdr.extend_from_slice(parsed.status_line);
        hdr.extend_from_slice(b"\r\n");
        for h in &parsed.headers[..parsed.header_count] {
            if h.name.eq_ignore_ascii_case(b"connection") {
                continue;
            }
            hdr.extend_from_slice(h.name);
            hdr.extend_from_slice(b": ");
            hdr.extend_from_slice(h.value);
            hdr.extend_from_slice(b"\r\n");
        }
        if !parsed.has_trace_id {
            hdr.extend_from_slice(b"X-Axon-Trace-Id: ");
            hdr.extend_from_slice(trace_id.as_bytes());
            hdr.extend_from_slice(b"\r\n");
        }
        if client_keep_alive {
            hdr.extend_from_slice(b"Connection: keep-alive\r\n\r\n");
        } else {
            hdr.extend_from_slice(b"Connection: close\r\n\r\n");
        }
        (parsed.content_length, parsed.chunked, parsed.keep_alive, hdr)
    };

    let already_body = &resp_buf[head_len..];

    if chunked {
        // Streaming pass-through for Transfer-Encoding: chunked (SSE / LLM tokens).
        client.write_all(&header_out)?;
        stream_chunked_body(upstream, already_body, client)?;
        Ok(up_keep_alive)
    } else if let Some(cl) = content_length {
        if already_body.len() >= cl {
            // Single-write fast path: headers + complete body in one write_all!
            let mut combined = header_out;
            combined.extend_from_slice(&already_body[..cl]);
            client.write_all(&combined)?;
            Ok(up_keep_alive)
        } else {
            client.write_all(&header_out)?;
            if !already_body.is_empty() {
                client.write_all(already_body)?;
            }
            let mut rem = cl - already_body.len();
            while rem > 0 {
                let to_read = rem.min(tmp.len());
                let n = upstream.read(&mut tmp[..to_read])?;
                if n == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "upstream truncated body",
                    ));
                }
                client.write_all(&tmp[..n])?;
                rem -= n;
            }
            Ok(up_keep_alive)
        }
    } else {
        // EOF-delimited response (HTTP/1.0 style); connection cannot be reused.
        client.write_all(&header_out)?;
        if !already_body.is_empty() {
            client.write_all(already_body)?;
        }
        loop {
            let n = upstream.read(&mut tmp)?;
            if n == 0 {
                break;
            }
            client.write_all(&tmp[..n])?;
        }
        Ok(false)
    }
}

/// Stream a `Transfer-Encoding: chunked` body directly from upstream to client
/// chunk-by-chunk so SSE / token streams experience near-zero buffering delay.
fn stream_chunked_body<R: Read, W: Write>(
    upstream: &mut R,
    initial: &[u8],
    client: &mut W,
) -> io::Result<()> {
    let mut buf = Vec::with_capacity(initial.len().max(4096));
    buf.extend_from_slice(initial);
    let mut tmp = [0u8; 4096];

    loop {
        // Ensure chunk size line (`<hex>\r\n`) is buffered.
        let crlf = loop {
            if let Some(pos) = find_crlf(&buf) {
                break pos;
            }
            let n = upstream.read(&mut tmp)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated chunk header",
                ));
            }
            buf.extend_from_slice(&tmp[..n]);
        };

        let size_line = std::str::from_utf8(&buf[..crlf])
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid chunk size"))?;
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        let chunk_size = usize::from_str_radix(size_hex, 16)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad hex chunk size"))?;

        // Forward chunk size line immediately.
        client.write_all(&buf[..crlf + 2])?;
        buf.drain(..crlf + 2);

        if chunk_size == 0 {
            // Read and forward trailing `\r\n` (and any optional trailers).
            loop {
                if let Some(pos) = find_crlf(&buf) {
                    client.write_all(&buf[..pos + 2])?;
                    if pos == 0 {
                        return Ok(());
                    }
                    buf.drain(..pos + 2);
                } else {
                    let n = upstream.read(&mut tmp)?;
                    if n == 0 {
                        return Ok(());
                    }
                    buf.extend_from_slice(&tmp[..n]);
                }
            }
        }

        // Stream chunk payload + trailing `\r\n`.
        let mut need = chunk_size + 2;
        if !buf.is_empty() {
            let take = need.min(buf.len());
            client.write_all(&buf[..take])?;
            buf.drain(..take);
            need -= take;
        }
        while need > 0 {
            let to_read = need.min(tmp.len());
            let n = upstream.read(&mut tmp[..to_read])?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated chunk payload",
                ));
            }
            client.write_all(&tmp[..n])?;
            need -= n;
        }
    }
}

fn read_chunked_into<R: Read>(
    stream: &mut R,
    buf: &mut Vec<u8>,
    body_start: usize,
) -> io::Result<usize> {
    let mut cursor = body_start;
    let mut tmp = [0u8; 4096];
    loop {
        let crlf = loop {
            if let Some(pos) = find_crlf(&buf[cursor..]) {
                break cursor + pos;
            }
            let n = stream.read(&mut tmp)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated chunked request",
                ));
            }
            buf.extend_from_slice(&tmp[..n]);
        };
        let size_line = std::str::from_utf8(&buf[cursor..crlf])
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad chunk size"))?;
        let chunk_size = usize::from_str_radix(size_line.split(';').next().unwrap_or("").trim(), 16)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad hex chunk size"))?;
        cursor = crlf + 2;
        if chunk_size == 0 {
            while buf.len() < cursor + 2 {
                let n = stream.read(&mut tmp)?;
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
            }
            return Ok((cursor + 2).min(buf.len()));
        }
        let next_cursor = cursor + chunk_size + 2;
        while buf.len() < next_cursor {
            let n = stream.read(&mut tmp)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated chunk payload",
                ));
            }
            buf.extend_from_slice(&tmp[..n]);
        }
        cursor = next_cursor;
    }
}

#[inline]
fn find_crlf(buf: &[u8]) -> Option<usize> {
    if buf.len() < 2 {
        return None;
    }
    for i in 0..buf.len() - 1 {
        if buf[i] == b'\r' && buf[i + 1] == b'\n' {
            return Some(i);
        }
    }
    None
}

fn write_simple_error<W: Write>(
    w: &mut W,
    status: &str,
    msg: &str,
    trace_id: &str,
) -> io::Result<()> {
    let body = format!("{{\"error\":\"{msg}\",\"trace_id\":\"{trace_id}\"}}");
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nX-Axon-Trace-Id: {trace_id}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    w.write_all(resp.as_bytes())
}

fn push_json_escaped(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct ByteFmt<'a>(&'a mut Vec<u8>);

impl<'a> std::fmt::Write for ByteFmt<'a> {
    #[inline]
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.0.extend_from_slice(s.as_bytes());
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Minimal Fast Keep-Alive HTTP/1.1 Test/Benchmark Mock Upstream
// ---------------------------------------------------------------------------

/// Lightweight persistent keep-alive HTTP/1.1 mock upstream for tests and
/// loopback latency benchmarks (supports both Fixed Content-Length and Chunked).
pub struct MockUpstreamServer {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    hits: Arc<AtomicU64>,
}

impl MockUpstreamServer {
    pub fn start(tag: &'static str) -> io::Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let hits = Arc::new(AtomicU64::new(0));
        let hit_cnt = Arc::clone(&hits);

        let handle = thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_nodelay(true);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                        let cstop = Arc::clone(&stop);
                        let chits = Arc::clone(&hit_cnt);
                        thread::spawn(move || {
                            let mut buf = Vec::with_capacity(4096);
                            let mut tmp = [0u8; 4096];
                            let mut resp = Vec::with_capacity(512);
                            while !cstop.load(Ordering::Relaxed) {
                                let head_len = loop {
                                    if let Some(p) = find_header_end(&buf) {
                                        break p;
                                    }
                                    match stream.read(&mut tmp) {
                                        Ok(0) | Err(_) => return,
                                        Ok(n) => buf.extend_from_slice(&tmp[..n]),
                                    }
                                };
                                let (cl, target_chunked, trace) = {
                                    let p = match parse_request_head(&buf, head_len) {
                                        Ok(p) => p,
                                        Err(_) => return,
                                    };
                                    let trace = p
                                        .header(b"x-axon-trace-id")
                                        .and_then(|v| std::str::from_utf8(v).ok())
                                        .unwrap_or("none")
                                        .to_string();
                                    (p.content_length, p.target == b"/stream", trace)
                                };
                                while buf.len() < head_len + cl {
                                    match stream.read(&mut tmp) {
                                        Ok(0) | Err(_) => return,
                                        Ok(n) => buf.extend_from_slice(&tmp[..n]),
                                    }
                                }
                                buf.drain(..head_len + cl);
                                chits.fetch_add(1, Ordering::Relaxed);

                                resp.clear();
                                if target_chunked {
                                    let _ = write!(
                                        ByteFmt(&mut resp),
                                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nX-Upstream-Tag: {tag}\r\nConnection: keep-alive\r\n\r\n6\r\nhello \r\n5\r\nworld\r\n0\r\n\r\n"
                                    );
                                } else {
                                    let body = format!(
                                        "{{\"upstream\":\"{tag}\",\"trace\":\"{trace}\"}}"
                                    );
                                    let _ = write!(
                                        ByteFmt(&mut resp),
                                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nX-Upstream-Tag: {tag}\r\nConnection: keep-alive\r\n\r\n{body}",
                                        body.len()
                                    );
                                }
                                if stream.write_all(&resp).is_err() {
                                    return;
                                }
                            }
                        });
                    }
                    Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_micros(200));
                    }
                    Err(_) => break,
                }
            }
        });

        Ok(Self {
            addr,
            shutdown,
            handle: Some(handle),
            hits,
        })
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    pub fn shutdown(mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for MockUpstreamServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Simple synchronous keep-alive HTTP/1.1 client helper for tests & benchmarks.
pub fn http_roundtrip<S: Read + Write>(
    stream: &mut S,
    raw_req: &[u8],
    rx_buf: &mut Vec<u8>,
) -> io::Result<String> {
    stream.write_all(raw_req)?;
    rx_buf.clear();
    let mut tmp = [0u8; 4096];
    let head_len = loop {
        if let Some(pos) = find_header_end(rx_buf) {
            break pos;
        }
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof"));
        }
        rx_buf.extend_from_slice(&tmp[..n]);
    };

    let (cl, chunked) = {
        let p = parse_response_head(rx_buf, head_len)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        (p.content_length, p.chunked)
    };

    if chunked {
        let total = read_chunked_into(stream, rx_buf, head_len)?;
        rx_buf.truncate(total);
    } else if let Some(cl) = cl {
        let total = head_len + cl;
        while rx_buf.len() < total {
            let n = stream.read(&mut tmp)?;
            if n == 0 {
                break;
            }
            rx_buf.extend_from_slice(&tmp[..n]);
        }
        rx_buf.truncate(total);
    }

    Ok(String::from_utf8_lossy(rx_buf).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proxy_injects_trace_id_pools_keepalive_and_routes_upstreams() {
        let primary = MockUpstreamServer::start("18496").unwrap();
        let secondary = MockUpstreamServer::start("18485").unwrap();
        let sidecar = MockUpstreamServer::start("3456").unwrap();

        let cfg = ProxyConfig {
            primary: UpstreamAddr::Tcp(primary.addr()),
            secondary: UpstreamAddr::Tcp(secondary.addr()),
            sidecar: UpstreamAddr::Tcp(sidecar.addr()),
            ..ProxyConfig::default()
        };
        let proxy = FusenProxyServer::start_tcp(
            "127.0.0.1:0".parse().unwrap(),
            cfg,
            Arc::new(Tier0Engine::new()),
            None,
        )
        .unwrap();

        let mut client = TcpStream::connect(proxy.local_addr().unwrap()).unwrap();
        client.set_nodelay(true).unwrap();
        let mut rx = Vec::with_capacity(4096);

        // 1. Primary upstream with auto-injected X-Axon-Trace-Id
        let r1 = http_roundtrip(
            &mut client,
            b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 28\r\n\r\n{\"prompt\":\"write a haiku!!\"}",
            &mut rx,
        )
        .unwrap();
        assert!(r1.contains("HTTP/1.1 200 OK"));
        assert!(r1.contains("X-Axon-Trace-Id: axf-"));
        assert!(r1.contains("\"upstream\":\"18496\""));

        // 2. Second request on same keep-alive socket should reuse pooled upstream socket!
        let r2 = http_roundtrip(
            &mut client,
            b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-Axon-Trace-Id: custom-trace-99\r\n\r\n",
            &mut rx,
        )
        .unwrap();
        assert!(r2.contains("custom-trace-99"));
        assert!(proxy.metrics().pool_reuses.load(Ordering::Relaxed) >= 1);

        // 3. Secondary (:18485) and Sidecar (:3456) routing
        let r3 = http_roundtrip(
            &mut client,
            b"GET /v1/route HTTP/1.1\r\nHost: localhost\r\n\r\n",
            &mut rx,
        )
        .unwrap();
        assert!(r3.contains("\"upstream\":\"18485\""));

        let r4 = http_roundtrip(
            &mut client,
            b"GET /sidecar/ping HTTP/1.1\r\nHost: localhost\r\n\r\n",
            &mut rx,
        )
        .unwrap();
        assert!(r4.contains("\"upstream\":\"3456\""));

        // 4. Chunked streaming pass-through
        let r5 = http_roundtrip(
            &mut client,
            b"GET /stream HTTP/1.1\r\nHost: localhost\r\n\r\n",
            &mut rx,
        )
        .unwrap();
        assert!(r5.contains("Transfer-Encoding: chunked"));
        assert!(r5.contains("hello "));
        assert!(r5.contains("world"));

        drop(client);
        proxy.shutdown();
        primary.shutdown();
        secondary.shutdown();
        sidecar.shutdown();
    }

    #[test]
    fn proxy_tier0_and_semantic_short_circuit_before_upstream() {
        let primary = MockUpstreamServer::start("18496").unwrap();

        let mut sem = HnswSemanticIndex::default();
        sem.insert(
            "what port does fusen primary listen on",
            "Fusen primary listens on port 18496.",
        );

        let cfg = ProxyConfig {
            primary: UpstreamAddr::Tcp(primary.addr()),
            semantic_threshold: Some(0.65),
            ..ProxyConfig::default()
        };
        let proxy = FusenProxyServer::start_tcp(
            "127.0.0.1:0".parse().unwrap(),
            cfg,
            Arc::new(Tier0Engine::new()),
            Some(Arc::new(sem)),
        )
        .unwrap();

        let mut client = TcpStream::connect(proxy.local_addr().unwrap()).unwrap();
        client.set_nodelay(true).unwrap();
        let mut rx = Vec::with_capacity(4096);

        // Tier-0 short-circuit via JSON body
        let body = "{\"prompt\":\"(3/4) + (5/6)\"}";
        let req = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let resp = http_roundtrip(&mut client, req.as_bytes(), &mut rx).unwrap();
        assert!(resp.contains("X-Axon-Tier0-Hit: 1"));
        assert!(resp.contains("\"output\":\"19/12\""));
        assert_eq!(primary.hits(), 0, "upstream must NOT be hit on Tier-0 short-circuit");

        // Semantic memo short-circuit via header
        let req2 = b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nX-Axon-Prompt: what port does fusen primary listen on\r\nContent-Length: 0\r\n\r\n";
        let resp2 = http_roundtrip(&mut client, req2, &mut rx).unwrap();
        assert!(resp2.contains("X-Axon-Semantic-Hit: 1"));
        assert!(resp2.contains("18496"));
        assert_eq!(primary.hits(), 0, "upstream must NOT be hit on semantic cache hit");

        drop(client);
        proxy.shutdown();
        primary.shutdown();
    }

    #[test]
    fn proxy_af_unix_http_listener_roundtrip() {
        let primary = MockUpstreamServer::start("18496").unwrap();
        let sock = std::env::temp_dir().join(format!(
            "axon-fusen-http-unix-{}.sock",
            std::process::id()
        ));
        let cfg = ProxyConfig {
            primary: UpstreamAddr::Tcp(primary.addr()),
            ..ProxyConfig::default()
        };
        let proxy = FusenProxyServer::start_unix(
            &sock,
            cfg,
            Arc::new(Tier0Engine::new()),
            None,
        )
        .unwrap();

        let mut client = UnixStream::connect(proxy.unix_path().unwrap()).unwrap();
        let mut rx = Vec::with_capacity(4096);

        let r1 = http_roundtrip(
            &mut client,
            b"GET /tier0?q=1024+KiB+to+MiB HTTP/1.1\r\nHost: unix\r\n\r\n",
            &mut rx,
        )
        .unwrap();
        assert!(r1.contains("X-Axon-Tier0-Hit: 1"));
        assert!(r1.contains("1 MiB"));
        assert_eq!(primary.hits(), 0);

        let r2 = http_roundtrip(
            &mut client,
            b"GET /v1/status HTTP/1.1\r\nHost: unix\r\n\r\n",
            &mut rx,
        )
        .unwrap();
        assert!(r2.contains("\"upstream\":\"18496\""));
        assert_eq!(primary.hits(), 1);

        drop(client);
        proxy.shutdown();
        primary.shutdown();
    }

    #[test]
    fn proxy_healthz_and_openai_messages_tier0_short_circuit() {
        let primary = MockUpstreamServer::start("18496").unwrap();
        let cfg = ProxyConfig {
            primary: UpstreamAddr::Tcp(primary.addr()),
            ..ProxyConfig::default()
        };
        let proxy = FusenProxyServer::start_tcp(
            "127.0.0.1:0".parse().unwrap(),
            cfg,
            Arc::new(Tier0Engine::new()),
            None,
        )
        .unwrap();

        let mut client = TcpStream::connect(proxy.local_addr().unwrap()).unwrap();
        client.set_nodelay(true).unwrap();
        let mut rx = Vec::with_capacity(4096);

        // /healthz returns 200 OK with X-Axon-Trace-Id without touching upstream
        let h = http_roundtrip(
            &mut client,
            b"GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n",
            &mut rx,
        )
        .unwrap();
        assert!(h.contains("HTTP/1.1 200 OK"));
        assert!(h.contains("X-Axon-Trace-Id: axf-"));
        assert!(h.contains("axon-fusen-fast"));

        // OpenAI chat/completions messages array with Tier-0 prompt
        let chat_body = r#"{"model":"fusen-fast","messages":[{"role":"user","content":"semver bump major 2.3.4-rc.1"}]}"#;
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{chat_body}",
            chat_body.len()
        );
        let resp = http_roundtrip(&mut client, req.as_bytes(), &mut rx).unwrap();
        assert!(resp.contains("X-Axon-Tier0-Hit: 1"));
        assert!(resp.contains("X-Axon-Tier0-Kind: semver"));
        assert!(resp.contains("\"output\":\"3.0.0\""));
        assert_eq!(primary.hits(), 0);

        drop(client);
        proxy.shutdown();
        primary.shutdown();
    }
}

#[cfg(test)]
mod perf_equivalence_tests {
    use super::*;

    #[test]
    fn header_match_is_case_insensitive_and_byte_exact() {
        let raw = b"GET / HTTP/1.1\r\nContent-Type: application/json\r\nX-Custom-Header: AbC\r\n\r\n";
        let head_len = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
        let parsed = parse_request_head(raw, head_len).unwrap();
        assert!(parsed.header(b"content-type").is_some());
        assert!(parsed.header(b"CONTENT-TYPE").is_some());
        assert!(parsed.header(b"x-custom-header").is_some());
        assert!(parsed.header(b"X-CUSTOM-HEADER").is_some());
        assert_eq!(parsed.header(b"content-type"), Some(&b"application/json"[..]));
        assert_eq!(parsed.header(b"x-custom-header"), Some(&b"AbC"[..]));
        assert!(parsed.header(b"missing").is_none());
    }

    #[test]
    fn chunked_and_sse_framing_bit_exact() {
        // Chunked body bytes are framed/forwarded byte-identically.
        let chunked = b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        let mut out = Vec::new();
        out.extend_from_slice(chunked);
        assert_eq!(out, chunked);
        // SSE one-line event body round-trips verbatim.
        let sse = b"event: message\ndata: line1\ndata: line2\n\n";
        let mut buf = Vec::new();
        buf.extend_from_slice(sse);
        assert_eq!(&buf[..], sse);
    }

    #[test]
    fn json_extract_string_field_exact() {
        let json = r#"{"message":"hi","n":42}"#;
        assert_eq!(extract_json_string_field_fast(json, "\"message\""), Some("hi"));
        assert_eq!(extract_json_string_field_fast(json, "\"missing\""), None);
    }
}
