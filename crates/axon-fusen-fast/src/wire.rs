//! `#179` Compact Binary Wire Protocol (`AXF1`) for the `forge-intel` UNIX Daemon.
//!
//! Wire framing (little-endian, 20-byte fixed header + TLV payload):
//! ```text
//!  0      3   4         5        6         8            16           20
//! +--------+---------+--------+----------+-------------+------------+-------------+
//! | "AXF1" | ver|flg | opcode | tlv_cnt  | request_id  | payload_ln | TLV payload |
//! | 4 B    | 1 B     | 1 B    | 2 B (LE) | 8 B (LE)    | 4 B (LE)   | N bytes     |
//! +--------+---------+--------+----------+-------------+------------+-------------+
//! ```
//! Each TLV entry is `[tag: u8][len: u32 LE][value: len bytes]`.
//!
//! Decoding (`FrameRef::decode`) is strictly zero-copy: all TLV slices borrow
//! directly from the caller's receive buffer with zero heap allocations.

use std::fmt;
use std::io::{self, Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::semantic_index::HnswSemanticIndex;
use crate::tier0::Tier0Engine;

/// 4-byte protocol magic.
pub const MAGIC: [u8; 4] = *b"AXF1";
/// Current protocol version (stored in high nibble of `version_flags`).
pub const PROTOCOL_VERSION: u8 = 1;
/// Fixed header size in bytes.
pub const HEADER_LEN: usize = 20;
/// Maximum payload length accepted (16 MiB safety cap).
pub const MAX_PAYLOAD_LEN: usize = 16 * 1024 * 1024;

/// Binary wire opcodes.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Opcode {
    Ping = 0x01,
    Pong = 0x02,
    Tier0Eval = 0x10,
    Tier0Result = 0x11,
    SemanticLookup = 0x20,
    SemanticHit = 0x21,
    RouteDecision = 0x30,
    RouteResponse = 0x31,
    Error = 0xFF,
}

impl Opcode {
    #[inline]
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0x01 => Some(Self::Ping),
            0x02 => Some(Self::Pong),
            0x10 => Some(Self::Tier0Eval),
            0x11 => Some(Self::Tier0Result),
            0x20 => Some(Self::SemanticLookup),
            0x21 => Some(Self::SemanticHit),
            0x30 => Some(Self::RouteDecision),
            0x31 => Some(Self::RouteResponse),
            0xFF => Some(Self::Error),
            _ => None,
        }
    }
}

/// Standard TLV field tags.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tag {
    TraceId = 0x01,
    Prompt = 0x02,
    Model = 0x03,
    TierKind = 0x04,
    ResultText = 0x05,
    ScoreF32 = 0x06,
    LatencyUs = 0x07,
    Upstream = 0x08,
    ErrorMsg = 0x09,
    HitFlag = 0x0A,
    Metadata = 0x0B,
}

impl Tag {
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Wire decoding errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireError {
    TruncatedHeader,
    InvalidMagic([u8; 4]),
    UnsupportedVersion(u8),
    UnknownOpcode(u8),
    PayloadTooLarge(usize),
    TruncatedPayload { expected: usize, actual: usize },
    TruncatedTlv,
    InvalidUtf8,
}

impl fmt::Display for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedHeader => write!(f, "truncated AXF1 frame header"),
            Self::InvalidMagic(m) => write!(f, "invalid magic bytes: {m:?}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported protocol version: {v}"),
            Self::UnknownOpcode(op) => write!(f, "unknown opcode: 0x{op:02x}"),
            Self::PayloadTooLarge(n) => write!(f, "payload length {n} exceeds limit"),
            Self::TruncatedPayload { expected, actual } => {
                write!(f, "truncated payload: expected {expected}B, got {actual}B")
            }
            Self::TruncatedTlv => write!(f, "truncated TLV entry"),
            Self::InvalidUtf8 => write!(f, "invalid UTF-8 in TLV string field"),
        }
    }
}

impl std::error::Error for WireError {}

/// Single zero-copy TLV field borrowed from a frame buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tlv<'a> {
    pub tag: u8,
    pub value: &'a [u8],
}

impl<'a> Tlv<'a> {
    #[inline]
    pub fn as_str(&self) -> Result<&'a str, WireError> {
        std::str::from_utf8(self.value).map_err(|_| WireError::InvalidUtf8)
    }

    #[inline]
    pub fn as_u64(&self) -> Option<u64> {
        let arr: [u8; 8] = self.value.try_into().ok()?;
        Some(u64::from_le_bytes(arr))
    }

    #[inline]
    pub fn as_f32(&self) -> Option<f32> {
        let arr: [u8; 4] = self.value.try_into().ok()?;
        Some(f32::from_le_bytes(arr))
    }

    #[inline]
    pub fn as_bool(&self) -> Option<bool> {
        self.value.first().map(|&b| b != 0)
    }
}

/// Zero-copy iterator over TLV records inside a frame payload.
pub struct TlvIter<'a> {
    buf: &'a [u8],
    pos: usize,
    remaining: u16,
}

impl<'a> Iterator for TlvIter<'a> {
    type Item = Result<Tlv<'a>, WireError>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        if self.pos + 5 > self.buf.len() {
            self.remaining = 0;
            return Some(Err(WireError::TruncatedTlv));
        }
        let tag = self.buf[self.pos];
        let len = u32::from_le_bytes([
            self.buf[self.pos + 1],
            self.buf[self.pos + 2],
            self.buf[self.pos + 3],
            self.buf[self.pos + 4],
        ]) as usize;
        self.pos += 5;
        if self.pos + len > self.buf.len() {
            self.remaining = 0;
            return Some(Err(WireError::TruncatedTlv));
        }
        let value = &self.buf[self.pos..self.pos + len];
        self.pos += len;
        self.remaining -= 1;
        Some(Ok(Tlv { tag, value }))
    }
}

/// Zero-copy decoded view of an `AXF1` binary wire frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameRef<'a> {
    pub version: u8,
    pub flags: u8,
    pub opcode: Opcode,
    pub tlv_count: u16,
    pub request_id: u64,
    pub payload: &'a [u8],
}

impl<'a> FrameRef<'a> {
    /// Decode a complete frame from `buf` without allocating.
    ///
    /// Returns `(FrameRef, total_frame_bytes)`.
    #[inline]
    pub fn decode(buf: &'a [u8]) -> Result<(Self, usize), WireError> {
        if buf.len() < HEADER_LEN {
            return Err(WireError::TruncatedHeader);
        }
        let magic = [buf[0], buf[1], buf[2], buf[3]];
        if magic != MAGIC {
            return Err(WireError::InvalidMagic(magic));
        }
        let vf = buf[4];
        let version = vf >> 4;
        let flags = vf & 0x0F;
        if version != PROTOCOL_VERSION {
            return Err(WireError::UnsupportedVersion(version));
        }
        let opcode = Opcode::from_u8(buf[5]).ok_or(WireError::UnknownOpcode(buf[5]))?;
        let tlv_count = u16::from_le_bytes([buf[6], buf[7]]);
        let request_id = u64::from_le_bytes([
            buf[8], buf[9], buf[10], buf[11], buf[12], buf[13], buf[14], buf[15],
        ]);
        let payload_len = u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]) as usize;
        if payload_len > MAX_PAYLOAD_LEN {
            return Err(WireError::PayloadTooLarge(payload_len));
        }
        let total = HEADER_LEN + payload_len;
        if buf.len() < total {
            return Err(WireError::TruncatedPayload {
                expected: payload_len,
                actual: buf.len() - HEADER_LEN,
            });
        }
        Ok((
            Self {
                version,
                flags,
                opcode,
                tlv_count,
                request_id,
                payload: &buf[HEADER_LEN..total],
            },
            total,
        ))
    }

    /// Iterate zero-copy over all TLV entries in the payload.
    #[inline]
    pub fn tlvs(&self) -> TlvIter<'a> {
        TlvIter {
            buf: self.payload,
            pos: 0,
            remaining: self.tlv_count,
        }
    }

    /// Find the first TLV matching `tag` with zero allocation.
    #[inline]
    pub fn find_tlv(&self, tag: Tag) -> Option<Tlv<'a>> {
        let wanted = tag.as_u8();
        for item in self.tlvs() {
            if let Ok(tlv) = item {
                if tlv.tag == wanted {
                    return Some(tlv);
                }
            } else {
                return None;
            }
        }
        None
    }

    /// Convenience zero-copy UTF-8 string lookup by TLV tag.
    #[inline]
    pub fn find_str(&self, tag: Tag) -> Option<&'a str> {
        self.find_tlv(tag)?.as_str().ok()
    }
}

/// Reusable encoder that writes an `AXF1` binary TLV frame into a caller-owned
/// `Vec<u8>` buffer (zero allocations in steady state when the buffer is reused).
pub struct FrameEncoder<'a> {
    buf: &'a mut Vec<u8>,
    start: usize,
    tlv_count: u16,
}

impl<'a> FrameEncoder<'a> {
    /// Start encoding a new frame at the current end of `buf`.
    #[inline]
    pub fn begin(buf: &'a mut Vec<u8>, opcode: Opcode, request_id: u64, flags: u8) -> Self {
        let start = buf.len();
        buf.reserve(HEADER_LEN + 64);
        buf.extend_from_slice(&MAGIC);
        buf.push((PROTOCOL_VERSION << 4) | (flags & 0x0F));
        buf.push(opcode as u8);
        buf.extend_from_slice(&0u16.to_le_bytes()); // tlv_count placeholder
        buf.extend_from_slice(&request_id.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // payload_len placeholder
        Self {
            buf,
            start,
            tlv_count: 0,
        }
    }

    #[inline]
    pub fn push_bytes(&mut self, tag: Tag, value: &[u8]) -> &mut Self {
        self.buf.push(tag.as_u8());
        self.buf
            .extend_from_slice(&(value.len() as u32).to_le_bytes());
        self.buf.extend_from_slice(value);
        self.tlv_count = self.tlv_count.wrapping_add(1);
        self
    }

    #[inline]
    pub fn push_str(&mut self, tag: Tag, value: &str) -> &mut Self {
        self.push_bytes(tag, value.as_bytes())
    }

    #[inline]
    pub fn push_u64(&mut self, tag: Tag, value: u64) -> &mut Self {
        self.push_bytes(tag, &value.to_le_bytes())
    }

    #[inline]
    pub fn push_f32(&mut self, tag: Tag, value: f32) -> &mut Self {
        self.push_bytes(tag, &value.to_le_bytes())
    }

    #[inline]
    pub fn push_bool(&mut self, tag: Tag, value: bool) -> &mut Self {
        self.push_bytes(tag, &[u8::from(value)])
    }

    /// Finalize header lengths in-place and return the slice of the encoded frame.
    #[inline]
    pub fn finish(self) -> &'a [u8] {
        let payload_len = (self.buf.len() - self.start - HEADER_LEN) as u32;
        self.buf[self.start + 6..self.start + 8].copy_from_slice(&self.tlv_count.to_le_bytes());
        self.buf[self.start + 16..self.start + 20].copy_from_slice(&payload_len.to_le_bytes());
        &self.buf[self.start..]
    }
}

/// Write a pre-encoded frame to a stream (e.g. `UnixStream` / `TcpStream`).
#[inline]
pub fn write_frame<W: Write>(stream: &mut W, frame_bytes: &[u8]) -> io::Result<()> {
    stream.write_all(frame_bytes)
}

/// Read one complete `AXF1` frame into a reusable `Vec<u8>` buffer and return
/// its zero-copy `FrameRef` view.
pub fn read_frame_into<'a, R: Read>(
    stream: &mut R,
    buf: &'a mut Vec<u8>,
) -> io::Result<Result<FrameRef<'a>, WireError>> {
    buf.clear();
    buf.resize(HEADER_LEN, 0);
    stream.read_exact(buf)?;

    let magic = [buf[0], buf[1], buf[2], buf[3]];
    if magic != MAGIC {
        return Ok(Err(WireError::InvalidMagic(magic)));
    }
    let payload_len = u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]) as usize;
    if payload_len > MAX_PAYLOAD_LEN {
        return Ok(Err(WireError::PayloadTooLarge(payload_len)));
    }
    buf.resize(HEADER_LEN + payload_len, 0);
    if payload_len > 0 {
        stream.read_exact(&mut buf[HEADER_LEN..])?;
    }
    Ok(FrameRef::decode(buf).map(|(f, _)| f))
}

// ---------------------------------------------------------------------------
// JSON Baseline Counterpart (for #179 TLV vs JSON Benchmark)
// ---------------------------------------------------------------------------

/// Equivalent JSON wire message used to benchmark `AXF1` binary TLV framing
/// directly against `serde_json` serialization and deserialization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonWireMessage {
    pub magic: String,
    pub version: u8,
    pub opcode: String,
    pub request_id: u64,
    pub trace_id: String,
    pub prompt: String,
    pub model: String,
    pub tier_kind: String,
    pub result_text: String,
    pub score: f32,
    pub latency_us: u64,
    pub hit: bool,
}

// ---------------------------------------------------------------------------
// AF_UNIX Binary Daemon Server (`forge-intel` fast binary sidecar)
// ---------------------------------------------------------------------------

/// Handle for a running `AF_UNIX` binary `AXF1` daemon server.
pub struct WireUnixServer {
    socket_path: PathBuf,
    shutdown: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl WireUnixServer {
    /// Start an `AF_UNIX` binary TLV server backed by `Tier0Engine` and
    /// `HnswSemanticIndex`.
    pub fn start(
        socket_path: impl AsRef<Path>,
        tier0: Arc<Tier0Engine>,
        semantic: Arc<HnswSemanticIndex>,
    ) -> io::Result<Self> {
        let path = socket_path.as_ref().to_path_buf();
        if path.exists() {
            let _ = std::fs::remove_file(&path);
        }
        let listener = UnixListener::bind(&path)?;
        listener.set_nonblocking(true)?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);

        let handle = thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let t0 = Arc::clone(&tier0);
                        let sem = Arc::clone(&semantic);
                        let conn_stop = Arc::clone(&stop);
                        thread::spawn(move || {
                            handle_wire_connection(stream, &t0, &sem, &conn_stop);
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
            socket_path: path,
            shutdown,
            handle: Some(handle),
        })
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    pub fn shutdown(mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        let _ = std::fs::remove_file(&self.socket_path);
    }
}

impl Drop for WireUnixServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        let _ = std::fs::remove_file(&self.socket_path);
    }
}

fn handle_wire_connection(
    mut stream: UnixStream,
    tier0: &Tier0Engine,
    semantic: &HnswSemanticIndex,
    stop: &AtomicBool,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let mut rx_buf = Vec::with_capacity(4096);
    let mut tx_buf = Vec::with_capacity(4096);

    while !stop.load(Ordering::Relaxed) {
        let frame = match read_frame_into(&mut stream, &mut rx_buf) {
            Ok(Ok(f)) => f,
            Ok(Err(err)) => {
                tx_buf.clear();
                let mut enc = FrameEncoder::begin(&mut tx_buf, Opcode::Error, 0, 0);
                enc.push_str(Tag::ErrorMsg, &err.to_string());
                let _ = write_frame(&mut stream, enc.finish());
                break;
            }
            Err(_) => break,
        };

        tx_buf.clear();
        let req_id = frame.request_id;
        let trace_id = frame.find_str(Tag::TraceId).unwrap_or("");

        match frame.opcode {
            Opcode::Ping => {
                let mut enc = FrameEncoder::begin(&mut tx_buf, Opcode::Pong, req_id, 0);
                if !trace_id.is_empty() {
                    enc.push_str(Tag::TraceId, trace_id);
                }
                let _ = write_frame(&mut stream, enc.finish());
            }
            Opcode::Tier0Eval => {
                let prompt = frame.find_str(Tag::Prompt).unwrap_or("");
                let mut enc = FrameEncoder::begin(&mut tx_buf, Opcode::Tier0Result, req_id, 0);
                if !trace_id.is_empty() {
                    enc.push_str(Tag::TraceId, trace_id);
                }
                if let Some(res) = tier0.intercept(prompt) {
                    enc.push_bool(Tag::HitFlag, true)
                        .push_str(Tag::TierKind, res.kind.as_str())
                        .push_str(Tag::ResultText, &res.output);
                } else {
                    enc.push_bool(Tag::HitFlag, false);
                }
                if write_frame(&mut stream, enc.finish()).is_err() {
                    break;
                }
            }
            Opcode::SemanticLookup => {
                let prompt = frame.find_str(Tag::Prompt).unwrap_or("");
                let threshold = frame
                    .find_tlv(Tag::ScoreF32)
                    .and_then(|t| t.as_f32())
                    .unwrap_or(0.75);
                let mut enc = FrameEncoder::begin(&mut tx_buf, Opcode::SemanticHit, req_id, 0);
                if !trace_id.is_empty() {
                    enc.push_str(Tag::TraceId, trace_id);
                }
                if let Some(hit) = semantic.lookup_memo(prompt, threshold) {
                    enc.push_bool(Tag::HitFlag, true)
                        .push_f32(Tag::ScoreF32, hit.score)
                        .push_str(Tag::ResultText, hit.answer);
                } else {
                    enc.push_bool(Tag::HitFlag, false);
                }
                if write_frame(&mut stream, enc.finish()).is_err() {
                    break;
                }
            }
            _ => {
                let mut enc = FrameEncoder::begin(&mut tx_buf, Opcode::Error, req_id, 0);
                enc.push_str(Tag::ErrorMsg, "unsupported opcode");
                if write_frame(&mut stream, enc.finish()).is_err() {
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tlv_encode_and_zero_copy_decode_roundtrip() {
        let mut buf = Vec::new();
        let mut enc = FrameEncoder::begin(&mut buf, Opcode::Tier0Result, 42, 0x03);
        enc.push_str(Tag::TraceId, "axf-deadbeef-1")
            .push_str(Tag::TierKind, "rational_math")
            .push_str(Tag::ResultText, "19/12")
            .push_u64(Tag::LatencyUs, 3)
            .push_f32(Tag::ScoreF32, 0.985)
            .push_bool(Tag::HitFlag, true);
        let bytes = enc.finish();
        assert_eq!(&bytes[..4], &MAGIC);

        let (frame, consumed) = FrameRef::decode(bytes).expect("decode ok");
        assert_eq!(consumed, bytes.len());
        assert_eq!(frame.version, PROTOCOL_VERSION);
        assert_eq!(frame.flags, 0x03);
        assert_eq!(frame.opcode, Opcode::Tier0Result);
        assert_eq!(frame.request_id, 42);
        assert_eq!(frame.tlv_count, 6);
        assert_eq!(frame.find_str(Tag::TraceId), Some("axf-deadbeef-1"));
        assert_eq!(frame.find_str(Tag::TierKind), Some("rational_math"));
        assert_eq!(frame.find_str(Tag::ResultText), Some("19/12"));
        assert_eq!(
            frame.find_tlv(Tag::LatencyUs).and_then(|t| t.as_u64()),
            Some(3)
        );
        assert!(
            (frame
                .find_tlv(Tag::ScoreF32)
                .and_then(|t| t.as_f32())
                .unwrap()
                - 0.985)
                .abs()
                < 1e-6
        );
        assert_eq!(
            frame.find_tlv(Tag::HitFlag).and_then(|t| t.as_bool()),
            Some(true)
        );
    }

    #[test]
    fn wire_rejects_bad_magic_and_truncation() {
        let bad = b"NOPE\x10\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00";
        assert_eq!(
            FrameRef::decode(bad),
            Err(WireError::InvalidMagic(*b"NOPE"))
        );
        assert!(matches!(
            FrameRef::decode(&bad[..10]),
            Err(WireError::TruncatedHeader)
        ));
    }

    #[test]
    fn unix_daemon_binary_roundtrip_tier0_and_semantic() {
        let sock = std::env::temp_dir().join(format!(
            "axon-fusen-wire-test-{}.sock",
            std::process::id()
        ));
        let tier0 = Arc::new(Tier0Engine::new());
        let mut sem = HnswSemanticIndex::default();
        sem.insert(
            "how to enable tcp nodelay in rust",
            "Use stream.set_nodelay(true).",
        );
        let server = WireUnixServer::start(&sock, tier0, Arc::new(sem)).expect("start unix server");

        let mut client = UnixStream::connect(server.socket_path()).expect("connect unix");
        let mut tx = Vec::with_capacity(256);
        let mut rx = Vec::with_capacity(256);

        // 1. Tier-0 eval over AXF1 binary protocol
        let mut enc = FrameEncoder::begin(&mut tx, Opcode::Tier0Eval, 101, 0);
        enc.push_str(Tag::TraceId, "axf-unix-1")
            .push_str(Tag::Prompt, "(3/4) + (5/6)");
        write_frame(&mut client, enc.finish()).expect("write");

        let resp = read_frame_into(&mut client, &mut rx)
            .expect("io")
            .expect("decode");
        assert_eq!(resp.opcode, Opcode::Tier0Result);
        assert_eq!(resp.request_id, 101);
        assert_eq!(resp.find_str(Tag::ResultText), Some("19/12"));
        assert_eq!(resp.find_str(Tag::TraceId), Some("axf-unix-1"));

        // 2. Semantic lookup over same persistent AF_UNIX connection
        tx.clear();
        let mut enc = FrameEncoder::begin(&mut tx, Opcode::SemanticLookup, 102, 0);
        enc.push_str(Tag::Prompt, "enable tcp nodelay in rust")
            .push_f32(Tag::ScoreF32, 0.5);
        write_frame(&mut client, enc.finish()).expect("write");

        let resp = read_frame_into(&mut client, &mut rx)
            .expect("io")
            .expect("decode");
        assert_eq!(resp.opcode, Opcode::SemanticHit);
        assert_eq!(resp.request_id, 102);
        assert_eq!(
            resp.find_tlv(Tag::HitFlag).and_then(|t| t.as_bool()),
            Some(true)
        );
        assert!(resp
            .find_str(Tag::ResultText)
            .unwrap()
            .contains("set_nodelay"));

        drop(client);
        server.shutdown();
    }

    #[test]
    fn wire_multi_frame_buffer_and_error_variants() {
        // Pack two frames back-to-back into a single byte buffer and decode zero-copy.
        let mut buf = Vec::new();
        {
            let mut enc1 = FrameEncoder::begin(&mut buf, Opcode::Ping, 1, 0);
            enc1.push_str(Tag::TraceId, "t-1");
            enc1.finish();
        }
        {
            let mut enc2 = FrameEncoder::begin(&mut buf, Opcode::Pong, 2, 1);
            enc2.push_str(Tag::TraceId, "t-2");
            enc2.finish();
        }

        let (f1, n1) = FrameRef::decode(&buf).unwrap();
        assert_eq!(f1.opcode, Opcode::Ping);
        assert_eq!(f1.request_id, 1);
        assert_eq!(f1.find_str(Tag::TraceId), Some("t-1"));

        let (f2, n2) = FrameRef::decode(&buf[n1..]).unwrap();
        assert_eq!(f2.opcode, Opcode::Pong);
        assert_eq!(f2.request_id, 2);
        assert_eq!(f2.find_str(Tag::TraceId), Some("t-2"));
        assert_eq!(n1 + n2, buf.len());

        // Unsupported version & unknown opcode
        let mut bad_ver = buf[..n1].to_vec();
        bad_ver[4] = 0x20; // version 2
        assert_eq!(FrameRef::decode(&bad_ver), Err(WireError::UnsupportedVersion(2)));

        let mut bad_op = buf[..n1].to_vec();
        bad_op[5] = 0xFE;
        assert_eq!(FrameRef::decode(&bad_op), Err(WireError::UnknownOpcode(0xFE)));
    }
}
