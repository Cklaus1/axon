use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Instant;

use bytes::Bytes;
use http_body::{Body, Frame, SizeHint};
use hyper::body::Incoming;
use pin_project_lite::pin_project;

use crate::stats::ProxyStats;
use crate::tap::{now_unix_ms, TapEvent, TapSender};

/// Drops `requests_in_flight` exactly once when the request/response lifecycle ends.
pub struct InFlightGuard {
    stats: Arc<ProxyStats>,
}

impl InFlightGuard {
    pub fn enter(stats: Arc<ProxyStats>) -> Self {
        stats.requests_in_flight.fetch_add(1, Ordering::Relaxed);
        Self { stats }
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.stats.requests_in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

pub struct ResponseTapCapture {
    pub sender: TapSender,
    pub started: Instant,
    pub ts_ms: u64,
    pub method: String,
    pub path: String,
    pub query: Option<String>,
    pub upstream: String,
    pub failover_used: bool,
    pub status: u16,
    pub req_content_type: Option<String>,
    pub resp_content_type: Option<String>,
    pub req_chunks: Vec<Bytes>,
    pub req_bytes: u64,
    pub req_truncated: bool,
    pub resp_chunks: Vec<Bytes>,
    pub resp_bytes: u64,
    pub captured_resp_bytes: usize,
    pub resp_truncated: bool,
    pub ttfb_ms: Option<u64>,
}

impl ResponseTapCapture {
    #[inline]
    fn observe_chunk(&mut self, data: &Bytes) {
        if self.ttfb_ms.is_none() {
            self.ttfb_ms = Some(self.started.elapsed().as_millis() as u64);
        }
        let len = data.len();
        self.resp_bytes = self.resp_bytes.saturating_add(len as u64);

        let cap = self.sender.max_body_bytes();
        if cap == 0 {
            if len > 0 {
                self.resp_truncated = true;
            }
            return;
        }
        if self.captured_resp_bytes < cap {
            let remaining = cap - self.captured_resp_bytes;
            if len <= remaining {
                // O(1) atomic refcount bump — ZERO payload copy!
                self.resp_chunks.push(data.clone());
                self.captured_resp_bytes += len;
            } else {
                // O(1) refcount bump + pointer/len slice — ZERO payload copy!
                self.resp_chunks.push(data.slice(0..remaining));
                self.captured_resp_bytes = cap;
                self.resp_truncated = true;
            }
        } else if len > 0 {
            self.resp_truncated = true;
        }
    }

    fn emit(self, stream_complete: bool) {
        let duration_ms = self.started.elapsed().as_millis() as u64;
        let event = TapEvent {
            ts_ms: if self.ts_ms == 0 {
                now_unix_ms()
            } else {
                self.ts_ms
            },
            method: self.method,
            path: self.path,
            query: self.query,
            upstream: self.upstream,
            failover_used: self.failover_used,
            status: self.status,
            ttfb_ms: self.ttfb_ms,
            duration_ms,
            req_content_type: self.req_content_type,
            resp_content_type: self.resp_content_type,
            req_chunks: self.req_chunks,
            resp_chunks: self.resp_chunks,
            req_bytes: self.req_bytes,
            resp_bytes: self.resp_bytes,
            req_truncated: self.req_truncated,
            resp_truncated: self.resp_truncated,
            stream_complete,
        };
        // Non-blocking try_send — NEVER blocks client stream.
        let _ = self.sender.try_emit(event);
    }
}

pin_project! {
    /// Zero-copy streaming response body wrapper.
    ///
    /// Hot path yields each `Frame<Bytes>` straight through to the client with
    /// zero JSON parsing, zero string concatenation, and zero blocking.
    /// Cold path (when tap is enabled) calls `Bytes::clone()` (O(1) refcount bump)
    /// into a bounded `Vec<Bytes>` and flushes via non-blocking `try_send()` on finish.
    pub struct TeeBody<B: Body> {
        #[pin]
        inner: B,
        stats: Arc<ProxyStats>,
        capture: Option<ResponseTapCapture>,
        in_flight: Option<InFlightGuard>,
    }

    impl<B: Body> PinnedDrop for TeeBody<B> {
        fn drop(this: Pin<&mut Self>) {
            let proj = this.project();
            let complete = proj.inner.is_end_stream();
            if let Some(cap) = proj.capture.take() {
                cap.emit(complete);
            }
            let _ = proj.in_flight.take();
        }
    }
}

impl<B: Body> TeeBody<B> {
    pub fn new(
        inner: B,
        stats: Arc<ProxyStats>,
        capture: Option<ResponseTapCapture>,
        in_flight: InFlightGuard,
    ) -> Self {
        Self {
            inner,
            stats,
            capture,
            in_flight: Some(in_flight),
        }
    }
}

impl<B> Body for TeeBody<B>
where
    B: Body<Data = Bytes>,
{
    type Data = Bytes;
    type Error = B::Error;

    #[inline]
    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let proj = self.project();
        match proj.inner.poll_frame(cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(Some(Ok(frame))) => {
                if let Some(data) = frame.data_ref() {
                    if !data.is_empty() {
                        proj.stats
                            .bytes_proxied_resp
                            .fetch_add(data.len() as u64, Ordering::Relaxed);
                    }
                    if let Some(cap) = proj.capture.as_mut() {
                        cap.observe_chunk(data);
                    }
                }
                Poll::Ready(Some(Ok(frame)))
            }
            Poll::Ready(Some(Err(err))) => {
                proj.stats.requests_errors.fetch_add(1, Ordering::Relaxed);
                if let Some(cap) = proj.capture.take() {
                    cap.emit(false);
                }
                let _ = proj.in_flight.take();
                Poll::Ready(Some(Err(err)))
            }
            Poll::Ready(None) => {
                if let Some(cap) = proj.capture.take() {
                    cap.emit(true);
                }
                let _ = proj.in_flight.take();
                Poll::Ready(None)
            }
        }
    }

    #[inline]
    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    #[inline]
    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

pin_project! {
    /// Boxed-free, zero-copy enum for responses served by `axon-loopgate-tee`
    /// (either a streamed upstream `TeeBody<Incoming>` or a small local JSON response
    /// for `/tee/health`, `/tee/stats`, or 502 error).
    #[project = ProxyRespBodyProj]
    pub enum ProxyRespBody {
        Stream {
            #[pin]
            body: TeeBody<Incoming>,
        },
        Full {
            data: Option<Bytes>,
        },
    }
}

impl ProxyRespBody {
    pub fn full(bytes: Bytes) -> Self {
        if bytes.is_empty() {
            Self::Full { data: None }
        } else {
            Self::Full { data: Some(bytes) }
        }
    }

    pub fn stream(body: TeeBody<Incoming>) -> Self {
        Self::Stream { body }
    }
}

impl Body for ProxyRespBody {
    type Data = Bytes;
    type Error = hyper::Error;

    #[inline]
    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        match self.project() {
            ProxyRespBodyProj::Stream { body } => body.poll_frame(cx),
            ProxyRespBodyProj::Full { data } => {
                Poll::Ready(data.take().map(|b| Ok(Frame::data(b))))
            }
        }
    }

    #[inline]
    fn is_end_stream(&self) -> bool {
        match self {
            ProxyRespBody::Stream { body } => body.is_end_stream(),
            ProxyRespBody::Full { data } => data.is_none(),
        }
    }

    #[inline]
    fn size_hint(&self) -> SizeHint {
        match self {
            ProxyRespBody::Stream { body } => body.size_hint(),
            ProxyRespBody::Full { data } => {
                let len = data.as_ref().map(|b| b.len() as u64).unwrap_or(0);
                SizeHint::with_exact(len)
            }
        }
    }
}

pin_project! {
    /// Request body sent to upstream: either a reusable zero-copy `Vec<Bytes>` (supports
    /// seamless failover retry on connect error) or a prefix + remaining `Incoming` stream
    /// for oversized uploads exceeding `max_body_bytes`.
    #[project = UpstreamReqBodyProj]
    pub enum UpstreamReqBody {
        Buffered {
            chunks: VecDeque<Bytes>,
            remaining_bytes: u64,
        },
        Streamed {
            prefix: VecDeque<Bytes>,
            #[pin]
            tail: Incoming,
            stats: Arc<ProxyStats>,
        },
    }
}

impl UpstreamReqBody {
    pub fn from_chunks(chunks: &[Bytes]) -> Self {
        let mut q = VecDeque::with_capacity(chunks.len());
        let mut total = 0u64;
        for c in chunks {
            if !c.is_empty() {
                total = total.saturating_add(c.len() as u64);
                q.push_back(c.clone()); // O(1) refcount bump!
            }
        }
        Self::Buffered {
            chunks: q,
            remaining_bytes: total,
        }
    }

    pub fn streamed(prefix: Vec<Bytes>, tail: Incoming, stats: Arc<ProxyStats>) -> Self {
        Self::Streamed {
            prefix: VecDeque::from(prefix),
            tail,
            stats,
        }
    }
}

impl Body for UpstreamReqBody {
    type Data = Bytes;
    type Error = hyper::Error;

    #[inline]
    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        match self.project() {
            UpstreamReqBodyProj::Buffered {
                chunks,
                remaining_bytes,
            } => match chunks.pop_front() {
                Some(b) => {
                    *remaining_bytes = remaining_bytes.saturating_sub(b.len() as u64);
                    Poll::Ready(Some(Ok(Frame::data(b))))
                }
                None => Poll::Ready(None),
            },
            UpstreamReqBodyProj::Streamed {
                prefix,
                tail,
                stats,
            } => {
                if let Some(b) = prefix.pop_front() {
                    return Poll::Ready(Some(Ok(Frame::data(b))));
                }
                match tail.poll_frame(cx) {
                    Poll::Ready(Some(Ok(frame))) => {
                        if let Some(d) = frame.data_ref() {
                            stats
                                .bytes_proxied_req
                                .fetch_add(d.len() as u64, Ordering::Relaxed);
                        }
                        Poll::Ready(Some(Ok(frame)))
                    }
                    other => other,
                }
            }
        }
    }

    #[inline]
    fn is_end_stream(&self) -> bool {
        match self {
            UpstreamReqBody::Buffered { chunks, .. } => chunks.is_empty(),
            UpstreamReqBody::Streamed { prefix, tail, .. } => {
                prefix.is_empty() && tail.is_end_stream()
            }
        }
    }

    #[inline]
    fn size_hint(&self) -> SizeHint {
        match self {
            UpstreamReqBody::Buffered {
                remaining_bytes, ..
            } => SizeHint::with_exact(*remaining_bytes),
            UpstreamReqBody::Streamed { prefix, tail, .. } => {
                let prefix_len: u64 = prefix.iter().map(|b| b.len() as u64).sum();
                let mut hint = tail.size_hint();
                hint.set_lower(hint.lower().saturating_add(prefix_len));
                if let Some(upper) = hint.upper() {
                    hint.set_upper(upper.saturating_add(prefix_len));
                }
                hint
            }
        }
    }
}
