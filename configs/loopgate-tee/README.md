# `axon-loopgate-tee` — Zero-Copy Streaming Proxy & Trajectory Tap Configs

`axon-loopgate-tee` is a single-binary Rust HTTP/1.1 keep-alive proxy built on `hyper` + `bytes::Bytes` designed to replace the legacy `HAProxy (:3456) + Node.js loopgate (:3459)` chain with `<0.5%` streaming overhead while supporting automatic upstream failover and asynchronous, non-blocking trajectory capture.

---

## Architecture Options

| Mode | Config File(s) | Hot-Path Tax | Failover | Canonical Spool | When to Use |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Option 1: Direct-to-`cered` Tap** | `direct-cered-tap.toml` | **0.0%** (no proxy hop) | None (single endpoint) | `cered` writes `/var/lib/loopgate/tap/trajectories.jsonl` | Internal callers talking directly to `cered :18307` where zero proxy hop is desired. |
| **Option 2: Standalone Zero-Copy Tee Proxy** | `zero-copy-proxy.toml` | **<0.5%** (`Bytes::clone()` O(1) refcount + async worker) | Priority failover (`:18307` -> `:18317`) | `axon-loopgate-tee` writes `/var/lib/loopgate/tap/trajectories.jsonl` | Fronting any OpenAI/Anthropic-compatible upstream that does **not** have a built-in tap. |
| **Hybrid (Recommended)** | `direct-cered-tap.toml` + `hybrid-router.toml` | **0.0%** direct / **<0.5%** proxied | Priority failover (`:18307` -> `:18317`) | **Single canonical spool** owned by `cered` (zero duplicate capture!) | Production setup: internal loops hit `:18307` directly at 0% tax; external/gateway traffic hits `:3456` through `axon-loopgate-tee` (`[tap] mode = "off"`) for pure zero-copy routing + failover. |

```text
Hybrid Mode Topology:

  Internal clients (0.0% tax) ─────────────────────────┐
                                                       ▼
  External / Gateway clients ──► axon-loopgate-tee ──► cered primary (:18307) ──► [telemetry.tap]
                                 (:3456, tap=off)  │                              (async JSONL spool)
                                                   └──► cered swap (:18317) ────► (failover)
```

---

## Why This Recovers Throughput

The legacy `HAProxy (:3456) -> Node.js (:3459) -> cered (:18307)` pipeline incurred two extra user-space TCP hops plus synchronous JavaScript string decoding, SSE line splitting, and `JSON.parse()` on every single token chunk on the hot path.

`axon-loopgate-tee` eliminates that tax:

1. **Zero-copy `bytes::Bytes` streaming:** Upstream response frames are yielded straight to the client socket with zero JSON parsing, zero UTF-8 scanning, and zero string concatenation on the hot path.
2. **O(1) cold-path capture (when `[tap] mode != "off"`):** Each response chunk only performs `Bytes::clone()` (an atomic reference-count increment, zero payload copy) up to `max_body_bytes`, then pushes to a bounded channel via non-blocking `mpsc::try_send()`. If the queue is full, the tap event is dropped cleanly and `tap_dropped` increments—client streaming is **never** stalled.
3. **Pure passthrough in Hybrid mode (`[tap] mode = "off"`):** Does not spawn a tap worker, does not create/open any spool file, and skips chunk cloning entirely (`tap_emitted == 0`).
4. **Background SSE reassembly:** When `parse_sse_async = true`, OpenAI (`delta.content`, `delta.reasoning_content`, `delta.tool_calls`, `usage`) and Anthropic (`content_block_delta`, `message_delta`) SSE frames are reassembled strictly on the background worker thread.
5. **HTTP/1.1 keep-alive pooling + `TCP_NODELAY`:** Eliminates per-request TCP handshake overhead and Nagle delays for token-by-token streaming.

---

## Toggling Modes via Config

- **Hybrid router (no duplicate capture):** set `[tap] mode = "off"` (see [`hybrid-router.toml`](./hybrid-router.toml)).
- **Proxy JSONL capture:** set `[tap] mode = "jsonl"` and `spool_path = "/var/lib/loopgate/tap/trajectories.jsonl"` (see [`zero-copy-proxy.toml`](./zero-copy-proxy.toml)).
- **Proxy Unix datagram capture (fire-and-forget IPC):** set `[tap] mode = "unix_dgram"` and `unix_dgram_path = "/run/loopgate/tap.sock"`.

---

## CLI & Admin Endpoints

Build and validate config:

```bash
cargo build --release -p axon-loopgate-tee
./target/release/axon-loopgate-tee --config configs/loopgate-tee/hybrid-router.toml --check-config
./target/release/axon-loopgate-tee --config configs/loopgate-tee/hybrid-router.toml
```

Built-in admin endpoints (never forwarded upstream):

- `GET /tee/health` — Returns `200 OK` (or `503 Service Unavailable` if 0 upstreams are healthy) with per-upstream health status.
- `GET /tee/stats` — Returns JSON counters: `requests`, `requests_in_flight`, `requests_errors`, `bytes_proxied`, `failover_count`, `tap_mode`, `tap_emitted`, `tap_dropped`, `tap_write_errors`, and per-upstream stats.

---

## Systemd Template

A ready-to-install unit file is provided at [`axon-loopgate-tee.service`](./axon-loopgate-tee.service). Review the comments inside before cutting over from HAProxy/Node.js on port `:3456`.
