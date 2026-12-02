# Realtime-Venus + Fusen Asynchronous `<delegate>` Integration Guide

This guide documents the architecture, HTTP bridge contract, GPU deployment workflow, and native CERE full-duplex roadmap connecting **`inclusionAI/Realtime-Venus`** (9B full-duplex audio/video model) with the **Axon Fusen meta-model router (`:18496`)**.

---

## 1. End-to-End Full-Duplex `<delegate>` Flow

Realtime-Venus maintains a continuous `<300 ms` full-duplex voice/video conversation loop. Heavy coding, research, verification, and ops tasks must never block that loop. Instead, Realtime-Venus emits inline `<delegate>` tags that are stripped from speech, triaged in ~24 ms by `fusen-decision`, executed asynchronously against Fusen (`:18496`), summarized for speech, and injected back into the duplex KV timeline via `<delegate_result>`.

```mermaid
flowchart LR
    U["User Voice / Video"] --> V["Realtime-Venus-Omni 9B\n(RTX 5090 or GCP RTX PRO 6000)"]
    V -- "Spoken text (<300 ms loop)" --> TTS["Voice Reply Stream"]
    V -- "<delegate> tag" --> B["venus_delegate_bridge\n(:18497)"]
    B -- "24 ms RLCD choice\nPOST /v1/fusen/decide" --> D["fusen-decision\n(fusen-fast | fusen | fusen-max)"]
    D --> B
    B -- "Async thread pool\nPOST /v1/messages + X-Axon-Trace-Id" --> F["Fusen Router\n(:18496)"]
    F -- "Tier 0 WASM / Local / Frontier" --> S["format_for_voice()\n(strip code/tables/tracebacks)"]
    S -- "<delegate_result id=... status=completed>" --> V
    V -- "Natural spoken update" --> TTS
    U -. "Semantic Interruption" .-> V
    V -. "POST /v1/venus/delegate/{id}/cancel" .-> B
```

### XML Wire Contract

**Outbound from Realtime-Venus:**
```xml
Sure, I'll check that right now while we keep talking.
<delegate id="calc_1" mode="auto" priority="high">Calculate exact rational (355/113) + (1/1000)</delegate>
```

- `parse_venus_delegates()` strips `<delegate ...>...</delegate>` immediately and returns clean `spoken_text` (`"Sure, I'll check that right now while we keep talking."`).
- `mode` accepts `auto` (default, triggers ~24 ms `fusen-decision` triage over `["fusen-fast", "fusen", "fusen-max"]` with instant fallback to `"fusen"`), or explicit `fusen`, `fusen-fast`, `fusen-max`, `fusen-local`.

**Inbound back into Duplex KV Timeline:**
```xml
<delegate_result id="calc_1" status="completed" tier="tier_0_wasm:forge.intel.exact_calculator@1" trace_id="venus-calc_1-a1b2c3">355113/113000</delegate_result>
```

- `voice_summary` is stripped of markdown code fences, tables, stack traces, and raw URLs (default `max_words=40`) so Realtime-Venus speaks cleanly.
- `full_text` preserves the complete unmodified answer/code artifact for UI display or follow-up inspection.
- **Semantic Interruption & Cancellation:** If the user interrupts or changes direction mid-task, Realtime-Venus calls `POST /v1/venus/delegate/{id}/cancel`. The bridge marks the task `cancelled` immediately, clears `timeline_injection` (`None`) and sets `injectable: false`, ensuring stale results are never injected into the voice stream even if the upstream request finishes later.

---

## 2. Bridge HTTP API (`venus_delegate_bridge.py`, `:18497`)

| Method & Path | Purpose |
| :--- | :--- |
| `GET /healthz` | Service health, Fusen target URL, active delegate count, triage latency & outcome stats |
| `POST /v1/venus/stream_parse` | Parse `<delegate>` tags from raw model text, return stripped `spoken_text`, and spawn tasks asynchronously |
| `POST /v1/venus/delegate` | Submit a delegate task directly; returns `202 Accepted` immediately with `delegate_id`, `selected_model`, `status: "running"` |
| `GET /v1/venus/delegate/{id}` | Poll live status, `voice_summary`, `full_text`, `trace_id`, `selected_tier`, `duration_ms`, and `timeline_injection` |
| `POST /v1/venus/delegate/{id}/cancel` | Cancel an in-flight delegate on semantic interruption so stale results are dropped |
| `GET /v1/venus/delegates` | List active and recent delegates (optional `?status=running&limit=50`) |

### Quick Smoke Commands

```bash
# Health check
curl -s http://127.0.0.1:18497/healthz | jq .

# Stream parse + async dispatch (0-token Tier 0 WASM task, $0 cloud spend)
curl -s -X POST http://127.0.0.1:18497/v1/venus/stream_parse \
  -H "Content-Type: application/json" \
  -d '{"text":"One second while I compute that. <delegate mode=\"auto\">Calculate exact rational (355/113) + (1/1000)</delegate>"}' | jq .

# Direct async delegate (returns 202 Accepted)
curl -s -i -X POST http://127.0.0.1:18497/v1/venus/delegate \
  -H "Content-Type: application/json" \
  -d '{"task":"Calculate exact rational (355/113) + (1/1000)","mode":"auto"}'

# Poll result + <delegate_result> XML
curl -s http://127.0.0.1:18497/v1/venus/delegate/<DELEGATE_ID> | jq .

# Cancel on user interruption
curl -s -X POST http://127.0.0.1:18497/v1/venus/delegate/<DELEGATE_ID>/cancel \
  -H "Content-Type: application/json" \
  -d '{"reason":"user_interrupted"}' | jq .
```

---

## 3. Running `axon-venus-delegate.service` on `gpumaster` (`:18497`)

To expose the bridge locally on `gpumaster` and to remote Realtime-Venus GPU nodes over Tailscale (`100.83.207.2:18497`), install the systemd unit below:

```ini
# /etc/systemd/system/axon-venus-delegate.service
[Unit]
Description=Axon Realtime-Venus Asynchronous <delegate> Bridge (:18497)
After=network-online.target axon-fusen-router.service
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/home/cklaus/projects/axon/tools/forge_inkling_eval
Environment=VENUS_BRIDGE_HOST=0.0.0.0
Environment=VENUS_BRIDGE_PORT=18497
Environment=FUSEN_BASE_URL=http://127.0.0.1:18496
Environment=VENUS_BRIDGE_WORKERS=8
ExecStart=/usr/bin/python3 /home/cklaus/projects/axon/tools/forge_inkling_eval/venus_delegate_bridge.py \
  --host 0.0.0.0 \
  --port 18497 \
  --fusen-url http://127.0.0.1:18496
Restart=on-failure
RestartSec=2

[Install]
WantedBy=multi-user.target
```

Enable & verify on `gpumaster`:
```bash
sudo systemctl daemon-reload
sudo systemctl enable --now axon-venus-delegate.service
curl -s http://100.83.207.2:18497/healthz
```

> **Firewall / Tailscale Hygiene:** Binding to `100.83.207.2` (the `tailscale0` IP) instead of `0.0.0.0` restricts access exclusively to your Tailscale tailnet (`--host 100.83.207.2`).

---

## 4. Connecting GPU Nodes (`megapc-wsl` RTX 5090 vs. GCP RTX PRO 6000)

Use `venus_rtx5090_deploy.sh` on the target GPU host. It enforces a **Hard Safety Guard**: it inspects `nvidia-smi` free VRAM and checks for Op's protected services (`vllm`, `ollama`, `chatterbox`, `whisper-sidecar`), refusing to touch or stop them and halting if a VRAM conflict exists unless `--acknowledge-vram-conflict` is explicitly passed.

### VRAM Budget Matrix

| Precision | Model | Min VRAM | Recommended | `megapc-wsl` RTX 5090 (32 GB) | GCP RTX PRO 6000 (96 GB) |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `bf16` | `Realtime-Venus-Omni` / `Audio` (9B) | ~19 GB | ~22 GB | Dedicated GPU only; conflicts if Op's voice stack is loaded | **0 conflicts** (~74 GB headroom) |
| `fp8` | `Realtime-Venus-Omni` / `Audio` (9B) | ~10 GB | ~12 GB | Can coexist **only** if `>=12 GB` VRAM is free without touching Op's services | **0 conflicts** (~84 GB headroom) |

### Option A — `megapc-wsl` (RTX 5090, 32 GB) over Tailscale

```bash
# 1. Read-only VRAM & protected-service check (safe while Op's services run)
./venus_rtx5090_deploy.sh --model omni --precision fp8 \
  --fusen-bridge http://100.83.207.2:18497 --check-vram

# 2. Dry-run to inspect the deployment plan
./venus_rtx5090_deploy.sh --model omni --precision fp8 \
  --fusen-bridge http://100.83.207.2:18497 --dry-run

# 3. Deploy (only if VRAM check passes; never stops Op's services)
./venus_rtx5090_deploy.sh --model omni --precision fp8 \
  --fusen-bridge http://100.83.207.2:18497
```

### Option B — GCP RTX PRO 6000 Blackwell (96 GB, Zero Conflicts)

```bash
# 1. Provision GCP VM (uses existing fleet script)
./gcp_rtx6000_join.sh create-vm us-central1-a axon-venus-rtx6000

# 2. Inside the GCP VM (joined to Tailscale, reaching gpumaster at 100.83.207.2:18497):
./venus_rtx5090_deploy.sh --model omni --precision bf16 \
  --fusen-bridge http://100.83.207.2:18497
```

---

## 5. Native CERE Full-Duplex Roadmap

`venus_delegate_bridge.py` decouples the **asynchronous `<delegate>` control plane** from the **real-time duplex model runtime**. This enables a smooth three-phase migration from external PyTorch Realtime-Venus to native CERE full-duplex execution on Blackwell hardware:

| Phase | Runtime | Vision / Audio Encoders | Vocoder | `<delegate>` Control Plane |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1 (Live Now)** | `inclusionAI/Realtime-Venus-Omni` 9B (PyTorch / Blackwell) | Built-in Venus encoders | Built-in Venus decoder | `venus_delegate_bridge.py` (`:18497`) -> `fusen-decision` (24 ms) -> `fusen` (`:18496`) |
| **Phase 2 (Hybrid)** | CERE `Qwen3-8B` NVFP4 backbone + external audio/vision sidecars | `SigLIP2` vision + Whisper-encoder audio sidecar | S3 flow-matching vocoder sidecar | Same `<delegate>` / `<delegate_result>` contract over `:18497` |
| **Phase 3 (Native CERE Duplex)** | CERE native 1s KV-slice duplex scheduler on `Qwen3-8B` NVFP4 | In-process `SigLIP2` + Whisper-encoder embeddings | Streaming S3 flow-matching vocoder sidecar | Direct CERE-to-Fusen `<delegate>` dispatch + zero-copy KV-slice `<delegate_result>` injection |

### Native CERE Building Blocks (Target Architecture)

1. **Backbone (`Qwen3-8B` NVFP4 in CERE):** Sub-5 GB weight footprint in NVFP4 on Blackwell (`sm_120`), leaving massive KV-cache headroom for multi-minute multimodal duplex sessions alongside local Fusen tiers.
2. **Vision Sidecar (`SigLIP2`):** Encodes 1 fps video/screen frames into compact visual patch tokens injected at each 1-second duplex boundary.
3. **Audio Sidecar (`Whisper-encoder`):** Streams continuous 1-second PCM audio frames into acoustic embeddings directly into the CERE KV prefix without waiting for end-of-utterance VAD.
4. **Duplex 1s KV-Slice Append Engine:** Interleaves `[AUDIO_1S | VISION_1S | LISTEN_OR_SPEAK_TOKENS | DELEGATE_RESULT]` slices into a persistent paged KV cache, allowing instant barge-in / semantic interruption (triggering `POST /v1/venus/delegate/{id}/cancel`) and non-blocking `<delegate_result>` injection at the next 1-second slice boundary.
5. **Vocoder Sidecar (`S3 Flow-Matching Vocoder`):** Synthesizes streaming discrete speech tokens emitted by CERE into 24 kHz waveform chunks with `<120 ms` first-packet audio latency, keeping end-to-end mouth-to-ear latency under `300 ms`.
