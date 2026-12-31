# Axon OS Native Default Apps (`apps/`)

**Architecture: Monorepo Today, Zero-Coupling `.axapp` Contract Boundary (Option A + D)**

All first-party Axon OS default apps live in `apps/` inside this repository for atomic development, while **strictly dogfooding the public third-party `.axapp` contract**:

1. **Zero Private OS Coupling:** No app under `apps/` may import private OS source paths or Rust internals. Enforced statically by `axonctl app audit apps`.
2. **Declarative Capability Allowlist (`app.axon.json`):** Every app declares least-privilege capabilities strictly from `["fs.read", "fs.write", "net.tailscale", "ui.wayland", "intent.emit", "kv.local"]`, typed OS `intents`, and `"provenance_on_hover": true`.
3. **Public Control-Plane Contract Only:** Apps communicate exclusively with `axond` / `axon-mc` public authenticated Bearer HTTP/SSE or `AF_UNIX` RPC endpoints, with 100% offline local fallback and zero external CDN dependencies.
4. **Signed `.axapp` Packaging:** Every app builds into a content-addressed Merkle + HMAC-SHA256 signed `.axapp` bundle via `apps/build_all_axapps.sh`.

## Default App Suite

| App ID | Directory | Kind | Purpose |
|---|---|---|---|
| `axon.notes` | `apps/axon-notes` | `wasm_ui` | Local-first Markdown notes + `Super+V` voice capture + BM25 semantic search + Merkle sync |
| `axon.files` | `apps/axon-files` | `wasm_ui` | World-aware file browser with Provenance-on-Hover, `< 1 ms` Time-Travel undo, `.conflict.<peer>` merge & Firecracker KVM dispatch |
| `axon.edit` | `apps/axon-edit` | `wasm_ui` | Fast text/code/diff viewer + 3-way Morning Diff Card reviewer (`/api/snapshot`, `/api/rsi/approve`, `/api/rsi/dismiss`) |
| `axon.vault` | `apps/axon-vault` | `wasm_ui` | Human UI over `PersistentKeyring` (`AES-256-GCM`), Ed25519 CTAP2 passkeys & host-pinned agent tokens |
| `axon.capture` | `apps/axon-capture` | `wayland_native` | Region screenshot + GPU-0 VA-API recorder with password-manager auto-redaction & local OCR/VLM |
| `axon.preview` | `apps/axon-preview` | `wasm_ui` | Instant `Spacebar` Quick-Look viewer for Markdown, JSON/CSV, images & `.ax` files |
| `axon.pim` | `apps/axon-pim` | `wasm_ui` | Unified Mail, Calendar & Contacts with 10-provider 2-way sync, `CONFIRM_*` outbox & Conflict Resolver |
| `axon.browser` | `apps/axon-browser` | `wasm_ui` | Dual-Mode Semantic-First + Chromium CDP Browser with Spaces, AdBlock, Agent Firewall & Encrypted Tab Sync |
| `axon.companion` | `apps/axon-companion` | `wasm_ui` | Offline-first Z Fold7 & Mobile Tailscale Companion PWA for Morning Diffs, VIP Alerts, Notes & Panic Kill |

## Build, Audit & Verify

```bash
bash apps/build_all_axapps.sh --self-test
bash apps/build_all_axapps.sh --build dist/v0.3.0/apps
```

## Future Standalone Repo Split (Zero Refactor)

Because every app strictly honors the zero-coupling `.axapp` boundary, extracting `apps/` into a standalone `axon-apps` repository is a single command:

```bash
git subtree split --prefix=apps -b axon-apps
```
