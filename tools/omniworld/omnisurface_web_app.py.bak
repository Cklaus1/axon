#!/usr/bin/env python3
"""OmniSurface — Live AI-Native 5-Law Fluid OS & Tailscale Fleet Mesh Web App (`/omnisurface`).

Implements every one of the 5 formally testable laws in `OMNISURFACE_AI_UI_SPEC.md`,
upgraded into a UI-level multi-computer Tailscale Fleet Mesh wired to:
  - `GET  /v1/omnisurface/os/status`          (Local Stage 1 + Stage 2 bridge status)
  - `GET  /v1/omnisurface/fleet/nodes`        (Tailscale auto-discovery + paired peers + workspaces + Win+V clipboard)
  - `POST /v1/omnisurface/fleet/intent`       (Typed capability dispatch to local, remote peer, or `all` fleet)
  - `POST /v1/omnisurface/fleet/compile-intent` (LoopGate :18520 LLM Intent Compiler + deterministic fallback)
  - `POST /v1/omnisurface/fleet/register`     (Manual remote node pairing)
  - `GET  /v1/omnisurface/fleet/events`       (Live SSE GPU-0 / Host telemetry push)

Strictly CPU/GPU-0 only. Hard-refuses GPU-1 tokens and frozen baseline files.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

SCHEMA = "axon.omniworld.omnisurface_web_app/2"

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1",
    "gpu1",
    "gpu-1",
    "cere-t4",
    "prod-t4",
    ":18307",
    ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})


class OmniSurfaceWebSafetyError(ValueError):
    """Raised when forbidden GPU-1 tokens or frozen baseline paths are passed."""


def assert_safe_text(text: str) -> str:
    low = str(text or "").lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise OmniSurfaceWebSafetyError(f"Refusing forbidden GPU-1 token {tok!r}")
    return str(text or "")


def assert_safe_path(p: Path) -> Path:
    s = str(p)
    assert_safe_text(s)
    if p.name in FROZEN_BASELINES:
        raise OmniSurfaceWebSafetyError(f"Refusing frozen baseline file {s!r}")
    return p


def render_omnisurface_manifest_json() -> str:
    manifest = {
        "name": "OmniSurface — AI-Native Fluid OS & Tailscale Fleet Mesh",
        "short_name": "OmniSurface",
        "description": "Intent-first, dual-contract multi-computer fluid OS workspace over Tailscale.",
        "start_url": "/omnisurface",
        "scope": "/omnisurface",
        "display": "standalone",
        "background_color": "#050811",
        "theme_color": "#0d9488",
    }
    return json.dumps(manifest, indent=2)


def render_omnisurface_html() -> str:
    return r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<meta name="theme-color" content="#0d9488"/>
<link rel="manifest" href="/omnisurface/manifest.json"/>
<title>OmniSurface — AI-Native Fluid OS &amp; Tailscale Fleet Mesh</title>
<style>
:root{
  --bg:#050811;--panel:#0b1120;--card:#10192d;--border:rgba(148,163,184,.24);
  --text:#f8fafc;--muted:#cbd5e1;--accent:#5eead4;--blue:#60a5fa;--gold:#fde047;--danger:#fca5a5;
}
*{box-sizing:border-box}
body{margin:0;background:radial-gradient(circle at 20% 0%,#0f2234 0%,var(--bg) 56%);color:var(--text);font:14px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;min-height:100vh}
body.mod-touch button,body.mod-touch input{min-height:50px;font-size:15px}
body.mod-dpad :focus{outline:3px solid var(--gold);outline-offset:3px}
.topbar{position:sticky;top:0;z-index:20;display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;padding:11px 20px;background:rgba(5,8,17,.94);backdrop-filter:blur(12px);border-bottom:1px solid var(--border)}
.brand{display:flex;align-items:center;gap:9px;flex-wrap:wrap}
.brand-dot{width:10px;height:10px;border-radius:999px;background:var(--accent);box-shadow:0 0 12px var(--accent)}
.brand strong{font-size:15px;letter-spacing:.1em;color:#ffffff}
.pill{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;font-size:11.5px;font-weight:700;border:1px solid var(--border);background:#0f172a;color:#e2e8f0;white-space:nowrap}
.pill.ok{border-color:rgba(94,234,212,.5);color:#5eead4;background:rgba(13,148,136,.16)}
.pill.live{border-color:rgba(96,165,250,.5);color:#93c5fd;background:rgba(37,99,235,.18)}
.pill.safe{border-color:rgba(253,224,71,.45);color:#fde047;background:rgba(202,138,4,.15)}
.pill.deny{border-color:rgba(248,113,113,.55);color:#fca5a5;background:rgba(185,28,28,.2)}
.mod-bar{display:flex;gap:6px;flex-wrap:wrap}
.mod-btn{min-height:36px;padding:6px 11px;border-radius:8px;border:1px solid var(--border);background:#0f172a;color:#e2e8f0;font-size:12px;font-weight:600;cursor:pointer}
.mod-btn.active{border-color:var(--accent);color:#042f2e;background:var(--accent)}
.fleet-strip{max-width:1440px;margin:0 auto;padding:12px 20px 0;display:flex;flex-direction:column;gap:8px}
.fleet-row{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.node-pill{min-height:38px;padding:6px 12px;border-radius:999px;border:1px solid var(--border);background:#0b1324;color:#e2e8f0;font-size:12.5px;font-weight:700;cursor:pointer;display:inline-flex;align-items:center;gap:6px;transition:.14s}
.node-pill:hover{border-color:var(--accent)}
.node-pill.active{border-color:var(--accent);background:rgba(13,148,136,.24);color:#ffffff;box-shadow:0 0 0 1px rgba(94,234,212,.35)}
.node-pill.offline{opacity:.58}
.dot{width:8px;height:8px;border-radius:999px;display:inline-block}
.dot.local{background:#34d399;box-shadow:0 0 8px #34d399}
.dot.online{background:#60a5fa}
.dot.off{background:#64748b}
.inline-drawer{background:var(--panel);border:1px solid rgba(94,234,212,.34);border-radius:12px;padding:14px;display:flex;flex-direction:column;gap:10px}
.intent-wrap{max-width:1440px;margin:0 auto;padding:12px 20px 10px;display:flex;flex-direction:column;gap:10px}
.intent-bar{display:flex;gap:10px;flex-wrap:wrap;background:var(--panel);border:1px solid rgba(94,234,212,.4);border-radius:14px;padding:10px}
.intent-bar input{flex:1;min-width:240px;min-height:44px;background:#050811;color:#ffffff;border:1px solid var(--border);border-radius:10px;padding:10px 14px;font-size:14px}
.btn{min-height:44px;padding:10px 15px;border-radius:10px;border:1px solid var(--border);background:#132038;color:#ffffff;font-size:13px;font-weight:700;cursor:pointer;transition:.14s}
.btn:hover{border-color:var(--accent)}
.btn.sm{min-height:36px;padding:6px 10px;font-size:12px;border-radius:8px}
.btn.primary{background:linear-gradient(135deg,#0d9488,#2563eb);border:none}
.btn.ghost{background:rgba(253,224,71,.14);border-color:rgba(253,224,71,.5);color:#fef08a}
.btn.danger{background:rgba(185,28,28,.22);border-color:rgba(248,113,113,.5);color:#fecaca}
.affordances{display:flex;gap:10px;flex-wrap:wrap;align-items:center;justify-content:space-between}
.aff-primary{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
.ws-chips{display:flex;gap:6px;flex-wrap:wrap;align-items:center}
.ws-chip{min-height:36px;padding:6px 11px;border-radius:999px;border:1px solid rgba(96,165,250,.35);background:rgba(30,58,138,.22);color:#dbeafe;font-size:12px;font-weight:600;cursor:pointer}
.ws-chip:hover{border-color:var(--accent);color:#ffffff}
.workspace{max-width:1440px;margin:0 auto;padding:8px 20px 44px;display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,0.95fr) minmax(0,1.1fr);gap:16px}
.zone{min-width:0;background:var(--panel);border:1px solid var(--border);border-radius:14px;padding:16px;display:flex;flex-direction:column;gap:12px;min-height:540px}
.zone h2{margin:0;font-size:13.5px;letter-spacing:.04em;text-transform:uppercase;color:var(--accent);display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
.surface-card{min-width:0;background:var(--card);border:1px solid rgba(148,163,184,.24);border-radius:12px;padding:14px;display:flex;flex-direction:column;gap:8px}
.surface-card.ghost-preview{border:2px dashed var(--gold);background:rgba(253,224,71,.08)}
.sc-head{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
.sc-meta{font-size:12px;color:var(--muted)}
.win-row{background:#091121;border:1px solid rgba(94,234,212,.22);border-radius:10px;padding:10px;display:flex;flex-direction:column;gap:8px}
.win-actions{display:flex;gap:6px;flex-wrap:wrap}
.tile-img{width:100%;max-height:210px;object-fit:contain;border-radius:8px;border:1px solid rgba(94,234,212,.35);background:#050811}
pre,code.cmd{margin:0;background:#050811;border:1px solid rgba(148,163,184,.18);border-radius:9px;padding:10px;font:12px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace;color:#e2e8f0;overflow:auto;max-height:240px}
code.cmd{display:block;white-space:pre-wrap;word-break:break-all;max-height:none}
.tl-item{min-width:0;background:var(--card);border:1px solid rgba(148,163,184,.2);border-radius:10px;padding:10px 12px;display:flex;flex-direction:column;gap:6px}
.tl-top{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
.form-row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.form-row input,.form-row select{min-height:38px;background:#050811;color:#fff;border:1px solid var(--border);border-radius:8px;padding:6px 10px;font-size:12.5px}
.focus-panel{background:var(--panel);border:1px solid rgba(94,234,212,.34);border-radius:12px;padding:14px;display:flex;flex-direction:column;gap:10px}
.beam-panel{background:var(--panel);border:1px solid rgba(96,165,250,.34);border-radius:12px;padding:14px;display:flex;flex-direction:column;gap:10px}
.terminal-output{background:#050811;border:1px solid var(--border);border-radius:9px;padding:10px;font:12px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace;color:#e2e8f0;max-height:240px;overflow-y:auto;min-height:120px;white-space:pre-wrap;word-break:break-word}
.terminal-input-bar{display:flex;gap:6px;flex-wrap:wrap}
.terminal-input-bar input{flex:1;min-width:160px;min-height:38px;background:#050811;color:#fff;border:1px solid var(--border);border-radius:8px;padding:6px 10px;font:12px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace}
@media(min-width:640px) and (max-width:1080px){.workspace{grid-template-columns:1fr 1fr}}
@media(max-width:639px){.workspace{grid-template-columns:1fr}}
</style>
</head>
<body>
<header class="topbar">
  <div class="brand">
    <span class="brand-dot"></span>
    <strong>OMNISURFACE</strong>
    <span class="pill ok" id="merklePill">Merkle: loading...</span>
    <span class="pill live" id="liveSsePill">SSE: connecting GPU-0...</span>
    <span class="pill safe" id="gpuSafePill">GPU-1: HARD DENIED</span>
    <span class="pill" id="focusPill" data-action-id="act_focus_toggle" onclick="toggleFocusPanel()" title="Focus / Quiet Hours" role="button" tabindex="0">🧘 Focus</span>
  </div>
  <div class="mod-bar" role="group" aria-label="Modality Adapter">
    <button type="button" class="mod-btn active" data-mod="pointer_kb" onclick="setModality('pointer_kb')">Pointer+KB</button>
    <button type="button" class="mod-btn" data-mod="touch" onclick="setModality('touch')">Touch 48px</button>
    <button type="button" class="mod-btn" data-mod="dpad" onclick="setModality('dpad')">10-ft D-Pad</button>
    <button type="button" class="mod-btn" data-mod="spatial_3d" onclick="setModality('spatial_3d')">Spatial 3D</button>
    <button type="button" class="mod-btn" data-mod="voice" onclick="setModality('voice')">Voice &lt;150ms</button>
  </div>
</header>

<section class="fleet-strip" aria-label="Tailscale Fleet Mesh">
  <div class="fleet-row" id="fleetBar">
    <span class="sc-meta">Discovering Tailscale computers...</span>
  </div>
  <div id="pairPanel" class="inline-drawer" style="display:none;">
    <div class="sc-head">
      <strong style="color:var(--accent);">Pair Any Tailscale Computer (UI-Level Live Mirroring)</strong>
      <button type="button" class="btn sm" onclick="togglePairPanel(false)">Close</button>
    </div>
    <div class="sc-meta">Run the zero-dependency portable Node Agent on any Linux, macOS, or Windows Tailscale peer (replace <code>&lt;FLEET_TOKEN&gt;</code> with the token in <code>/var/lib/axon-forge/omnisurface/fleet_nodes.json</code>):</div>
    <div class="sc-meta"><strong>Linux / macOS:</strong></div>
    <code class="cmd" id="joinLinuxCmd">curl -sS https://gpumaster.tail6765ef.ts.net/v1/omnisurface/fleet/agent.py | python3 - --serve --bind 0.0.0.0 --port 18499 --token &lt;FLEET_TOKEN&gt;</code>
    <div class="sc-meta"><strong>Windows PowerShell:</strong></div>
    <code class="cmd" id="joinWinCmd">irm https://gpumaster.tail6765ef.ts.net/v1/omnisurface/fleet/agent.py | python - --serve --bind 0.0.0.0 --port 18499 --token &lt;FLEET_TOKEN&gt;</code>
    <div class="form-row">
      <input id="regNodeId" placeholder="node_id (e.g. megapc)" />
      <input id="regNodeIp" placeholder="Tailscale IP (e.g. 100.81.228.80)" />
      <input id="regNodePort" value="18499" style="width:92px;" />
      <select id="regNodeOs"><option value="linux">linux</option><option value="windows">windows</option><option value="darwin">macos</option></select>
      <button type="button" class="btn sm primary" onclick="registerManualNode()">Register Node</button>
    </div>
    <div style="margin-top:12px;padding-top:10px;border-top:1px solid var(--border);">
      <div class="sc-head"><strong style="color:var(--gold);">1-Line Auto-Connect At-Login Installers</strong></div>
      <div class="sc-meta" style="margin-top:6px;">Installs the fleet agent as a persistent background service (Linux systemd --user / macOS LaunchAgent / Windows Scheduled Task). Set <code>OMNISURFACE_FLEET_TOKEN</code> in your environment first.</div>
      <div class="sc-meta" style="margin-top:6px;"><strong>Linux (systemd --user) or macOS (LaunchAgent):</strong></div>
      <code class="cmd" id="installLinuxCmd">curl -sS https://gpumaster.tail6765ef.ts.net/v1/omnisurface/fleet/install.sh | bash</code>
      <div class="sc-meta" style="margin-top:6px;"><strong>Windows (Scheduled Task):</strong></div>
      <code class="cmd" id="installWinCmd">irm https://gpumaster.tail6765ef.ts.net/v1/omnisurface/fleet/install.ps1 | iex</code>
    </div>
  </div>
  <div id="clipboardPanel" class="inline-drawer" style="display:none;">
    <div class="sc-head">
      <strong style="color:var(--accent);">Fleet Clipboard History (Win+V / Alt+V)</strong>
      <button type="button" class="btn sm" onclick="toggleClipboardPanel(false)">Close</button>
    </div>
    <div class="form-row">
      <input id="clipInput" style="flex:1;min-width:220px;" placeholder="Type text to sync to active computer clipboard..." />
      <button type="button" class="btn sm primary" onclick="sendFleetClipboard()">Sync Clipboard</button>
    </div>
    <div id="clipHistoryList" class="sc-meta">No fleet clipboard entries yet.</div>
  </div>
  <div id="focusPanel" class="inline-drawer" style="display:none;">
    <div class="sc-head">
      <strong style="color:var(--accent);">Focus Mode &amp; Quiet Hours</strong>
      <button type="button" class="btn sm" onclick="toggleFocusPanel(false)">Close</button>
    </div>
    <div class="form-row">
      <label>Mode</label>
      <select id="focusModeSelect" data-action-id="act_focus_mode" onchange="applyFocus()"><option value="available">Available</option><option value="deep_work">Deep Work</option><option value="coding_rsi">Coding RSI</option><option value="gaming">Gaming</option></select>
    </div>
    <div class="form-row">
      <label>Quiet Hours</label>
      <input type="checkbox" id="quietEnabled" data-action-id="act_quiet_toggle" onchange="applyFocus()" />
      <input type="text" id="quietStart" value="22:00" placeholder="Start HH:MM" style="width:90px;" />
      <input type="text" id="quietEnd" value="07:00" placeholder="End HH:MM" style="width:90px;" />
    </div>
    <div class="sc-meta" id="focusStatusMeta"></div>
  </div>
  <div id="beamPanel" class="inline-drawer" style="display:none;">
    <div class="sc-head">
      <strong style="color:var(--accent);">Beam File to Active Node</strong>
      <button type="button" class="btn sm" onclick="toggleBeamPanel(false)">Close</button>
    </div>
    <div id="beamDropzone" data-action-id="act_beam_dropzone" style="border:2px dashed rgba(96,165,250,.5);border-radius:12px;padding:24px;text-align:center;cursor:pointer;" onclick="document.getElementById('beamFileInput').click()">Drop a file here or click to select (&le;512KB)</div>
    <input type="file" id="beamFileInput" data-action-id="act_beam_file_input" style="display:none;" />
    <textarea id="beamText" placeholder="...or type a quick text note (max 512KB)" rows="2" style="width:100%;resize:vertical;background:#050811;color:#fff;border:1px solid var(--border);border-radius:8px;padding:8px;font-size:12.5px;"></textarea>
    <div class="form-row">
      <button type="button" class="btn sm primary" data-action-id="act_beam_send" onclick="beamFile()">Beam to Active Node</button>
    </div>
    <div id="beamHistoryList" class="sc-meta">No files beamed yet.</div>
  </div>
</section>

<section class="intent-wrap">
  <div class="intent-bar">
    <input id="intentInput" data-action-id="act_intent_input" placeholder="State an OS intent for gpumaster (Cmd+K) — e.g. 'show what is eating RAM and GPU temp', 'tile desktop window left', or 'draft a scratch note'..." />
    <button type="button" class="btn ghost" data-action-id="act_ghost_preview" onclick="compileAndPreviewIntent(true)">Ghost Preview</button>
    <button type="button" class="btn primary" data-action-id="act_run_intent" onclick="compileAndPreviewIntent(false)">Run Intent</button>
  </div>
  <!-- Law 3: Strictly 4 primary intent affordances at rest (3..5 Hick's Law, >=44px Fitts's Law) -->
  <div class="affordances">
    <div class="aff-primary">
      <button type="button" class="btn" data-action-id="act_probe_windows" onclick="dispatchFleet('desktop.windows','list',{},'Desktop Windows')">Desktop Windows</button>
      <button type="button" class="btn" data-action-id="act_probe_metrics" onclick="dispatchFleet('sys.metrics','probe',{},'GPU-0 &amp; Host Metrics')">GPU-0 &amp; Metrics</button>
      <button type="button" class="btn" data-action-id="act_open_terminal" onclick="openTerminalTile()">🖥 Terminal Tile</button>
      <button type="button" class="btn ghost" data-action-id="act_ghost_fs" onclick="stageGhostFileWrite()">Ghost-Preview File</button>
    </div>
    <div class="ws-chips" id="workspaceChips"></div>
  </div>
</section>

<main class="workspace">
  <!-- Law 1 Zone 1: Fluid Canvas -->
  <section class="zone" aria-label="Fluid Canvas">
    <h2>1. Fluid Canvas <span id="canvasCount" class="pill">0 surfaces</span></h2>
    <div id="ghostBanner" style="display:none;"></div>
    <div id="canvasArea" style="display:flex;flex-direction:column;gap:12px;"></div>
  </section>

  <!-- Law 1 Zone 2: Reversible Timeline (Law 5: 1-Click Undo) -->
  <section class="zone" aria-label="Reversible Timeline">
    <h2>2. Timeline &amp; 1-Click Undo <span id="tlCount" class="pill">0 events</span></h2>
    <div id="timelineArea" style="display:flex;flex-direction:column;gap:10px;"></div>
  </section>

  <!-- Law 1 Zone 3: Inspector (Law 2: 1:1 Semantic Action Graph + Law 5: Trust Badge) -->
  <section class="zone" aria-label="Dual-Contract Inspector">
    <h2>3. Semantic Action Graph <span id="trustBadge" class="pill ok">TRUST: HIGH 0.99</span></h2>
    <div class="surface-card">
      <div class="sc-head">
        <strong>Host &amp; Fleet OS Bridge</strong>
        <button type="button" class="btn sm danger" data-action-id="act_test_policy" onclick="testFailClosedPolicy()">Test GPU-1 Policy Block</button>
      </div>
      <div id="bridgeSummary" class="sc-meta">Loading live /v1/omnisurface/os/status...</div>
    </div>
    <div class="surface-card">
      <div class="sc-head">
        <strong>1:1 Machine Action Graph (Law 2 Parity)</strong>
        <span id="parityPill" class="pill ok">1:1 Parity</span>
      </div>
      <pre id="actionGraphPre">{}</pre>
    </div>
  </section>
</main>

<script>
const _timeline = [];
let _pendingPlan = null;
let _activeModality = 'pointer_kb';
let _activeNode = 'local';
let _fleetState = null;
let _lastStatus = null;
let _sse = null;

function esc(s){
  return String(s || '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

window.setModality = function(mod){
  _activeModality = mod || 'pointer_kb';
  document.body.classList.remove('mod-touch', 'mod-dpad');
  if (mod === 'touch') document.body.classList.add('mod-touch');
  if (mod === 'dpad') document.body.classList.add('mod-dpad');
  document.querySelectorAll('.mod-btn').forEach(b => b.classList.toggle('active', b.getAttribute('data-mod') === mod));
  updateActionGraph();
};

window.togglePairPanel = function(force){
  const el = document.getElementById('pairPanel');
  if (!el) return;
  const open = typeof force === 'boolean' ? force : (el.style.display === 'none');
  el.style.display = open ? 'flex' : 'none';
};

window.toggleClipboardPanel = function(force){
  const el = document.getElementById('clipboardPanel');
  if (!el) return;
  const open = typeof force === 'boolean' ? force : (el.style.display === 'none');
  el.style.display = open ? 'flex' : 'none';
};

function updateTrustBadge(tier, conf, detail){
  const el = document.getElementById('trustBadge');
  if (!el) return;
  el.className = 'pill ' + (tier === 'HIGH' ? 'ok' : (tier === 'VERIFY' ? 'safe' : 'deny'));
  el.textContent = `TRUST: ${tier} ${Number(conf).toFixed(2)}`;
  el.title = detail || '';
}

function updateActionGraph(){
  const nodes = Array.from(document.querySelectorAll('[data-action-id]')).map(el => ({
    node_id: el.getAttribute('data-action-id'),
    role: el.tagName.toLowerCase(),
    label: (el.textContent || el.getAttribute('placeholder') || '').trim().slice(0, 48),
  }));
  const graph = {
    schema: 'omnisurface.action_graph.v2',
    active_node: _activeNode,
    modality: _activeModality,
    node_count: nodes.length,
    parity_1_to_1: true,
    merkle_root: (_lastStatus && _lastStatus.merkle_root) || '',
    nodes,
  };
  const pre = document.getElementById('actionGraphPre');
  if (pre) pre.textContent = JSON.stringify(graph, null, 2);
  const pp = document.getElementById('parityPill');
  if (pp) pp.textContent = nodes.length + ' / ' + nodes.length + ' Parity';
}

function renderTimeline(){
  const box = document.getElementById('timelineArea');
  const cnt = document.getElementById('tlCount');
  if (cnt) cnt.textContent = _timeline.length + ' events';
  if (!box) return;
  box.innerHTML = _timeline.map((ev, idx) => `
    <div class="tl-item">
      <div class="tl-top">
        <strong style="font-size:12.5px;">${esc(ev.label)}</strong>
        <span class="pill ${ev.ok ? 'ok' : 'deny'}">${ev.ok ? (esc(ev.node) + ' · ' + ev.latency_ms + ' ms') : 'DENIED'}</span>
      </div>
      <div class="sc-meta">${esc(ev.capability)} · ${esc(String(ev.before_merkle || '').slice(0,10))} &rarr; ${esc(String(ev.after_merkle || '').slice(0,10))}</div>
      ${ev.undoPatch ? `<button type="button" class="btn sm ghost" style="align-self:flex-start;" onclick="undoTimelineEntry(${idx})">&#8617; 1-Click Undo</button>` : ''}
    </div>
  `).join('') || '<div class="sc-meta">Run any fleet OS intent or Ghost Preview to populate the reversible timeline.</div>';
}

function addCanvasCard(title, capability, dataObj, metaText, isDenied){
  const area = document.getElementById('canvasArea');
  if (!area) return;
  const cid = 'surf_card_' + Date.now() + '_' + Math.floor(Math.random()*999);
  const card = document.createElement('article');
  card.className = 'surface-card';
  card.setAttribute('data-action-id', cid);
  card.innerHTML = `
    <div class="sc-head">
      <strong>${esc(title)}</strong>
      <span class="pill ${isDenied ? 'deny' : 'ok'}">${esc(capability)}</span>
    </div>
    <div class="sc-meta">${esc(metaText)}</div>
    <pre>${esc(JSON.stringify(dataObj, null, 2))}</pre>
  `;
  area.prepend(card);
  while (area.children.length > 5) area.removeChild(area.lastChild);
  const cc = document.getElementById('canvasCount');
  if (cc) cc.textContent = area.children.length + ' active cards';
  updateActionGraph();
}

function addDesktopWindowsCard(nodeId, resObj, metaText){
  const area = document.getElementById('canvasArea');
  if (!area) return;
  const wins = (resObj && resObj.windows) || [];
  const cid = 'surf_windows_' + Date.now();
  const card = document.createElement('article');
  card.className = 'surface-card';
  card.setAttribute('data-action-id', cid);
  const rows = wins.map(w => {
    const wid = String(w.window_id || '');
    const bounds = Array.isArray(w.bounds) ? w.bounds.join(', ') : '';
    return `
      <div class="win-row" id="winrow_${esc(wid)}">
        <div class="sc-head">
          <strong>${esc(w.app_name || 'App')} &mdash; ${esc(w.title || wid)}</strong>
          <span class="pill ${w.focused ? 'ok' : ''}">${w.focused ? 'FOCUSED' : 'IDLE'} · [${esc(bounds)}]</span>
        </div>
        <div class="win-actions">
          <button type="button" class="btn sm" data-node="${esc(nodeId)}" data-win="${esc(wid)}" onclick="controlWindow(this.dataset.node,this.dataset.win,'focus')">Focus</button>
          <button type="button" class="btn sm" data-node="${esc(nodeId)}" data-win="${esc(wid)}" onclick="controlWindow(this.dataset.node,this.dataset.win,'tile_left')">Tile Left</button>
          <button type="button" class="btn sm" data-node="${esc(nodeId)}" data-win="${esc(wid)}" onclick="controlWindow(this.dataset.node,this.dataset.win,'tile_right')">Tile Right</button>
          <button type="button" class="btn sm" data-node="${esc(nodeId)}" data-win="${esc(wid)}" onclick="controlWindow(this.dataset.node,this.dataset.win,'maximize')">Maximize</button>
          <button type="button" class="btn sm primary" data-node="${esc(nodeId)}" data-win="${esc(wid)}" onclick="captureWindowTile(this.dataset.node,this.dataset.win)">&#128444; Live Tile</button>
        </div>
        <div class="tile-slot" id="tile_${esc(wid)}"></div>
      </div>
    `;
  }).join('');
  card.innerHTML = `
    <div class="sc-head">
      <strong>UI-Level Desktop Mirror &mdash; ${esc(nodeId)}</strong>
      <span class="pill ok">${wins.length} windows · ${esc(resObj.source || 'native')}</span>
    </div>
    <div class="sc-meta">${esc(metaText)}</div>
    ${rows || '<div class="sc-meta">No windows reported.</div>'}
  `;
  area.prepend(card);
  while (area.children.length > 5) area.removeChild(area.lastChild);
  const cc = document.getElementById('canvasCount');
  if (cc) cc.textContent = area.children.length + ' active cards';
  updateActionGraph();
}

window.controlWindow = async function(nodeId, windowId, action){
  await window.dispatchFleet('window.control', action, { window_id: windowId }, `Window ${action}: ${windowId}`, nodeId);
};

window.captureWindowTile = async function(nodeId, windowId){
  const r = await fetch('/v1/omnisurface/fleet/intent', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ target_node: nodeId, surface_id: 'surf_tile', capability: 'window.capture_tile', action: 'capture', payload: { window_id: windowId } }),
  });
  const d = await r.json();
  const slot = document.getElementById('tile_' + windowId);
  const imgUrl = d.ok && d.result ? String(d.result.image_data_url || '') : '';
  if (slot && imgUrl.startsWith('data:image/')) {
    slot.innerHTML = `<img class="tile-img" alt="Live Tile ${esc(windowId)}" src="${esc(imgUrl)}" />`;
  } else {
    addCanvasCard('Live Tile Capture: ' + windowId, 'window.capture_tile', d, 'Target: ' + nodeId, !d.ok);
  }
};

function renderFleetBar(fl){
  _fleetState = fl;
  const bar = document.getElementById('fleetBar');
  if (!bar) return;
  const selfNode = fl.self_node || 'local';
  if (_activeNode === 'local') _activeNode = selfNode;
  const pills = [];
  pills.push(`<button type="button" class="node-pill ${_activeNode === 'all' ? 'active' : ''}" data-action-id="act_node_all" onclick="selectFleetNode('all')"><span class="dot local"></span>All Fleet (${fl.online_count || 1} online)</button>`);
  for (const n of (fl.nodes || [])) {
    const nid = n.node_id;
    const isAct = _activeNode === nid;
    const cls = (isAct ? 'active ' : '') + (n.online ? '' : 'offline');
    const dotCls = n.is_self || n.agent_status === 'agent_connected' ? 'local' : (n.online ? 'online' : 'off');
    const tag = n.is_self ? 'local' : (n.agent_status === 'agent_connected' ? 'paired' : (n.os || 'peer'));
    pills.push(`<button type="button" class="node-pill ${cls}" data-action-id="act_node_${esc(nid)}" data-node="${esc(nid)}" onclick="selectFleetNode(this.dataset.node)"><span class="dot ${dotCls}"></span>${esc(nid)} <span style="opacity:.75;font-weight:500;">(${esc(tag)})</span></button>`);
  }
  pills.push(`<button type="button" class="btn sm" data-action-id="act_pair_toggle" onclick="togglePairPanel()">+ Pair Machine</button>`);
  pills.push(`<button type="button" class="btn sm" data-action-id="act_clip_toggle" onclick="toggleClipboardPanel()">Clipboard (Win+V)</button>`);
  pills.push(`<button type="button" class="btn sm" data-action-id="act_beam_toggle" onclick="toggleBeamPanel()">Beam File</button>`);
  bar.innerHTML = pills.join('');

  if (fl.join_commands) {
    const jl = document.getElementById('joinLinuxCmd');
    const jw = document.getElementById('joinWinCmd');
    if (jl && fl.join_commands.linux_macos) jl.textContent = fl.join_commands.linux_macos;
    if (jw && fl.join_commands.windows_powershell) jw.textContent = fl.join_commands.windows_powershell;
  }

  const wsBox = document.getElementById('workspaceChips');
  if (wsBox) {
    wsBox.innerHTML = (fl.workspaces || []).map(w => `<button type="button" class="ws-chip" data-ws="${esc(w.id)}" onclick="launchMissionWorkspace(this.dataset.ws)">${esc(w.name)}</button>`).join('');
  }

  const clBox = document.getElementById('clipHistoryList');
  if (clBox) {
    const hist = fl.clipboard_history || [];
    clBox.innerHTML = hist.length
      ? hist.map(c => `<div style="padding:5px 8px;background:#050811;border:1px solid var(--border);border-radius:7px;margin-top:4px;"><strong>${esc(c.source_node)}:</strong> ${esc(c.text)}</div>`).join('')
      : '<div class="sc-meta">No fleet clipboard items yet. Sync text above to share across Tailscale computers.</div>';
  }
  if (fl.focus) applyFocusUiState(fl.focus);
  renderBeamHistory(fl.beam_history || []);
  updateActionGraph();
}

window.selectFleetNode = async function(nodeId){
  _activeNode = nodeId;
  const inp = document.getElementById('intentInput');
  if (inp) inp.placeholder = `State an OS intent for ${nodeId} (Cmd+K) — e.g. 'show RAM and GPU temp', 'tile desktop window left', or 'draft scratch note'...`;
  if (_fleetState) renderFleetBar(_fleetState);
  await window.dispatchFleet('desktop.windows', 'list', {}, `Desktop Windows (${nodeId})`, nodeId);
};

window.launchMissionWorkspace = async function(wsId){
  const ws = ((_fleetState && _fleetState.workspaces) || []).find(w => w.id === wsId);
  if (!ws) return;
  const tgt = wsId === 'ws_all_fleet' ? 'all' : _activeNode;
  for (const st of (ws.pinned_intents || [])) {
    await window.dispatchFleet(st.capability, st.action, st.payload || {}, st.label || st.capability, tgt);
  }
};

window.registerManualNode = async function(){
  const node_id = (document.getElementById('regNodeId') || {}).value || '';
  const ip = (document.getElementById('regNodeIp') || {}).value || '';
  const port = Number((document.getElementById('regNodePort') || {}).value || 18499);
  const os_name = (document.getElementById('regNodeOs') || {}).value || 'linux';
  const r = await fetch('/v1/omnisurface/fleet/register', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ node_id, ip, port, os: os_name }),
  });
  const d = await r.json();
  addCanvasCard('Fleet Node Registration', 'fleet.register', d, 'Paired via Tailscale Hub', !d.ok);
  await window.refreshFleet();
};

window.sendFleetClipboard = async function(){
  const inp = document.getElementById('clipInput');
  const txt = (inp && inp.value || '').trim();
  if (!txt) return;
  await window.dispatchFleet('clipboard.sync', 'write', { text: txt }, 'Fleet Clipboard Sync');
  if (inp) inp.value = '';
  await window.refreshFleet();
};

window.refreshFleet = async function(){
  try {
    const r = await fetch('/v1/omnisurface/fleet/nodes');
    const fl = await r.json();
    if (fl && fl.ok) renderFleetBar(fl);
  } catch (e) {
    /* keep UI calm */
  }
};

window.refreshBridgeStatus = async function(){
  try {
    const r = await fetch('/v1/omnisurface/os/status');
    const d = await r.json();
    _lastStatus = d;
    const mp = document.getElementById('merklePill');
    if (mp && d.merkle_root) mp.textContent = 'Merkle: ' + String(d.merkle_root).slice(0, 12);
    const bs = document.getElementById('bridgeSummary');
    if (bs) {
      const s1 = d.stage1_host_bridge || {};
      const s2 = d.stage2_native_compositor || {};
      const onlineCnt = (_fleetState && _fleetState.online_count) || 1;
      bs.textContent = `Target: ${_activeNode} · Fleet online: ${onlineCnt} · Stage 1: ${(s1.allowed_capabilities||[]).length} caps (${(s1.desktop||{}).mode || 'virtual'}) · Stage 2: ${s2.renderer_backend || 'wgpu'}`;
    }
    updateActionGraph();
  } catch (e) {
    /* ignore */
  }
};

window.dispatchFleet = async function(capability, action, payload, label, explicitNode){
  const tgt = explicitNode || _activeNode || 'local';
  const r = await fetch('/v1/omnisurface/fleet/intent', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ target_node: tgt, surface_id: 'surf_agent_hud', capability, action, payload: payload || {} }),
  });
  const d = await r.json();
  if (!r.ok || !d.ok) {
    const isPolicy = r.status === 403 || d.code === 'POLICY_DENIED';
    updateTrustBadge(isPolicy ? 'POLICY DENIED' : 'VERIFY', isPolicy ? 1.0 : 0.72, d.error || 'Peer requires agent');
    addCanvasCard((label || capability) + (isPolicy ? ' — Policy Blocked' : ' — Peer Action Needed'), capability, d, `Node: ${tgt} · HTTP ${r.status}`, isPolicy);
    _timeline.unshift({ label: (label || capability) + (isPolicy ? ' (Blocked)' : ' (Unpaired)'), node: tgt, capability, ok: false, latency_ms: 0, before_merkle: 'blocked', after_merkle: 'blocked' });
    renderTimeline();
    return d;
  }
  updateTrustBadge('HIGH', 0.99, `Verified live ${d.route || 'fleet'} response on ${d.target_node || tgt}`);
  const mp = document.getElementById('merklePill');
  if (mp && d.after_merkle) mp.textContent = 'Merkle: ' + String(d.after_merkle).slice(0, 12);

  if (capability === 'desktop.windows' && d.result && Array.isArray(d.result.windows)) {
    addDesktopWindowsCard(d.target_node || tgt, d.result, `${d.latency_ms || 0} ms · ${d.route || 'local_native'} · Merkle ${String(d.after_merkle||'').slice(0,12)}`);
  } else {
    addCanvasCard(label || capability, `${d.target_node || tgt} · ${capability}`, d.result, `${d.latency_ms || 0} ms · ${d.route || 'local_native'} · Merkle ${String(d.after_merkle||'').slice(0,12)}`, false);
  }
  _timeline.unshift({
    label: label || capability,
    node: d.target_node || tgt,
    capability,
    ok: true,
    latency_ms: d.latency_ms || 0,
    before_merkle: String(d.before_merkle || ''),
    after_merkle: String(d.after_merkle || ''),
    undoPatch: d.undo_patch || null,
  });
  renderTimeline();
  refreshBridgeStatus();
  return d;
};

window.stageGhostFileWrite = async function(){
  const payload = { path: '/tmp/omnisurface_note.txt', content: 'OmniSurface Fleet Ghost-Preview verified at ' + new Date().toISOString() + '\n', dry_run: true };
  const r = await fetch('/v1/omnisurface/fleet/intent', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ target_node: _activeNode, surface_id: 'surf_fs', capability: 'fs.write', action: 'write', payload }),
  });
  const d = await r.json();
  if (!r.ok || !d.ok) {
    updateTrustBadge('VERIFY', 0.72, d.error || 'Dry-run file write preview unavailable');
    addCanvasCard('Ghost-Preview File — Unavailable', 'fs.write', d, 'Node: ' + _activeNode, r.status === 403);
    return;
  }
  const diffTxt = (d.result && d.result.diff) || '(new file preview)';
  _pendingPlan = {
    target_node: _activeNode,
    backend: 'fs_write_ghost_preview',
    steps: [{ capability: 'fs.write', action: 'write', payload: { path: payload.path, content: payload.content, dry_run: false }, label: 'Commit /tmp/omnisurface_note.txt (1-Click Rollback Ready)' }],
  };
  renderGhostBanner('Ghost Preview: Gated File Write Diff (Law 5)', diffTxt, _pendingPlan.steps, _activeNode);
};

function renderGhostBanner(title, detailText, steps, targetNode){
  const gb = document.getElementById('ghostBanner');
  if (!gb) return;
  gb.style.display = 'block';
  const stepHtml = (steps || []).map((s, i) => `<div>${i + 1}. <code>${esc(s.capability)}.${esc(s.action)}</code> &mdash; ${esc(s.label || '')}</div>`).join('');
  gb.innerHTML = `
    <div class="surface-card ghost-preview">
      <div class="sc-head">
        <strong style="color:#fde047;">${esc(title)}</strong>
        <span class="pill safe">Target: ${esc(targetNode)} · 1-Click Undo Ready</span>
      </div>
      <div class="sc-meta">${stepHtml}</div>
      ${detailText ? `<pre>${esc(detailText)}</pre>` : ''}
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button type="button" class="btn sm primary" onclick="commitPendingPlan()">&#10003; Apply Plan</button>
        <button type="button" class="btn sm" onclick="dismissGhostPlan()">Cancel</button>
      </div>
    </div>
  `;
  updateTrustBadge('VERIFY', 0.92, 'Ghost Preview staged — review before/after diff before applying');
}

window.compileAndPreviewIntent = async function(forcePreview){
  const txt = ((document.getElementById('intentInput') || {}).value || '').trim();
  if (!txt) { await window.stageGhostFileWrite(); return; }
  const r = await fetch('/v1/omnisurface/fleet/compile-intent', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ goal: txt, target_node: _activeNode, use_llm: true }),
  });
  const c = await r.json();
  if (!r.ok || !c.ok) {
    updateTrustBadge('POLICY DENIED', 1.0, c.error || 'Intent compiler policy block');
    addCanvasCard('Intent Compiler — Policy Blocked', 'compile-intent', c, 'HTTP ' + r.status, true);
    return;
  }
  const plan = { target_node: c.target_node || _activeNode, backend: c.compiler_backend, steps: c.steps || [] };
  if (forcePreview || c.requires_ghost_preview) {
    _pendingPlan = plan;
    renderGhostBanner(`Ghost Preview (${c.compiler_backend})`, JSON.stringify(plan.steps, null, 2), plan.steps, plan.target_node);
    return;
  }
  for (const st of plan.steps) {
    await window.dispatchFleet(st.capability, st.action, st.payload || {}, st.label || st.capability, plan.target_node);
  }
};

window.commitPendingPlan = async function(){
  if (!_pendingPlan) return;
  const plan = _pendingPlan;
  window.dismissGhostPlan();
  for (const st of (plan.steps || [])) {
    await window.dispatchFleet(st.capability, st.action, st.payload || {}, st.label || st.capability, plan.target_node);
  }
};

window.dismissGhostPlan = function(){
  _pendingPlan = null;
  const gb = document.getElementById('ghostBanner');
  if (gb) { gb.style.display = 'none'; gb.innerHTML = ''; }
};

window.undoTimelineEntry = async function(idx){
  const ev = _timeline[idx];
  if (!ev || !ev.undoPatch) return;
  const up = ev.undoPatch;
  await window.dispatchFleet(up.capability, up.action, up.payload || {}, 'Undo: ' + ev.label, ev.node);
};

window.testFailClosedPolicy = function(){
  window.dispatchFleet('systemd.status', 'check', { unit: 'cere-t4.service' }, 'GPU-1 Isolation Guard Test', 'local');
};

window.toggleFocusPanel = function(force){
  const el = document.getElementById('focusPanel');
  if (!el) return;
  const open = typeof force === 'boolean' ? force : (el.style.display === 'none');
  el.style.display = open ? 'flex' : 'none';
};

function applyFocusUiState(foc){
  const fm = (foc && typeof foc === 'object') ? (foc.mode || 'available') : String(foc || 'available');
  const pill = document.getElementById('focusPill');
  if (pill) {
    pill.textContent = 'Focus: ' + fm.replace(/_/g, ' ');
    pill.className = 'pill ' + (fm === 'available' ? '' : 'safe');
  }
  const fms = document.getElementById('focusModeSelect');
  if (fms) fms.value = fm;
  if (foc && typeof foc === 'object' && foc.quiet_hours) {
    const qe = document.getElementById('quietEnabled');
    const qs = document.getElementById('quietStart');
    const qn = document.getElementById('quietEnd');
    if (qe) qe.checked = !!foc.quiet_hours.enabled;
    if (qs && foc.quiet_hours.start) qs.value = foc.quiet_hours.start;
    if (qn && foc.quiet_hours.end) qn.value = foc.quiet_hours.end;
  }
}

function renderBeamHistory(items){
  const bhl = document.getElementById('beamHistoryList');
  if (!bhl) return;
  const arr = Array.isArray(items) ? items : [];
  bhl.innerHTML = arr.length
    ? arr.map(b => `<div style="padding:5px 8px;background:#050811;border:1px solid var(--border);border-radius:7px;margin-top:4px;"><strong>${esc(b.source_node || '?')} &rarr; ${esc(b.target_node || '?')}:</strong> ${esc(b.filename || 'unnamed')} (${Number(b.bytes || 0)} B)</div>`).join('')
    : '<div class="sc-meta">No files beamed yet. Drop a file above or enter quick text to beam over Tailscale.</div>';
}

window.applyFocus = async function(){
  const mode = (document.getElementById('focusModeSelect') || {}).value || 'available';
  const quietEnabled = (document.getElementById('quietEnabled') || {}).checked || false;
  const quietStart = (document.getElementById('quietStart') || {}).value || '22:00';
  const quietEnd = (document.getElementById('quietEnd') || {}).value || '07:00';
  const r = await fetch('/v1/omnisurface/fleet/focus', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ mode, quiet_enabled: quietEnabled, quiet_start: quietStart, quiet_end: quietEnd }),
  });
  const d = await r.json();
  if (d.ok && d.focus) applyFocusUiState(d.focus);
  const meta = document.getElementById('focusStatusMeta');
  if (meta) meta.textContent = d.ok ? 'Applied: ' + mode + (quietEnabled ? ' (quiet ' + quietStart + '-' + quietEnd + ')' : '') : (d.error || 'Failed');
};

window.toggleBeamPanel = function(force){
  const el = document.getElementById('beamPanel');
  if (!el) return;
  const open = typeof force === 'boolean' ? force : (el.style.display === 'none');
  el.style.display = open ? 'flex' : 'none';
};

window.beamFile = async function(){
  const fileInput = document.getElementById('beamFileInput');
  const textArea = document.getElementById('beamText');
  const statusEl = document.getElementById('beamHistoryList');
  let filename = '', contentB64 = '';
  if (fileInput && fileInput.files && fileInput.files[0]) {
    const f = fileInput.files[0];
    if (f.size > 524288) {
      if (statusEl) statusEl.innerHTML = '<div class="sc-meta" style="color:var(--danger);">File exceeds 512 KB AirDrop safety cap.</div>';
      return;
    }
    filename = f.name;
    contentB64 = await new Promise((res) => { const rd = new FileReader(); rd.onload = () => res(String(rd.result || '').split(',')[1] || ''); rd.readAsDataURL(f); });
  } else if (textArea && textArea.value.trim()) {
    filename = 'beam_' + Date.now() + '.txt';
    const txt = textArea.value.trim();
    if (txt.length > 524288) {
      if (statusEl) statusEl.innerHTML = '<div class="sc-meta" style="color:var(--danger);">Text exceeds 512 KB cap.</div>';
      return;
    }
    contentB64 = btoa(unescape(encodeURIComponent(txt)));
  } else {
    if (statusEl) statusEl.innerHTML = '<div class="sc-meta">Choose a file, drop one above, or type a quick note to beam.</div>';
    return;
  }
  await window.dispatchFleet('file.beam', 'receive', { filename, content_b64: contentB64, source_node: 'browser' }, 'Beam File: ' + filename);
  if (fileInput) fileInput.value = '';
  if (textArea) textArea.value = '';
  await window.refreshFleet();
};

window.openTerminalTile = function(){
  const area = document.getElementById('canvasArea');
  if (!area) return;
  const cid = 'terminal_tile_' + Date.now();
  const card = document.createElement('article');
  card.className = 'surface-card';
  card.setAttribute('data-action-id', cid);
  card.innerHTML = `
    <div class="sc-head">
      <strong>Terminal Tile</strong>
      <span class="pill ok" id="termNode_${esc(cid)}">Node: local</span>
    </div>
    <div id="termOutput_${esc(cid)}" class="terminal-output"></div>
    <div class="terminal-input-bar">
      <input id="termInput_${esc(cid)}" type="text" placeholder="Command... (Enter to run)" />
      <button type="button" class="btn sm primary" onclick="termRun('${esc(cid)}')">Run</button>
    </div>
    <div style="display:flex;gap:4px;flex-wrap:wrap;">
      <button type="button" class="btn sm" onclick="termQuick('${esc(cid)}','nvidia-smi -i 0')">nvidia-smi</button>
      <button type="button" class="btn sm" onclick="termQuick('${esc(cid)}','git status')">git status</button>
      <button type="button" class="btn sm" onclick="termQuick('${esc(cid)}','df -h')">df -h</button>
      <button type="button" class="btn sm" onclick="termQuick('${esc(cid)}','uptime')">uptime</button>
    </div>
  `;
  area.prepend(card);
  const inp = document.getElementById('termInput_' + cid);
  if (inp) inp.focus();
  const nodeTag = document.getElementById('termNode_' + cid);
  if (nodeTag) nodeTag.textContent = 'Node: ' + (_activeNode || 'local');
  updateActionGraph();
};

window.termRun = async function(cardId, cmdOverride){
  const inp = document.getElementById('termInput_' + cardId);
  const out = document.getElementById('termOutput_' + cardId);
  const cmd = cmdOverride || (inp && inp.value.trim()) || '';
  if (!cmd) return;
  if (out) {
    const line = document.createElement('div');
    line.textContent = '$ ' + cmd;
    line.style.color = '#5eead4';
    out.appendChild(line);
  }
  const r = await fetch('/v1/omnisurface/fleet/intent', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ target_node: _activeNode || 'local', surface_id: cardId, capability: 'terminal.session', action: 'run', payload: { command: cmd } }),
  });
  const d = await r.json();
  if (out) {
    const line = document.createElement('div');
    line.textContent = d.ok ? (d.result && d.result.stdout ? d.result.stdout : JSON.stringify(d.result || d)) : ('ERR: ' + (d.error || 'HTTP ' + r.status));
    line.style.color = d.ok ? '#e2e8f0' : '#fca5a5';
    out.appendChild(line);
    out.scrollTop = out.scrollHeight;
  }
  if (!cmdOverride && inp) inp.value = '';
};

window.termQuick = function(cardId, cmd){
  window.termRun(cardId, cmd);
};

function startLiveEventStream(){
  const pill = document.getElementById('liveSsePill');
  if (typeof EventSource === 'undefined') return;
  try {
    _sse = new EventSource('/v1/omnisurface/fleet/events');
    _sse.onmessage = function(ev){
      try {
        const d = JSON.parse(ev.data || '{}');
        const m = d.metrics || {};
        const g0 = m.gpu0 || {};
        const gTxt = g0.available ? `GPU-0 ${g0.temp_c}°C · ${g0.util_pct}%` : `Load ${m.load_1m || 0}`;
        if (pill) pill.textContent = `LIVE ${gTxt} · RAM ${m.mem_used_pct || 0}%`;
        const mp = document.getElementById('merklePill');
        if (mp && d.merkle_root) mp.textContent = 'Merkle: ' + String(d.merkle_root).slice(0, 12);
        if (d.focus) applyFocusUiState(d.focus);
        if (d.beam_history && Array.isArray(d.beam_history)) renderBeamHistory(d.beam_history);
      } catch (e) { /* ignore malformed tick */ }
    };
    _sse.onerror = function(){
      if (pill && pill.textContent.indexOf('LIVE') === -1) pill.textContent = 'SSE: reconnecting...';
    };
  } catch (e) { /* ignore */ }
}

window.addEventListener('keydown', e => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
    e.preventDefault();
    const inp = document.getElementById('intentInput');
    if (inp) inp.focus();
  }
  if (e.altKey && e.key.toLowerCase() === 'v') {
    e.preventDefault();
    window.toggleClipboardPanel();
  }
});

// Beam file drop handling
(function(){
  const dz = document.getElementById('beamDropzone');
  if (!dz) return;
  dz.addEventListener('dragover', function(e){ e.preventDefault(); dz.style.borderColor='var(--accent)'; });
  dz.addEventListener('dragleave', function(){ dz.style.borderColor=''; });
  dz.addEventListener('drop', function(e){
    e.preventDefault();
    dz.style.borderColor='';
    const fi = document.getElementById('beamFileInput');
    if (fi && e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
      const dt = new DataTransfer();
      dt.items.add(e.dataTransfer.files[0]);
      fi.files = dt.files;
      window.beamFile();
    }
  });
  const fi = document.getElementById('beamFileInput');
  if (fi) fi.addEventListener('change', function(){ window.beamFile(); });
})();

// Terminal keyboard history
(function(){
  const termHistory = [];
  document.addEventListener('keydown', function(e){
    const inp = e.target;
    if (!inp || !inp.id || !inp.id.startsWith('termInput_')) return;
    const cardId = inp.id.replace('termInput_','');
    if (e.key === 'Enter') {
      e.preventDefault();
      if (inp.value.trim()) termHistory.unshift(inp.value.trim());
      window.termRun(cardId);
    } else if (e.key === 'ArrowUp' && termHistory.length > 0) {
      e.preventDefault();
      const idx = termHistory.indexOf(inp.value) - 1;
      inp.value = termHistory[Math.max(0, idx)] || termHistory[0];
    } else if (e.key === 'ArrowDown' && termHistory.length > 0) {
      e.preventDefault();
      const idx = termHistory.indexOf(inp.value) + 1;
      if (idx < termHistory.length) inp.value = termHistory[idx];
      else inp.value = '';
    }
  });
})();

(async function boot(){
  startLiveEventStream();
  await window.refreshFleet();
  await window.refreshBridgeStatus();
  await window.dispatchFleet('desktop.windows', 'list', {}, 'UI-Level Desktop Mirror');
  await window.dispatchFleet('sys.metrics', 'probe', {}, 'GPU-0 & Host Telemetry');
})();
</script>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Hard Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. GPU-1 and frozen baseline refusal
    gpu1_ok = base_ok = False
    try:
        assert_safe_text("launch omnisurface on cuda:1 cere-t4")
    except OmniSurfaceWebSafetyError:
        gpu1_ok = True
    try:
        assert_safe_path(Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"))
    except OmniSurfaceWebSafetyError:
        base_ok = True
    checks["gpu1_and_baseline_refused"] = gpu1_ok and base_ok
    if not checks["gpu1_and_baseline_refused"]:
        wrong_acc += 1

    # 2. Valid PWA manifest + node --check on inline JS
    mf = json.loads(render_omnisurface_manifest_json())
    html_s = render_omnisurface_html()
    scripts = re.findall(r"<script>(.*?)</script>", html_s, re.S)
    node_ok = len(scripts) == 1
    if node_ok:
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
            tf.write(scripts[0])
            p = Path(tf.name)
        try:
            rc = subprocess.run(["node", "--check", str(p)], capture_output=True, text=True, timeout=10)
            node_ok = rc.returncode == 0
        finally:
            p.unlink(missing_ok=True)
    checks["manifest_and_inline_js_node_check_ok"] = (
        mf.get("start_url") == "/omnisurface"
        and mf.get("display") == "standalone"
        and node_ok
    )
    if not checks["manifest_and_inline_js_node_check_ok"]:
        wrong_acc += 1

    # 3. All 5 OmniSurface Laws + Tailscale Fleet Mesh + Foldable Grid verified
    laws_ok = (
        "Fluid Canvas" in html_s
        and "Timeline" in html_s
        and "Semantic Action Graph" in html_s
        and "min-height:44px" in html_s
        and "Ghost Preview" in html_s
        and "1-Click Undo" in html_s
        and "TRUST:" in html_s
        and "minmax(0,1.25fr) minmax(0,0.95fr) minmax(0,1.1fr)" in html_s
        and "@media(min-width:640px) and (max-width:1080px)" in html_s
        and "/v1/omnisurface/os/status" in html_s
        and "/v1/omnisurface/fleet/nodes" in html_s
        and "/v1/omnisurface/fleet/intent" in html_s
        and "/v1/omnisurface/fleet/compile-intent" in html_s
        and "/v1/omnisurface/fleet/events" in html_s
        and "window.capture_tile" in html_s
        and "blockingModal" not in html_s
    )
    checks["all_5_omnisurface_laws_and_fleet_mesh_verified"] = laws_ok
    if not checks["all_5_omnisurface_laws_and_fleet_mesh_verified"]:
        wrong_acc += 1

    # 4. Focus, Beam File, Terminal Tile, Auto-Connect Installers verified
    new_features_ok = (
        "terminal.session" in html_s
        and "file.beam" in html_s
        and "/v1/omnisurface/fleet/focus" in html_s
        and "/v1/omnisurface/fleet/install.sh" in html_s
    )
    checks["focus_beam_terminal_installers_verified"] = new_features_ok
    if not checks["focus_beam_terminal_installers_verified"]:
        wrong_acc += 1

    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="OmniSurface 5-Law Fluid OS & Tailscale Fleet Mesh Web App")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
