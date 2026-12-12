#!/usr/bin/env python3
"""Melete (Mel) — Standalone Personal Mentor, Advisor & Chief of Staff App.

Completely separated from the CereWorld multi-tenant game platform:
  - Standalone PWA installable at `/mel` (with `/mel/manifest.json`)
  - Owner-only access guard (`check_mel_owner_access` — blocks public/invited game guests with 403)
  - Executive Chief of Staff workspace:
      * Daily Priorities (`P0` / `P1` / `P2`, add / toggle done / delete)
      * Strategic Open Decisions (add / resolve with outcome)
      * Live Spoken Voice Briefing (Kokoro-82M via `/v1/mel/tts`)
      * Mel Settings (Advisor Mode, Kokoro Voice, Photoreal Look preset, Hands-Free default)
  - Zero game/RPG clutter (no Worlds, Play 3D, Avatars, HP bars, or loot).

Strictly CPU/GPU-0 only. Hard-refuses GPU-1 tokens and frozen baseline files.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import html
import json
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

SCHEMA = "melete.chief_of_staff.v1"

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

DEFAULT_STATE_DIR = Path("/var/lib/axon-forge/mel")
DEFAULT_OWNER_HANDLE = "cklaus"

VALID_ADVISOR_MODES: tuple[str, ...] = (
    "chief_of_staff",
    "executive_mentor",
    "devils_advocate",
    "calm_coach",
)
VALID_VOICES: tuple[str, ...] = (
    "af_heart",
    "af_bella",
    "bf_emma",
    "af_sarah",
    "am_adam",
)
VALID_APPEARANCES: tuple[str, ...] = (
    "executive_studio",
    "warm_study",
    "classic_oracle",
)
VALID_PRIORITY_LEVELS: tuple[str, ...] = ("P0", "P1", "P2")

APPEARANCE_PORTRAITS: dict[str, str] = {
    "executive_studio": "/v1/media/files/melete_avatar_layerB_zimage.png",
    "warm_study": "/v1/media/files/melete_avatar_layerB_zimage.png",
    "classic_oracle": "/v1/media/files/melete_avatar_layerB_zimage.png",
}


class MeleteSafetyError(ValueError):
    """Raised when forbidden GPU-1 tokens or frozen baseline paths are passed."""


def assert_safe_text(text: str) -> str:
    low = str(text or "").lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise MeleteSafetyError(f"Refusing forbidden GPU-1 token {tok!r}")
    return str(text or "")


def assert_safe_path(p: Path) -> Path:
    s = str(p)
    assert_safe_text(s)
    if p.name in FROZEN_BASELINES:
        raise MeleteSafetyError(f"Refusing frozen baseline file {s!r}")
    return p


def check_mel_owner_access(user_param: str = "", owner_handle: str = DEFAULT_OWNER_HANDLE) -> dict[str, Any]:
    """Owner-only lock for private Chief of Staff routes.

    Allows empty user_param (owner's direct Tailscale session) or the configured owner handle.
    Refuses any explicit non-owner handle (e.g. invited game players like `alex_explorer` or `guest`).
    """
    owner = str(owner_handle or DEFAULT_OWNER_HANDLE).strip().lstrip("@").lower() or DEFAULT_OWNER_HANDLE
    raw_u = assert_safe_text(str(user_param or "").strip().lstrip("@"))
    if not raw_u or raw_u.lower() == owner:
        return {"ok": True, "status": 200, "owner": owner}
    return {
        "ok": False,
        "status": 403,
        "error": "owner_only_chief_of_staff",
        "message": "Melete is a private personal Chief of Staff workspace accessible only to its owner.",
    }


def _default_state() -> dict[str, Any]:
    now = round(time.time(), 3)
    return {
        "schema": SCHEMA,
        "settings": {
            "advisor_mode": "chief_of_staff",
            "kokoro_voice": "af_heart",
            "appearance_preset": "executive_studio",
            "hands_free_default": True,
            "owner_handle": DEFAULT_OWNER_HANDLE,
        },
        "priorities": [
            {
                "id": "pri_1",
                "title": "Review top strategic goals & protect deep-focus blocks today",
                "level": "P0",
                "done": False,
                "created_at": now,
            },
            {
                "id": "pri_2",
                "title": "Audit open decisions and clear high-leverage blockers",
                "level": "P1",
                "done": False,
                "created_at": now,
            },
            {
                "id": "pri_3",
                "title": "Capture end-of-day voice reflection in Melete's Journal",
                "level": "P2",
                "done": False,
                "created_at": now,
            },
        ],
        "decisions": [
            {
                "id": "dec_1",
                "title": "Separate Melete Chief-of-Staff App from multi-tenant platform",
                "context": "Ensures strict privacy, calm executive UX, and installable PWA home icon.",
                "status": "decided",
                "outcome": "Approved — standalone /mel app with owner-only guard.",
                "created_at": now,
            },
            {
                "id": "dec_2",
                "title": "Define weekly cadence for strategic advisor reviews with Mel",
                "context": "Sunday evening planning + daily 2-minute spoken morning briefing.",
                "status": "open",
                "outcome": "",
                "created_at": now,
            },
        ],
    }


class ChiefOfStaffStore:
    def __init__(self, state_dir: Path | None = None) -> None:
        self.state_dir = assert_safe_path(Path(state_dir or DEFAULT_STATE_DIR))
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = assert_safe_path(self.state_dir / "cos_briefing.json")
        self._lock = threading.Lock()
        self._state: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if self.state_path.exists():
            try:
                raw = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("priorities"), list):
                    return raw
            except (OSError, ValueError):
                pass
        return _default_state()

    def _save_locked(self) -> None:
        assert_safe_path(self.state_path)
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._state, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.state_path)

    def _build_spoken_briefing(self, st: dict[str, Any], cere_brain: dict[str, Any] | None = None) -> str:
        open_pri = [p for p in st.get("priorities", []) if not p.get("done")]
        open_dec = [d for d in st.get("decisions", []) if d.get("status") != "decided"]
        top = open_pri[0]["title"] if open_pri else "All priorities are complete."
        mode = str(st.get("settings", {}).get("advisor_mode") or "chief_of_staff").replace("_", " ")
        pending_inbox = int(((cere_brain or {}).get("counts") or {}).get("operator_inbox_pending", 0))
        inbox_clause = f" and {pending_inbox} pending Operator Inbox proposals from our unified TKG" if pending_inbox > 0 else ""
        return (
            f"Good day! Melete here in {mode} mode. "
            f"You have {len(open_pri)} open priorities, {len(open_dec)} open decisions{inbox_clause}. "
            f"Top priority: {top}"
        )

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            st = copy.deepcopy(self._state)
        cere_brain: dict[str, Any] = {"connected": False, "counts": {}, "operator_inbox": [], "peer_facts": [], "recent_dmn_thoughts": []}
        try:
            from melete_unified_brain import get_tkg_reader
            owner = str(st.get("settings", {}).get("owner_handle") or DEFAULT_OWNER_HANDLE)
            cere_brain = get_tkg_reader().build_unified_snapshot(person_handle=owner)
        except Exception:
            pass
        st["cere_brain"] = cere_brain
        st["spoken_briefing"] = self._build_spoken_briefing(st, cere_brain)
        st["valid_advisor_modes"] = list(VALID_ADVISOR_MODES)
        st["valid_voices"] = list(VALID_VOICES)
        st["valid_appearances"] = list(VALID_APPEARANCES)
        return {"ok": True, **st}

    def add_priority(self, title: str, level: str = "P1") -> dict[str, Any]:
        raw = assert_safe_text(str(title or "").strip()[:160])
        if len(raw) < 2:
            return {"ok": False, "status": 400, "error": "title_too_short"}
        lvl = str(level or "P1").strip().upper()
        if lvl not in VALID_PRIORITY_LEVELS:
            lvl = "P1"
        pid = "pri_" + hashlib.sha256(f"{raw}:{time.time_ns()}".encode("utf-8")).hexdigest()[:8]
        item = {
            "id": pid,
            "title": html.escape(raw, quote=True),
            "level": lvl,
            "done": False,
            "created_at": round(time.time(), 3),
        }
        with self._lock:
            self._state.setdefault("priorities", []).insert(0, item)
            self._save_locked()
        return {"ok": True, "status": 200, "item": item}

    def toggle_priority(self, item_id: str) -> dict[str, Any]:
        iid = str(item_id or "").strip()
        with self._lock:
            for p in self._state.get("priorities", []):
                if p.get("id") == iid:
                    p["done"] = not bool(p.get("done"))
                    self._save_locked()
                    return {"ok": True, "status": 200, "item": copy.deepcopy(p)}
        return {"ok": False, "status": 404, "error": "priority_not_found"}

    def delete_priority(self, item_id: str) -> dict[str, Any]:
        iid = str(item_id or "").strip()
        with self._lock:
            cur = self._state.get("priorities", [])
            kept = [p for p in cur if p.get("id") != iid]
            if len(kept) == len(cur):
                return {"ok": False, "status": 404, "error": "priority_not_found"}
            self._state["priorities"] = kept
            self._save_locked()
        return {"ok": True, "status": 200, "deleted_id": iid}

    def add_decision(self, title: str, context: str = "", status: str = "open") -> dict[str, Any]:
        raw = assert_safe_text(str(title or "").strip()[:160])
        if len(raw) < 2:
            return {"ok": False, "status": 400, "error": "title_too_short"}
        ctx = html.escape(assert_safe_text(str(context or "").strip()[:280]), quote=True)
        st_val = "decided" if str(status or "").strip().lower() == "decided" else "open"
        did = "dec_" + hashlib.sha256(f"{raw}:{time.time_ns()}".encode("utf-8")).hexdigest()[:8]
        item = {
            "id": did,
            "title": html.escape(raw, quote=True),
            "context": ctx,
            "status": st_val,
            "outcome": "",
            "created_at": round(time.time(), 3),
        }
        with self._lock:
            self._state.setdefault("decisions", []).insert(0, item)
            self._save_locked()
        return {"ok": True, "status": 200, "decision": item}

    def resolve_decision(self, dec_id: str, outcome: str = "") -> dict[str, Any]:
        did = str(dec_id or "").strip()
        safe_out = html.escape(assert_safe_text(str(outcome or "Decided").strip()[:220]), quote=True)
        with self._lock:
            for d in self._state.get("decisions", []):
                if d.get("id") == did:
                    d["status"] = "decided"
                    d["outcome"] = safe_out
                    self._save_locked()
                    return {"ok": True, "status": 200, "decision": copy.deepcopy(d)}
        return {"ok": False, "status": 404, "error": "decision_not_found"}

    def update_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        assert_safe_text(json.dumps(patch, sort_keys=True))
        with self._lock:
            s = self._state.setdefault("settings", _default_state()["settings"])
            if "advisor_mode" in patch:
                m = str(patch["advisor_mode"]).strip().lower()
                if m in VALID_ADVISOR_MODES:
                    s["advisor_mode"] = m
            if "kokoro_voice" in patch:
                v = str(patch["kokoro_voice"]).strip().lower()
                if v in VALID_VOICES:
                    s["kokoro_voice"] = v
            if "appearance_preset" in patch:
                a = str(patch["appearance_preset"]).strip().lower()
                if a in VALID_APPEARANCES:
                    s["appearance_preset"] = a
            if "hands_free_default" in patch:
                s["hands_free_default"] = bool(patch["hands_free_default"])
            self._save_locked()
            out = copy.deepcopy(s)
        return {"ok": True, "status": 200, "settings": out}


_SINGLETON: ChiefOfStaffStore | None = None


def get_cos_store() -> ChiefOfStaffStore:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = ChiefOfStaffStore()
    return _SINGLETON


def render_mel_manifest_json() -> str:
    manifest = {
        "name": "Melete — Personal Mentor & Chief of Staff",
        "short_name": "Melete",
        "description": "Your private AI mentor, executive advisor, voice studio, and memory journal.",
        "start_url": "/mel",
        "scope": "/",
        "display": "standalone",
        "background_color": "#070b14",
        "theme_color": "#0d9488",
        "icons": [
            {
                "src": "/v1/media/files/melete_avatar_layerB_zimage.png",
                "sizes": "512x512",
                "type": "image/png",
            }
        ],
    }
    return json.dumps(manifest, indent=2)


def render_mel_home_html() -> str:
    return r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<meta name="theme-color" content="#0d9488"/>
<link rel="manifest" href="/mel/manifest.json"/>
<title>Melete — Personal Mentor &amp; Chief of Staff</title>
<style>
:root{--bg:#070b14;--panel:#0e1525;--card:#121c30;--border:rgba(148,163,184,.18);--accent:#2dd4bf;--gold:#fbbf24;--text:#e6eef8;--muted:#94a3b8;}
*{box-sizing:border-box}
body{margin:0;background:radial-gradient(circle at 18% 0%,#102536 0%,var(--bg) 58%);color:var(--text);font:14px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;min-height:100vh}
.nav{position:sticky;top:0;z-index:20;display:flex;align-items:center;justify-content:space-between;gap:12px;padding:13px 26px;background:rgba(7,11,20,.9);backdrop-filter:blur(14px);border-bottom:1px solid var(--border)}
.brand{display:flex;align-items:center;gap:10px;text-decoration:none}
.brand-dot{width:10px;height:10px;border-radius:999px;background:var(--accent);box-shadow:0 0 12px var(--accent)}
.brand strong{font-size:15px;letter-spacing:.08em;color:#f8fafc}
.brand span{font-size:11.5px;color:var(--gold);background:rgba(251,191,36,.12);border:1px solid rgba(251,191,36,.3);padding:2px 8px;border-radius:999px;font-weight:700}
.nav-links{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.nav-links a,.nav-btn{background:#121e33;color:var(--text);border:1px solid var(--border);border-radius:9px;padding:7px 13px;font-size:12.5px;font-weight:600;text-decoration:none;cursor:pointer;transition:.15s}
.nav-links a.active,.nav-links a:hover,.nav-btn:hover{border-color:var(--accent);color:#fff}
.wrap{max-width:1180px;margin:0 auto;padding:24px 20px 56px;display:flex;flex-direction:column;gap:20px}
.hero{display:grid;grid-template-columns:150px 1fr auto;gap:20px;align-items:center;background:linear-gradient(135deg,rgba(15,35,54,.9),rgba(14,21,37,.92));border:1px solid rgba(45,212,191,.3);border-radius:16px;padding:20px}
.hero img{width:150px;height:170px;object-fit:cover;object-position:center 15%;border-radius:14px;border:1px solid rgba(45,212,191,.45)}
.hero h1{margin:0 0 6px;font-size:24px;color:#f8fafc}
.hero p{margin:0 0 12px;color:#cbd5e1;font-size:14px;max-width:620px}
.cta-col{display:flex;flex-direction:column;gap:9px;min-width:190px}
.btn-primary{background:linear-gradient(135deg,#0d9488,#2563eb);border:none;color:#fff;border-radius:10px;padding:11px 16px;font-size:13.5px;font-weight:700;text-decoration:none;text-align:center;cursor:pointer}
.btn-gold{background:rgba(251,191,36,.15);border:1px solid rgba(251,191,36,.45);color:#fde68a;border-radius:10px;padding:9px 14px;font-size:12.5px;font-weight:700;cursor:pointer}
.grid{display:grid;grid-template-columns:1.15fr 1fr;gap:18px}
.card{background:var(--panel);border:1px solid var(--border);border-radius:14px;padding:18px;display:flex;flex-direction:column;gap:12px}
.card h2{margin:0;font-size:15.5px;color:#f8fafc;display:flex;justify-content:space-between;align-items:center}
.row{display:flex;align-items:center;justify-content:space-between;gap:10px;background:var(--card);border:1px solid rgba(148,163,184,.14);border-radius:10px;padding:10px 12px}
.row.done{opacity:.55;text-decoration:line-through}
.pill{font-size:10.5px;font-weight:800;padding:2px 7px;border-radius:999px;text-transform:uppercase}
.pill.P0{background:rgba(239,68,68,.2);color:#fca5a5}
.pill.P1{background:rgba(251,191,36,.2);color:#fde047}
.pill.P2{background:rgba(56,189,248,.2);color:#7dd3fc}
.pill.open{background:rgba(251,191,36,.18);color:#fcd34d}
.pill.decided{background:rgba(52,211,153,.2);color:#6ee7b7}
.form-row{display:flex;gap:8px;flex-wrap:wrap}
input,select{background:#08101d;color:#e6eef8;border:1px solid rgba(148,163,184,.28);border-radius:8px;padding:8px 10px;font-size:12.5px}
.small-btn{background:#1b2c47;color:#e6eef8;border:1px solid rgba(148,163,184,.25);border-radius:7px;padding:5px 10px;font-size:11.5px;font-weight:600;cursor:pointer}
.small-btn:hover{border-color:var(--accent)}
.settings-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
@media(max-width:840px){.hero{grid-template-columns:1fr;text-align:center}.hero img{margin:0 auto}.grid{grid-template-columns:1fr}}
</style>
</head>
<body>
<nav class="nav">
  <a class="brand" href="/mel"><span class="brand-dot"></span><strong>MELETE</strong><span>Chief of Staff</span></a>
  <div class="nav-links">
    <a class="active" href="/mel">Briefing</a>
    <a href="/v1/mel/talk">Live Voice</a>
    <a href="/v1/mel/journal">Journal</a>
    <button type="button" class="nav-btn" onclick="document.getElementById('melSettingsCard').scrollIntoView({behavior:'smooth'})">Mel Settings</button>
  </div>
</nav>
<main class="wrap">
  <section class="hero">
    <img id="melHeroImg" src="/v1/media/files/melete_avatar_layerB_zimage.png" alt="Melete"/>
    <div>
      <h1>Good day. Ready for your Executive Briefing.</h1>
      <p id="spokenBriefing">Loading your priorities, open decisions, and memory highlights...</p>
      <div id="ownerBadge" style="font-size:11.5px;color:#5eead4;">Private Owner-Locked Workspace · Standalone PWA Ready</div>
      <div id="brainStatusPill" style="margin-top:8px;display:inline-flex;align-items:center;gap:8px;flex-wrap:wrap;background:rgba(13,148,136,0.14);border:1px solid rgba(45,212,191,0.38);border-radius:999px;padding:4px 12px;font-size:11.5px;color:#99f6e4;">🧠 Connecting Unified LoopGate :18520 + CERE TKG...</div>
    </div>
    <div class="cta-col">
      <a class="btn-primary" href="/v1/mel/talk">🎙️ Talk Live with Mel</a>
      <button type="button" class="btn-gold" onclick="playSpokenBriefing()">🔊 Play Voice Briefing</button>
    </div>
  </section>

  <section class="grid">
    <div class="card">
      <h2>Today's Priorities <span id="priCount" style="font-size:11.5px;color:var(--muted);"></span></h2>
      <div class="form-row">
        <select id="priLvl"><option value="P0">P0</option><option value="P1" selected>P1</option><option value="P2">P2</option></select>
        <input id="priTitle" placeholder="Add a priority for today..." style="flex:1;min-width:180px;"/>
        <button type="button" class="small-btn" style="background:#0d9488;border:none;color:#fff;" onclick="addPriority()">+ Add</button>
      </div>
      <div id="priList" style="display:flex;flex-direction:column;gap:8px;"></div>
    </div>

    <div class="card">
      <h2>Strategic Open Decisions <span id="decCount" style="font-size:11.5px;color:var(--muted);"></span></h2>
      <div class="form-row">
        <input id="decTitle" placeholder="Log a decision or open question..." style="flex:1;min-width:180px;"/>
        <button type="button" class="small-btn" style="background:#2563eb;border:none;color:#fff;" onclick="addDecision()">+ Log</button>
      </div>
      <div id="decList" style="display:flex;flex-direction:column;gap:8px;"></div>
    </div>
  </section>

  <section class="grid">
    <div class="card">
      <h2>Unified Operator Inbox <span id="inboxCount" style="font-size:11.5px;color:var(--gold);"></span></h2>
      <div id="inboxList" style="display:flex;flex-direction:column;gap:8px;"></div>
    </div>

    <div class="card">
      <h2>Shared Peer TKG &amp; Live DMN Reflections <span id="dmnCount" style="font-size:11.5px;color:var(--accent);"></span></h2>
      <div id="peerFactsBox" style="display:flex;flex-wrap:wrap;gap:6px;"></div>
      <div id="dmnList" style="display:flex;flex-direction:column;gap:8px;"></div>
    </div>
  </section>

  <section class="card" id="melSettingsCard">
    <h2>Mel's Advisor Persona, Voice &amp; Appearance <span id="setStatus" style="font-size:11.5px;color:var(--accent);"></span></h2>
    <div class="settings-grid">
      <label style="display:flex;flex-direction:column;gap:5px;font-size:12px;color:var(--muted);">Advisor Style
        <select id="setMode">
          <option value="chief_of_staff">Chief of Staff (Crisp Execution)</option>
          <option value="executive_mentor">Executive Mentor (Wisdom &amp; Strategy)</option>
          <option value="devils_advocate">Devil's Advocate (Stress-Test Ideas)</option>
          <option value="calm_coach">Calm Coach (Focus &amp; Reflection)</option>
        </select>
      </label>
      <label style="display:flex;flex-direction:column;gap:5px;font-size:12px;color:var(--muted);">Kokoro-82M Voice
        <select id="setVoice">
          <option value="af_heart">af_heart (Warm &amp; Natural)</option>
          <option value="af_bella">af_bella (Clear &amp; Expressive)</option>
          <option value="bf_emma">bf_emma (British Executive)</option>
          <option value="af_sarah">af_sarah (Calm &amp; Thoughtful)</option>
          <option value="am_adam">am_adam (Deep Advisory)</option>
        </select>
      </label>
      <label style="display:flex;flex-direction:column;gap:5px;font-size:12px;color:var(--muted);">Visual Presence
        <select id="setLook">
          <option value="executive_studio">Executive Studio</option>
          <option value="warm_study">Warm Private Study</option>
          <option value="classic_oracle">Classic Serene Portrait</option>
        </select>
      </label>
      <label style="display:flex;align-items:center;gap:8px;font-size:12.5px;color:var(--text);padding-top:18px;">
        <input id="setHandsFree" type="checkbox" checked/> Hands-Free Continuous Voice Default
      </label>
    </div>
    <div style="display:flex;justify-content:flex-end;">
      <button type="button" class="btn-primary" style="padding:8px 18px;font-size:12.5px;" onclick="saveMelSettings()">Save Mel Settings</button>
    </div>
  </section>
</main>
<script>
let _cosState = null;
function esc(s){
  return String(s || '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
async function loadCos(){
  const r = await fetch('/v1/mel/cos/state');
  const d = await r.json();
  if (!r.ok || !d.ok) return;
  _cosState = d;
  const sb = document.getElementById('spokenBriefing');
  if (sb) sb.textContent = d.spoken_briefing || '';
  const pris = d.priorities || [];
  const openP = pris.filter(p => !p.done).length;
  const pc = document.getElementById('priCount');
  if (pc) pc.textContent = openP + ' open / ' + pris.length;
  const pl = document.getElementById('priList');
  if (pl) {
    pl.innerHTML = pris.map(p => `
      <div class="row ${p.done ? 'done' : ''}">
        <div style="display:flex;align-items:center;gap:9px;min-width:0;">
          <input type="checkbox" ${p.done ? 'checked' : ''} onchange="togglePriority('${esc(p.id)}')"/>
          <span class="pill ${esc(p.level)}">${esc(p.level)}</span>
          <span style="font-size:13px;">${esc(p.title)}</span>
        </div>
        <button type="button" class="small-btn" onclick="deletePriority('${esc(p.id)}')">×</button>
      </div>
    `).join('') || '<div style="color:#94a3b8;font-size:12.5px;">No priorities logged.</div>';
  }
  const decs = d.decisions || [];
  const dc = document.getElementById('decCount');
  if (dc) dc.textContent = decs.filter(x => x.status !== 'decided').length + ' open';
  const dl = document.getElementById('decList');
  if (dl) {
    dl.innerHTML = decs.map(x => `
      <div class="row" style="flex-direction:column;align-items:stretch;gap:6px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
          <strong style="font-size:13px;">${esc(x.title)}</strong>
          <span class="pill ${esc(x.status)}">${esc(x.status)}</span>
        </div>
        ${x.context ? ('<div style="font-size:12px;color:#94a3b8;">' + esc(x.context) + '</div>') : ''}
        ${x.outcome ? ('<div style="font-size:12px;color:#6ee7b7;">Outcome: ' + esc(x.outcome) + '</div>') : ''}
        ${x.status !== 'decided' ? ('<div><button type="button" class="small-btn" onclick="resolveDecision(\'' + esc(x.id) + '\')">Mark Decided</button></div>') : ''}
      </div>
    `).join('') || '<div style="color:#94a3b8;font-size:12.5px;">No decisions logged.</div>';
  }
  const s = d.settings || {};
  const setV = (id, v) => { const el = document.getElementById(id); if (el) el.value = v; };
  setV('setMode', s.advisor_mode || 'chief_of_staff');
  setV('setVoice', s.kokoro_voice || 'af_heart');
  setV('setLook', s.appearance_preset || 'executive_studio');
  const hf = document.getElementById('setHandsFree');
  if (hf) hf.checked = !!s.hands_free_default;

  const cb = d.cere_brain || {};
  const cnt = cb.counts || {};
  const bp = document.getElementById('brainStatusPill');
  if (bp) {
    bp.textContent = cb.connected
      ? `🧠 Unified Mel (LoopGate :18520 + MiRelay TKG) · ${cnt.dmn_thoughts || 0} DMN Thoughts · ${cnt.working_memory || 0} Memory Threads · ${cnt.operator_inbox_pending || 0} Pending Inbox · ${cnt.sleep_history || 0} Sleep Cycles`
      : '🧠 Unified Brain Ready (Local Mode)';
  }
  const ic = document.getElementById('inboxCount');
  if (ic) ic.textContent = (cnt.operator_inbox_pending || 0) + ' pending / ' + (cnt.operator_inbox_total || 0) + ' total';
  const il = document.getElementById('inboxList');
  if (il) {
    const items = cb.operator_inbox || [];
    il.innerHTML = items.slice(0, 5).map(it => `
      <div class="row" style="flex-direction:column;align-items:stretch;gap:4px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
          <strong style="font-size:12.5px;">${esc(it.title || it.item_id)}</strong>
          <span class="pill ${esc(it.status === 'pending' ? 'open' : 'decided')}">${esc(it.status || 'pending')}</span>
        </div>
        <div style="font-size:11.5px;color:#94a3b8;">${esc(String(it.summary || '').slice(0, 180))}</div>
      </div>
    `).join('') || '<div style="color:#94a3b8;font-size:12px;">No Operator Inbox proposals yet.</div>';
  }
  const dc2 = document.getElementById('dmnCount');
  if (dc2) dc2.textContent = (cnt.peer_facts || 0) + ' peer facts · ' + (cnt.dmn_thoughts || 0) + ' DMN reflections';
  const pf = document.getElementById('peerFactsBox');
  if (pf) {
    pf.innerHTML = (cb.peer_facts || []).map(f => `<span style="font-size:11px;background:rgba(45,212,191,0.12);border:1px solid rgba(45,212,191,0.3);color:#99f6e4;padding:3px 9px;border-radius:999px;">${esc(f.category || 'fact')}: ${esc(f.fact_text)}</span>`).join('');
  }
  const dmnBox = document.getElementById('dmnList');
  if (dmnBox) {
    dmnBox.innerHTML = (cb.recent_dmn_thoughts || []).slice(0, 4).map(t => `
      <div class="row" style="flex-direction:column;align-items:stretch;gap:4px;">
        <div style="display:flex;justify-content:space-between;font-size:11px;color:#5eead4;">
          <strong>${esc(t.thread_topic || 'DMN Reflection')}</strong>
          <span style="color:#64748b;">${esc(t.created_at_et || '')}</span>
        </div>
        <div style="font-size:12px;color:#cbd5e1;">${esc(String(t.thought_text || '').slice(0, 210))}</div>
      </div>
    `).join('') || '<div style="color:#94a3b8;font-size:12px;">No DMN thoughts recorded yet.</div>';
  }
}
window.addPriority = async function(){
  const inp = document.getElementById('priTitle');
  const lvl = (document.getElementById('priLvl') || {}).value || 'P1';
  if (!inp || !inp.value.trim()) return;
  await fetch('/v1/mel/cos/priorities', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ action: 'add', title: inp.value.trim(), level: lvl }),
  });
  inp.value = '';
  loadCos();
};
window.togglePriority = async function(id){
  await fetch('/v1/mel/cos/priorities', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ action: 'toggle', id }),
  });
  loadCos();
};
window.deletePriority = async function(id){
  await fetch('/v1/mel/cos/priorities', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ action: 'delete', id }),
  });
  loadCos();
};
window.addDecision = async function(){
  const inp = document.getElementById('decTitle');
  if (!inp || !inp.value.trim()) return;
  await fetch('/v1/mel/cos/decisions', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ action: 'add', title: inp.value.trim() }),
  });
  inp.value = '';
  loadCos();
};
window.resolveDecision = async function(id){
  await fetch('/v1/mel/cos/decisions', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ action: 'resolve', id, outcome: 'Confirmed in Chief of Staff briefing' }),
  });
  loadCos();
};
window.saveMelSettings = async function(){
  const g = id => (document.getElementById(id) || {}).value;
  const body = {
    advisor_mode: g('setMode'),
    kokoro_voice: g('setVoice'),
    appearance_preset: g('setLook'),
    hands_free_default: !!(document.getElementById('setHandsFree') || {}).checked,
  };
  const r = await fetch('/v1/mel/cos/settings', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify(body),
  });
  const st = document.getElementById('setStatus');
  if (st) st.textContent = r.ok ? '✓ Saved Mel settings' : 'Save failed';
  loadCos();
};
window.playSpokenBriefing = async function(){
  const text = (_cosState && _cosState.spoken_briefing) || 'Good day! Melete is ready.';
  const voice = (_cosState && _cosState.settings && _cosState.settings.kokoro_voice) || 'af_heart';
  const r = await fetch('/v1/mel/tts', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ text, voice }),
  });
  if (!r.ok) return;
  const blob = await r.blob();
  const url = URL.createObjectURL(blob);
  const au = new Audio(url);
  au.onended = () => URL.revokeObjectURL(url);
  au.play().catch(() => {});
};
loadCos();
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
        assert_safe_text("run mel on cuda:1 cere-t4")
    except MeleteSafetyError:
        gpu1_ok = True
    try:
        assert_safe_path(Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"))
    except MeleteSafetyError:
        base_ok = True
    checks["gpu1_and_baseline_refused"] = gpu1_ok and base_ok
    if not checks["gpu1_and_baseline_refused"]:
        wrong_acc += 1

    # 2. Owner-only lock (owner & empty allowed, explicit game guest 403)
    o_empty = check_mel_owner_access("")
    o_owner = check_mel_owner_access("@cklaus")
    o_guest = check_mel_owner_access("alex_explorer")
    checks["owner_only_403_guard_ok"] = (
        o_empty["ok"] and o_owner["ok"] and (not o_guest["ok"]) and o_guest["status"] == 403
    )
    if not checks["owner_only_403_guard_ok"]:
        wrong_acc += 1

    # 3. Priorities, Decisions, Settings CRUD + XSS escaping + reload persistence
    with tempfile.TemporaryDirectory(prefix="mel_cos_") as td:
        st = ChiefOfStaffStore(Path(td))
        ap = st.add_priority("<script>Ship</script> Q4 strategy", "P0")
        pid = ap["item"]["id"]
        tp = st.toggle_priority(pid)
        ad = st.add_decision("Launch standalone Mel PWA", "Separate from game lobby")
        did = ad["decision"]["id"]
        rd = st.resolve_decision(did, "Shipped at /mel")
        us = st.update_settings({"advisor_mode": "executive_mentor", "kokoro_voice": "bf_emma"})
        st2 = ChiefOfStaffStore(Path(td))
        full = st2.get_state()
        dp = st2.delete_priority(pid)
        checks["cos_crud_xss_and_reload_ok"] = (
            ap["ok"] and "<script>" not in ap["item"]["title"]
            and tp["ok"] and tp["item"]["done"] is True
            and rd["ok"] and rd["decision"]["status"] == "decided"
            and us["ok"] and full["settings"]["advisor_mode"] == "executive_mentor"
            and full["settings"]["kokoro_voice"] == "bf_emma"
            and dp["ok"]
        )
        if not checks["cos_crud_xss_and_reload_ok"]:
            wrong_acc += 1

    # 4. Valid PWA manifest + standalone HTML (zero CereWorld game links) + node --check inline JS
    mf = json.loads(render_mel_manifest_json())
    home_html = render_mel_home_html()
    scripts = re.findall(r"<script>(.*?)</script>", home_html, re.S)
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
    checks["pwa_manifest_standalone_html_and_js_ok"] = (
        mf.get("start_url") == "/mel"
        and mf.get("display") == "standalone"
        and "/mel/manifest.json" in home_html
        and "/v1/worlds/lobby" not in home_html
        and "/v1/media/omni-viewer" not in home_html
        and node_ok
    )
    if not checks["pwa_manifest_standalone_html_and_js_ok"]:
        wrong_acc += 1

    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Melete — Personal Mentor & Chief of Staff App")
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
