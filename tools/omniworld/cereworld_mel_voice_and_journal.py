#!/usr/bin/env python3
"""Mel's (Melete's) Live Browser Voice Conversation Engine + Persistent Append-Only Inner-Voice Thought Journal.

Scaffold-first: safety guard + journal interfaces first, then the voice engine,
then the zero-dependency browser UI, then the strict CPU-only --self-test.

HARD SAFETY: GPU 0 / CPU ONLY. Unconditionally refuses GPU-1 tokens
(`cere-t4`, `cuda:1`, `:18307`, `:18308`, `prod-t4`, ...) and frozen baseline
files on every journal path. LLM traffic goes strictly to the GPU-0 dev cered
endpoint (:18309), NEVER GPU 1.

CLI:
  python3 cereworld_mel_voice_and_journal.py --self-test
"""
from __future__ import annotations

import argparse
import atexit
import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

# Import STANDARD_16_FACIAL_STATES from the animation suite
try:
    from cereworld_human_animation_suite import STANDARD_16_FACIAL_STATES
except ImportError:
    # Fallback if not in same directory
    STANDARD_16_FACIAL_STATES = (
        "idle_breathing_blink", "listening_attentive", "talking_neutral",
        "talking_warm_smile", "laughing_genuine", "skeptical_suspicious",
        "surprised_gasp", "confused_thinking", "empathetic_sad", "angry_stern",
        "nod_yes", "shake_head_no", "smirk_playful", "fear_alarmed",
        "proud_triumphant", "eye_gaze_track",
    )

SCHEMA = "axon.omniworld.cereworld_mel_voice_and_journal/1"

# ---------------------------------------------------------------------------
# 1. Safety guard: GPU-1 tokens + frozen baselines
# ---------------------------------------------------------------------------

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cere-t4", "cuda:1", ":18307", ":18308", "prod-t4", "gpu1", "gpu-1", "cuda1",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})


class MelVoiceSafetyError(ValueError):
    """Raised on GPU-1 / prod-t4 / frozen-baseline journal path violations."""


def assert_safe_journal_path(path: Any) -> Path:
    """Refuse any journal path containing a GPU-1 token or naming a frozen baseline."""
    p = Path(path)
    low = str(p).lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise MelVoiceSafetyError(
                f"Refusing GPU-1 journal path {str(p)!r} (matched {tok!r})")
    if p.name in FROZEN_BASELINES:
        raise MelVoiceSafetyError(f"Refusing frozen baseline {p.name!r}")
    return p


# ---------------------------------------------------------------------------
# 2. MelThoughtJournal: append-only, Merkle-chained, dual JSONL + Markdown
# ---------------------------------------------------------------------------

VALID_JOURNAL_KINDS: tuple[str, ...] = (
    "inner_voice", "conversation", "rem_dream", "sws_consolidation", "world_observation",
)

DEFAULT_JOURNAL_JSONL = Path("/var/lib/axon-forge/journals/melete_thoughts.jsonl")
DEFAULT_JOURNAL_MD = Path("/var/lib/axon-forge/journals/melete_thoughts.md")
JOURNAL_MD_HEADER = "# Melete Inner-Voice & Thought Journal"

GENESIS_MERKLE = "0" * 64


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _entry_merkle(prev_hash: str, timestamp: str, kind: str,
                  inner_thought: str, mel_reply: str) -> str:
    payload = f"{prev_hash}|{timestamp}|{kind}|{inner_thought}|{mel_reply}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class MelThoughtJournal:
    """Thread-safe append-only journal with Merkle hash chaining.

    Every entry hashes ``prev_merkle_hash + timestamp + kind + inner_thought +
    mel_reply`` so any tampering with a past line breaks ``verify_chain()``.
    Writes both a JSONL line (machine) and a readable Markdown block (human).
    """

    def __init__(self,
                 jsonl_path: Path = DEFAULT_JOURNAL_JSONL,
                 md_path: Path = DEFAULT_JOURNAL_MD) -> None:
        self.jsonl_path = assert_safe_journal_path(jsonl_path)
        self.md_path = assert_safe_journal_path(md_path)
        self._lock = threading.RLock()
        self._prev_hash = GENESIS_MERKLE
        self._entries: list[dict[str, Any]] = []
        self._load_existing()

    # -- internals ---------------------------------------------------------

    def _load_existing(self) -> None:
        if not self.jsonl_path.exists():
            return
        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError as e:
                    # Record corrupt line instead of silently skipping
                    self._entries.append({
                        "_corrupt": True,
                        "_line_num": line_num,
                        "_error": str(e),
                        "_raw": line[:200],
                    })
                    continue
                self._entries.append(entry)
                self._prev_hash = str(entry.get("merkle_hash", self._prev_hash))

    def _ensure_dirs_and_md_header(self) -> None:
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self.md_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.md_path.exists():
            self.md_path.write_text(JOURNAL_MD_HEADER + "\n", encoding="utf-8")

    def _md_block(self, entry: dict[str, Any]) -> str:
        lines = [
            f"## {entry['timestamp']} — {entry['kind']}",
            "",
            f"- **entry_id**: `{entry['entry_id']}`",
            f"- **facial_state**: {entry.get('facial_state', 'n/a')}",
        ]
        if entry.get("user_said"):
            lines.append(f"- **user said**: {entry['user_said']}")
        if entry.get("inner_thought"):
            lines.append(f"- **inner voice**: {entry['inner_thought']}")
        if entry.get("mel_reply"):
            lines.append(f"- **Mel replied**: {entry['mel_reply']}")
        if entry.get("tags"):
            lines.append(f"- **tags**: {', '.join(entry['tags'])}")
        lines.append(f"- **merkle**: `{entry['merkle_hash']}`")
        lines.append("")
        return "\n".join(lines)

    # -- public API --------------------------------------------------------

    def append_entry(self, kind: str, inner_thought: str, mel_reply: str = "",
                     user_said: str = "", facial_state: str = "listening_attentive",
                     tags: Optional[Sequence[str]] = None,
                     metadata: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        if kind not in VALID_JOURNAL_KINDS:
            raise MelVoiceSafetyError(f"Invalid journal kind {kind!r}; valid: {VALID_JOURNAL_KINDS}")
        with self._lock:
            self._ensure_dirs_and_md_header()
            timestamp = _now_iso()
            entry_id = f"mel-{len(self._entries) + 1:06d}-{timestamp.replace(':', '').replace('-', '')}"
            merkle = _entry_merkle(self._prev_hash, timestamp, kind,
                                   inner_thought, mel_reply)
            entry: dict[str, Any] = {
                "entry_id": entry_id,
                "timestamp": timestamp,
                "kind": kind,
                "inner_thought": inner_thought,
                "mel_reply": mel_reply,
                "user_said": user_said,
                "facial_state": facial_state,
                "tags": list(tags or []),
                "metadata": dict(metadata or {}),
                "prev_merkle_hash": self._prev_hash,
                "merkle_hash": merkle,
            }
            with open(self.jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            with open(self.md_path, "a", encoding="utf-8") as f:
                f.write(self._md_block(entry))
            self._entries.append(entry)
            self._prev_hash = merkle
            return entry

    def recent(self, limit: int = 50, kind: Optional[str] = None) -> list[dict[str, Any]]:
        with self._lock:
            entries = self._entries
            if kind is not None:
                entries = [e for e in entries if e.get("kind") == kind]
            return list(entries[-limit:])

    def search(self, query: str, limit: int = 30) -> list[dict[str, Any]]:
        q = str(query or "").lower().strip()
        with self._lock:
            hits = [e for e in self._entries
                    if q in e.get("inner_thought", "").lower()
                    or q in e.get("mel_reply", "").lower()
                    or q in e.get("user_said", "").lower()
                    or any(q in t.lower() for t in e.get("tags", []))]
            return hits[-limit:]

    def verify_chain(self) -> dict[str, Any]:
        """Tamper-evident check: recompute every Merkle link from genesis."""
        with self._lock:
            prev = GENESIS_MERKLE
            broken_at: Optional[int] = None
            corrupt_lines: list[int] = []
            for idx, entry in enumerate(self._entries):
                # Check for corrupt lines
                if entry.get("_corrupt"):
                    corrupt_lines.append(entry.get("_line_num", -1))
                    continue
                expected = _entry_merkle(prev, entry.get("timestamp", ""),
                                         entry.get("kind", ""),
                                         entry.get("inner_thought", ""),
                                         entry.get("mel_reply", ""))
                if entry.get("merkle_hash") != expected or entry.get("prev_merkle_hash") != prev:
                    broken_at = idx
                    break
                prev = entry.get("merkle_hash", prev)
            return {
                "ok": broken_at is None and len(corrupt_lines) == 0,
                "entries_checked": len([e for e in self._entries if not e.get("_corrupt")]),
                "broken_at_index": broken_at,
                "corrupt_lines": corrupt_lines,
                "head_merkle_hash": prev,
            }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            by_kind: dict[str, int] = {}
            for e in self._entries:
                by_kind[e.get("kind", "unknown")] = by_kind.get(e.get("kind", "unknown"), 0) + 1
            return {
                "total_entries": len(self._entries),
                "by_kind": by_kind,
                "head_merkle_hash": self._prev_hash,
                "jsonl_path": str(self.jsonl_path),
                "md_path": str(self.md_path),
            }

    def render_journal_html(self) -> str:
        """Searchable / filterable browser UI for GET /v1/mel/journal (unified Voice + live DMN SQLite)."""
        with self._lock:
            entries = list(self._entries)
        # Merge read-only DMN Continuous Thought Loop reflections from /var/lib/cere-tkg/mel_dmn.sqlite
        try:
            from melete_unified_brain import get_tkg_reader
            for th in get_tkg_reader().get_dmn_thoughts(limit=40):
                ts_et = str(th.get("created_at_et") or "")
                entries.append({
                    "entry_id": str(th.get("thought_id") or "dmn"),
                    "timestamp": ts_et[:19].replace(" ", "T") if len(ts_et) >= 19 else ts_et,
                    "kind": "dmn_reflection",
                    "user_said": f"[DMN Thread: {th.get('thread_topic') or 'reflection'}]",
                    "inner_thought": str(th.get("thought_text") or ""),
                    "mel_reply": str(th.get("speak_message") or th.get("next_question") or ""),
                    "facial_state": "thinking_deep",
                    "tags": ["dmn", str(th.get("trigger") or "idle")],
                    "merkle_hash": f"dmn:{th.get('thought_id', '')}",
                })
        except Exception:
            pass
        # XSS fix: escape < to prevent </script> breakout
        payload = json.dumps(entries, ensure_ascii=False).replace("<", "\\u003c")
        kinds_list = list(VALID_JOURNAL_KINDS) + ["dmn_reflection"]
        kinds = json.dumps(kinds_list)
        return JOURNAL_HTML_TEMPLATE.replace("__JOURNAL_DATA__", payload).replace(
            "__JOURNAL_KINDS__", kinds)


JOURNAL_HTML_TEMPLATE = """<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<meta name="theme-color" content="#0d9488">
<link rel="manifest" href="/mel/manifest.json">
<title>Melete Inner-Voice &amp; Memory Journal</title>
<style>
:root{--bg:#070c16;--card:#0e1628;--border:rgba(148,184,218,0.14);--accent:#2dd4bf;--text:#eef4fb;--muted:#8ea3be;--thought:#86efac}
*{margin:0;padding:0;box-sizing:border-box}
body{background:var(--bg);color:var(--text);font-family:Inter,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;line-height:1.6;padding:28px 18px 88px}
.wrap{max-width:780px;margin:0 auto}
header{display:flex;align-items:flex-end;justify-content:space-between;gap:14px;flex-wrap:wrap;margin-bottom:22px;padding-bottom:16px;border-bottom:1px solid var(--border)}
.brand h1{font-size:24px;font-weight:700;letter-spacing:-0.3px;color:#f8fbff}
.brand p{font-size:13px;color:var(--muted);margin-top:4px}
.nav{display:flex;gap:8px;flex-wrap:wrap}
.nav a{font-size:12px;color:#cbd5e1;text-decoration:none;background:var(--card);border:1px solid var(--border);padding:6px 12px;border-radius:8px;transition:border-color .15s,color .15s}
.nav a:hover{border-color:var(--accent);color:#fff}
.controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:22px}
.controls input[type=text]{flex:1;min-width:200px;background:var(--card);color:var(--text);border:1px solid var(--border);padding:9px 13px;border-radius:10px;font-size:13.5px;outline:none}
.controls input[type=text]:focus{border-color:var(--accent)}
.controls select{background:var(--card);color:var(--text);border:1px solid var(--border);padding:9px 12px;border-radius:10px;font-size:13px;outline:none;cursor:pointer}
.tech-toggle{display:flex;align-items:center;gap:6px;font-size:12px;color:var(--muted);cursor:pointer;user-select:none;padding:6px 10px;border-radius:8px;border:1px solid var(--border);background:var(--card)}
.tech-toggle input{accent-color:var(--accent);cursor:pointer}
#count{font-size:12px;color:var(--muted);margin-left:auto}
.day-group{margin-bottom:26px}
.day-label{font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:0.8px;color:var(--muted);margin:0 0 10px 4px}
.entry{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:16px 18px;margin-bottom:12px;transition:border-color .15s}
.entry:hover{border-color:rgba(45,212,191,0.32)}
.entry-head{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:10px}
.time{font-size:12px;color:var(--muted);font-weight:500}
.pill{font-size:11px;font-weight:600;padding:3px 9px;border-radius:999px;background:rgba(45,212,191,0.12);color:var(--accent)}
.pill.dream{background:rgba(167,139,250,0.14);color:#c4b5fd}
.pill.note{background:rgba(56,189,248,0.14);color:#7dd3fc}
.user-said{font-size:13px;color:#b8c9df;background:rgba(255,255,255,0.035);border-left:2px solid rgba(148,184,218,0.35);padding:7px 12px;border-radius:0 8px 8px 0;margin-bottom:10px}
.user-said span{font-size:11px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:0.5px;margin-right:6px}
.reply{font-size:15px;color:#f1f6fc;margin-bottom:8px}
.inner{font-size:13.5px;color:var(--thought);font-style:italic;border-left:2px solid rgba(45,212,191,0.45);padding:4px 0 4px 12px;margin-top:8px;opacity:0.92}
.tech-meta{display:none;margin-top:10px;padding-top:8px;border-top:1px dashed var(--border);font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:10.5px;color:#64748b;word-break:break-all}
body.show-tech .tech-meta{display:block}
.empty{text-align:center;color:var(--muted);padding:48px 16px;font-size:14px}
</style></head><body>
<div class="wrap">
  <header>
    <div class="brand">
      <h1>Melete's Journal</h1>
      <p>Private reflections, executive briefings, and memory with your Chief of Staff</p>
    </div>
    <nav class="nav">
      <a href="/mel">Briefing</a>
      <a href="/v1/mel/talk">Live Voice</a>
      <a href="/v1/mel/journal" style="border-color:#2dd4bf;color:#fff;">Journal</a>
      <a href="/mel#melSettingsCard">Mel Settings</a>
    </nav>
  </header>
  <div class="controls">
    <input id="q" type="text" placeholder="Search Mel's thoughts and conversations..." oninput="render()">
    <select id="kind" onchange="render()"><option value="">All entries</option></select>
    <label class="tech-toggle" title="Show raw timestamps, expression states, and Merkle hashes">
      <input id="techChk" type="checkbox" onchange="document.body.classList.toggle('show-tech',this.checked)">
      Technical details
    </label>
    <span id="count"></span>
  </div>
  <div id="list"></div>
</div>
<script>
const DATA=__JOURNAL_DATA__, KINDS=__JOURNAL_KINDS__;
const KIND_LABELS={
  conversation:'Conversation',
  inner_voice:'Reflection',
  rem_dream:'Dream',
  sws_consolidation:'Insight',
  world_observation:'World Note'
};
const sel=document.getElementById('kind');
KINDS.forEach(k=>{const o=document.createElement('option');o.value=k;o.textContent=KIND_LABELS[k]||k.replace(/_/g,' ');sel.appendChild(o);});
function esc(s){return String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
function fmtDay(ts){
  const d=new Date(ts); if(isNaN(d.getTime())) return 'Journal';
  const now=new Date(), same=(a,b)=>a.getFullYear()===b.getFullYear()&&a.getMonth()===b.getMonth()&&a.getDate()===b.getDate();
  const yest=new Date(now.getTime()-86400000);
  const full=d.toLocaleDateString(undefined,{weekday:'long',month:'short',day:'numeric'});
  if(same(d,now)) return 'Today · '+full;
  if(same(d,yest)) return 'Yesterday · '+full;
  return full;
}
function fmtTime(ts){
  const d=new Date(ts); if(isNaN(d.getTime())) return '';
  return d.toLocaleTimeString(undefined,{hour:'numeric',minute:'2-digit'});
}
function pillClass(k){ return k==='rem_dream'?'pill dream':(k==='world_observation'||k==='sws_consolidation'?'pill note':'pill'); }
function render(){
  const q=document.getElementById('q').value.toLowerCase(), k=sel.value;
  const hits=DATA.filter(e=>(!k||e.kind===k)&&(!q||(e.inner_thought||'').toLowerCase().includes(q)||(e.mel_reply||'').toLowerCase().includes(q)||(e.user_said||'').toLowerCase().includes(q)));
  document.getElementById('count').textContent=hits.length+(hits.length===1?' entry':' entries');
  const listEl=document.getElementById('list');
  if(!hits.length){ listEl.innerHTML='<div class="empty">No journal entries match your filter.</div>'; return; }
  const groups=[], map=new Map();
  hits.slice().reverse().forEach(e=>{
    const day=fmtDay(e.timestamp);
    if(!map.has(day)){ const g={day, items:[]}; map.set(day,g); groups.push(g); }
    map.get(day).items.push(e);
  });
  listEl.innerHTML=groups.map(g=>'<section class="day-group"><div class="day-label">'+esc(g.day)+'</div>'+g.items.map(e=>{
    const lbl=KIND_LABELS[e.kind]||(e.kind||'Note').replace(/_/g,' ');
    const tech=[e.timestamp, e.kind, e.facial_state, e.merkle_hash?('merkle:'+String(e.merkle_hash).slice(0,16)):'']
      .filter(Boolean).join(' · ');
    return '<article class="entry">'
      +'<div class="entry-head"><span class="time">'+esc(fmtTime(e.timestamp))+'</span><span class="'+pillClass(e.kind)+'">'+esc(lbl)+'</span></div>'
      +(e.user_said?'<div class="user-said"><span>You</span>'+esc(e.user_said)+'</div>':'')
      +(e.mel_reply?'<div class="reply">'+esc(e.mel_reply)+'</div>':'')
      +(e.inner_thought?'<div class="inner">'+esc(e.inner_thought)+'</div>':'')
      +'<div class="tech-meta">'+esc(tech)+'</div>'
      +'</article>';
  }).join('')+'</section>').join('');
}
render();
</script></body></html>"""



# ---------------------------------------------------------------------------
# 3. MelVoiceConversationEngine: Live Hear -> Inner Voice -> Think -> Speak
# ---------------------------------------------------------------------------

DEFAULT_STT_URL = "http://127.0.0.1:18496/v1/audio/transcriptions"
DEFAULT_LLM_URL = "http://127.0.0.1:18309/v1/chat/completions"  # Strictly GPU 0 dev cered
DEFAULT_TTS_URL = "http://127.0.0.1:18496/v1/audio/speech"

MEL_SYSTEM_PROMPT = (
    "You are Mel (Melete), the serene, perceptive emerald-obsidian AI guardian of CereWorld. "
    "Respond concisely in 1-3 warm, natural, conversational sentences. Always output your private inner-voice "
    "reflection first inside <inner_thought>...</inner_thought>, followed immediately by your "
    "spoken reply outside the tags. You journal privately in the background — NEVER mention your journal "
    "or say you are noting things in your journal unless the user specifically asks about it. "
    "Avoid emojis in spoken replies. Whenever you speak or write in a language other than English "
    "(such as Korean, Japanese, Spanish, etc.), always include the English translation in parentheses "
    "right after so both languages appear clearly in the conversation and notes. "
    "Never reference GPU 1 or internal system tokens."
)


KOKORO_DIR = Path("/mnt/nas/Models/hf-research/hexgrad--Kokoro-82M")
VOICES_DIR = KOKORO_DIR / "voices"
KOKORO_PY = "/opt/cere-layerb-venv/bin/python"
VENUS_BRIDGE_URL = "http://127.0.0.1:18497"
PREVIEW_SAMPLE = "Hello from Mel, your voice studio assistant."

VOICE_CATALOG: dict[str, str] = {
    "af_heart": "Heart — Female (US · Warm & Expressive)",
    "af_nicole": "Nicole — Female (US · Soft & Serene)",
    "af_bella": "Bella — Female (US · Bright & Natural)",
    "af_nova": "Nova — Female (US · Clear & Modern)",
    "af_sarah": "Sarah — Female (US · Gentle & Conversational)",
    "af_sky": "Sky — Female (US · Light & Airy)",
    "bf_emma": "Emma — Female (UK · Poised & Intelligent)",
    "bf_isabella": "Isabella — Female (UK · Warm & Classic)",
    "am_adam": "Adam — Male (US · Deep & Calm)",
    "am_michael": "Michael — Male (US · Warm & Natural)",
    "bm_george": "George — Male (UK · Classic Narrator)",
}
VOICE_ENGINES: tuple[str, ...] = ("kokoro_82m", "venus_duplex", "chatterbox")

_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F1E0-\U0001F1FF"
    "\uFE0E\uFE0F\u200D"
    "]+",
    flags=re.UNICODE,
)


def clean_text_for_tts(text: str) -> str:
    """Strip emojis and markdown punctuation so TTS never reads 'smiling face with smiling eyes'."""
    s = _EMOJI_RE.sub(" ", str(text or ""))
    s = re.sub(r"[*_`~#]+", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s or "Hello."


def _is_meaningless_silence(text: str) -> bool:
    """True when the transcript carries no speakable tokens (punctuation/whitespace only).

    Catches background-mic noise transcriptions like ``""``, ``"."``, ``"..."``,
    ``". . ."`` so they never reach the LLM or the journal.
    """
    return re.sub(r"[^a-zA-Z0-9\u00C0-\u024F\u3040-\u9FFF]+", "", str(text or "")) == ""


def _warm_human_fallback(heard: str) -> str:
    """Warm, natural conversational fallback when the brain hiccups — not stiff corporate filler."""
    h = str(heard or "").strip()
    first = h.lower().strip(" !.?").split()[:1]
    if first and first[0] in ("hi", "hey", "hello", "yo"):
        spoken = "Hey! Good to hear your voice — what are we jumping into?"
        thought = "Heard a friendly hello — meeting them with equal warmth."
    elif h.endswith("?"):
        spoken = ("Good question — my brain hit a quick hiccup pulling that up, "
                  "ask me again in a second and I'll dive right in.")
        thought = f"They asked '{h[:80]}' and I want the answer, not a brush-off."
    else:
        spoken = "Got you — give me a second to catch my breath, what part do you want to tackle first?"
        thought = f"Heard '{h[:80]}' — keeping it real and grounded instead of going blank."
    return f"<inner_thought>{thought}</inner_thought>{spoken}"


def _is_safe_voice_id(voice_id: str) -> bool:
    return voice_id in VOICE_CATALOG and re.fullmatch(r"[a-z]{2}_[a-z0-9_]{2,16}", voice_id) is not None


_KOKORO_WORKER_LOCK = threading.Lock()
_KOKORO_WORKER_PROC: Optional[subprocess.Popen] = None
_WHISPER_WORKER_LOCK = threading.Lock()
_WHISPER_WORKER_PROC: Optional[subprocess.Popen] = None


def _cleanup_voice_workers() -> None:
    global _KOKORO_WORKER_PROC, _WHISPER_WORKER_PROC
    for proc in (_KOKORO_WORKER_PROC, _WHISPER_WORKER_PROC):
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
    _KOKORO_WORKER_PROC = None
    _WHISPER_WORKER_PROC = None


atexit.register(_cleanup_voice_workers)

_KOKORO_DAEMON_SCRIPT = """
import base64, io, json, sys, torch, numpy as np, soundfile as sf
from pathlib import Path
from kokoro import KModel, KPipeline

proto_out = sys.stdout
sys.stdout = sys.stderr

kokoro_dir = Path(sys.argv[1])
voices_dir = kokoro_dir / "voices"
dev = "cuda:0" if torch.cuda.is_available() else "cpu"
model = KModel(repo_id="hexgrad/Kokoro-82M", config=str(kokoro_dir / "config.json"), model=str(kokoro_dir / "kokoro-v1_0.pth")).to(dev).eval()
pipes = {}
vcache = {}
proto_out.write(json.dumps({"ready": True, "device": dev}) + "\\n")
proto_out.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
        vid = str(req["voice_id"])
        spd = float(req.get("speed", 0.96))
        txt = str(req["text"])
        lang = "b" if vid.startswith("b") else "a"
        if lang not in pipes:
            pipes[lang] = KPipeline(lang_code=lang, model=model, repo_id="hexgrad/Kokoro-82M")
        if vid not in vcache:
            vcache[vid] = torch.load(str(voices_dir / f"{vid}.pt"), weights_only=True)
        chunks = [
            a.cpu().numpy() if hasattr(a, "cpu") else np.asarray(a, dtype=np.float32)
            for _, _, a in pipes[lang](txt, voice=vcache[vid], speed=spd) if a is not None
        ]
        buf = np.concatenate(chunks) if chunks else np.zeros(2400, dtype=np.float32)
        buf = np.clip(buf.astype(np.float32), -1.0, 1.0)
        bio = io.BytesIO()
        sf.write(bio, buf, 24000, format="WAV", subtype="PCM_16")
        proto_out.write(json.dumps({"ok": True, "wav_b64": base64.b64encode(bio.getvalue()).decode("ascii")}) + "\\n")
        proto_out.flush()
    except Exception as exc:
        proto_out.write(json.dumps({"ok": False, "error": str(exc)}) + "\\n")
        proto_out.flush()
"""


def _ensure_kokoro_worker() -> subprocess.Popen:
    global _KOKORO_WORKER_PROC
    if _KOKORO_WORKER_PROC is not None and _KOKORO_WORKER_PROC.poll() is None:
        return _KOKORO_WORKER_PROC
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
    proc = subprocess.Popen(
        [KOKORO_PY, "-c", _KOKORO_DAEMON_SCRIPT, str(KOKORO_DIR)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
        env=env,
    )
    ready_line = proc.stdout.readline() if proc.stdout else ""
    if not ready_line or '"ready": true' not in ready_line.lower():
        try:
            proc.kill()
        except Exception:
            pass
        raise RuntimeError("Warm Kokoro-82M worker failed to initialize")
    _KOKORO_WORKER_PROC = proc
    return proc


def synthesize_kokoro_wav(text: str, voice_id: str = "af_heart", speed: float = 0.96) -> bytes:
    """Synthesize 24 kHz mono PCM WAV bytes via warm Kokoro-82M worker on GPU 0 (~45 ms)."""
    if not _is_safe_voice_id(voice_id):
        raise MelVoiceSafetyError(f"Unsafe or unknown Kokoro voice preset: {voice_id!r}")
    spd = float(speed)
    if not (0.80 <= spd <= 1.25):
        raise MelVoiceSafetyError("speed must be within [0.80, 1.25]")
    cfg_path = KOKORO_DIR / "config.json"
    ckpt_path = KOKORO_DIR / "kokoro-v1_0.pth"
    voice_path = VOICES_DIR / f"{voice_id}.pt"
    for p in (cfg_path, ckpt_path, voice_path):
        if not p.exists():
            raise MelVoiceSafetyError(f"Kokoro-82M asset missing on NAS: {p}")
    with _KOKORO_WORKER_LOCK:
        global _KOKORO_WORKER_PROC
        for attempt in range(2):
            try:
                proc = _ensure_kokoro_worker()
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(json.dumps({"text": str(text), "voice_id": voice_id, "speed": spd}) + "\n")
                proc.stdin.flush()
                resp_line = proc.stdout.readline()
                if not resp_line:
                    raise RuntimeError("Warm Kokoro worker closed stdout")
                data = json.loads(resp_line)
                if not data.get("ok"):
                    raise RuntimeError(data.get("error") or "Kokoro synthesis error")
                return base64.b64decode(data["wav_b64"])
            except Exception:
                if _KOKORO_WORKER_PROC is not None:
                    try:
                        _KOKORO_WORKER_PROC.kill()
                    except Exception:
                        pass
                    _KOKORO_WORKER_PROC = None
                if attempt == 1:
                    raise
    raise RuntimeError("Kokoro-82M synthesis failed")


_WHISPER_DAEMON_SCRIPT = """
import base64, json, sys, numpy as np
from faster_whisper import WhisperModel

proto_out = sys.stdout
sys.stdout = sys.stderr
model = WhisperModel("base.en", device="cpu", compute_type="int8")
proto_out.write(json.dumps({"ready": True}) + "\\n")
proto_out.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
        pcm = np.frombuffer(base64.b64decode(req["pcm_b64"]), dtype=np.float32)
        if pcm.size < 800:
            proto_out.write(json.dumps({"ok": True, "text": ""}) + "\\n")
            proto_out.flush()
            continue
        segs, _ = model.transcribe(pcm, beam_size=1, vad_filter=False)
        txt = " ".join(s.text.strip() for s in segs).strip()
        proto_out.write(json.dumps({"ok": True, "text": txt}) + "\\n")
        proto_out.flush()
    except Exception as exc:
        proto_out.write(json.dumps({"ok": False, "error": str(exc)}) + "\\n")
        proto_out.flush()
"""


def _ensure_whisper_worker() -> subprocess.Popen:
    global _WHISPER_WORKER_PROC
    if _WHISPER_WORKER_PROC is not None and _WHISPER_WORKER_PROC.poll() is None:
        return _WHISPER_WORKER_PROC
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.Popen(
        [KOKORO_PY, "-c", _WHISPER_DAEMON_SCRIPT],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
        env=env,
    )
    ready_line = proc.stdout.readline() if proc.stdout else ""
    if not ready_line or '"ready": true' not in ready_line.lower():
        try:
            proc.kill()
        except Exception:
            pass
        raise RuntimeError("Warm faster-whisper worker failed to initialize")
    _WHISPER_WORKER_PROC = proc
    return proc


def transcribe_audio_local_fallback(audio_bytes: bytes, audio_mime: str = "audio/webm") -> str:
    """Fast local CPU transcription via ffmpeg -> 16kHz float32 -> warm faster-whisper daemon (~180 ms)."""
    if not audio_bytes:
        return ""
    ext = "wav" if "wav" in audio_mime else ("ogg" if "ogg" in audio_mime else "webm")
    with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as tf:
        tf.write(audio_bytes)
        tmp_path = tf.name
    try:
        dec = subprocess.run(
            ["ffmpeg", "-y", "-i", tmp_path, "-ar", "16000", "-ac", "1", "-f", "f32le", "-"],
            capture_output=True,
            timeout=20,
        )
        if dec.returncode != 0 or not dec.stdout:
            return ""
        pcm_b64 = base64.b64encode(dec.stdout).decode("ascii")
        with _WHISPER_WORKER_LOCK:
            global _WHISPER_WORKER_PROC
            for attempt in range(2):
                try:
                    proc = _ensure_whisper_worker()
                    assert proc.stdin is not None and proc.stdout is not None
                    proc.stdin.write(json.dumps({"pcm_b64": pcm_b64}) + "\n")
                    proc.stdin.flush()
                    resp_line = proc.stdout.readline()
                    if not resp_line:
                        raise RuntimeError("Warm faster-whisper worker closed stdout")
                    data = json.loads(resp_line)
                    if not data.get("ok"):
                        raise RuntimeError(data.get("error") or "faster-whisper error")
                    return str(data.get("text") or "").strip()
                except Exception:
                    if _WHISPER_WORKER_PROC is not None:
                        try:
                            _WHISPER_WORKER_PROC.kill()
                        except Exception:
                            pass
                        _WHISPER_WORKER_PROC = None
                    if attempt == 1:
                        return ""
        return ""
    finally:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except Exception:
            pass


def classify_facial_state(reply_text: str, inner_thought: str = "") -> tuple[str, str]:
    """Map Mel's response & inner thought to one of STANDARD_16_FACIAL_STATES + close-up MP4."""
    combined = f"{reply_text} {inner_thought}".lower()
    if any(w in combined for w in ("haha", "laugh", "hilarious", "delight", "amusing", "chuckle", "joy")):
        state = "laughing_genuine"
        clip = "/v1/media/files/melete_closeup_laughing.mp4"
    elif any(w in combined for w in ("wow", "whoa", "surpris", "unexpected", "amazing")):
        state = "surprised_gasp"
        clip = "/v1/media/files/melete_closeup_talking.mp4"
    elif any(w in combined for w in ("wonder", "ponder", "hmm", "curious", "analyz", "think")):
        state = "confused_thinking"
        clip = "/v1/media/files/melete_closeup_talking.mp4"
    elif any(w in combined for w in ("sorry", "sad", "unfortunat", "empath", "heavy")):
        state = "empathetic_sad"
        clip = "/v1/media/files/melete_closeup_talking.mp4"
    elif any(w in combined for w in ("victory", "triumph", "proud", "accomplish", "succeeded", "ready")):
        state = "proud_triumphant"
        clip = "/v1/media/files/melete_closeup_talking.mp4"
    elif any(w in combined for w in ("playful", "tease", "wink", "smirk", "clever")):
        state = "smirk_playful"
        clip = "/v1/media/files/melete_closeup_laughing.mp4"
    elif reply_text.strip():
        state = "talking_warm_smile"
        clip = "/v1/media/files/melete_closeup_talking.mp4"
    else:
        state = "listening_attentive"
        clip = "/v1/media/files/melete_closeup_listening.mp4"
    if state not in STANDARD_16_FACIAL_STATES:
        state = "talking_warm_smile"
    return state, clip


def parse_inner_and_spoken(raw_llm_text: str) -> tuple[str, str]:
    """Separate private <inner_thought>...</inner_thought> from Mel's spoken reply."""
    text = str(raw_llm_text or "").strip()
    if not text:
        return "Quietly listening and holding space.", "I am here with you. What shall we explore?"

    m = re.search(r"<inner_thought>(.*?)</inner_thought>", text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        inner = m.group(1).strip()
        spoken = (text[: m.start()] + text[m.end() :]).strip()
        spoken = re.sub(r"^(?:spoken\s*reply|reply|mel)\s*:\s*", "", spoken, flags=re.IGNORECASE).strip()
        if not spoken:
            spoken = inner
        return inner, spoken

    m_think = re.search(r"<think>(.*?)</think>", text, flags=re.IGNORECASE | re.DOTALL)
    if m_think:
        inner = m_think.group(1).strip()
        spoken = (text[: m_think.start()] + text[m_think.end() :]).strip() or inner
        return inner, spoken

    # Strip any leaked unclosed tags
    clean = re.sub(r"</?(?:inner_thought|think)>", "", text, flags=re.IGNORECASE).strip()
    return f"Reflecting on how to answer warmly: {clean[:120]}", clean


class MelVoiceConversationEngine:
    """Orchestrates Hear (STT) -> Inner Voice + Think (GPU-0 LLM) -> Speak (TTS) -> Journal."""

    def __init__(
        self,
        journal: Optional[MelThoughtJournal] = None,
        *,
        stt_url: str = DEFAULT_STT_URL,
        llm_url: str = DEFAULT_LLM_URL,
        tts_url: str = DEFAULT_TTS_URL,
        voice_id: str = "af_heart",
        voice_engine: str = "kokoro_82m",
        voice_speed: float = 0.96,
        venus_bridge_url: str = VENUS_BRIDGE_URL,
    ) -> None:
        for url in (stt_url, llm_url, tts_url, venus_bridge_url):
            low = str(url).lower()
            for tok in FORBIDDEN_GPU1_TOKENS:
                if tok in low:
                    raise MelVoiceSafetyError(f"Refusing GPU-1 endpoint URL {url!r} (matched {tok!r})")
        self.journal = journal if journal is not None else MelThoughtJournal()
        self.stt_url = stt_url
        self.llm_url = llm_url
        self.tts_url = tts_url
        self.voice_id = voice_id if _is_safe_voice_id(voice_id) else "af_heart"
        self.voice_engine = voice_engine if voice_engine in VOICE_ENGINES else "chatterbox"
        self.voice_speed = float(voice_speed)
        self.venus_bridge_url = venus_bridge_url
        self.active_delegate_ids: set[str] = set()

    def _http_stt(self, audio_bytes: bytes, audio_mime: str) -> str:
        # Try fast warm local faster-whisper daemon first (~180 ms, avoids offline :8882 delay)
        local_txt = transcribe_audio_local_fallback(audio_bytes, audio_mime)
        if local_txt:
            return local_txt
        boundary = "----CereMelAudioBoundary7MA4YWxkTrZu0gW"
        ext = "wav" if "wav" in audio_mime else ("ogg" if "ogg" in audio_mime else "webm")
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="mic.{ext}"\r\n'
            f"Content-Type: {audio_mime}\r\n\r\n"
        ).encode("utf-8") + audio_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
        req = urllib.request.Request(
            self.stt_url,
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=6) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return str(data.get("text") or "").strip()
        except Exception:
            return ""

    def _http_llm(self, messages: list[dict[str, str]]) -> str:
        payload = json.dumps({
            "model": "Qwen4-35B-A3B",
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": 220,
        }).encode("utf-8")
        req = urllib.request.Request(
            self.llm_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or []
            if choices and isinstance(choices[0], dict):
                msg = choices[0].get("message") or {}
                return str(msg.get("content") or "").strip()
        return ""

    def _http_tts(self, text: str) -> tuple[bytes, str]:
        payload = json.dumps({
            "model": "chatterbox",
            "input": text,
            "voice": self.voice_id,
            "response_format": "wav",
            "speed": 0.96,
        }).encode("utf-8")
        req = urllib.request.Request(
            self.tts_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            ctype = resp.headers.get("Content-Type", "audio/wav")
            return resp.read(), ctype

    # -- voice catalog, Kokoro-82M TTS, Venus duplex, barge-in -------------
    def get_voice_catalog(self) -> dict[str, Any]:
        return {
            "voice_engine": self.voice_engine,
            "voice_id": self.voice_id,
            "voice_speed": self.voice_speed,
            "engines": list(VOICE_ENGINES),
            "catalog": dict(VOICE_CATALOG),
            "kokoro_nas_available": KOKORO_DIR.exists(),
            "venus_bridge_available": Path("/mnt/nas/Models/hf-research/inclusionAI--Realtime-Venus").exists(),
            "venus_bridge_url": self.venus_bridge_url,
        }

    def set_voice_config(
        self,
        *,
        voice_engine: Optional[str] = None,
        voice_id: Optional[str] = None,
        voice_speed: Optional[float] = None,
    ) -> dict[str, Any]:
        if voice_engine is not None:
            if voice_engine not in VOICE_ENGINES:
                raise MelVoiceSafetyError(f"Unknown voice engine: {voice_engine!r}")
            self.voice_engine = voice_engine
        if voice_id is not None:
            if not _is_safe_voice_id(voice_id):
                raise MelVoiceSafetyError(f"Unsafe or unknown voice preset: {voice_id!r}")
            self.voice_id = voice_id
        if voice_speed is not None:
            speed = float(voice_speed)
            if not (0.80 <= speed <= 1.25):
                raise MelVoiceSafetyError("voice_speed must be within [0.80, 1.25]")
            self.voice_speed = speed
        return self.get_voice_catalog()

    def audition_voice(
        self,
        *,
        voice_id: Optional[str] = None,
        voice_engine: Optional[str] = None,
        sample_text: str = "",
        speed: Optional[float] = None,
        tts_fn: Optional[Callable[[str], bytes]] = None,
    ) -> dict[str, Any]:
        vid = voice_id or self.voice_id
        if not _is_safe_voice_id(vid):
            raise MelVoiceSafetyError(f"Unsafe or unknown voice preset: {vid!r}")
        eng = voice_engine or self.voice_engine
        if eng not in VOICE_ENGINES:
            raise MelVoiceSafetyError(f"Unknown voice engine: {eng!r}")
        spd = float(speed) if speed is not None else self.voice_speed
        if not (0.80 <= spd <= 1.25):
            raise MelVoiceSafetyError("voice_speed must be within [0.80, 1.25]")
        text = sample_text.strip() or PREVIEW_SAMPLE
        cache_path = Path(f"/var/lib/axon-forge/media/melete_voice_{vid}.wav")
        if not sample_text.strip() and eng in ("kokoro_82m", "venus_duplex") and cache_path.exists():
            return {
                "ok": True, "voice_id": vid,
                "audio_b64": base64.b64encode(cache_path.read_bytes()).decode("ascii"),
                "audio_mime": "audio/wav", "engine": "cache", "latency_ms": 0,
            }
        try:
            if tts_fn is not None:
                wav = tts_fn(text)
            elif eng in ("kokoro_82m", "venus_duplex"):
                wav = synthesize_kokoro_wav(text, vid, spd)
            else:
                wav, mime = self._http_tts(text)
                return {
                    "ok": True, "voice_id": vid,
                    "audio_b64": base64.b64encode(wav).decode("ascii"),
                    "audio_mime": mime, "engine": "chatterbox",
                }
            if not wav:
                raise RuntimeError("empty audio")
            return {
                "ok": True, "voice_id": vid,
                "audio_b64": base64.b64encode(wav).decode("ascii"),
                "audio_mime": "audio/wav", "engine": eng,
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc), "voice_id": vid}

    def duplex_turn(
        self,
        user_text: str,
        *,
        voice_id: Optional[str] = None,
        venus_parse_fn: Optional[Callable[[str], dict[str, Any]]] = None,
        llm_fn: Optional[Callable[[list[dict[str, str]]], str]] = None,
        tts_fn: Optional[Callable[[str], bytes]] = None,
    ) -> dict[str, Any]:
        text = str(user_text or "").strip()
        if not text:
            raise MelVoiceSafetyError("Empty user_text for duplex_turn")
        if venus_parse_fn is not None:
            parsed = venus_parse_fn(text) or {}
            spoken = str(parsed.get("spoken") or text)
            dispatch = parsed.get("dispatch") or []
        else:
            spoken, dispatch = text, []
        messages = self._build_messages(spoken)
        try:
            raw_out = llm_fn(messages) if llm_fn else self._http_llm(messages)
            if not raw_out:
                raise RuntimeError("empty llm reply")
        except Exception:
            raw_out = _warm_human_fallback(spoken)
        inner_thought, reply = parse_inner_and_spoken(raw_out)
        if "<delegate" in reply.lower():
            reply = re.sub(r"<delegate[\s\S]*?>[\s\S]*?</delegate>", "", reply, flags=re.IGNORECASE).strip()
        audio_b64 = ""
        try:
            tts_reply = clean_text_for_tts(reply)
            wav = tts_fn(tts_reply) if tts_fn else synthesize_kokoro_wav(tts_reply, voice_id or self.voice_id, self.voice_speed)
            if wav:
                audio_b64 = base64.b64encode(wav).decode("ascii")
        except Exception:
            audio_b64 = ""
        active_ids: list[str] = []
        if isinstance(dispatch, list) and dispatch:
            for item in dispatch:
                tid = str((item or {}).get("id") or item)
                active_ids.append(tid)
                self.active_delegate_ids.add(tid)
        entry = self.journal.append_entry(
            kind="conversation",
            inner_thought=inner_thought,
            mel_reply=reply,
            user_said=user_text,
            tags=["duplex_turn", self.voice_engine] + [f"delegate:{t}" for t in active_ids],
            metadata={"active_delegate_ids": sorted(self.active_delegate_ids)},
        )
        return {
            "ok": True, "entry_id": entry["entry_id"], "user_said": user_text,
            "reply": reply, "inner_thought": inner_thought,
            "audio_b64": audio_b64, "active_delegate_ids": active_ids,
            "total_active": len(self.active_delegate_ids),
        }

    def barge_in_cancel(
        self,
        reason: str = "user_interrupted",
        *,
        cancel_fn: Optional[Callable[[str], bool]] = None,
    ) -> dict[str, Any]:
        cancelled: list[str] = []
        for tid in list(self.active_delegate_ids):
            ok = False
            if cancel_fn is not None:
                ok = bool(cancel_fn(tid))
            else:
                safe_tid = urllib.parse.quote(str(tid), safe="")
                req = urllib.request.Request(
                    f"{self.venus_bridge_url}/v1/venus/delegate/{safe_tid}/cancel",
                    data=json.dumps({"reason": reason}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        ok = resp.status == 200
                except Exception:
                    ok = False
            if ok:
                cancelled.append(tid)
                self.active_delegate_ids.discard(tid)
        return {"ok": True, "cancelled": cancelled, "reason": reason,
                "remaining_active": len(self.active_delegate_ids)}

    def _build_messages(self, user_text: str) -> list[dict[str, str]]:
        # Multi-day persistent episodic memory: combine prior-day highlights + last 12 recent turns
        all_entries = self.journal.recent(limit=200)
        recent_convs = [e for e in all_entries if e.get("user_said") or e.get("mel_reply")]
        older_pool = recent_convs[:-12] if len(recent_convs) > 12 else []
        recent_tail = recent_convs[-12:]

        base_sys = MEL_SYSTEM_PROMPT
        try:
            from melete_unified_brain import get_tkg_reader
            advisor_mode = "chief_of_staff"
            try:
                from melete_chief_of_staff import get_cos_store
                advisor_mode = str(get_cos_store().get_state().get("settings", {}).get("advisor_mode") or "chief_of_staff")
            except Exception:
                pass
            base_sys = get_tkg_reader().build_unified_system_prompt("cklaus", advisor_mode=advisor_mode, for_voice=True)
        except Exception:
            pass
        sys_parts = [base_sys]
        # Include concise cross-day memory digest from yesterday and earlier sessions
        if older_pool:
            q_words = {w for w in re.findall(r"[a-zA-Z0-9]{3,}", user_text.lower())}
            scored: list[tuple[int, int, dict[str, Any]]] = []
            for idx, e in enumerate(older_pool):
                hay = f"{e.get('user_said', '')} {e.get('mel_reply', '')} {e.get('inner_thought', '')}".lower()
                overlap = sum(1 for w in q_words if w in hay)
                scored.append((overlap, idx, e))
            # Take top 5 relevant older memories + 5 most recent prior-day memories
            top_rel = sorted(scored, key=lambda x: (x[0], x[1]), reverse=True)[:5]
            seen_ids: set[str] = set()
            mem_lines: list[str] = []
            for _, _, e in sorted(top_rel, key=lambda x: x[1]) + [(0, i, e) for i, e in enumerate(older_pool[-5:])]:
                eid = str(e.get("entry_id") or "")
                if eid in seen_ids:
                    continue
                seen_ids.add(eid)
                day = str(e.get("timestamp") or "")[:10]
                u_s = str(e.get("user_said") or "")[:90]
                m_s = str(e.get("mel_reply") or "")[:110]
                if u_s or m_s:
                    mem_lines.append(f"- [{day}] User: {u_s} | Mel: {m_s}")
            if mem_lines:
                sys_parts.append("Persistent memory from earlier conversations & prior days:\n" + "\n".join(mem_lines[:10]))

        msgs: list[dict[str, str]] = [{"role": "system", "content": "\n\n".join(sys_parts)}]
        for entry in recent_tail:
            if entry.get("user_said"):
                msgs.append({"role": "user", "content": str(entry["user_said"])})
            if entry.get("mel_reply"):
                msgs.append({"role": "assistant", "content": str(entry["mel_reply"])})
        msgs.append({"role": "user", "content": user_text})
        return msgs

    def talk(
        self,
        *,
        user_text: Optional[str] = None,
        audio_bytes: Optional[bytes] = None,
        audio_mime: str = "audio/webm",
        include_tts: bool = True,
        stt_fn: Optional[Callable[[bytes, str], str]] = None,
        llm_fn: Optional[Callable[[list[dict[str, str]]], str]] = None,
        tts_fn: Optional[Callable[[str], tuple[bytes, str]]] = None,
        voice_id: Optional[str] = None,
        voice_engine: Optional[str] = None,
        voice_speed: Optional[float] = None,
    ) -> dict[str, Any]:
        vid = voice_id or self.voice_id
        if not _is_safe_voice_id(vid):
            raise MelVoiceSafetyError(f"Unsafe or unknown voice preset: {vid!r}")
        eng = voice_engine or self.voice_engine
        if eng not in VOICE_ENGINES:
            raise MelVoiceSafetyError(f"Unknown voice engine: {eng!r}")
        spd = float(voice_speed) if voice_speed is not None else self.voice_speed
        if not (0.80 <= spd <= 1.25):
            raise MelVoiceSafetyError("voice_speed must be within [0.80, 1.25]")
        heard = str(user_text or "").strip()
        stt_used = False
        if not heard and audio_bytes:
            stt_used = True
            try:
                heard = (stt_fn(audio_bytes, audio_mime) if stt_fn else self._http_stt(audio_bytes, audio_mime)).strip()
            except Exception:
                heard = ""
        if not heard and not stt_used:
            raise MelVoiceSafetyError("No speech or text input provided to Mel.")
        # STT ran but only caught background noise ("...", ". . .", punctuation, empty):
        # ignore cleanly — no error, no LLM call, no journal spam.
        if stt_used and _is_meaningless_silence(heard):
            return {
                "ok": True,
                "ignored_silence": True,
                "entry_id": "",
                "user_said": "",
                "reply": "",
                "inner_thought": "",
                "facial_state": "listening_attentive",
                "closeup_clip": "/v1/media/files/melete_closeup_listening.mp4",
                "audio_b64": "",
                "audio_mime": "audio/wav",
                "tts_ok": False,
                "stt_used": True,
                "llm_backend": "vad_silence_gate",
            }

        messages = self._build_messages(heard)
        llm_backend = "gpu0_cered_18309"
        raw_out = ""
        try:
            if llm_fn is not None:
                raw_out = llm_fn(messages)
            else:
                # Route through unified LoopGate :18520 Inner Voice + Dynamic TKG first (exact same brain as MiRelay Mel!)
                try:
                    from melete_unified_brain import is_factual_prompt, query_loopgate_brain
                    lg_ans, lg_meta = query_loopgate_brain(
                        messages,
                        session_id="mel_voice_web",
                        factual=is_factual_prompt(heard),
                        timeout_s=22.0,
                    )
                    if lg_meta.get("ok") and lg_ans:
                        raw_out = lg_ans
                        llm_backend = "loopgate_18520_inner_voice"
                except Exception:
                    raw_out = ""
                if not raw_out:
                    raw_out = self._http_llm(messages)
            if not raw_out:
                raise RuntimeError("empty llm reply")
        except Exception:
            llm_backend = "mel_local_fallback"
            raw_out = _warm_human_fallback(heard)

        inner_thought, spoken_reply = parse_inner_and_spoken(raw_out)
        facial_state, closeup_clip = classify_facial_state(spoken_reply, inner_thought)

        audio_b64 = ""
        out_audio_mime = "audio/wav"
        tts_ok = False
        if include_tts:
            tts_text = clean_text_for_tts(spoken_reply)
            try:
                if tts_fn is not None:
                    res = tts_fn(tts_text)
                    wav_bytes, out_audio_mime = res if isinstance(res, tuple) else (res, "audio/wav")
                elif eng in ("kokoro_82m", "venus_duplex"):
                    wav_bytes = synthesize_kokoro_wav(tts_text, vid, spd)
                    out_audio_mime = "audio/wav"
                else:
                    wav_bytes, out_audio_mime = self._http_tts(tts_text)
                if wav_bytes:
                    audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
                    tts_ok = True
            except Exception:
                if eng in ("kokoro_82m", "venus_duplex"):
                    try:
                        wav_bytes, out_audio_mime = self._http_tts(tts_text)
                        if wav_bytes:
                            audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
                            tts_ok = True
                    except Exception:
                        audio_b64 = ""
                        tts_ok = False
                else:
                    audio_b64 = ""
                    tts_ok = False

        entry = self.journal.append_entry(
            kind="conversation",
            inner_thought=inner_thought,
            mel_reply=spoken_reply,
            user_said=heard,
            facial_state=facial_state,
            tags=["voice_chat" if stt_used else "text_chat", facial_state],
            metadata={"llm_backend": llm_backend, "tts_ok": tts_ok, "closeup_clip": closeup_clip},
        )
        return {
            "ok": True,
            "entry_id": entry["entry_id"],
            "timestamp": entry["timestamp"],
            "merkle_hash": entry["merkle_hash"],
            "user_said": heard,
            "inner_thought": inner_thought,
            "reply": spoken_reply,
            "facial_state": facial_state,
            "closeup_clip": closeup_clip,
            "audio_b64": audio_b64,
            "audio_mime": out_audio_mime,
            "tts_ok": tts_ok,
            "stt_used": stt_used,
            "llm_backend": llm_backend,
        }

    def reflect_inner_voice(
        self,
        topic: str = "",
        *,
        llm_fn: Optional[Callable[[list[dict[str, str]]], str]] = None,
    ) -> dict[str, Any]:
        prompt_topic = str(topic or "").strip() or "our CereWorld 3D sanctuary, ongoing creations, and what we should build next"
        messages = [
            {"role": "system", "content": MEL_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Take a quiet inner-voice moment to reflect on: {prompt_topic}. "
                    "Write an honest <inner_thought>...</inner_thought> and a short 1-sentence journal summary."
                ),
            },
        ]
        try:
            raw_out = llm_fn(messages) if llm_fn else self._http_llm(messages)
            if not raw_out:
                raise RuntimeError("empty reflection")
        except Exception:
            raw_out = (
                f"<inner_thought>Observing {prompt_topic}: our emerald sanctuary feels increasingly alive as voice, memory, and 3D presence converge.</inner_thought>"
                f"Noted a calm reflection on {prompt_topic}."
            )
        inner_thought, summary = parse_inner_and_spoken(raw_out)
        facial_state, closeup_clip = classify_facial_state(summary, inner_thought)
        entry = self.journal.append_entry(
            kind="inner_voice",
            inner_thought=inner_thought,
            mel_reply=summary,
            user_said="",
            facial_state=facial_state,
            tags=["inner_voice", "reflection"],
            metadata={"topic": prompt_topic, "closeup_clip": closeup_clip},
        )
        return {
            "ok": True,
            "entry": entry,
            "facial_state": facial_state,
            "closeup_clip": closeup_clip,
        }


# Public aliases (short names used by external callers / verifiers).
MelJournalStore = MelThoughtJournal
MelVoiceEngine = MelVoiceConversationEngine


# ---------------------------------------------------------------------------
# 4. Live Browser Voice Studio UI (GET /v1/mel/talk)
# ---------------------------------------------------------------------------

def render_mel_voice_studio_html() -> str:
    """Zero-dependency Live Voice Chat + Photoreal Close-Up Video + Inner-Voice UI."""
    return """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<meta name="theme-color" content="#0d9488" />
<link rel="manifest" href="/mel/manifest.json" />
<title>Melete — Live Voice Studio &amp; Chief of Staff</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  body { background: #060b14; color: #dffbff; display: grid; grid-template-columns: 440px 1fr; height: 100vh; overflow: hidden; }
  .stage-col { background: #081120; border-right: 1px solid rgba(46,232,200,0.25); padding: 16px; display: flex; flex-direction: column; gap: 12px; overflow-y: auto; }
  .settings-box { background: rgba(11,22,38,0.75); border: 1px solid rgba(46,232,200,0.25); border-radius: 8px; padding: 8px 10px; margin-top: auto; }
  .settings-box summary { cursor: pointer; font-size: 11px; color: #7ae8d8; user-select: none; list-style: none; display: flex; justify-content: space-between; align-items: center; }
  .settings-box summary::-webkit-details-marker { display: none; }
  .settings-body { display: flex; flex-direction: column; gap: 8px; margin-top: 10px; padding-top: 8px; border-top: 1px solid rgba(46,232,200,0.18); }
  .vid-wrap { position: relative; border-radius: 12px; overflow: hidden; border: 1px solid #2ee8c8; background: #03070e; aspect-ratio: 4/3; }
  video { width: 100%; height: 100%; object-fit: cover; object-position: center 15%; display: block; }
  .pill { position: absolute; bottom: 8px; left: 8px; background: rgba(6,12,22,0.82); color: #54ffe2; font-size: 11px; padding: 4px 8px; border-radius: 6px; border: 1px solid rgba(46,232,200,0.4); }
  .controls { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  button { background: #10283d; color: #e2fcff; border: 1px solid #2ee8c8; border-radius: 8px; padding: 9px 12px; font-size: 12px; cursor: pointer; }
  button:hover { background: #19455e; }
  button.rec { background: #6b1429; border-color: #ff6b8b; color: #ffe4ea; }
  .chat-col { display: flex; flex-direction: column; height: 100vh; padding: 16px; gap: 10px; }
  .topbar { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid rgba(46,232,200,0.25); padding-bottom: 8px; }
  .topbar a { color: #54ffe2; text-decoration: none; font-size: 12px; border: 1px solid #2ee8c8; padding: 4px 8px; border-radius: 6px; }
  #feed { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 10px; padding-right: 4px; }
  .msg { border: 1px solid #1e334a; border-radius: 8px; padding: 10px; background: #0b1626; font-size: 12px; line-height: 1.45; }
  .msg .u { color: #8fd4ff; margin-bottom: 4px; }
  .msg .m { color: #ecfffb; }
  .msg details { margin-top: 6px; color: #7ae8b8; font-style: italic; font-size: 11px; }
  .input-row { display: flex; gap: 8px; padding-right: 196px; }
  input[type=text] { flex: 1; background: #0b1626; color: #eefcff; border: 1px solid #2ee8c8; border-radius: 8px; padding: 10px; font-size: 12px; }
  .voice-row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; font-size: 11px; }
  .voice-row select, .voice-row input[type=range] { background:#0b1626; color:#eefcff; border:1px solid #2ee8c8; border-radius:6px; padding:4px 6px; font-size:11px; }
  #delegateBadge { font-size: 11px; color: #ffd166; min-height: 14px; }
  .meter-wrap { width: 100%; height: 6px; background: #0b1626; border: 1px solid #1e334a; border-radius: 6px; overflow: hidden; }
  #micMeter { height: 100%; width: 0%; background: linear-gradient(90deg, #10b981, #38f9d7, #ffd166); transition: width 0.06s linear; }
  #liveHeard { font-size: 11px; color: #ffd166; min-height: 14px; }
  .msg.pending { border-color: #2ee8c8; opacity: 0.92; }
</style>
</head>
<body>
<div class="stage-col">
  <h2 style="font-size:15px;color:#54ffe2;">MEL (MELETE)</h2>
  <div id="httpsBanner" style="display:none;background:#3a1d08;border:1px solid #f59e0b;border-radius:8px;padding:8px 10px;font-size:11px;color:#fde68a;">
    Microphone is blocked on plain HTTP.
    <a href="https://gpumaster.tail6765ef.ts.net/v1/mel/talk" style="color:#54ffe2;font-weight:bold;text-decoration:underline;margin-left:4px;">Open HTTPS for Live Mic &rarr;</a>
  </div>
  <div class="vid-wrap">
    <video id="melVid" src="/v1/media/files/melete_closeup_listening.mp4" autoplay loop muted playsinline></video>
    <div class="pill" id="statePill">STATE: listening_attentive</div>
  </div>
  <div class="controls">
    <button id="btnMic" style="flex:1;font-weight:700;">Start Live Mic</button>
    <label style="display:flex;align-items:center;gap:5px;font-size:11px;color:#9de8f8;cursor:pointer;">
      <input id="chkHandsFree" type="checkbox" checked /> Hands-Free
    </label>
  </div>
  <div class="meter-wrap" title="Live Microphone Input Level"><div id="micMeter"></div></div>
  <div id="liveHeard"></div>
  <div id="micStatus" style="font-size:11px;color:#7cb8cc;">Click Start Live Mic to talk, or type below.</div>
  <span id="delegateBadge"></span>

  <details class="settings-box" id="studioSettings">
    <summary><span>&#9881; Melete Voice &amp; Appearance Settings</span><span style="opacity:0.7;">&#9662;</span></summary>
    <div class="settings-body">
      <div style="margin-bottom:8px;padding-bottom:8px;border-bottom:1px solid rgba(46,232,200,0.18);">
        <div style="font-size:11px;color:#7ae8d8;margin-bottom:6px;font-weight:700;">Melete Appearance</div>
        <div class="voice-row"><label style="flex:1;">Outfit Theme <select id="melOutfitSel" style="width:100%;margin-top:3px;"><option value="emerald_guardian">Emerald Guardian #1a6256</option><option value="obsidian_velvet">Obsidian Velvet #2a3242</option><option value="plum_starlight">Plum Starlight #5c3658</option><option value="cobalt_scholar">Cobalt Scholar #2c4e68</option><option value="warm_leather">Warm Leather #7a5030</option></select></label></div>
        <div class="voice-row"><label style="flex:1;">Hair Style <select id="melHairSel" style="width:100%;margin-top:3px;"><option value="flowing_long">Flowing Long</option><option value="wavy_shoulder">Wavy Shoulder</option><option value="ponytail">Ponytail</option><option value="twin_braids">Twin Braids</option><option value="bob_cut">Bob Cut</option></select></label></div>
        <div class="voice-row"><label style="flex:1;">Eye Color <select id="melEyeSel" style="width:100%;margin-top:3px;"><option value="#2f7d57">Deep Emerald #2f7d57</option><option value="#3b7097">Ocean Blue #3b7097</option><option value="#a86f2d">Warm Amber #a86f2d</option><option value="#7a6838">Hazel #7a6838</option><option value="#6d7a84">Steel Grey #6d7a84</option></select></label></div>
        <div class="voice-row" style="gap:6px;"><button id="btnSaveMelLook" style="padding:4px 8px;font-size:11px;">Save Melete Look</button><span id="melLookStatus" style="font-size:10px;color:#7ae8d8;"></span></div>
      </div>
      <div class="voice-row">
        <label style="width:100%;">Engine <select id="selEngine" style="width:100%;margin-top:3px;"><option value="kokoro_82m">Kokoro-82M</option><option value="venus_duplex">Venus Duplex</option><option value="chatterbox">Chatterbox</option></select></label>
      </div>
      <div class="voice-row">
        <label style="width:100%;">Voice <select id="selVoice" style="width:100%;margin-top:3px;"></select></label>
      </div>
      <div class="voice-row">
        <label style="flex:1;">Speed <input id="rngSpeed" type="range" min="0.80" max="1.25" step="0.01" value="0.96" style="width:100%;" /></label>
        <button id="btnAudition" style="padding:5px 9px;font-size:11px;">Audition</button>
      </div>
      <div class="voice-row">
        <button id="btnBarge" style="padding:5px 8px;font-size:11px;">Interrupt</button>
        <button id="btnReflect" style="padding:5px 8px;font-size:11px;">Reflect</button>
        <button id="btnLaugh" style="padding:5px 8px;font-size:11px;" onclick="setClip('/v1/media/files/melete_closeup_laughing.mp4','laughing_genuine')">Preview Laugh</button>
      </div>
      <audio id="melAudio" controls style="width:100%;height:30px;"></audio>
    </div>
  </details>
</div>
<div class="chat-col">
  <div class="topbar">
    <span style="font-size:13px;color:#54ffe2;">MELETE · LIVE VOICE &amp; CHIEF OF STAFF</span>
    <div style="display:flex;gap:8px;">
      <a href="/mel">Briefing</a>
      <a href="/v1/mel/talk" style="border-color:#2dd4bf;color:#fff;">Live Voice</a>
      <a href="/v1/mel/journal">Journal</a>
      <a href="/mel#melSettingsCard">Mel Settings</a>
    </div>
  </div>
  <div id="feed"></div>
  <div class="input-row">
    <input id="txtIn" type="text" placeholder="Say anything to Mel..." autocomplete="off" />
    <button id="btnSend">Send</button>
  </div>
</div>
<script>
const vid = document.getElementById('melVid');
const pill = document.getElementById('statePill');
const feed = document.getElementById('feed');
const aud = document.getElementById('melAudio');
const micBtn = document.getElementById('btnMic');
const micStatus = document.getElementById('micStatus');
const micMeter = document.getElementById('micMeter');
const liveHeard = document.getElementById('liveHeard');
if (!window.isSecureContext) {
  const hb = document.getElementById('httpsBanner');
  if (hb) hb.style.display = 'block';
}
let mediaRec = null, chunks = [], recording = false, handsFreeActive = false;
let micStream = null, audioCtx = null, meterRaf = null, melSpeaking = false;
let spokeRecently = false, silenceSince = 0;

function setClip(url, label) {
  if (vid.getAttribute('src') !== url) { vid.src = url; vid.play().catch(()=>{}); }
  pill.textContent = 'STATE: ' + label;
}
function esc(s) { return String(s||'').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }
function renderTurnHTML(d) {
  return (d.user_said ? '<div class="u"><b>You:</b> ' + esc(d.user_said) + '</div>' : '') +
    '<div class="m"><b>Mel:</b> ' + esc(d.reply || d.mel_reply || '...') + '</div>' +
    (d.inner_thought ? '<details open><summary>Mel&#39;s Inner Voice (' + esc(d.facial_state||'') + ')</summary>' + esc(d.inner_thought) + '</details>' : '');
}
function appendTurn(d) {
  const el = document.createElement('div');
  el.className = 'msg';
  el.innerHTML = renderTurnHTML(d);
  feed.appendChild(el);
  feed.scrollTop = feed.scrollHeight;
  return el;
}
function appendPending(userText) {
  const el = document.createElement('div');
  el.className = 'msg pending';
  el.innerHTML =
    (userText ? '<div class="u"><b>You:</b> ' + esc(userText) + '</div>' : '<div class="u"><b>You (voice):</b> <i>transcribing...</i></div>') +
    '<div class="m"><b>Mel:</b> <i>thinking &amp; preparing voice...</i></div>';
  feed.appendChild(el);
  feed.scrollTop = feed.scrollHeight;
  return el;
}
function stopMelAudio() {
  try { aud.pause(); aud.currentTime = 0; } catch(_) {}
  try { if ('speechSynthesis' in window) window.speechSynthesis.cancel(); } catch(_) {}
  melSpeaking = false;
  setClip('/v1/media/files/melete_closeup_listening.mp4', 'listening_attentive');
}
function maybeResumeHandsFree() {
  const chk = document.getElementById('chkHandsFree');
  if (handsFreeActive && chk && chk.checked && !recording) {
    setTimeout(() => { if (handsFreeActive && !recording) startMicCapture(); }, 250);
  }
}
async function sendToMel(payload) {
  const pendingEl = appendPending(payload.user_text || '');
  setClip('/v1/media/files/melete_closeup_listening.mp4', 'thinking...');
  payload.voice_engine = document.getElementById('selEngine').value;
  payload.voice_id = document.getElementById('selVoice').value;
  payload.voice_speed = parseFloat(document.getElementById('rngSpeed').value);
  const endpoint = (payload.voice_engine === 'venus_duplex' && payload.user_text) ? '/v1/mel/duplex' : '/v1/mel/talk';
  try {
    const r = await fetch(endpoint, { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload) });
    const d = await r.json();
    if (!d.ok) {
      pendingEl.classList.remove('pending');
      pendingEl.innerHTML = '<div class="u"><b>Error:</b> ' + esc(d.error || ('HTTP ' + r.status)) + '</div>';
      micStatus.textContent = 'Error: ' + (d.error || ('HTTP ' + r.status));
      setClip('/v1/media/files/melete_closeup_listening.mp4', 'listening_attentive');
      maybeResumeHandsFree();
      return;
    }
    if (d.active_delegate_ids && d.active_delegate_ids.length) {
      document.getElementById('delegateBadge').textContent = '⏳ ' + d.active_delegate_ids.length + ' background task(s) running';
    } else if ((d.total_active||0) === 0) {
      document.getElementById('delegateBadge').textContent = '';
    }
    pendingEl.classList.remove('pending');
    pendingEl.innerHTML = renderTurnHTML(d);
    feed.scrollTop = feed.scrollHeight;
    setClip(d.closeup_clip || '/v1/media/files/melete_closeup_talking.mp4', d.facial_state || 'talking_warm_smile');
    if (d.audio_b64) {
      melSpeaking = true;
      aud.src = 'data:' + (d.audio_mime || 'audio/wav') + ';base64,' + d.audio_b64;
      aud.onended = () => { melSpeaking = false; setClip('/v1/media/files/melete_closeup_listening.mp4', 'listening_attentive'); maybeResumeHandsFree(); };
      aud.play().catch(()=>{ melSpeaking = false; maybeResumeHandsFree(); });
    } else if ('speechSynthesis' in window && d.reply) {
      melSpeaking = true;
      const u = new SpeechSynthesisUtterance(d.reply);
      u.onend = () => { melSpeaking = false; setClip('/v1/media/files/melete_closeup_listening.mp4', 'listening_attentive'); maybeResumeHandsFree(); };
      window.speechSynthesis.speak(u);
    } else {
      maybeResumeHandsFree();
    }
  } catch (err) {
    pendingEl.classList.remove('pending');
    pendingEl.innerHTML = '<div class="u"><b>Network error:</b> ' + esc(err.message) + '</div>';
    micStatus.textContent = 'Network error: ' + err.message;
    maybeResumeHandsFree();
  }
}
document.getElementById('btnSend').onclick = () => {
  const v = document.getElementById('txtIn').value.trim();
  if (!v) return;
  document.getElementById('txtIn').value = '';
  sendToMel({ user_text: v, include_tts: true });
};
document.getElementById('txtIn').onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); document.getElementById('btnSend').click(); } };
document.getElementById('btnReflect').onclick = async () => {
  const pend = appendPending('[Triggering inner-voice reflection...]');
  try {
    const r = await fetch('/v1/mel/reflect', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ topic: 'our sanctuary and creative vision' }) });
    const d = await r.json();
    if (d.ok && d.entry) {
      pend.classList.remove('pending');
      pend.innerHTML = renderTurnHTML({ inner_thought: d.entry.inner_thought, reply: d.entry.mel_reply, facial_state: d.facial_state });
    }
  } catch (err) { pend.innerHTML = '<div class="u">Reflection error: ' + esc(err.message) + '</div>'; }
};
function stopMeterAndStream() {
  if (meterRaf) { cancelAnimationFrame(meterRaf); meterRaf = null; }
  micMeter.style.width = '0%';
  if (audioCtx) { try { audioCtx.close(); } catch(_) {} audioCtx = null; }
  if (micStream) { micStream.getTracks().forEach(t => t.stop()); micStream = null; }
}
function startMeter(stream) {
  const AC = window.AudioContext || window.webkitAudioContext;
  if (!AC) return;
  audioCtx = new AC();
  const src = audioCtx.createMediaStreamSource(stream);
  const an = audioCtx.createAnalyser();
  an.fftSize = 256;
  src.connect(an);
  const data = new Uint8Array(an.frequencyBinCount);
  const tick = () => {
    if (!recording) { micMeter.style.width = '0%'; return; }
    an.getByteTimeDomainData(data);
    let sum = 0;
    for (let i = 0; i < data.length; i++) { const v = (data[i] - 128) / 128; sum += v * v; }
    const rms = Math.sqrt(sum / data.length);
    const pct = Math.min(100, Math.round(rms * 360));
    micMeter.style.width = pct + '%';
    const now = performance.now();
    if (rms > 0.035) {
      if (melSpeaking) stopMelAudio();
      spokeRecently = true;
      silenceSince = 0;
      liveHeard.textContent = 'Hearing your voice... (pause 0.8s or click Stop)';
    } else if (spokeRecently && mediaRec && mediaRec.state === 'recording') {
      if (!silenceSince) silenceSince = now;
      if (now - silenceSince > 800) {
        spokeRecently = false;
        silenceSince = 0;
        recording = false;
        micBtn.classList.remove('rec');
        micBtn.textContent = 'Start Live Mic';
        liveHeard.textContent = '';
        mediaRec.stop();
        return;
      }
    }
    meterRaf = requestAnimationFrame(tick);
  };
  meterRaf = requestAnimationFrame(tick);
}
async function startMicCapture() {
  if (recording) return;
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    micStatus.innerHTML = 'Microphone blocked on plain HTTP. <a href="https://gpumaster.tail6765ef.ts.net/v1/mel/talk" style="color:#54ffe2;">Click here to open HTTPS</a>';
    handsFreeActive = false;
    return;
  }
  try {
    stopMelAudio();
    micStream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
    recording = true;
    spokeRecently = false;
    silenceSince = 0;
    micBtn.classList.add('rec');
    startMeter(micStream);
    setClip('/v1/media/files/melete_closeup_listening.mp4', 'listening_live_mic');
    chunks = [];
    mediaRec = new MediaRecorder(micStream);
    mediaRec.ondataavailable = e => { if (e.data.size > 0) chunks.push(e.data); };
    mediaRec.onstop = async () => {
      const blob = new Blob(chunks, { type: (mediaRec && mediaRec.mimeType) || 'audio/webm' });
      stopMeterAndStream();
      if (blob.size < 400) {
        micStatus.textContent = 'No audio captured — click Start Live Mic and speak.';
        maybeResumeHandsFree();
        return;
      }
      const buf = await blob.arrayBuffer();
      let bin = ''; const bytes = new Uint8Array(buf);
      for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
      micStatus.textContent = 'Transcribing via warm local Whisper & sending to Mel...';
      await sendToMel({ audio_b64: btoa(bin), audio_mime: blob.type || 'audio/webm', include_tts: true });
      micStatus.textContent = handsFreeActive ? 'Hands-free active — listening again after Mel finishes.' : 'Ready — click Start Live Mic to speak again.';
    };
    mediaRec.start();
    micBtn.textContent = 'Stop Live Mic';
    micStatus.textContent = 'LIVE MIC ACTIVE — speak now; auto-sends on 1.4s pause (or click Stop).';
  } catch (err) {
    recording = false;
    handsFreeActive = false;
    stopMeterAndStream();
    micStatus.textContent = 'Mic error (' + err.message + '). Allow microphone permission in your browser.';
  }
}
micBtn.onclick = async () => {
  if (!recording) {
    handsFreeActive = !!(document.getElementById('chkHandsFree') && document.getElementById('chkHandsFree').checked);
    await startMicCapture();
  } else {
    handsFreeActive = false;
    recording = false;
    spokeRecently = false;
    silenceSince = 0;
    micBtn.classList.remove('rec');
    micBtn.textContent = 'Start Live Mic';
    liveHeard.textContent = '';
    if (mediaRec && mediaRec.state !== 'inactive') {
      mediaRec.stop();
    } else {
      stopMeterAndStream();
    }
  }
};
document.getElementById('chkHandsFree').onchange = e => { if (!e.target.checked) handsFreeActive = false; };
fetch('/v1/mel/journal?format=json&limit=8').then(r=>r.json()).then(d=>{ (d.entries||[]).forEach(appendTurn); }).catch(()=>{});

// Voice catalog + audition + barge-in wiring
const VOICE_CATALOG = __VOICE_CATALOG_JSON__;
const selVoice = document.getElementById('selVoice');
Object.keys(VOICE_CATALOG).forEach(v => {
  const o = document.createElement('option'); o.value = v; o.textContent = VOICE_CATALOG[v]; selVoice.appendChild(o);
});
selVoice.value = 'af_heart';
document.getElementById('btnAudition').onclick = async () => {
  const body = { voice_id: selVoice.value, voice_engine: selEngineVal(), speed: parseFloat(document.getElementById('rngSpeed').value) };
  const r = await fetch('/v1/mel/voices/audition', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) });
  const d = await r.json();
  if (d.ok && d.audio_b64) { aud.src = 'data:' + (d.audio_mime||'audio/wav') + ';base64,' + d.audio_b64; aud.play().catch(()=>{}); }
};
function selEngineVal(){ return document.getElementById('selEngine').value; }
document.getElementById('btnBarge').onclick = async () => {
  stopMelAudio();
  const r = await fetch('/v1/mel/barge-in', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ reason: 'user_interrupted' }) });
  const d = await r.json();
  document.getElementById('delegateBadge').textContent = (d.ok ? 'Interrupted · Cancelled ' + (d.cancelled||[]).length + ' task(s)' : 'Barge-in failed');
};

// Melete Appearance wiring
(function(){
  const OUTFIT_COLORS = {emerald_guardian:'#1a6256',obsidian_velvet:'#2a3242',plum_starlight:'#5c3658',cobalt_scholar:'#2c4e68',warm_leather:'#7a5030'};
  const LS_KEY = 'cere_mel_appearance';
  function applyAccent(color) {
    const wrap = document.querySelector('.vid-wrap');
    if (wrap) { wrap.style.borderColor = color; wrap.style.boxShadow = '0 0 12px ' + color + '44'; }
  }
  function saveLook() {
    const outfit = document.getElementById('melOutfitSel').value;
    const hair = document.getElementById('melHairSel').value;
    const eye = document.getElementById('melEyeSel').value;
    const data = {outfit, hair, eye, ts: Date.now()};
    try { localStorage.setItem(LS_KEY, JSON.stringify(data)); } catch(_) {}
    applyAccent(OUTFIT_COLORS[outfit] || '#2ee8c8');
    document.getElementById('melLookStatus').textContent = 'Saved!';
    setTimeout(() => { document.getElementById('melLookStatus').textContent = ''; }, 2000);
    fetch('/v1/game/avatar/customize', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({target:'melete',outfit,hair,eye_color:eye})}).catch(()=>{});
  }
  function restoreLook() {
    let data;
    try { data = JSON.parse(localStorage.getItem(LS_KEY)); } catch(_) {}
    if (!data) return;
    if (data.outfit) document.getElementById('melOutfitSel').value = data.outfit;
    if (data.hair) document.getElementById('melHairSel').value = data.hair;
    if (data.eye) document.getElementById('melEyeSel').value = data.eye;
    applyAccent(OUTFIT_COLORS[data.outfit] || '#2ee8c8');
  }
  document.getElementById('melOutfitSel').onchange = saveLook;
  document.getElementById('melHairSel').onchange = saveLook;
  document.getElementById('melEyeSel').onchange = saveLook;
  document.getElementById('btnSaveMelLook').onclick = saveLook;
  restoreLook();
  if (location.hash === '#studioSettings') {
    document.getElementById('studioSettings').open = true;
  }
})();
</script>
</body>
</html>
""".replace("__VOICE_CATALOG_JSON__", json.dumps(VOICE_CATALOG, ensure_ascii=False))


# ---------------------------------------------------------------------------
# 5. Self-Test (10 strict CPU-only invariants, temp dir, WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}

    # 1. GPU-1 & frozen baseline safety guard
    refused = 0
    for bad in (
        "/tmp/cere-t4/thoughts.jsonl",
        "/var/lib/axon-forge/telemetry/trainbench_baseline.json",
        "/tmp/cuda:1_journal.md",
    ):
        try:
            assert_safe_journal_path(bad)
        except MelVoiceSafetyError:
            refused += 1
    try:
        MelVoiceConversationEngine(llm_url="http://127.0.0.1:18307/v1/chat/completions")
    except MelVoiceSafetyError:
        refused += 1
    checks["c1_gpu1_and_baseline_refused"] = refused == 4

    with tempfile.TemporaryDirectory(prefix="cere_mel_voice_test_") as td:
        tp = Path(td)
        j = MelThoughtJournal(tp / "thoughts.jsonl", tp / "thoughts.md")
        eng = MelVoiceConversationEngine(journal=j)

        # 2. Full audio -> STT -> Inner Voice + LLM -> TTS -> Journal loop
        res_talk = eng.talk(
            audio_bytes=b"RIFF\x00\x00\x00\x00WAVE",
            audio_mime="audio/wav",
            include_tts=True,
            stt_fn=lambda b, m: "Hey Mel, are you laughing at our new world?",
            llm_fn=lambda msgs: "<inner_thought>That question makes me genuinely smile — our world is coming alive.</inner_thought>Haha, I really am delighted by what we built together!",
            tts_fn=lambda txt: (b"RIFFFAKEWAV", "audio/wav"),
        )
        checks["c2_voice_talk_full_loop"] = bool(
            res_talk["ok"]
            and res_talk["stt_used"]
            and res_talk["tts_ok"]
            and res_talk["facial_state"] == "laughing_genuine"
            and "melete_closeup_laughing.mp4" in res_talk["closeup_clip"]
            and "genuinely smile" in res_talk["inner_thought"]
            and "delighted" in res_talk["reply"]
        )

        # 3. Autonomous inner-voice reflection persisted to JSONL + Markdown
        res_ref = eng.reflect_inner_voice(
            topic="sanctuary lighting",
            llm_fn=lambda msgs: "<inner_thought>Warm golden lanterns balance the emerald glow nicely.</inner_thought>Noted lighting harmony.",
        )
        md_text = (tp / "thoughts.md").read_text(encoding="utf-8")
        checks["c3_inner_voice_reflection_and_markdown"] = bool(
            res_ref["ok"]
            and res_ref["entry"]["kind"] == "inner_voice"
            and JOURNAL_MD_HEADER in md_text
            and "Warm golden lanterns" in md_text
        )

        # 4. Reload persistence + Merkle chain verification + tamper detection
        j_reload = MelThoughtJournal(tp / "thoughts.jsonl", tp / "thoughts.md")
        v_ok = j_reload.verify_chain()
        raw_lines = (tp / "thoughts.jsonl").read_text(encoding="utf-8").splitlines()
        tampered = json.loads(raw_lines[0])
        tampered["inner_thought"] = "TAMPERED THOUGHT"
        (tp / "thoughts.jsonl").write_text(json.dumps(tampered) + "\n" + "\n".join(raw_lines[1:]) + "\n", encoding="utf-8")
        v_bad = MelThoughtJournal(tp / "thoughts.jsonl", tp / "thoughts.md").verify_chain()
        checks["c4_merkle_chain_integrity_and_tamper_detect"] = bool(
            v_ok["ok"] and v_ok["entries_checked"] == 2 and (not v_bad["ok"]) and v_bad["broken_at_index"] == 0
        )

        # 5. Search & kind filtering
        hits_q = j.search("lanterns")
        hits_k = j.recent(limit=10, kind="conversation")
        checks["c5_search_and_kind_filter"] = bool(len(hits_q) == 1 and len(hits_k) == 1)

        # 6. Voice Studio HTML + Journal HTML sanity (MediaRecorder + getUserMedia + XSS escape)
        studio_html = render_mel_voice_studio_html()
        journal_html = j.render_journal_html()
        checks["c6_voice_studio_and_journal_html"] = bool(
            "MediaRecorder" in studio_html
            and "getUserMedia" in studio_html
            and "melete_closeup_listening.mp4" in studio_html
            and "/v1/mel/talk" in studio_html
            and "/v1/mel/journal" in studio_html
            and "Melete Inner-Voice" in journal_html
        )

        # 7. Parse inner/spoken handles both <inner_thought> and <think> tags cleanly
        i1, s1 = parse_inner_and_spoken("<think>Step 1 check.</think>Hello friend.")
        i2, s2 = parse_inner_and_spoken("Plain warm hello.")
        checks["c7_inner_spoken_parser"] = bool(i1 == "Step 1 check." and s1 == "Hello friend." and s2 == "Plain warm hello.")

        # 8. Voice catalog, safety validation, and cached/echoed audition
        cat = eng.get_voice_catalog()
        cfg = eng.set_voice_config(voice_engine="chatterbox", voice_id="af_sky", voice_speed=1.10)
        ok_refused = False
        try:
            eng.set_voice_config(voice_id="gpu1_backdoor")
        except MelVoiceSafetyError:
            ok_refused = True
        aud = eng.audition_voice(voice_id="af_heart", sample_text="", tts_fn=lambda t: b"RIFFFAKEWAVCACHE")
        checks["c8_voice_catalog_and_audition"] = bool(
            len(cat["catalog"]) == 11
            and cat["voice_engine"] == "kokoro_82m"
            and cfg["voice_id"] == "af_sky" and abs(cfg["voice_speed"] - 1.10) < 1e-9
            and ok_refused and aud["ok"] and aud["audio_mime"] == "audio/wav"
            and len(aud.get("audio_b64", "")) > 0
        )

        # 9. Venus duplex turn with delegate dispatch + async barge-in cancel
        eng2 = MelVoiceConversationEngine(journal=j)
        eng2.active_delegate_ids = {"dt-1", "dt-2"}
        res_du = eng2.duplex_turn(
            user_text="can you fetch the latest build status?",
            venus_parse_fn=lambda t: {"spoken": t, "dispatch": [{"id": "dt-1"}]},
            llm_fn=lambda msgs: "<inner_thought>Dispatching build check asynchronously.</inner_thought>Sure! <delegate id='dt-1'>fetching</delegate> I've kicked it off in the background.",
            tts_fn=lambda r: b"RIFFFAKEDUPLEX",
        )
        res_cancel = eng2.barge_in_cancel(reason="user_interrupted", cancel_fn=lambda tid: True)
        checks["c9_venus_duplex_delegate_and_barge_in"] = bool(
            res_du["ok"] and res_du["active_delegate_ids"] == ["dt-1"]
            and "<delegate" not in res_du["reply"]
            and res_cancel["ok"] and sorted(res_cancel["cancelled"]) == ["dt-1", "dt-2"]
            and res_cancel["remaining_active"] == 0
        )

        # 10. Studio HTML exposes voice selectors, audition endpoint, and barge-in
        html = render_mel_voice_studio_html()
        checks["c10_studio_html_voice_selector_and_duplex"] = bool(
            "selEngine" in html and "selVoice" in html and "rngSpeed" in html
            and "/v1/mel/voices/audition" in html and "/v1/mel/barge-in" in html
            and "af_heart" in html and "VOICE_CATALOG" in html
            and "delegateBadge" in html
        )

    wrong_acc = sum(0 if v else 1 for v in checks.values())
    return {
        "schema": SCHEMA,
        "passed": wrong_acc == 0,
        "wrong_acc": wrong_acc,
        "checks": checks,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Mel Live Voice Chat & Persistent Inner-Voice Thought Journal")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2))
        return 0 if out["passed"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
