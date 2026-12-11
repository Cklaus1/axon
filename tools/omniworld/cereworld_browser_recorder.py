#!/usr/bin/env python3
"""CereWorld Local Browser Flight Recorder — zero-dependency local session telemetry & diagnostics."""
from __future__ import annotations

import argparse
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

UNSAFE_TELEMETRY_TOKENS = ('cere-t4', 'cuda:1', ':18307', ':18308', 'prod-t4')
FROZEN_BASELINE_FILES = frozenset({
    'trainbench_baseline.json',
    'trainbench_track_b_baseline.json',
    'axon_tools_perf_baseline.json',
})
ERROR_KINDS = frozenset({
    'js_error', 'promise_rejection', 'console_error', 'fetch_error', 'media_error',
})
MAX_EVENTS_PER_BATCH = 100
MAX_STRING_LEN = 1000
REDACT_KEYS = frozenset({'audio_b64', 'image_b64', 'password', 'authorization', 'cookie', 'token'})

FLIGHT_RECORDER_JS = (
    '<!-- cere-flight-recorder -->\n<script>(function(){'
    'var sid=crypto.randomUUID?crypto.randomUUID():Math.random().toString(36).slice(2);'
    'var q=[];function log(k,d){q.push({kind:k,ts:Date.now(),session_id:sid,data:d||{}});if(q.length>=50||k.indexOf("error")>=0||k==="dom_snapshot")flush()}'
    'function flush(){if(!q.length)return;var batch=q;q=[];var b=JSON.stringify({session_id:sid,events:batch});'
    "try{fetch('/v1/debug/session/event',{method:'POST',headers:{'Content-Type':'application/json'},body:b,keepalive:true})}catch(e){}}"
    'log("page_load",{url:location.href,protocol:location.protocol,isSecureContext:!!window.isSecureContext,'
    'hasMediaDevices:!!(navigator.mediaDevices&&navigator.mediaDevices.getUserMedia),vw:innerWidth,vh:innerHeight,ua:navigator.userAgent.slice(0,160)});'
    "window.addEventListener('error',function(e){log('js_error',{msg:e.message,src:e.filename,line:e.lineno})});"
    "window.addEventListener('unhandledrejection',function(e){log('promise_rejection',{r:String(e.reason)})});"
    'var ce=console.error;console.error=function(){log("console_error",{m:String(arguments[0])});ce.apply(console,arguments)};'
    'document.addEventListener("click",function(e){var t=e.target;if(t)log("click",{tag:t.tagName,id:t.id||"",txt:(t.textContent||"").trim().slice(0,80)})});'
    'document.addEventListener("change",function(e){var t=e.target;if(t){var v=t.type==="password"?"[redacted]":String(t.value||"").slice(0,80);log("change",{tag:t.tagName,id:t.id||"",val:v})}});'
    'var of=window.fetch;window.fetch=function(u,o){if(String(u).indexOf("/v1/debug/session/")>=0)return of.apply(this,arguments);'
    'var t0=performance.now();return of.apply(this,arguments).then(function(r){'
    'log(r.ok?"fetch":"fetch_error",{url:String(u).slice(0,200),method:(o&&o.method)||"GET",status:r.status,ok:r.ok,ms:Math.round(performance.now()-t0)});return r},'
    'function(e){log("fetch_error",{url:String(u).slice(0,200),err:String(e),ok:false});throw e})};'
    'document.addEventListener("error",function(e){var t=e.target;if(t&&(t.tagName==="VIDEO"||t.tagName==="AUDIO"))log("media_error",{tag:t.tagName,src:t.currentSrc||t.src||""})},true);'
    'document.addEventListener("stalled",function(e){var t=e.target;if(t&&(t.tagName==="VIDEO"||t.tagName==="AUDIO"))log("media_stall",{tag:t.tagName})},true);'
    'var btn=document.createElement("button");btn.id="cereBugSnapBtn";btn.textContent="Bug Snap";'
    'btn.style.cssText="position:fixed;bottom:8px;right:8px;z-index:99999;background:rgba(10,22,38,0.85);color:#54ffe2;border:1px solid #2ee8c8;border-radius:6px;padding:4px 8px;font-size:10px;cursor:pointer;opacity:0.75;";'
    'btn.onclick=function(){var ms=document.getElementById("micStatus"),sp=document.getElementById("statePill"),v=document.querySelector("video");'
    'log("dom_snapshot",{url:location.href,isSecureContext:!!window.isSecureContext,micStatus:ms?ms.textContent:"",statePill:sp?sp.textContent:"",videoReady:v?v.readyState:-1,videoSrc:v?(v.currentSrc||v.src):""});btn.textContent="Saved!";setTimeout(function(){btn.textContent="Bug Snap"},1200)};'
    'document.body&&document.body.appendChild(btn);'
    'setInterval(flush,1500);'
    "window.addEventListener('pagehide',function(){if(!q.length)return;var batch=q;q=[];var b=JSON.stringify({session_id:sid,events:batch});navigator.sendBeacon&&navigator.sendBeacon('/v1/debug/session/event',b)});"
    '})();</script>'
)


def inject_flight_recorder(html: str) -> str:
    if '<!-- cere-flight-recorder -->' in html:
        return html
    if '</body>' in html:
        return html.replace('</body>', FLIGHT_RECORDER_JS + '</body>', 1)
    return html + FLIGHT_RECORDER_JS


class BrowserRecorderSafetyError(ValueError):
    """Raised when telemetry would violate a safety guard."""


def assert_safe_telemetry_path(path: str | Path) -> Path:
    s = str(path)
    for tok in UNSAFE_TELEMETRY_TOKENS:
        if tok in s:
            raise BrowserRecorderSafetyError(f"unsafe telemetry path (forbidden token): {s}")
    if Path(s).name in FROZEN_BASELINE_FILES:
        raise BrowserRecorderSafetyError(f"refusing to write frozen baseline: {Path(s).name}")
    return Path(s)


def _sanitize(obj):
    if isinstance(obj, dict):
        return {k: ('[redacted]' if str(k).lower() in REDACT_KEYS else _sanitize(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(x) for x in obj]
    if isinstance(obj, str) and len(obj) > MAX_STRING_LEN:
        return obj[:MAX_STRING_LEN]
    return obj


def _ev_field(rec: dict, *keys: str, default=None):
    data = rec.get('data') if isinstance(rec.get('data'), dict) else {}
    for k in keys:
        if k in rec and rec[k] is not None:
            return rec[k]
        if k in data and data[k] is not None:
            return data[k]
    return default


def _is_http_error(rec: dict) -> bool:
    st = _ev_field(rec, 'status')
    return isinstance(st, (int, float)) and not isinstance(st, bool) and st >= 400


def _is_error_event(rec: dict) -> bool:
    return rec.get('kind') in ERROR_KINDS or _is_http_error(rec)


class BrowserSessionRecorder:
    def __init__(self, jsonl_path: Path = Path('/var/lib/axon-forge/telemetry/browser_sessions.jsonl')):
        self.jsonl_path = assert_safe_telemetry_path(jsonl_path)
        self._lock = threading.RLock()

    def record_events(self, session_id: str, events: list[dict], client_ip: str = '') -> dict:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError('session_id must be a non-empty string')
        if not isinstance(events, list):
            raise ValueError('events must be a list of dicts')
        if len(events) > MAX_EVENTS_PER_BATCH:
            raise ValueError(f'batch exceeds {MAX_EVENTS_PER_BATCH} events')
        now = datetime.now(timezone.utc).isoformat()
        lines = []
        for ev in events:
            if not isinstance(ev, dict):
                raise ValueError('each event must be a dict')
            rec = _sanitize(ev)
            rec['server_ts_iso'] = now
            rec['session_id'] = session_id
            rec['client_ip'] = client_ip
            lines.append(json.dumps(rec, ensure_ascii=False))
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with open(self.jsonl_path, 'a', encoding='utf-8') as f:
                for ln in lines:
                    f.write(ln + '\n')
        return {'ok': True, 'accepted': len(lines), 'session_id': session_id}

    def recent_events(self, limit: int = 100, session_id: str | None = None, errors_only: bool = False) -> list[dict]:
        out: list[dict] = []
        if not self.jsonl_path.exists():
            return out
        with self._lock:
            with open(self.jsonl_path, encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if session_id is not None and rec.get('session_id') != session_id:
                        continue
                    if errors_only and not _is_error_event(rec):
                        continue
                    out.append(rec)
        return out[-max(1, limit):]

    def summarize_sessions(self, limit: int = 20) -> dict:
        events = self.recent_events(limit=limit * 10)
        by_sid: dict[str, list[dict]] = {}
        for ev in events:
            by_sid.setdefault(ev.get('session_id', '?'), []).append(ev)
        out = {}
        for sid, evs in by_sid.items():
            errs = sum(1 for e in evs if _is_error_event(e))
            fetch_fail = sum(
                1 for e in evs
                if e.get('kind') == 'fetch_error' or (_ev_field(e, 'ok') is False) or _is_http_error(e)
            )
            last = evs[-1] if evs else {}
            page_loads = [e for e in evs if e.get('kind') == 'page_load']
            pl = page_loads[-1] if page_loads else last
            out[sid] = {
                'url': _ev_field(pl, 'url', default=''),
                'is_secure_context': _ev_field(pl, 'is_secure_context', 'isSecureContext'),
                'has_media_devices': _ev_field(pl, 'has_media_devices', 'hasMediaDevices'),
                'event_count': len(evs),
                'error_count': errs,
                'failed_fetches': fetch_fail,
                'last_event_kind': last.get('kind', ''),
                'latest_ts': last.get('server_ts_iso', ''),
            }
        return out


def _self_test() -> int:
    import tempfile
    fails = 0
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # c1_safety_guards
        try:
            assert_safe_telemetry_path('/tmp/ok.jsonl')
            assert_safe_telemetry_path('/tmp/cere-t4.log')
            print('c1_safety_guards FAIL: did not raise'); fails += 1
        except BrowserRecorderSafetyError:
            pass
        try:
            assert_safe_telemetry_path('/tmp/trainbench_baseline.json')
            print('c1_safety_guards FAIL: baseline not blocked'); fails += 1
        except BrowserRecorderSafetyError:
            pass
        # c2_record_and_redact
        rec = BrowserSessionRecorder(jsonl_path=td / 's.jsonl')
        rec.record_events('s1', [{'kind': 'page_load', 'url': 'https://x', 'password': 'hunter2',
                                  'audio_b64': 'x' * 5000, 'long': 'L' * 1200}])
        raw = (td / 's.jsonl').read_text()
        if 'hunter2' in raw or len(raw) > 2000:
            print('c2_record_and_redact FAIL'); fails += 1
        # c3_recent_and_errors_filter (also checks nested JS data + null status safety)
        rec.record_events('s2', [
            {'kind': 'page_load', 'data': {'url': 'https://gpumaster/v1/mel/talk', 'isSecureContext': True, 'hasMediaDevices': True}},
            {'kind': 'js_error', 'data': {'msg': 'x'}},
            {'kind': 'fetch', 'data': {'status': 200, 'ok': True}},
            {'kind': 'fetch', 'data': {'status': None}},
            {'kind': 'fetch_error', 'data': {'status': 500, 'ok': False}},
        ])
        errs = rec.recent_events(errors_only=True)
        if len(errs) != 2 or errs[0]['kind'] != 'js_error':
            print('c3_recent_and_errors_filter FAIL'); fails += 1
        # c4_session_summary (verifies page_load metadata survives subsequent events!)
        summ = rec.summarize_sessions()
        if (
            's1' not in summ or 's2' not in summ
            or summ['s2']['url'] != 'https://gpumaster/v1/mel/talk'
            or summ['s2']['is_secure_context'] is not True
            or summ['s2']['failed_fetches'] != 1
        ):
            print('c4_session_summary FAIL'); fails += 1
        # c5_inject_idempotent
        h = '<html><body><p>hi</p></body></html>'
        i1 = inject_flight_recorder(h)
        i2 = inject_flight_recorder(i1)
        if i1 != i2 or '<!-- cere-flight-recorder -->' not in i1:
            print('c5_inject_idempotent FAIL'); fails += 1
        # c6_js_recursion_guard_and_hooks
        if '/v1/debug/session/' not in FLIGHT_RECORDER_JS or 'sendBeacon' not in FLIGHT_RECORDER_JS:
            print('c6_js_recursion_guard_and_hooks FAIL'); fails += 1
        # c7_schema_and_limits
        try:
            rec.record_events('s3', [{'k': i} for i in range(MAX_EVENTS_PER_BATCH + 1)])
            print('c7_schema_and_limits FAIL: no limit enforcement'); fails += 1
        except ValueError:
            pass
        print('ALL 7 CHECKS PASS — WrongAcc == 0' if fails == 0 else f'{fails} CHECK(S) FAILED')
    return 0 if fails == 0 else 1


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--self-test', action='store_true')
    a = p.parse_args()
    if a.self_test:
        raise SystemExit(_self_test())
    print(json.dumps({'ok': True, 'note': 'use --self-test or import'}))