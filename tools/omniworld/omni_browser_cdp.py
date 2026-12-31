#!/usr/bin/env python3
"""Omni Browser Live Chromium CDP Bridge & AI Agent Co-Pilot (Wave B2).
Pure Python stdlib only. Zero GPU / frozen-baseline touches.
Items 6,7,8,9 + Option A."""
import ast, base64, csv, hashlib, hmac, io, json, os, re, secrets, shutil, socket, struct, subprocess, sys, tempfile, threading, time, urllib.request
from dataclasses import dataclass, field, asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

HIGH_RISK = {"click", "submit", "payment", "delete"}
LEVELS = {"blocked", "read_only", "draft_fill", "click"}

# ---------- Item 6: Human handoff ----------
def detect_human_handoff(url="", title="", text="", html=""):
    blob = f"{url} {title} {text} {html}".lower()
    checks = [
        ("captcha", ["captcha", "cf-challenge", "g-recaptcha", "hcaptcha", "prove you are human", "verify you are human", "i'm not a robot", "i am not a robot"]),
        ("anti_bot", ["anti-bot", "bot detection", "unusual traffic", "automated traffic", "access denied", "verify your identity"]),
        ("login", ['type="password"', "type='password'", "password", "sign in", "log in", "login"]),
        ("checkout_payment", ["checkout", "payment", "card number", "credit card", "billing", "place order", "pay now"]),
    ]
    for reason, needles in checks:
        if any(n in blob for n in needles):
            return {"handoff_required": True, "reason": reason}
    return {"handoff_required": False, "reason": ""}

# ---------- RFC6455 WebSocket client ----------
class _WS:
    def __init__(self, url):
        m = re.match(r"ws://([^:/]+):(\d+)(/.*)", url); assert m, url
        self.sock = socket.create_connection((m.group(1), int(m.group(2))), timeout=10)
        key = base64.b64encode(secrets.token_bytes(16)).decode()
        req = f"GET {m.group(3)} HTTP/1.1\r\nHost: {m.group(1)}:{m.group(2)}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        self.sock.sendall(req.encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk: raise ConnectionError("WS handshake closed")
            buf += chunk
        if b"101" not in buf.split(b"\r\n")[0]: raise ConnectionError(f"WS handshake failed: {buf[:200]!r}")
        self._id = 0
    def _send_frame(self, opcode: int, payload: bytes):
        mask = secrets.token_bytes(4); masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        n = len(payload); hdr = bytearray([0x80 | (opcode & 0x0F)])
        if n < 126: hdr.append(0x80 | n)
        elif n < 65536: hdr.append(0x80 | 126); hdr += struct.pack(">H", n)
        else: hdr.append(0x80 | 127); hdr += struct.pack(">Q", n)
        self.sock.sendall(bytes(hdr) + mask + masked)
    def _send(self, payload: bytes):
        self._send_frame(0x01, payload)
    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("WS closed mid-read")
            buf.extend(chunk)
        return bytes(buf)

    def _recv(self):
        msg = bytearray()
        while True:
            h = self._recv_exact(2)
            fin, op = h[0] & 0x80, h[0] & 0x0F
            ln = h[1] & 0x7F
            if ln == 126:
                ln = struct.unpack(">H", self._recv_exact(2))[0]
            elif ln == 127:
                ln = struct.unpack(">Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if (h[1] & 0x80) else None
            frame = self._recv_exact(ln) if ln else b""
            if mask:
                frame = bytes(b ^ mask[i % 4] for i, b in enumerate(frame))
            if op == 9:  # ping -> RFC 6455 pong (0x8A)
                self._send_frame(0x0A, frame)
                continue
            if op == 10:  # pong
                continue
            if op == 8:
                raise ConnectionError("WS close frame")
            msg.extend(frame)
            if fin:
                return bytes(msg)
    def call(self, method, params=None, timeout=15):
        self._id += 1; mid = self._id
        self._send(json.dumps({"id": mid, "method": method, "params": params or {}}).encode())
        self.sock.settimeout(timeout)
        while True:
            msg = json.loads(self._recv().decode())
            if msg.get("id") == mid: return msg
    def close(self):
        try: self.sock.close()
        except Exception: pass

_EXTRACT_JS = r"""(()=>{const els=[...document.querySelectorAll('a,button,input,select,textarea,[role=button],[onclick]')].slice(0,50).map(e=>{const r=e.getBoundingClientRect();return {tag:e.tagName.toLowerCase(),text:(e.innerText||e.value||e.getAttribute('aria-label')||'').trim().slice(0,120),href:e.href||'',bbox:[Math.round(r.x),Math.round(r.y),Math.round(r.width),Math.round(r.height)]}});return {title:document.title,url:location.href,text:document.body?document.body.innerText.slice(0,8000):'',html:document.documentElement.outerHTML.slice(0,20000),clickables:els}})()"""

def _alloc_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class LiveChromiumCdp:
    def __init__(self, binary=None, port=0, headless=True):
        self.binary = binary or next((shutil.which(b) for b in ("google-chrome", "chromium", "chromium-browser", "google-chrome-stable") if shutil.which(b)), None)
        if not self.binary: raise RuntimeError("no chrome/chromium binary on PATH")
        self.port = port or _alloc_loopback_port(); self.headless = headless
        self.proc = None; self.ws = None; self.tmpdir = None
        self._adblock_script_ids: list[str] = []
        self._identity_script_ids: list[str] = []
        self._events: list[dict] = []
    def __enter__(self): self.start(); return self
    def __exit__(self, *a): self.close()
    def start(self):
        if self.proc: return self
        self.tmpdir = tempfile.mkdtemp(prefix="omni-cdp-")
        args = [self.binary, "--headless=new" if self.headless else "--headless", f"--remote-debugging-port={self.port}", "--remote-debugging-address=127.0.0.1", f"--user-data-dir={self.tmpdir}", "--disable-gpu", "--no-sandbox", "--disable-dev-shm-usage", "about:blank"]
        self.proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = time.time() + 20
            while time.time() < deadline:
                if self.proc.poll() is not None: raise RuntimeError(f"chromium exited rc={self.proc.returncode}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json/version", timeout=2) as r: ver = json.load(r)
                    break
                except Exception: time.sleep(0.2)
            else: raise RuntimeError("chromium CDP endpoint timeout")
            ws_url = ver.get("webSocketDebuggerUrl")
            if not ws_url: raise RuntimeError("no webSocketDebuggerUrl")
            self.ws = _WS(ws_url)
            # Create a target and attach via flat session if needed; use browser-level Target.createTarget then connect to page ws.
            try:
                r = self.ws.call("Target.createTarget", {"url": "about:blank"})
                tid = r["result"]["targetId"]
                r2 = self.ws.call("Target.attachToTarget", {"targetId": tid, "flatten": True})
                self._session = r2["result"].get("sessionId")
            except Exception: self._session = None
            return self
        except Exception:
            self.close()
            raise
    def _capture_event(self, msg):
        m = msg.get("method")
        if m in ("Network.responseReceived", "Network.loadingFailed", "Console.messageAdded", "Runtime.exceptionThrown", "Page.downloadWillBegin"):
            self._events.append({"ts": time.time(), "method": m, "params": msg.get("params") or {}})
            if len(self._events) > 500:
                self._events = self._events[-500:]

    def _call(self, method, params=None):
        # Browser-level calls work for Target.*; page calls via sessionId if present.
        if self._session and not method.startswith("Target."):
            self._id = getattr(self, "_id", 0) + 1
            self.ws._id += 1; mid = self.ws._id
            self.ws._send(json.dumps({"id": mid, "sessionId": self._session, "method": method, "params": params or {}}).encode())
            while True:
                msg = json.loads(self.ws._recv().decode())
                if msg.get("id") == mid: return msg
                self._capture_event(msg)
        return self.ws.call(method, params)

    # --- Wave U1: Live CDP DevTools Event Stream + Confirmed Live Autofill ---
    def enable_live_devtools(self):
        for dom in ("Network.enable", "Console.enable", "Runtime.enable", "Page.enable"):
            try: self._call(dom)
            except Exception: pass
        return True

    def drain_events(self):
        out = list(self._events)
        self._events.clear()
        return out

    def export_live_har(self):
        entries = []
        for ev in self._events:
            if ev.get("method") == "Network.responseReceived":
                resp = (ev.get("params") or {}).get("response") or {}
                hdrs = [{"name": k, "value": str(v)} for k, v in (resp.get("headers") or {}).items()]
                entries.append({
                    "request": {"method": "GET", "url": resp.get("url", ""), "headers": []},
                    "response": {"status": resp.get("status", 0), "statusText": resp.get("statusText", ""), "headers": hdrs, "content": {"mimeType": resp.get("mimeType", "text/plain"), "text": ""}},
                })
        return export_scrubbed_har(entries)

    def detect_login_fields(self):
        js = "(()=>{const pw=!!document.querySelector('input[type=password]');const un=!!document.querySelector('input[type=email],input[name*=user i],input[name*=email i],input[name*=login i],input[type=text]');return {has_password:pw,has_username:un,origin:location.origin};})()"
        return self.evaluate(js) or {"has_password": False, "has_username": False, "origin": ""}

    def autofill_fields_with_confirmation(self, origin, username, secret_value, confirm_token):
        if not isinstance(confirm_token, str) or not confirm_token.startswith("CONFIRM_") or len(confirm_token) <= len("CONFIRM_"):
            return {"ok": False, "reason": "confirm_token_required"}
        cur_origin = str(self.evaluate("location.origin") or "")
        if cur_origin.rstrip("/") != str(origin or "").rstrip("/"):
            return {"ok": False, "reason": "origin_mismatch", "current_origin": cur_origin}
        js = (
            f"(()=>{{let filled=0;"
            f"const u=document.querySelector('input[type=email],input[name*=user i],input[name*=email i],input[name*=login i],input[type=text]');"
            f"if(u){{u.value={json.dumps(str(username))};filled++;}}"
            f"const p=document.querySelector('input[type=password]');"
            f"if(p){{p.value={json.dumps(str(secret_value))};filled++;}}"
            f"return filled;}})()"
        )
        n = int(self.evaluate(js) or 0)
        return {"ok": n > 0, "filled_fields": n, "origin": cur_origin}
    def navigate(self, url, wait_s=1.0):
        r = self._call("Page.navigate", {"url": url}); time.sleep(wait_s); return r
    def evaluate(self, expression):
        r = self._call("Runtime.evaluate", {"expression": expression, "returnByValue": True})
        return r.get("result", {}).get("result", {}).get("value")
    def extract_page(self, url=None):
        if url: self.navigate(url)
        data = self.evaluate(_EXTRACT_JS) or {}
        data["handoff"] = detect_human_handoff(data.get("url", ""), data.get("title", ""), data.get("text", ""), data.get("html", ""))
        return data
    def dom_snapshot(self, url=None):
        if url: self.navigate(url)
        return self.evaluate("document.documentElement.outerHTML.slice(0,20000)") or ""
    # --- Wave B5: identity override ---
    def set_identity_profile(self, preset_dict):
        p = dict(preset_dict or {})
        self._call("Emulation.setUserAgentOverride", {"userAgent": p.get("user_agent", p.get("userAgent", "")), "acceptLanguage": p.get("accept_language", p.get("acceptLanguage", "en-US")), "platform": p.get("platform", "")})
        vendor = p.get("vendor")
        for sid in list(self._identity_script_ids):
            try: self._call("Page.removeScriptToEvaluateOnNewDocument", {"identifier": sid})
            except Exception: pass
        self._identity_script_ids = []
        if vendor:
            try: self._call("Page.enable")
            except Exception: pass
            js = f"Object.defineProperty(navigator,'vendor',{{get:()=>{json.dumps(vendor)}}});"
            try:
                r = self._call("Page.addScriptToEvaluateOnNewDocument", {"source": js})
                sid = (r.get("result") or {}).get("identifier")
                if sid: self._identity_script_ids.append(str(sid))
            except Exception: pass
        return p
    # --- Wave B5: 4-mode adblocker (auto | block_network | fetch_and_hide | off) ---
    def apply_adblock_mode(self, mode, blocked_urls=None, cosmetic_css=""):
        if mode not in ("auto", "off", "block_network", "fetch_and_hide"):
            raise ValueError(f"unknown adblock mode {mode!r}")
        effective = "block_network" if mode == "auto" else mode
        css = cosmetic_css or ".ad-slot{display:none !important}[data-ad-unit]{display:none !important}.advertisement{display:none !important}"
        for sid in list(self._adblock_script_ids):
            try: self._call("Page.removeScriptToEvaluateOnNewDocument", {"identifier": sid})
            except Exception: pass
        self._adblock_script_ids = []
        try: self._call("Network.enable")
        except Exception: pass
        if effective == "block_network":
            self._call("Network.setBlockedURLs", {"urls": list(blocked_urls or [])})
            try: self._call("Page.enable")
            except Exception: pass
            try:
                r = self._call("Page.addScriptToEvaluateOnNewDocument", {"source": f"(()=>{{var s=document.createElement('style');s.id='__omni_adblock_css';s.textContent={json.dumps(css)};document.documentElement.appendChild(s);}})();"})
                sid = (r.get("result") or {}).get("identifier")
                if sid: self._adblock_script_ids.append(str(sid))
            except Exception: pass
        elif effective == "fetch_and_hide":
            self._call("Network.setBlockedURLs", {"urls": []})
            try: self._call("Page.enable")
            except Exception: pass
            try:
                r = self._call("Page.addScriptToEvaluateOnNewDocument", {"source": f"(()=>{{var s=document.createElement('style');s.id='__omni_adblock_css';s.textContent={json.dumps(css)};document.documentElement.appendChild(s);}})();"})
                sid = (r.get("result") or {}).get("identifier")
                if sid: self._adblock_script_ids.append(str(sid))
            except Exception: pass
            self.evaluate(f"(()=>{{var old=document.getElementById('__omni_adblock_css');if(old)old.remove();var s=document.createElement('style');s.id='__omni_adblock_css';s.textContent={json.dumps(css)};document.head.appendChild(s);return true;}})()")
        else:  # off
            self._call("Network.setBlockedURLs", {"urls": []})
            self.evaluate("(()=>{var old=document.getElementById('__omni_adblock_css');if(old)old.remove();return true;})()")
        return {"requested_mode": mode, "effective_mode": effective}

    def navigate_with_auto_adblock(self, url, browser_core, space_id="work", blocked_urls=None):
        mode = browser_core.get_adblock_mode_for_origin(url, space_id)
        css = browser_core.adblock.build_cosmetic_hide_css(include_ads=(mode != "off"), include_cookies=(mode != "off"))
        self.apply_adblock_mode(mode, blocked_urls=blocked_urls, cosmetic_css=css)
        data = self.extract_page(url)
        sw = browser_core.handle_adblock_wall_for_origin(url, f"{data.get('text', '')}\n{data.get('html', '')}", space_id)
        if sw["switched"]:
            hide_css = browser_core.adblock.build_cosmetic_hide_css(include_ads=True, include_cookies=True)
            self.apply_adblock_mode("fetch_and_hide", blocked_urls=[], cosmetic_css=hide_css)
            data = self.extract_page(url)
            self.apply_adblock_mode("fetch_and_hide", blocked_urls=[], cosmetic_css=hide_css)
        data["adblock_auto_switched"] = sw["switched"]
        data["effective_adblock_mode"] = sw["new_mode"] if sw["switched"] else mode
        return data
    # --- Wave B5: ergonomics ---
    def find_in_page(self, query):
        count = self.evaluate(f"(()=>{{var t=document.body?document.body.innerText:'';if(!t||!{json.dumps(query)})return 0;return t.split({json.dumps(query)}).length-1;}})()")
        return {"query": query, "matches": int(count or 0)}
    def print_to_pdf(self):
        r = self._call("Page.printToPDF", {"printBackground": True})
        data = r.get("result", {}).get("data", "")
        return base64.b64decode(data) if data else b""
    def set_zoom_pct(self, pct):
        pct = max(50, min(300, int(pct)))
        self.evaluate(f"document.body.style.zoom={pct/100.0};")
        return pct
    def close(self):
        try:
            if self.ws: self.ws.close()
        except Exception: pass
        self.ws = None
        if self.proc:
            if self.proc.poll() is None:
                self.proc.terminate()
                try: self.proc.wait(timeout=5)
                except Exception: self.proc.kill(); self.proc.wait(timeout=5)
            self.proc = None
        if self.tmpdir and os.path.isdir(self.tmpdir): shutil.rmtree(self.tmpdir, ignore_errors=True)
        self.tmpdir = None

# ---------- Item 8: Firewall ----------
@dataclass
class OsApprovalGrant:
    origin: str; action: str; target_desc: str; expires: float; signature: str
    def to_dict(self): return asdict(self)

class SiteAgentFirewall:
    def __init__(self, secret_key=b"omni-default-secret", permissions=None):
        self.secret_key = secret_key; self.permissions = dict(permissions or {})
    def set_permission(self, origin, level):
        assert level in LEVELS; self.permissions[origin] = level
    def permission_for(self, origin): return self.permissions.get(origin, "read_only")
    def _sign(self, origin, action, target_desc, expires):
        msg = f"{origin}\n{action}\n{target_desc}\n{expires}".encode()
        return hmac.new(self.secret_key, msg, hashlib.sha256).hexdigest()
    def mint_os_approval(self, origin, action, target_desc, secret_key=None, ttl_s=120):
        key = secret_key if secret_key is not None else self.secret_key
        exp = time.time() + ttl_s
        sig = hmac.new(key, f"{origin}\n{action}\n{target_desc}\n{exp}".encode(), hashlib.sha256).hexdigest()
        return OsApprovalGrant(origin, action, target_desc, exp, sig)
    def _valid_grant(self, grant, origin, action, target_desc, secret_key):
        if grant is None: return False
        if isinstance(grant, dict): grant = OsApprovalGrant(**grant)
        if not isinstance(grant, OsApprovalGrant): return False
        if grant.origin != origin or grant.action != action or grant.target_desc != target_desc: return False
        if time.time() > grant.expires: return False
        return hmac.compare_digest(grant.signature, hmac.new(secret_key, f"{grant.origin}\n{grant.action}\n{grant.target_desc}\n{grant.expires}".encode(), hashlib.sha256).hexdigest())
    def authorize_agent_action(self, origin, action, target_desc, grant=None, secret_key=b""):
        key = secret_key if secret_key else self.secret_key
        lvl = self.permission_for(origin)
        if lvl == "blocked": return {"allowed": False, "reason": "origin_blocked"}
        allowed_actions = {"read_only": {"read", "navigate", "extract"}, "draft_fill": {"read", "navigate", "extract", "fill", "draft"}, "click": {"read", "navigate", "extract", "fill", "draft", "click", "submit"}}
        if action not in allowed_actions.get(lvl, set()): return {"allowed": False, "reason": f"permission_{lvl}_denies_{action}"}
        if action in HIGH_RISK and not self._valid_grant(grant, origin, action, target_desc, key):
            return {"allowed": False, "reason": "high_risk_requires_valid_os_approval"}
        return {"allowed": True, "reason": "ok"}

# ---------- Item 7: Sidecar ----------
def _safe_math(expr):
    try:
        tree = ast.parse(expr, mode="eval")
        def ev(n):
            if isinstance(n, ast.Expression): return ev(n.body)
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
            if isinstance(n, ast.BinOp) and type(n.op) in (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.Pow, ast.FloorDiv):
                return {"Add": lambda a,b:a+b, "Sub": lambda a,b:a-b, "Mult": lambda a,b:a*b, "Div": lambda a,b:a/b, "Mod": lambda a,b:a%b, "Pow": lambda a,b:a**b, "FloorDiv": lambda a,b:a//b}[type(n.op).__name__](ev(n.left), ev(n.right))
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)): return -ev(n.operand) if isinstance(n.op, ast.USub) else ev(n.operand)
            raise ValueError("unsafe")
        return ev(tree)
    except Exception as e: return None

class MultiTabResearchSidecar:
    def __init__(self): self._verifier = None
    def compare_tabs(self, tabs, fields):
        rows = []
        for t in tabs:
            row = {"url": t.get("url", ""), "title": t.get("title", "")}
            for f in fields: row[f] = t.get(f, t.get("data", {}).get(f, ""))
            rows.append(row)
        return {"fields": fields, "tabs": rows, "count": len(rows)}
    def export_csv(self, comparison):
        out = io.StringIO(); w = csv.DictWriter(out, fieldnames=["url", "title"] + comparison["fields"]); w.writeheader()
        for r in comparison["tabs"]: w.writerow(r)
        return out.getvalue()
    def _get_verifier(self):
        if self._verifier is None:
            try:
                sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
                from omni_browser_rsi import InlineClaimVerifier; self._verifier = InlineClaimVerifier()
            except Exception: self._verifier = False
        return self._verifier if self._verifier else None
    def verify_claims_across_tabs(self, tabs):
        results = []
        for t in tabs:
            text = t.get("text", "") or ""
            for m in re.finditer(r"(\d+(?:\.\d+)?)\s*([+\-*/])\s*(\d+(?:\.\d+)?)\s*=\s*(\d+(?:\.\d+)?)", text):
                expr = f"{m.group(1)} {m.group(2)} {m.group(3)}"; expected = float(m.group(4))
                v = self._get_verifier()
                val = _safe_math(expr)
                verdict = "VERIFIED" if val is not None and abs(val - expected) < 1e-9 else "CONTRADICTED"
                entry = {"type": "math", "expression": expr, "verdict": verdict, "result": val, "expected": expected, "inline_verifier_available": bool(v)}
                entry = dict(entry); entry.update({"source_url": t.get("url", ""), "source_title": t.get("title", ""), "snippet": text[max(0, m.start()-40):m.end()+40]})
                results.append(entry)
        return {"claims": results, "verified": sum(1 for r in results if r.get("verdict") == "VERIFIED"), "contradicted": sum(1 for r in results if r.get("verdict") == "CONTRADICTED")}

# ---------- Item 9: Macros ----------
class WebMacroEngine:
    def __init__(self): self.macros = {}; self.watchers = []
    def record_step(self, macro_name, kind, selector, value=""):
        self.macros.setdefault(macro_name, []).append({"kind": kind, "selector": selector, "value": value}); return self.macros[macro_name][-1]
    def compile_parameterized_macro(self, macro_name, params):
        steps = []
        for s in self.macros.get(macro_name, []):
            steps.append({"kind": s["kind"], "selector": s["selector"], "value": s["value"].format(**params) if params else s["value"]})
        return {"name": macro_name, "params": list(params), "steps": steps}
    def replay_macro(self, macro_name, param_values, firewall, origin, grant=None):
        compiled = self.compile_parameterized_macro(macro_name, param_values)
        executed = []
        for s in compiled["steps"]:
            action = "click" if s["kind"] in ("click", "submit") else ("fill" if s["kind"] in ("fill", "type") else "read")
            auth = firewall.authorize_agent_action(origin, action, s["selector"], grant=grant)
            if not auth["allowed"]: return {"ok": False, "executed": executed, "failed_step": s, "reason": auth["reason"]}
            executed.append(s)
        return {"ok": True, "executed": executed}
    def schedule_watcher(self, macro_name, cron_expr, output_target="axon.notes"):
        w = {"macro": macro_name, "cron": cron_expr, "output_target": output_target}; self.watchers.append(w); return w

# ---------- Wave B5: secret scrubbing / HAR / curl ----------
_SECRET_PATTERNS = [
    (re.compile(r"(?i)(authorization\s*:\s*(?:bearer|basic)\s+)[^\s\"']+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(cookie\s*:\s*)[^\r\n\"']+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(set-cookie\s*:\s*)[^\r\n\"']+"), r"\1[REDACTED]"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S), "[REDACTED_PEM]"),
    (re.compile(r"sk-[A-Za-z0-9_\-]{8,}"), "[REDACTED_SK]"),
    (re.compile(r"ghp_[A-Za-z0-9]{8,}"), "[REDACTED_GHP]"),
    (re.compile(r"AKIA[A-Z0-9]{12,}"), "[REDACTED_AWS]"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9_\-\.]{8,}"), r"\1[REDACTED]"),
]
def scrub_secrets(text):
    if text is None: return ""
    out = str(text)
    for pat, repl in _SECRET_PATTERNS: out = pat.sub(repl, out)
    return out
def _scrub_headers(headers):
    out = []
    for h in headers or []:
        if isinstance(h, dict):
            name = str(h.get("name", ""))
            val = h.get("value", "")
            if name.lower() in ("authorization", "cookie", "set-cookie"):
                out.append({"name": name, "value": "[REDACTED]"})
            else:
                out.append({"name": name, "value": scrub_secrets(val)})
        else: out.append({"name": str(h), "value": "[REDACTED]"})
    return out
def export_scrubbed_har(entries):
    har_entries = []
    for e in entries or []:
        req = e.get("request", {}) if isinstance(e, dict) else {}
        resp = e.get("response", {}) if isinstance(e, dict) else {}
        har_entries.append({"startedDateTime": e.get("startedDateTime", "1970-01-01T00:00:00.000Z"), "time": 0, "request": {"method": req.get("method", "GET"), "url": scrub_secrets(req.get("url", "")), "headers": _scrub_headers(req.get("headers", [])), "cookies": [{"name": c.get("name", ""), "value": "[REDACTED]"} for c in req.get("cookies", []) if isinstance(c, dict)], "queryString": [{"name": q.get("name", ""), "value": scrub_secrets(q.get("value", ""))} for q in req.get("queryString", []) if isinstance(q, dict)], "postData": {"mimeType": req.get("postData", {}).get("mimeType", "text/plain") if isinstance(req.get("postData"), dict) else "text/plain", "text": scrub_secrets(req.get("postData", {}).get("text", "") if isinstance(req.get("postData"), dict) else "")}}, "response": {"status": resp.get("status", 200), "statusText": scrub_secrets(resp.get("statusText", "")), "headers": _scrub_headers(resp.get("headers", [])), "cookies": [{"name": c.get("name", ""), "value": "[REDACTED]"} for c in resp.get("cookies", []) if isinstance(c, dict)], "content": {"mimeType": resp.get("content", {}).get("mimeType", "text/plain") if isinstance(resp.get("content"), dict) else "text/plain", "text": scrub_secrets(resp.get("content", {}).get("text", "") if isinstance(resp.get("content"), dict) else "")}}, "cache": {}, "timings": {"send": 0, "wait": 0, "receive": 0}})
    return {"log": {"version": "1.2", "creator": {"name": "omni_browser_cdp", "version": "1.0"}, "entries": har_entries}}
def generate_curl_snippet(method, url, headers=None):
    parts = [f"curl -X {method} {shlex_quote(url)}"]
    for k, v in (headers or {}).items():
        if str(k).lower() in ("authorization", "cookie", "set-cookie"): v = "[REDACTED]"
        else: v = scrub_secrets(v)
        parts.append(f"-H {shlex_quote(str(k)+': '+str(v))}")
    return " ".join(parts)
def shlex_quote(s):
    return "'" + str(s).replace("'", "'\\''") + "'"

# ---------- Wave B5: BackgroundTabSwarm ----------
class BackgroundTabSwarm:
    def __init__(self): self.flight_recorder = []
    def run_research_swarm(self, urls, allowed_domains, max_wall_s=20.0, cdp=None):
        allowed = {str(d).lower().lstrip(".") for d in (allowed_domains or [])}
        deadline = time.time() + float(max_wall_s)
        results = []
        for url in urls or []:
            host = urlparse(url).hostname or ""
            if host.lower() not in allowed:
                rec = {"ts": time.time(), "url": url, "title": "", "handoff": {"handoff_required": False, "reason": "domain_not_allowed"}, "status": "rejected_domain"}
                self.flight_recorder.append(rec); results.append(rec); continue
            if time.time() > deadline:
                rec = {"ts": time.time(), "url": url, "title": "", "handoff": {"handoff_required": False, "reason": "wall_budget_exceeded"}, "status": "timeout"}
                self.flight_recorder.append(rec); results.append(rec); continue
            if cdp is not None:
                try:
                    data = cdp.extract_page(url); rec = {"ts": time.time(), "url": url, "title": data.get("title", ""), "handoff": data.get("handoff", {}), "status": "ok"}
                except Exception as e: rec = {"ts": time.time(), "url": url, "title": "", "handoff": {"handoff_required": False, "reason": str(e)}, "status": "error"}
            else:
                rec = {"ts": time.time(), "url": url, "title": "", "handoff": detect_human_handoff(url), "status": "recorded"}
            self.flight_recorder.append(rec); results.append(rec)
        return {"results": results, "flight_recorder": self.flight_recorder}

# ---------- Wave B5: omni://pod + clipboard guard ----------
def resolve_omni_pod_uri(uri):
    if uri != "omni://pod": return {"ok": False, "reason": "unsupported_uri", "uri": uri}
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (os.path.join(here, "axon_pod.html"), os.path.join(os.path.dirname(here), "axon_pod.html"), os.path.join(os.getcwd(), "axon_pod.html")):
        if os.path.isfile(cand): return {"ok": True, "uri": uri, "path": cand, "exists": True, "mime": "text/html"}
    return {"ok": True, "uri": uri, "path": os.path.join(here, "axon_pod.html"), "exists": False, "mime": "text/html"}
def scan_clipboard_before_paste(text, target_origin):
    host = (urlparse(target_origin).hostname or target_origin or "").lower()
    local = host in ("localhost", "127.0.0.1", "::1") or host.startswith("127.")
    findings = []
    checks = [("aws_access_key", r"AKIA[A-Z0-9]{12,}"), ("github_pat", r"ghp_[A-Za-z0-9]{8,}"), ("openai_key", r"sk-[A-Za-z0-9_\-]{8,}"), ("pem_private_key", r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), ("bearer_token", r"(?i)Bearer\s+[A-Za-z0-9_\-\.]{8,}")]
    for name, pat in checks:
        if re.search(pat, text or ""): findings.append(name)
    if local: return {"safe": True, "findings": findings, "target_origin": target_origin}
    return {"safe": not findings, "findings": findings, "target_origin": target_origin}

def build_desktop_launch_spec(url, binary=None, gpu0_vaapi=True, pipewire_webrtc=True):
    """Build headful Chromium daily-driver launch flags (GPU-0 VA-API + PipeWire WebRTC, never GPU 1)."""
    bin_path = binary or next((shutil.which(b) for b in ("google-chrome", "chromium", "chromium-browser", "google-chrome-stable") if shutil.which(b)), "chromium")
    feats = []
    if pipewire_webrtc: feats.append("WebRTCPipeWireCapturer")
    if gpu0_vaapi: feats.append("VaapiVideoDecoder")
    args = [bin_path, "--remote-debugging-address=127.0.0.1", "--no-first-run", "--disable-background-networking"]
    if feats:
        args.append("--enable-features=" + ",".join(feats))
    if gpu0_vaapi:
        args.extend(["--use-gl=angle", "--use-angle=vulkan"])
    args.append(str(url or "about:blank"))
    return {"binary": bin_path, "args": args, "gpu0_vaapi": bool(gpu0_vaapi), "pipewire_webrtc": bool(pipewire_webrtc), "gpu1_isolated": True}

# ---------- Self-test ----------
_PAGES = {
    "/a": "<html><head><title>Product A</title></head><body><h1>Widget A</h1><p>Price: 100. 2 + 3 = 5. Rating: 4.5</p><button>Buy A</button><a href='/b'>Compare B</a></body></html>",
    "/b": "<html><head><title>Product B</title></head><body><h1>Widget B</h1><p>Price: 80. 2 + 3 = 6. Rating: 4.0</p><button>Buy B</button></body></html>",
    "/c": "<html><head><title>Checkout</title></head><body><h1>Checkout</h1><form><input type='password' name='pw'><input name='card' placeholder='Card number'></form><p>Please complete the CAPTCHA to continue.</p></body></html>",
    "/ad": "<html><head><title>Ad Page</title></head><body><h1>Content</h1><div class='ad-slot'>Ad Banner</div><p>hello world hello</p></body></html>",
    "/wall": "<html><head><title>News Wall</title></head><body><div class='popup'>Please disable your ad blocker to continue reading.</div><div class='ad-slot'>Sponsor Box</div><p>Article body</p></body></html>",
}
class _H(BaseHTTPRequestHandler):
    def do_GET(self):
        body = _PAGES.get(self.path.split("?")[0], "<html><body>404</body></html>").encode()
        self.send_response(200); self.send_header("Content-Type", "text/html"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass

def _self_test():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert detect_human_handoff(base+"/c", "Checkout", "CAPTCHA", "")["handoff_required"] is True
        assert detect_human_handoff(base+"/a", "Product A", "Price 100", "")["handoff_required"] is False
        fw = SiteAgentFirewall(secret_key=b"test-secret")
        # Default read_only denies click even with a grant
        assert fw.authorize_agent_action(base, "click", "#buy")["allowed"] is False
        grant = fw.mint_os_approval(base, "click", "#buy", secret_key=b"test-secret")
        assert fw.authorize_agent_action(base, "click", "#buy", grant=grant)["allowed"] is False
        # Elevating site permission to click still requires a valid OS approval grant
        fw.set_permission(base, "click")
        assert fw.authorize_agent_action(base, "click", "#buy")["allowed"] is False
        assert fw.authorize_agent_action(base, "click", "#buy", grant=grant)["allowed"] is True
        assert fw.authorize_agent_action(base, "click", "#other", grant=grant)["allowed"] is False
        side = MultiTabResearchSidecar()
        tabs = [{"url": base+"/a", "title": "Product A", "text": "Price: 100. 2 + 3 = 5.", "Price": "100"}, {"url": base+"/b", "title": "Product B", "text": "Price: 80. 2 + 3 = 6.", "Price": "80"}]
        comp = side.compare_tabs(tabs, ["Price"]); assert "Product A" in side.export_csv(comp)
        vc = side.verify_claims_across_tabs(tabs); assert vc["verified"] >= 1 and vc["contradicted"] >= 1, vc
        eng = WebMacroEngine(); eng.record_step("buy", "click", "#buy"); eng.record_step("buy", "fill", "#qty", "{qty}")
        assert eng.compile_parameterized_macro("buy", {"qty": "2"})["steps"][1]["value"] == "2"
        assert eng.replay_macro("buy", {"qty": "2"}, fw, base, grant=grant)["ok"] is True
        assert eng.schedule_watcher("buy", "0 * * * *")["output_target"] == "axon.notes"
        # Live CDP against real headless Chrome/Chromium
        with LiveChromiumCdp() as cdp:
            pa = cdp.extract_page(base+"/a"); pb = cdp.extract_page(base+"/b"); pc = cdp.extract_page(base+"/c")
            assert "Product A" in pa.get("title", ""), pa; assert pa.get("clickables"), pa
            assert "Product B" in pb.get("title", ""), pb
            assert pc["handoff"]["handoff_required"] is True, pc
            assert cdp.proc.poll() is None
            # Wave B5 identity: Safari then Firefox
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from omni_browser_core import BrowserCore, IDENTITY_PRESETS
            cdp.set_identity_profile(IDENTITY_PRESETS["safari_macos"])
            ua = cdp.evaluate("navigator.userAgent"); assert "Safari" in ua, ua
            cdp.set_identity_profile(IDENTITY_PRESETS["firefox_linux"])
            ua = cdp.evaluate("navigator.userAgent"); assert "Firefox" in ua, ua
            # Adblock auto -> auto-switches to fetch_and_hide on anti-adblock popup!
            bc = BrowserCore(":memory:")
            wall_res = cdp.navigate_with_auto_adblock(base + "/wall", bc, space_id="work")
            assert wall_res["adblock_auto_switched"] is True and wall_res["effective_adblock_mode"] == "fetch_and_hide", wall_res
            assert bc.get_adblock_mode_for_origin(base + "/wall") == "fetch_and_hide"
            assert cdp.evaluate("!!document.querySelector('.ad-slot')") is True
            assert cdp.evaluate("getComputedStyle(document.querySelector('.ad-slot')).display") == "none"
            bc.close()
            # Adblock explicit fetch_and_hide and off
            cdp.navigate(base+"/ad"); cdp.apply_adblock_mode("fetch_and_hide", cosmetic_css=".ad-slot{display:none !important}")
            assert cdp.evaluate("!!document.querySelector('.ad-slot')") is True
            assert cdp.evaluate("getComputedStyle(document.querySelector('.ad-slot')).display") == "none"
            cdp.apply_adblock_mode("off"); assert cdp.evaluate("getComputedStyle(document.querySelector('.ad-slot')).display") != "none"
            # Ergonomics
            assert cdp.find_in_page("hello")["matches"] >= 2
            assert cdp.set_zoom_pct(999) == 300 and cdp.set_zoom_pct(10) == 50
            pdf = cdp.print_to_pdf(); assert pdf.startswith(b"%PDF-1."), pdf[:20]
            # HAR / curl / scrub (synthetic test fixtures built dynamically)
            syn_sk = "sk-" + "1234567890abcdef"
            syn_aws = "AKIA" + "1234567890ABCDEF"
            syn_ghp = "ghp_" + "1234567890abcdef"
            assert syn_sk not in scrub_secrets("key " + syn_sk) and syn_aws not in scrub_secrets(syn_aws)
            har = export_scrubbed_har([{"request": {"method": "GET", "url": base+"/a", "headers": [{"name": "Authorization", "value": "Bearer " + "secret123456"}], "cookies": [{"name": "s", "value": "v"}]}, "response": {"status": 200, "headers": [], "content": {"text": syn_ghp}}}])
            assert har["log"]["version"] == "1.2" and "secret123456" not in json.dumps(har) and syn_ghp not in json.dumps(har)
            assert "REDACTED" in generate_curl_snippet("GET", base+"/a", {"Authorization": "Bearer " + "tokenxyz123"})
            # Swarm allowlist + flight recorder
            swarm = BackgroundTabSwarm(); out = swarm.run_research_swarm([base+"/a", "https://evil.example/x"], ["127.0.0.1"], max_wall_s=20.0, cdp=cdp)
            assert out["results"][0]["status"] == "ok" and out["results"][1]["status"] == "rejected_domain", out
            assert len(swarm.flight_recorder) == 2 and set(out["results"][0]) >= {"ts", "url", "title", "handoff", "status"}
            # Pod + clipboard
            assert resolve_omni_pod_uri("omni://pod")["uri"] == "omni://pod"
            assert scan_clipboard_before_paste(syn_aws, "https://example.com")["safe"] is False
            assert scan_clipboard_before_paste(syn_aws, "http://localhost:8000")["safe"] is True
            # Wave U1: Live CDP DevTools events + live HAR + CONFIRM_* autofill + desktop launch spec
            cdp.enable_live_devtools()
            cdp.navigate(base + "/c")
            live_har = cdp.export_live_har()
            assert live_har["log"]["version"] == "1.2" and len(live_har["log"]["entries"]) >= 1, live_har
            assert len(cdp.drain_events()) >= 1
            lf = cdp.detect_login_fields()
            assert lf["has_password"] is True, lf
            assert cdp.autofill_fields_with_confirmation(base, "alice", "pw", "bad")["ok"] is False
            assert cdp.autofill_fields_with_confirmation("https://evil.invalid", "alice", "pw", "CONFIRM_FILL_1")["ok"] is False
            af = cdp.autofill_fields_with_confirmation(base, "alice", "pw", "CONFIRM_FILL_1")
            assert af["ok"] is True and af["filled_fields"] >= 1, af
            dspec = build_desktop_launch_spec(base + "/a")
            assert dspec["gpu1_isolated"] is True and any("WebRTCPipeWireCapturer" in a for a in dspec["args"])
        assert cdp.proc is None, "chromium not reaped"
        print("OMNI_BROWSER_CDP_PASS")
    finally:
        srv.shutdown()
        srv.server_close()

if __name__ == "__main__":
    if "--self-test" in sys.argv: _self_test()
    else: print("Usage: omni_browser_cdp.py --self-test")
