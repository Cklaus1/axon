#!/usr/bin/env python3
"""Omni Browser Core Engine — pure Python stdlib + SQLite. Zero GPU/frozen touches."""
import hashlib, hmac, json, os, re, sqlite3, stat, time
from dataclasses import dataclass, field
from html.parser import HTMLParser
from urllib.parse import urlparse, parse_qsl, urlencode, urlunparse

BLOCKED_DOMAINS = ["doubleclick.net","googlesyndication.com","google-analytics.com","facebook.net","hotjar.com","segment.io","googletagmanager.com","adsystem.amazon.com","criteo.com","taboola.com","outbrain.com"]
TRACKING_PARAMS = {"fbclid","gclid","mc_cid","ref_src","ref","_ga","yclid"}
COOKIE_BANNER_SELECTORS = [".cookie-banner","#cookie-consent",".cookie-notice","[role='dialog'][aria-label*='cookie' i]",".gdpr-banner",".cc-banner"]
SHORTENERS = {"bit.ly","t.co","tinyurl.com","goo.gl","ow.ly","is.gd","buff.ly","rebrand.ly"}
INTERACTIVE_HINTS = ("figma.com","meet.google.com","zoom.us","youtube.com/watch","netflix.com","webgpu","bank","chase.com","wellsfargo.com","paypal.com","docs.google.com","github.com","x.com/compose")
SEMANTIC_HINTS = ("wikipedia.org","developer.mozilla.org","arxiv.org","en.wikipedia","omni://mail","omni://calendar","omni://contacts",".md","markdown","docs.","blog.","news.","article")

def _host(url):
    try: return (urlparse(url).hostname or "").lower()
    except Exception: return ""
def _is_ip(host):
    return bool(re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host or ""))

@dataclass
class VaultHandle:
    handle_id: str; host: str; username: str; kind: str = "password"
    # Never holds plaintext secret; secret lives only in external vault (simulated by handle).
    def __repr__(self): return f"VaultHandle({self.handle_id!r}, host={self.host!r}, user={self.username!r})"

class AdBlockEngine:
    def is_blocked(self, url):
        h = _host(url)
        return any(h == d or h.endswith("."+d) for d in BLOCKED_DOMAINS)
    def strip_tracking_params(self, url):
        p = urlparse(url)
        kept = [(k,v) for k,v in parse_qsl(p.query, keep_blank_values=True) if not k.lower().startswith("utm_") and k.lower() not in TRACKING_PARAMS]
        return urlunparse(p._replace(query=urlencode(kept)))
    def cookie_banner_rules(self): return list(COOKIE_BANNER_SELECTORS)
    def dns_blocklist_export(self):
        return "\n".join(f"0.0.0.0 {d}" for d in BLOCKED_DOMAINS) + "\n"

class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(); self.skip=False; self.text=[]; self.headings=[]; self.links=[]; self._h=None
    def handle_starttag(self, tag, attrs):
        if tag in ("script","style","noscript","iframe"): self.skip=True
        if tag.startswith("h") and tag[1:].isdigit(): self._h=int(tag[1])
        if tag=="a":
            for k,v in attrs:
                if k=="href" and v and not v.startswith(("javascript:","#")): self.links.append(v)
    def handle_endtag(self, tag):
        if tag in ("script","style","noscript","iframe"): self.skip=False
        if self._h and tag==f"h{self._h}": self._h=None
    def handle_data(self, data):
        if self.skip: return
        t=data.strip()
        if t:
            self.text.append(t)
            if self._h: self.headings.append(t)

class BrowserCore:
    DEFAULT_SPACES = [
        {"id":"work","name":"Work","container_id":"container-work","theme_color":"#2563eb","extension_allowlist":["devtools-plus","json-viewer"]},
        {"id":"personal","name":"Personal","container_id":"container-personal","theme_color":"#16a34a","extension_allowlist":["adblock-plus"]},
        {"id":"agent","name":"Agent","container_id":"container-agent","theme_color":"#9333ea","extension_allowlist":[]},
        {"id":"banking","name":"Banking","container_id":"container-banking","theme_color":"#dc2626","extension_allowlist":[]},
    ]
    def __init__(self, db_path=":memory:"):
        self.db_path=db_path; self.conn=sqlite3.connect(db_path); self.conn.row_factory=sqlite3.Row
        self.adblock=AdBlockEngine(); self._passkeys={}; self._vault={}; self._handoff=[]
        self._init_db()
        for s in self.DEFAULT_SPACES:
            self.conn.execute("INSERT OR IGNORE INTO spaces(id,name,container_id,theme_color,extension_allowlist) VALUES(?,?,?,?,?)",
                (s["id"],s["name"],s["container_id"],s["theme_color"],json.dumps(s["extension_allowlist"])))
        self.conn.commit()
    def _init_db(self):
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS spaces(id TEXT PRIMARY KEY,name TEXT,container_id TEXT,theme_color TEXT,extension_allowlist TEXT);
        CREATE TABLE IF NOT EXISTS tabs(id INTEGER PRIMARY KEY AUTOINCREMENT,space_id TEXT,url TEXT,title TEXT,parent_tab_id INTEGER,mode TEXT,created_at REAL);
        CREATE TABLE IF NOT EXISTS bookmarks(id INTEGER PRIMARY KEY AUTOINCREMENT,space_id TEXT,url TEXT,title TEXT);
        CREATE TABLE IF NOT EXISTS reading_list(id INTEGER PRIMARY KEY AUTOINCREMENT,space_id TEXT,url TEXT,title TEXT,content TEXT,added_at REAL);
        CREATE TABLE IF NOT EXISTS split_view(id INTEGER PRIMARY KEY AUTOINCREMENT,left_tab_id INTEGER,right_tab_id INTEGER);
        CREATE TABLE IF NOT EXISTS vault_handles(id TEXT PRIMARY KEY,host TEXT,username TEXT,kind TEXT);
        CREATE TABLE IF NOT EXISTS passkeys(rp_id TEXT PRIMARY KEY,credential_id TEXT,public_key TEXT);
        """)
    def close(self): self.conn.close()
    # --- Item 1 ---
    def spaces(self): return [dict(r) for r in self.conn.execute("SELECT * FROM spaces ORDER BY id")]
    def get_space(self, sid):
        r=self.conn.execute("SELECT * FROM spaces WHERE id=?",(sid,)).fetchone()
        if not r: raise ValueError(f"unknown space {sid}")
        return dict(r)
    def open_tab(self, space_id, url, title, parent_tab_id=None, mode='auto'):
        self.get_space(space_id)
        if self.adblock.is_blocked(url): raise ValueError("blocked by AdBlockEngine")
        url=self.adblock.strip_tracking_params(url)
        cur=self.conn.execute("INSERT INTO tabs(space_id,url,title,parent_tab_id,mode,created_at) VALUES(?,?,?,?,?,?)",
            (space_id,url,title,parent_tab_id,mode,time.time())); self.conn.commit()
        return cur.lastrowid
    def close_tab(self, tab_id):
        cur=self.conn.execute("DELETE FROM tabs WHERE id=?",(tab_id,)); self.conn.commit()
        return cur.rowcount>0
    def list_tabs(self, space_id=None):
        q="SELECT * FROM tabs"; a=()
        if space_id: q+=" WHERE space_id=?"; a=(space_id,)
        return [dict(r) for r in self.conn.execute(q+" ORDER BY id",a)]
    def set_split_view(self, left_tab_id, right_tab_id):
        if left_tab_id==right_tab_id: raise ValueError("split view needs distinct tabs")
        cur=self.conn.execute("INSERT INTO split_view(left_tab_id,right_tab_id) VALUES(?,?)",(left_tab_id,right_tab_id)); self.conn.commit()
        return cur.lastrowid
    def add_bookmark(self, space_id, url, title=""):
        self.get_space(space_id); cur=self.conn.execute("INSERT INTO bookmarks(space_id,url,title) VALUES(?,?,?)",(space_id,self.adblock.strip_tracking_params(url),title)); self.conn.commit(); return cur.lastrowid
    def add_reading_list(self, space_id, url, title="", content=""):
        self.get_space(space_id); cur=self.conn.execute("INSERT INTO reading_list(space_id,url,title,content,added_at) VALUES(?,?,?,?,?)",(space_id,url,title,content,time.time())); self.conn.commit(); return cur.lastrowid
    def command_palette_search(self, query):
        q=query.lower(); out=[]
        for t in self.list_tabs():
            if q in t["url"].lower() or q in (t["title"] or "").lower(): out.append({"type":"tab","id":t["id"],"url":t["url"],"title":t["title"]})
        for r in self.conn.execute("SELECT * FROM bookmarks"):
            if q in r["url"].lower() or q in (r["title"] or "").lower(): out.append({"type":"bookmark","id":r["id"],"url":r["url"],"title":r["title"]})
        for r in self.conn.execute("SELECT * FROM reading_list"):
            if q in r["url"].lower() or q in (r["title"] or "").lower(): out.append({"type":"reading_list","id":r["id"],"url":r["url"],"title":r["title"]})
        for a in ("open new tab","clear browsing data","toggle split view"):
            if q in a: out.append({"type":"action","id":a,"url":"","title":a})
        return out
    # --- Item 3 ---
    def import_chrome_bookmarks_json(self, data, space_id):
        self.get_space(space_id); n=0
        def walk(node):
            nonlocal n
            if isinstance(node, dict):
                if node.get("type")=="url" and node.get("url"): self.add_bookmark(space_id, node["url"], node.get("name","")); n+=1
                for v in node.values(): walk(v)
            elif isinstance(node, list):
                for v in node: walk(v)
        walk(data); return n
    def import_passwords_into_vault(self, entries, vault=None):
        handles=[]
        for e in entries:
            host=_host(e.get("url","") or e.get("host","")) or e.get("host","")
            if not host: raise ValueError("password entry missing host")
            hid="vh_"+hashlib.sha256(f"{host}:{e.get('username','')}".encode()).hexdigest()[:16]
            # Never store password value; only handle metadata.
            self.conn.execute("INSERT OR REPLACE INTO vault_handles(id,host,username,kind) VALUES(?,?,?,?)",(hid,host,e.get("username",""),"password"))
            h=VaultHandle(hid,host,e.get("username","")); self._vault[hid]=h; handles.append(h)
            if vault is not None:
                try: vault.store(hid, e.get("password",""))
                except Exception: pass
        self.conn.commit(); return handles
    def check_extension_allowed(self, space_id, extension_id):
        allow=json.loads(self.get_space(space_id)["extension_allowlist"])
        if space_id=="banking": return False
        return extension_id in allow
    def install_extension(self, space_id, extension_id):
        if not self.check_extension_allowed(space_id, extension_id): raise PermissionError(f"extension {extension_id} not allowlisted for {space_id}")
        return True
    # --- Item 4 ---
    def autofill_for_origin(self, origin, space_id):
        host=_host(origin); self.get_space(space_id)
        rows=self.conn.execute("SELECT * FROM vault_handles WHERE host=?",(host,)).fetchall()
        return [VaultHandle(r["id"],r["host"],r["username"],r["kind"]) for r in rows]
    def register_passkey(self, rp_id, credential_id, public_key=""):
        self.conn.execute("INSERT OR REPLACE INTO passkeys(rp_id,credential_id,public_key) VALUES(?,?,?)",(rp_id,credential_id,public_key)); self.conn.commit()
        self._passkeys[rp_id]=(credential_id,public_key); return credential_id
    def assert_passkey(self, rp_id, challenge, user_present=True):
        if not user_present: return False
        if rp_id not in self._passkeys: return False
        return bool(challenge)
    def should_route_to_kvm(self, url, space_id):
        h=_host(url)
        if _is_ip(h) or h in SHORTENERS or url.startswith("omni://untrusted"): return True
        if space_id=="banking" and h not in ("chase.com","wellsfargo.com","paypal.com"): return True
        return False
    def escalate_to_kvm_tab(self, url, reason):
        return {"mode":"disposable_kvm","url":url,"reason":reason,"ttl_ms":16000,"disposable":True}
    # --- Item 5 / Option D ---
    def choose_render_mode(self, url, content_type='text/html', user_override='auto'):
        if user_override in ('semantic_reader','chromium_cdp','disposable_kvm'): return user_override
        if self.should_route_to_kvm(url, "personal") or self.adblock.is_blocked(url): return 'disposable_kvm'
        low=url.lower()
        if any(h in low for h in INTERACTIVE_HINTS) or 'text/html' in content_type and any(h in low for h in ("figma","meet","zoom","video","webgpu")): return 'chromium_cdp'
        if any(h in low for h in SEMANTIC_HINTS) or content_type in ('text/markdown','text/plain','application/json'): return 'semantic_reader'
        if url.startswith("omni://"): return 'semantic_reader'
        return 'semantic_reader' if 'article' in low or 'blog' in low else 'chromium_cdp'
    def extract_semantic_reader(self, url, raw_html):
        p=_TextExtractor(); p.feed(raw_html or "")
        text=" ".join(p.text); words=len(text.split())
        result={"url":url,"text":text,"headings":p.headings,"links":p.links,"reading_time_min":max(1, round(words/200)) if words else 0,"word_count":words}
        self.add_reading_list("personal", url, p.headings[0] if p.headings else url, text)
        return result
    def quarantine_download(self, filename, data_bytes, source_url, quarantine_dir):
        safe=re.sub(r"[^A-Za-z0-9._-]+","_", os.path.basename(filename or "download")).lstrip(".") or "download"
        os.makedirs(quarantine_dir, exist_ok=True)
        path=os.path.join(quarantine_dir, safe)
        with open(path,"wb") as f: f.write(data_bytes)
        os.chmod(path, 0o600)
        magic=data_bytes[:4] if data_bytes else b""
        risky = magic.startswith(b"\x7fELF") or magic.startswith(b"MZ") or magic.startswith(b"\xfe\xed") or magic.startswith(b"\xcf\xfa") or data_bytes.startswith(b"#!")
        return {"path":path,"filename":safe,"sha256":hashlib.sha256(data_bytes).hexdigest(),"mode":oct(stat.S_IMODE(os.stat(path).st_mode)),"risky_executable":risky,"taint_class":"UntrustedExternal","source_url":source_url}
    # --- Item 10 ---
    def _merkle_root(self, items):
        if not items: return hashlib.sha256(b"").hexdigest()
        level=[hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest() for x in items]
        while len(level)>1:
            level=[hashlib.sha256((level[i]+level[i+1 if i+1<len(level) else i]).encode()).hexdigest() for i in range(0,len(level),2)]
        return level[0]
    def export_sync_packet(self, device_id, key_bytes):
        payload={"device_id":device_id,"tabs":self.list_tabs(),"bookmarks":[dict(r) for r in self.conn.execute("SELECT * FROM bookmarks")],"reading_list":[dict(r) for r in self.conn.execute("SELECT * FROM reading_list")]}
        payload["merkle_root"]=self._merkle_root(payload["tabs"]+payload["bookmarks"]+payload["reading_list"])
        mac=hmac.new(key_bytes, json.dumps(payload,sort_keys=True).encode(), hashlib.sha256).hexdigest()
        return {"payload":payload,"hmac":mac}
    def import_sync_packet(self, packet, key_bytes):
        try:
            payload=packet["payload"]; expected=hmac.new(key_bytes, json.dumps(payload,sort_keys=True).encode(), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(expected, packet["hmac"]): return False
            if payload.get("merkle_root") != self._merkle_root(payload.get("tabs",[])+payload.get("bookmarks",[])+payload.get("reading_list",[])): return False
            return True
        except Exception: return False
    def send_tab_to_peer(self, tab_id, target_peer):
        row=self.conn.execute("SELECT * FROM tabs WHERE id=?",(tab_id,)).fetchone()
        if not row: raise ValueError("unknown tab")
        msg={"tab_id":tab_id,"target_peer":target_peer,"url":row["url"],"title":row["title"]}; self._handoff.append(msg); return msg

def _self_test():
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as td:
        db=os.path.join(td,"b.db"); b=BrowserCore(db)
        assert {s["id"] for s in b.spaces()}=={"work","personal","agent","banking"}
        assert b.get_space("banking")["extension_allowlist"]=="[]"
        t1=b.open_tab("work","https://example.com/article?utm_source=x&keep=1","Article"); t2=b.open_tab("work","https://example.com/other","Other",parent_tab_id=t1)
        assert b.list_tabs("work")[0]["url"]=="https://example.com/article?keep=1"
        assert b.set_split_view(t1,t2); b.add_bookmark("work","https://example.com/bm","BM"); b.add_reading_list("work","https://example.com/rl","RL")
        assert any(r["type"]=="tab" for r in b.command_palette_search("article"))
        assert b.adblock.is_blocked("https://www.doubleclick.net/x") and b.adblock.is_blocked("https://google-analytics.com/g")
        assert b.adblock.strip_tracking_params("https://e.com/?utm_a=1&fbclid=2&ok=3")=="https://e.com/?ok=3"
        assert "0.0.0.0 doubleclick.net" in b.adblock.dns_blocklist_export()
        assert b.import_chrome_bookmarks_json({"roots":{"bookmark_bar":{"children":[{"type":"url","name":"X","url":"https://x.com"}]}}},"work")==1
        handles=b.import_passwords_into_vault([{"url":"https://example.com/login","username":"alice","password":"SECRET123"}])
        assert handles[0].host=="example.com"
        raw=pathlib.Path(db).read_bytes(); assert b"SECRET123" not in raw
        assert b.autofill_for_origin("https://example.com","work") and not b.autofill_for_origin("https://evil.com","work")
        assert not b.check_extension_allowed("banking","anything") and b.check_extension_allowed("work","json-viewer")
        try: b.install_extension("banking","x"); assert False
        except PermissionError: pass
        b.register_passkey("example.com","cred1","pk"); assert b.assert_passkey("example.com","chal") and not b.assert_passkey("evil.com","chal") and not b.assert_passkey("example.com","chal",user_present=False)
        assert b.should_route_to_kvm("https://bit.ly/abc","personal") and b.should_route_to_kvm("http://1.2.3.4/x","personal")
        assert b.escalate_to_kvm_tab("https://bit.ly/abc","shortener")["mode"]=="disposable_kvm"
        assert b.choose_render_mode("https://en.wikipedia.org/wiki/X")=="semantic_reader"
        assert b.choose_render_mode("omni://mail")=="semantic_reader"
        assert b.choose_render_mode("https://figma.com/f/1")=="chromium_cdp"
        assert b.choose_render_mode("https://bit.ly/abc")=="disposable_kvm"
        r=b.extract_semantic_reader("https://example.com/a","<h1>Hi</h1><p>Hello world</p><script>evil()</script><a href='https://x.com'>x</a>")
        assert r["headings"]==["Hi"] and "evil" not in r["text"] and r["links"]==["https://x.com"]
        q=b.quarantine_download("../../evil.sh", b"#!/bin/sh\necho hi", "https://e.com/f", os.path.join(td,"q"))
        assert q["taint_class"]=="UntrustedExternal" and q["risky_executable"] and q["mode"]=="0o600" and "/" not in q["filename"]
        pkt=b.export_sync_packet("dev1", b"key123"); assert b.import_sync_packet(pkt, b"key123")
        bad=json.loads(json.dumps(pkt)); bad["payload"]["tabs"][0]["title"]="tampered"; assert not b.import_sync_packet(bad, b"key123")
        assert not b.import_sync_packet(pkt, b"wrongkey")
        assert b.send_tab_to_peer(t1,"zfold7")["target_peer"]=="zfold7"
        b.close(); print("OMNI_BROWSER_CORE_PASS")

if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv: _self_test()
    else: print("Usage: omni_browser_core.py --self-test")

