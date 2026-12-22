#!/usr/bin/env python3
"""Omni Browser Core Engine — pure Python stdlib + SQLite. Zero GPU/frozen touches."""
import hashlib, hmac, json, os, re, shutil, sqlite3, stat, tempfile, time
from dataclasses import dataclass, field
from html.parser import HTMLParser
from urllib.parse import urlparse, parse_qsl, urlencode, urlunparse

BLOCKED_DOMAINS = ["doubleclick.net","googlesyndication.com","google-analytics.com","facebook.net","hotjar.com","segment.io","googletagmanager.com","adsystem.amazon.com","criteo.com","taboola.com","outbrain.com"]
TRACKING_PARAMS = {"fbclid","gclid","mc_cid","ref_src","ref","_ga","yclid"}
COOKIE_BANNER_SELECTORS = [".cookie-banner","#cookie-consent",".cookie-notice","[role='dialog'][aria-label*='cookie' i]",".gdpr-banner",".cc-banner"]
SHORTENERS = {"bit.ly","t.co","tinyurl.com","goo.gl","ow.ly","is.gd","buff.ly","rebrand.ly"}
INTERACTIVE_HINTS = ("figma.com","meet.google.com","zoom.us","youtube.com/watch","netflix.com","webgpu","bank","chase.com","wellsfargo.com","paypal.com","docs.google.com","github.com","x.com/compose")
SEMANTIC_HINTS = ("wikipedia.org","developer.mozilla.org","arxiv.org","en.wikipedia","omni://mail","omni://calendar","omni://contacts",".md","markdown","docs.","blog.","news.","article")

IDENTITY_PRESETS={
 "axon_native":{"user_agent":"AxonBrowser/1.0 (Axon; native)","platform":"Axon","vendor":"Axon","accept_language":"en-US,en;q=0.9","sec_ch_ua":'"AxonBrowser";v="1", "Not A(Brand)";v="99"'},
 "chrome_macos":{"user_agent":"Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36","platform":"macOS","vendor":"Google Inc.","accept_language":"en-US,en;q=0.9","sec_ch_ua":'"Chromium";v="126", "Google Chrome";v="126", "Not-A.Brand";v="99"'},
 "chrome_windows":{"user_agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36","platform":"Windows","vendor":"Google Inc.","accept_language":"en-US,en;q=0.9","sec_ch_ua":'"Chromium";v="126", "Google Chrome";v="126", "Not-A.Brand";v="99"'},
 "chrome_linux":{"user_agent":"Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36","platform":"Linux","vendor":"Google Inc.","accept_language":"en-US,en;q=0.9","sec_ch_ua":'"Chromium";v="126", "Google Chrome";v="126", "Not-A.Brand";v="99"'},
 "safari_macos":{"user_agent":"Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Safari/605.1.15","platform":"macOS","vendor":"Apple Computer, Inc.","accept_language":"en-US,en;q=0.9","sec_ch_ua":""},
 "safari_ios":{"user_agent":"Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Mobile/15E148 Safari/604.1","platform":"iOS","vendor":"Apple Computer, Inc.","accept_language":"en-US,en;q=0.9","sec_ch_ua":""},
 "firefox_linux":{"user_agent":"Mozilla/5.0 (X11; Linux x86_64; rv:127.0) Gecko/20100101 Firefox/127.0","platform":"Linux","vendor":"Mozilla","accept_language":"en-US,en;q=0.9","sec_ch_ua":""},
 "firefox_windows":{"user_agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:127.0) Gecko/20100101 Firefox/127.0","platform":"Windows","vendor":"Mozilla","accept_language":"en-US,en;q=0.9","sec_ch_ua":""},
 "edge_windows":{"user_agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36 Edg/126.0.0.0","platform":"Windows","vendor":"Microsoft","accept_language":"en-US,en;q=0.9","sec_ch_ua":'"Chromium";v="126", "Microsoft Edge";v="126", "Not-A.Brand";v="99"'},
}
AD_COSMETIC_SELECTORS=[".ad-slot","[data-ad-unit]",".sponsored-banner","ins.adsbygoogle",'[id*="google_ads"]',".advertisement",".ad-container","#ad-banner"]
BOUNCE_TRACKERS=set(BLOCKED_DOMAINS)|SHORTENERS|{"doubleclick.net","googlesyndication.com","google-analytics.com","facebook.net","hotjar.com","segment.io","googletagmanager.com","criteo.com","taboola.com","outbrain.com","adsystem.amazon.com","bing.com","yahoo.com","duckduckgo.com","google.com"}
ADBLOCK_MODES=("auto","off","block_network","fetch_and_hide")
def _origin_key(url):
    try:
        pr=urlparse(url); return f"{pr.scheme}://{pr.hostname}" if pr.hostname else url
    except Exception: return url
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

class EasyListParser:
    """Adblock Plus / EasyList / EasyPrivacy filter-list parser.
    Supports: ||domain^ (block), @@||domain^ (allowlist exception),
    ##selector (global cosmetic), and domain##selector (site-specific cosmetic)."""
    def parse(self, text):
        blocked = set(); exceptions = set(); cosmetic_global = []; cosmetic_by_domain = {}
        for raw in (text or "").splitlines():
            line = raw.strip()
            if not line or line.startswith("!") or line.startswith("["):
                continue
            if line.startswith("@@||"):
                dom = line[4:].split("^", 1)[0].split("/", 1)[0].split("$", 1)[0].strip().lower()
                if dom: exceptions.add(dom)
            elif line.startswith("||"):
                dom = line[2:].split("^", 1)[0].split("/", 1)[0].split("$", 1)[0].strip().lower()
                if dom: blocked.add(dom)
            elif "##" in line and not line.startswith("#@#"):
                dom_part, sel = line.split("##", 1)
                sel = sel.strip()
                if not sel: continue
                if not dom_part.strip():
                    cosmetic_global.append(sel)
                else:
                    for d in dom_part.split(","):
                        dn = d.strip().lower()
                        if dn and not dn.startswith("~"):
                            cosmetic_by_domain.setdefault(dn, []).append(sel)
        return {"blocked": blocked, "exceptions": exceptions, "cosmetic_global": cosmetic_global, "cosmetic_by_domain": cosmetic_by_domain}

class AdBlockEngine:
    def __init__(self):
        self._extra_blocked = set()
        self._exceptions = set()
        self._cosmetic_global = []
        self._cosmetic_by_domain = {}
    def load_easylist_rules(self, text):
        parsed = EasyListParser().parse(text)
        self._extra_blocked |= parsed["blocked"]
        self._exceptions |= parsed["exceptions"]
        self._cosmetic_global.extend(parsed["cosmetic_global"])
        for d, sels in parsed["cosmetic_by_domain"].items():
            self._cosmetic_by_domain.setdefault(d, []).extend(sels)
        return {k: (len(v) if not isinstance(v, dict) else sum(len(x) for x in v.values())) for k, v in parsed.items()}
    def is_blocked(self, url):
        h = _host(url)
        if any(h == d or h.endswith("."+d) for d in self._exceptions):
            return False
        return any(h == d or h.endswith("."+d) for d in (set(BLOCKED_DOMAINS) | self._extra_blocked))
    def strip_tracking_params(self, url):
        p = urlparse(url)
        kept = [(k,v) for k,v in parse_qsl(p.query, keep_blank_values=True) if not k.lower().startswith("utm_") and k.lower() not in TRACKING_PARAMS]
        return urlunparse(p._replace(query=urlencode(kept)))
    def cookie_banner_rules(self): return list(COOKIE_BANNER_SELECTORS)
    AD_COSMETIC_SELECTORS=AD_COSMETIC_SELECTORS
    def dns_blocklist_export(self):
        all_d = sorted((set(BLOCKED_DOMAINS) | self._extra_blocked) - self._exceptions)
        return "\n".join(f"0.0.0.0 {d}" for d in all_d) + "\n"
    def build_cosmetic_hide_css(self, include_ads=True, include_cookies=True, origin=None, extra_selectors=None):
        hide="display:none !important; visibility:hidden !important; height:0 !important; pointer-events:none !important;"
        rules=[]
        if include_ads:
            for sel in AD_COSMETIC_SELECTORS: rules.append(f"{sel} {{ {hide} }}")
            for sel in self._cosmetic_global: rules.append(f"{sel} {{ {hide} }}")
            if origin:
                h = _host(origin)
                for d, sels in self._cosmetic_by_domain.items():
                    if h == d or h.endswith("."+d):
                        for sel in sels: rules.append(f"{sel} {{ {hide} }}")
        if include_cookies:
            for sel in COOKIE_BANNER_SELECTORS: rules.append(f"{sel} {{ {hide} }}")
        for sel in (extra_selectors or []):
            if sel and str(sel).strip():
                rules.append(f"{str(sel).strip()} {{ {hide} }}")
        return "\n".join(rules)
    def detect_adblock_wall(self, html_or_text):
        t=(html_or_text or "").lower()
        return any(p in t for p in (
            "disable your ad blocker","turn off adblock","ad blocker detected",
            "please disable your adblocker","disable adblock","adblock detected",
            "whitelist us","please whitelist","turn off your ad blocker","allow ads to continue"
        ))
def detect_adblock_wall(html_or_text):
    return AdBlockEngine().detect_adblock_wall(html_or_text)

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
        CREATE TABLE IF NOT EXISTS closed_tabs(id INTEGER PRIMARY KEY AUTOINCREMENT,tab_id INTEGER,space_id TEXT,url TEXT,title TEXT,parent_tab_id INTEGER,mode TEXT,closed_at REAL,data TEXT);
        CREATE TABLE IF NOT EXISTS tab_snapshots(tab_id INTEGER PRIMARY KEY,url TEXT,title TEXT,snapshot TEXT,hibernated INTEGER DEFAULT 0,updated_at REAL);
        CREATE TABLE IF NOT EXISTS site_settings(origin TEXT,setting TEXT,value TEXT,PRIMARY KEY(origin,setting));
        CREATE TABLE IF NOT EXISTS kv_settings(key TEXT PRIMARY KEY,value TEXT);
        CREATE TABLE IF NOT EXISTS space_meta(space_id TEXT PRIMARY KEY,ephemeral INTEGER DEFAULT 0,burner INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS session_snapshots(name TEXT PRIMARY KEY,data TEXT,saved_at REAL);
        CREATE TABLE IF NOT EXISTS history_fallback(id INTEGER PRIMARY KEY AUTOINCREMENT,space_id TEXT,url TEXT,title TEXT,text TEXT,visited_at REAL);
        CREATE TABLE IF NOT EXISTS zapped_elements(origin TEXT,selector TEXT,created_at REAL,PRIMARY KEY(origin,selector));
        """)
        try: self.conn.execute("ALTER TABLE tabs ADD COLUMN hibernated INTEGER DEFAULT 0")
        except Exception: pass
        try:
            self.conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS history_fts USING fts5(space_id,url,title,text)")
            self._fts5=True
        except Exception:
            self._fts5=False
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
        row=self.conn.execute("SELECT * FROM tabs WHERE id=?",(tab_id,)).fetchone()
        if row:
            d=dict(row); self.conn.execute("INSERT INTO closed_tabs(tab_id,space_id,url,title,parent_tab_id,mode,closed_at,data) VALUES(?,?,?,?,?,?,?,?)",(tab_id,d.get("space_id"),d.get("url"),d.get("title"),d.get("parent_tab_id"),d.get("mode"),time.time(),json.dumps(d)))
        cur=self.conn.execute("DELETE FROM tabs WHERE id=?",(tab_id,)); self.conn.commit()
        return cur.rowcount>0
    def reopen_last_closed_tab(self):
        row=self.conn.execute("SELECT * FROM closed_tabs ORDER BY id DESC LIMIT 1").fetchone()
        if not row: return None
        self.conn.execute("DELETE FROM closed_tabs WHERE id=?",(row["id"],))
        try: data=json.loads(row["data"] or "{}")
        except Exception: data={}
        cur=self.conn.execute("INSERT INTO tabs(space_id,url,title,parent_tab_id,mode,created_at,hibernated) VALUES(?,?,?,?,?,?,0)",(row["space_id"],row["url"],row["title"],row["parent_tab_id"],row["mode"],time.time())); self.conn.commit()
        return cur.lastrowid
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

    # --- Wave B4: identity / adblock / hibernation / history / burner / privacy ---
    def _kv_get(self,k):
        r=self.conn.execute("SELECT value FROM kv_settings WHERE key=?",(k,)).fetchone(); return r["value"] if r else None
    def _kv_set(self,k,v):
        self.conn.execute("INSERT OR REPLACE INTO kv_settings(key,value) VALUES(?,?)",(k,str(v))); self.conn.commit()
    def list_identity_presets(self): return sorted(IDENTITY_PRESETS.keys())
    def set_identity_profile(self, scope_key, preset_id):
        if preset_id not in IDENTITY_PRESETS: raise ValueError(f"unknown identity preset {preset_id}")
        self._kv_set(f"identity:{scope_key}", preset_id)
        if not scope_key.startswith(("global","space:")):
            self.conn.execute("INSERT OR REPLACE INTO site_settings(origin,setting,value) VALUES(?,?,?)",(scope_key,"identity_preset",preset_id)); self.conn.commit()
        return preset_id
    def get_identity_for_origin(self, origin, space_id='work'):
        for key in (origin, _origin_key(origin), f"space:{space_id}", "global"):
            v=self._kv_get(f"identity:{key}")
            if v and v in IDENTITY_PRESETS:
                d=dict(IDENTITY_PRESETS[v]); d["preset_id"]=v; d["id"]=v; return d
        d=dict(IDENTITY_PRESETS["axon_native"]); d["preset_id"]="axon_native"; d["id"]="axon_native"; return d
    def set_adblock_mode(self, scope_key, mode):
        if mode not in ADBLOCK_MODES: raise ValueError(f"invalid adblock mode {mode}")
        self._kv_set(f"adblock:{scope_key}", mode)
        if not scope_key.startswith(("global","space:")):
            self.conn.execute("INSERT OR REPLACE INTO site_settings(origin,setting,value) VALUES(?,?,?)",(scope_key,"adblock_mode",mode)); self.conn.commit()
        return mode
    def get_adblock_mode_for_origin(self, origin, space_id='work'):
        for key in (origin, _origin_key(origin), f"space:{space_id}", "global"):
            v=self._kv_get(f"adblock:{key}")
            if v in ADBLOCK_MODES: return v
        return 'auto'
    def handle_adblock_wall_for_origin(self, origin, html_or_text, space_id='work'):
        cur = self.get_adblock_mode_for_origin(origin, space_id)
        wall = self.adblock.detect_adblock_wall(html_or_text)
        if cur == 'auto' and wall:
            self.set_adblock_mode(_origin_key(origin), 'fetch_and_hide')
            return {"switched": True, "wall_detected": True, "previous_mode": "auto", "new_mode": "fetch_and_hide", "reload_required": True}
        return {"switched": False, "wall_detected": wall, "previous_mode": cur, "new_mode": cur, "reload_required": False}
    def _is_ephemeral(self, space_id):
        r=self.conn.execute("SELECT * FROM space_meta WHERE space_id=?",(space_id,)).fetchone()
        return bool(r and (r["ephemeral"] or r["burner"]))
    def hibernate_tab(self, tab_id, raw_html):
        row=self.conn.execute("SELECT * FROM tabs WHERE id=?",(tab_id,)).fetchone()
        if not row: raise ValueError("unknown tab")
        p=_TextExtractor(); p.feed(raw_html or "")
        snap={"url":row["url"],"title":row["title"],"text":" ".join(p.text),"headings":p.headings,"links":p.links,"word_count":len(" ".join(p.text).split())}
        self.conn.execute("INSERT OR REPLACE INTO tab_snapshots(tab_id,url,title,snapshot,hibernated,updated_at) VALUES(?,?,?,?,1,?)",(tab_id,row["url"],row["title"],json.dumps(snap),time.time()))
        try: self.conn.execute("UPDATE tabs SET hibernated=1 WHERE id=?",(tab_id,))
        except Exception: pass
        self.conn.commit(); return {'tab_id':tab_id,'hibernated':True,'estimated_ram_saved_mb':85}
    def wake_tab(self, tab_id):
        row=self.conn.execute("SELECT * FROM tabs WHERE id=?",(tab_id,)).fetchone()
        if not row: raise ValueError("unknown tab")
        try: self.conn.execute("UPDATE tabs SET hibernated=0 WHERE id=?",(tab_id,))
        except Exception: pass
        s=self.conn.execute("SELECT * FROM tab_snapshots WHERE tab_id=?",(tab_id,)).fetchone()
        snap=json.loads(s["snapshot"]) if s else None
        if s: self.conn.execute("UPDATE tab_snapshots SET hibernated=0 WHERE tab_id=?",(tab_id,))
        self.conn.commit()
        tab=dict(row); tab["hibernated"]=0
        return {"tab":tab,"snapshot":snap,"tab_id":tab_id,"hibernated":False}
    def save_session_snapshot(self, name='last'):
        data={"tabs":self.list_tabs(),"bookmarks":[dict(r) for r in self.conn.execute("SELECT * FROM bookmarks")],"closed_tabs":[dict(r) for r in self.conn.execute("SELECT * FROM closed_tabs")]}
        self.conn.execute("INSERT OR REPLACE INTO session_snapshots(name,data,saved_at) VALUES(?,?,?)",(name,json.dumps(data),time.time())); self.conn.commit(); return True
    def restore_session_snapshot(self, name='last'):
        r=self.conn.execute("SELECT * FROM session_snapshots WHERE name=?",(name,)).fetchone()
        if not r: return False
        data=json.loads(r["data"])
        self.conn.execute("DELETE FROM tabs")
        for t in data.get("tabs",[]):
            self.conn.execute("INSERT INTO tabs(space_id,url,title,parent_tab_id,mode,created_at,hibernated) VALUES(?,?,?,?,?,?,?)",(t.get("space_id"),t.get("url"),t.get("title"),t.get("parent_tab_id"),t.get("mode"),t.get("created_at") or time.time(),t.get("hibernated") or 0))
        self.conn.commit(); return True
    def record_history_visit(self, space_id, url, title, text):
        if space_id=='banking' or self._is_ephemeral(space_id): return False
        if getattr(self,'_fts5',False):
            try: self.conn.execute("INSERT INTO history_fts(space_id,url,title,text) VALUES(?,?,?,?)",(space_id,url,title or "",text or "")); self.conn.commit(); return True
            except Exception: pass
        self.conn.execute("INSERT INTO history_fallback(space_id,url,title,text,visited_at) VALUES(?,?,?,?,?)",(space_id,url,title or "",text or "",time.time())); self.conn.commit(); return True
    def search_history(self, query):
        if not query: return []
        if getattr(self,'_fts5',False):
            try:
                rows=self.conn.execute("SELECT space_id,url,title,text FROM history_fts WHERE history_fts MATCH ?",(query,)).fetchall()
                if rows: return [dict(r) for r in rows]
            except Exception: pass
        q=f"%{query.lower()}%"
        return [dict(r) for r in self.conn.execute("SELECT space_id,url,title,text FROM history_fallback WHERE lower(url) LIKE ? OR lower(title) LIKE ? OR lower(text) LIKE ?",(q,q,q))]
    def create_burner_space(self, name='Burner'):
        sid="burner-"+hashlib.sha256(f"{name}:{time.time()}".encode()).hexdigest()[:12]
        self.conn.execute("INSERT INTO spaces(id,name,container_id,theme_color,extension_allowlist) VALUES(?,?,?,?,?)",(sid,name,f"container-{sid}","#f59e0b","[]"))
        self.conn.execute("INSERT OR REPLACE INTO space_meta(space_id,ephemeral,burner) VALUES(?,1,1)",(sid,)); self.conn.commit(); return sid
    def destroy_burner_space(self, space_id):
        if not self._is_ephemeral(space_id): raise ValueError("not a burner/ephemeral space")
        for tbl,col in (("tabs","space_id"),("bookmarks","space_id"),("reading_list","space_id"),("history_fallback","space_id")):
            self.conn.execute(f"DELETE FROM {tbl} WHERE {col}=?",(space_id,))
        self.conn.execute("DELETE FROM closed_tabs WHERE space_id=?",(space_id,))
        self.conn.execute("DELETE FROM space_meta WHERE space_id=?",(space_id,))
        self.conn.execute("DELETE FROM spaces WHERE id=?",(space_id,))
        if getattr(self,'_fts5',False):
            try: self.conn.execute("DELETE FROM history_fts WHERE space_id=?",(space_id,))
            except Exception: pass
        self.conn.commit(); return True
    def check_https_only(self, url):
        pr=urlparse(url)
        if pr.scheme=='https': return {'upgrade_url':url,'downgrade_warning':False}
        if pr.scheme=='http' and pr.hostname not in ('127.0.0.1','localhost','::1'):
            return {'upgrade_url':urlunparse(pr._replace(scheme='https')),'downgrade_warning':True}
        return {'upgrade_url':url,'downgrade_warning':False}
    def purge_bounce_trackers(self, visited_hosts):
        return [h for h in (visited_hosts or []) if (h or "").lower() in BOUNCE_TRACKERS or any((h or "").lower().endswith("."+d) for d in BOUNCE_TRACKERS)]
    def set_zoom(self, origin, pct):
        clamped=max(50,min(300,int(pct)))
        self.conn.execute("INSERT OR REPLACE INTO site_settings(origin,setting,value) VALUES(?,?,?)",(origin,"zoom",str(clamped))); self.conn.commit(); return clamped
    def get_zoom(self, origin):
        r=self.conn.execute("SELECT value FROM site_settings WHERE origin=? AND setting='zoom'",(origin,)).fetchone()
        return int(r["value"]) if r else 100
    def build_privacy_hardening_policy(self, space_id):
        return {"space_id":space_id,"canvas_noise":True,"webgl_noise":True,"audio_noise":True,"referrer_policy":"strict-origin-when-cross-origin","do_not_track":True,"https_only":True,"fingerprint_resistance":True,"webrtc_ip_protection":True,"font_fingerprint_noise":True,"timezone_spoofing":False,"user_agent_spoofing":True}

    # --- Wave U1: Element Zapper + Read-Only Chrome/Firefox Profile Importer ---
    def zap_element(self, origin, selector):
        sel = str(selector or "").strip()
        if not sel: raise ValueError("selector cannot be empty")
        ok_key = _origin_key(origin)
        self.conn.execute("INSERT OR REPLACE INTO zapped_elements(origin,selector,created_at) VALUES(?,?,?)", (ok_key, sel, time.time()))
        self.conn.commit()
        return {"origin": ok_key, "selector": sel}

    def list_zapped_elements(self, origin):
        ok_key = _origin_key(origin)
        return [r["selector"] for r in self.conn.execute("SELECT selector FROM zapped_elements WHERE origin=? ORDER BY created_at", (ok_key,))]

    def build_cosmetic_css_for_origin(self, origin, space_id="work"):
        mode = self.get_adblock_mode_for_origin(origin, space_id)
        if mode == "off":
            return ""
        zapped = self.list_zapped_elements(origin)
        return self.adblock.build_cosmetic_hide_css(include_ads=True, include_cookies=True, origin=origin, extra_selectors=zapped)

    def discover_and_import_local_browser_profiles(self, home_dir, space_id="personal"):
        """Strictly read-only scanner for Chrome/Brave Bookmarks JSON and Firefox places.sqlite."""
        home = os.path.abspath(str(home_dir))
        imported_chrome = 0
        imported_firefox = 0
        for rel in (
            os.path.join(".config", "google-chrome", "Default", "Bookmarks"),
            os.path.join(".config", "chromium", "Default", "Bookmarks"),
            os.path.join(".config", "BraveSoftware", "Brave-Browser", "Default", "Bookmarks"),
        ):
            p = os.path.join(home, rel)
            if os.path.isfile(p):
                try:
                    with open(p, "r", encoding="utf-8") as fh:
                        data = json.load(fh)
                    imported_chrome += self.import_chrome_bookmarks_json(data, space_id)
                except Exception:
                    pass
        ff_root = os.path.join(home, ".mozilla", "firefox")
        if os.path.isdir(ff_root):
            with tempfile.TemporaryDirectory(prefix="omni_ff_import_") as td:
                for entry in sorted(os.listdir(ff_root)):
                    src = os.path.join(ff_root, entry, "places.sqlite")
                    if os.path.isfile(src):
                        dst = os.path.join(td, f"{entry}_places.sqlite")
                        try:
                            shutil.copy2(src, dst)
                            c = sqlite3.connect(f"file:{dst}?mode=ro", uri=True)
                            try:
                                rows = c.execute(
                                    "SELECT p.url, COALESCE(b.title, p.title, '') FROM moz_bookmarks b JOIN moz_places p ON b.fk = p.id WHERE p.url LIKE 'http%'"
                                ).fetchall()
                                for u, title in rows:
                                    self.add_bookmark(space_id, str(u), str(title))
                                    imported_firefox += 1
                            finally:
                                c.close()
                        except Exception:
                            pass
        return {"chrome_bookmarks": imported_chrome, "firefox_bookmarks": imported_firefox, "total_imported": imported_chrome + imported_firefox}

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
        # Wave B4 identity
        assert set(b.list_identity_presets())>={"axon_native","chrome_macos","chrome_windows","chrome_linux","safari_macos","safari_ios","firefox_linux","firefox_windows","edge_windows"}
        for pid in b.list_identity_presets(): assert all(k in IDENTITY_PRESETS[pid] for k in ("user_agent","platform","vendor","accept_language","sec_ch_ua"))
        b.set_identity_profile("global","chrome_windows"); assert b.get_identity_for_origin("https://x.com")["preset_id"]=="chrome_windows"
        b.set_identity_profile("space:work","safari_macos"); assert b.get_identity_for_origin("https://x.com","work")["preset_id"]=="safari_macos"
        b.set_identity_profile("https://x.com","firefox_linux"); assert b.get_identity_for_origin("https://x.com","work")["preset_id"]=="firefox_linux"
        b.set_identity_profile("https://y.com","chrome_macos"); assert b.get_identity_for_origin("https://y.com","personal")["preset_id"]=="chrome_macos"
        # adblock (4 modes: auto [default], block_network, fetch_and_hide, off)
        assert b.get_adblock_mode_for_origin("https://x.com")=="auto"
        sw=b.handle_adblock_wall_for_origin("https://wall.example/news", "Please disable your ad blocker to read")
        assert sw["switched"] is True and sw["new_mode"]=="fetch_and_hide" and b.get_adblock_mode_for_origin("https://wall.example/other")=="fetch_and_hide"
        b.set_adblock_mode("https://strict.example","block_network")
        assert b.handle_adblock_wall_for_origin("https://strict.example/p", "Ad blocker detected")["switched"] is False
        b.set_adblock_mode("global","fetch_and_hide"); assert b.get_adblock_mode_for_origin("https://x.com")=="fetch_and_hide"
        b.set_adblock_mode("https://z.com","off"); assert b.get_adblock_mode_for_origin("https://z.com")=="off"
        try: b.set_adblock_mode("global","bogus"); assert False
        except ValueError: pass
        css=b.adblock.build_cosmetic_hide_css(); assert ".ad-slot" in css and "display:none !important; visibility:hidden !important; height:0 !important; pointer-events:none !important;" in css and ".cookie-banner" in css
        assert b.adblock.build_cosmetic_hide_css(include_ads=True,include_cookies=False) and ".cookie-banner" not in b.adblock.build_cosmetic_hide_css(include_ads=True,include_cookies=False)
        assert b.adblock.detect_adblock_wall("Please disable your ad blocker") and b.adblock.detect_adblock_wall("Ad blocker detected") and b.adblock.detect_adblock_wall("turn off adblock") and not b.adblock.detect_adblock_wall("hello")
        # hibernation / closed / session / history
        ht=b.open_tab("work","https://example.com/hib","Hib"); assert b.hibernate_tab(ht,"<h1>Hi</h1><p>semantic text</p>")=={'tab_id':ht,'hibernated':True,'estimated_ram_saved_mb':85}
        w=b.wake_tab(ht); assert w["snapshot"]["text"]=="Hi semantic text" and w["tab"]["hibernated"]==0
        ct=b.open_tab("work","https://example.com/closed","Closed"); assert b.close_tab(ct); assert b.reopen_last_closed_tab() and any(t["url"]=="https://example.com/closed" for t in b.list_tabs("work"))
        assert b.save_session_snapshot(); assert b.restore_session_snapshot()
        assert b.record_history_visit("work","https://example.com/hist","Hist","unique zebra quokka text")
        assert b.record_history_visit("banking","https://bank.example","Bank","unique zebra quokka text")==False
        burner=b.create_burner_space(); assert b.record_history_visit(burner,"https://b.example","B","unique zebra quokka text")==False
        assert any("zebra" in (r.get("text") or "") for r in b.search_history("zebra"))
        assert not any(r.get("space_id")=="banking" for r in b.search_history("zebra"))
        # burner destruction
        bt=b.open_tab(burner,"https://b.example/x","BX"); b.add_bookmark(burner,"https://b.example/bm","BM")
        assert b.destroy_burner_space(burner); assert not b.list_tabs(burner) and burner not in {s["id"] for s in b.spaces()}
        # privacy / zoom / https / bounce
        assert b.check_https_only("http://example.com/x")["downgrade_warning"] and b.check_https_only("http://example.com/x")["upgrade_url"].startswith("https://")
        assert not b.check_https_only("http://127.0.0.1/x")["downgrade_warning"] and not b.check_https_only("http://localhost/x")["downgrade_warning"] and not b.check_https_only("https://example.com")["downgrade_warning"]
        assert b.purge_bounce_trackers(["example.com","doubleclick.net","bit.ly","good.com"])==["doubleclick.net","bit.ly"]
        assert b.set_zoom("https://example.com",999)==300 and b.get_zoom("https://example.com")==300 and b.set_zoom("https://example.com",10)==50 and b.get_zoom("https://example.com")==50 and b.get_zoom("https://unknown.example")==100
        pol=b.build_privacy_hardening_policy("work"); assert pol["canvas_noise"] and pol["webgl_noise"] and pol["audio_noise"] and pol["referrer_policy"]=="strict-origin-when-cross-origin"
        # Wave U1: EasyList/EasyPrivacy + Element Zapper + Read-Only Chrome/Firefox Importer
        rules = "! EasyList sample\n||tracker.test^\n@@||safe.tracker.test^\n##.global-promo\nnews.test##.paywall-nag\n"
        st = b.adblock.load_easylist_rules(rules)
        assert st["blocked"] == 1 and st["exceptions"] == 1
        assert b.adblock.is_blocked("https://tracker.test/px.js") is True
        assert b.adblock.is_blocked("https://safe.tracker.test/ok.js") is False
        b.zap_element("https://news.test/story", "#annoying-sticky")
        assert "#annoying-sticky" in b.list_zapped_elements("https://news.test/story")
        site_css = b.build_cosmetic_css_for_origin("https://news.test/story", "work")
        assert ".paywall-nag" in site_css and "#annoying-sticky" in site_css and ".global-promo" in site_css
        with tempfile.TemporaryDirectory(prefix="omni_prof_test_") as fake_home:
            cdir = os.path.join(fake_home, ".config", "google-chrome", "Default")
            os.makedirs(cdir, exist_ok=True)
            with open(os.path.join(cdir, "Bookmarks"), "w", encoding="utf-8") as fh:
                json.dump({"roots": {"bookmark_bar": {"children": [{"type": "url", "name": "Axon Docs", "url": "https://docs.axon.local"}]}}}, fh)
            fdir = os.path.join(fake_home, ".mozilla", "firefox", "abc.default")
            os.makedirs(fdir, exist_ok=True)
            fc = sqlite3.connect(os.path.join(fdir, "places.sqlite"))
            fc.executescript("CREATE TABLE moz_places(id INTEGER PRIMARY KEY, url TEXT, title TEXT); CREATE TABLE moz_bookmarks(id INTEGER PRIMARY KEY, fk INTEGER, title TEXT); INSERT INTO moz_places VALUES(1,'https://rust-lang.org','Rust'); INSERT INTO moz_bookmarks VALUES(1,1,'Rust Lang');")
            fc.commit(); fc.close()
            imp = b.discover_and_import_local_browser_profiles(fake_home, "personal")
            assert imp["chrome_bookmarks"] == 1 and imp["firefox_bookmarks"] == 1 and imp["total_imported"] == 2, imp
        b.close(); print("OMNI_BROWSER_CORE_PASS")

if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv: _self_test()
    else: print("Usage: omni_browser_core.py --self-test")

