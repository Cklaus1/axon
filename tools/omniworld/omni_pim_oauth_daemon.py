#!/usr/bin/env python3
"""Axon OS / OmniWorld — OAuth2 PKCE Loopback Flow, 0o600 Sealed Keyring & Background PIM Sync Daemon.

Pure Python stdlib (zero external pip deps, zero GPU 1 or frozen baseline touches).
Implements PM Items 3 & 10:
  1. RFC 7636 OAuth2 PKCE (`S256`) + ephemeral `127.0.0.1:0` loopback callback server
     with constant-time CSRF `state` verification and automatic refresh-token rotation
     for Google Workspace, Microsoft 365, and Fastmail JMAP.
  2. `SealedOAuthKeyring` — `0o600` atomic PBKDF2-HMAC-SHA256 (100,000 iters) +
     domain-separated SHA-256 CTR stream cipher + Encrypt-then-MAC HMAC-SHA256 store
     (zero plaintext tokens on disk; fail-closed on tamper or wrong passphrase) wired
     directly into `omni_pim_sync.HostPinnedCredentialVault`.
  3. `PimSyncDaemon` (`omni-pim-syncd`) — background periodic `pull_sync` scheduler
     respecting Focus Mode (`deep_work` suppresses non-VIP alerts), read-only AC power
     probing (ignoring `scope == "Device"` peripheral batteries), and `VALARM`/upcoming
     meeting + VIP email notification queue.

Usage:
  python3 tools/omniworld/omni_pim_oauth_daemon.py --self-test
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import http.server
import json
import os
import secrets
import stat
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Optional

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from omni_pim_sync import HostPinnedCredentialVault, PimSyncEngine  # type: ignore[import-not-found]

SCHEMA_ID = "axon.omniworld.omni_pim_oauth_daemon/1"
KEYRING_SCHEMA = "axon.os.sealed_oauth_keyring/1"
PBKDF2_ITERS = 100_000

OAUTH_PROVIDERS: dict[str, dict[str, Any]] = {
    "google": {
        "name": "Google Workspace (Gmail + Calendar + Contacts)",
        "auth_url": "https://accounts.google.com/o/oauth2/v2/auth",
        "token_url": "https://oauth2.googleapis.com/token",
        "scopes": [
            "https://www.googleapis.com/auth/gmail.modify",
            "https://www.googleapis.com/auth/calendar",
            "https://www.googleapis.com/auth/contacts",
        ],
        "pinned_hosts": [
            "gmail.googleapis.com",
            "www.googleapis.com",
            "people.googleapis.com",
            "oauth2.googleapis.com",
        ],
    },
    "microsoft": {
        "name": "Microsoft 365 / Outlook (Graph v1.0)",
        "auth_url": "https://login.microsoftonline.com/common/oauth2/v2.0/authorize",
        "token_url": "https://login.microsoftonline.com/common/oauth2/v2.0/token",
        "scopes": [
            "offline_access",
            "Mail.ReadWrite",
            "Mail.Send",
            "Calendars.ReadWrite",
            "Contacts.ReadWrite",
        ],
        "pinned_hosts": ["graph.microsoft.com", "login.microsoftonline.com"],
    },
    "jmap": {
        "name": "Fastmail / JMAP (RFC 8620/8621)",
        "auth_url": "https://app.fastmail.com/oauth/authorize",
        "token_url": "https://api.fastmail.com/oauth/token",
        "scopes": ["urn:ietf:params:jmap:core", "urn:ietf:params:jmap:mail"],
        "pinned_hosts": ["api.fastmail.com"],
    },
}


# ==========================================================================
# 1. RFC 7636 OAuth2 PKCE + Loopback Callback Server
# ==========================================================================
def _b64url_nopad(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def generate_pkce_pair() -> dict[str, str]:
    verifier = _b64url_nopad(secrets.token_bytes(32))
    challenge = _b64url_nopad(hashlib.sha256(verifier.encode("ascii")).digest())
    return {"code_verifier": verifier, "code_challenge": challenge, "method": "S256"}


def build_authorize_url(
    provider: str,
    client_id: str,
    redirect_uri: str,
    state: str,
    code_challenge: str,
    scopes: Optional[list[str]] = None,
) -> str:
    if provider not in OAUTH_PROVIDERS:
        raise ValueError(f"Unsupported OAuth provider `{provider}`")
    spec = OAUTH_PROVIDERS[provider]
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "scope": " ".join(scopes or spec["scopes"]),
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "access_type": "offline",
        "prompt": "consent",
    }
    return f"{spec['auth_url']}?{urllib.parse.urlencode(params)}"


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            newurl, code, f"OAuthRedirectDenied ({code} -> {newurl})", headers, fp
        )


def _post_form_json(url: str, form: dict[str, str], timeout_s: float = 10.0) -> dict[str, Any]:
    opener = urllib.request.build_opener(_NoRedirectHandler())
    body = urllib.parse.urlencode(form).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
        method="POST",
    )
    with opener.open(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def exchange_pkce_code(
    token_url: str,
    client_id: str,
    code: str,
    code_verifier: str,
    redirect_uri: str,
) -> dict[str, Any]:
    return _post_form_json(
        token_url,
        {
            "grant_type": "authorization_code",
            "client_id": client_id,
            "code": code,
            "code_verifier": code_verifier,
            "redirect_uri": redirect_uri,
        },
    )


def refresh_access_token(
    token_url: str,
    client_id: str,
    refresh_token: str,
) -> dict[str, Any]:
    return _post_form_json(
        token_url,
        {
            "grant_type": "refresh_token",
            "client_id": client_id,
            "refresh_token": refresh_token,
        },
    )


class LoopbackOAuthCallbackServer:
    """Ephemeral `127.0.0.1:0` OAuth2 PKCE redirect receiver with constant-time CSRF check."""

    def __init__(self, expected_state: str) -> None:
        if not expected_state:
            raise ValueError("expected_state must be non-empty")
        self.expected_state = expected_state
        self.received_code: Optional[str] = None
        self.error: Optional[str] = None
        self._event = threading.Event()
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                if parsed.path != "/oauth/callback":
                    self.send_response(404)
                    self.end_headers()
                    return
                qs = urllib.parse.parse_qs(parsed.query)
                got_state = (qs.get("state") or [""])[0]
                code = (qs.get("code") or [""])[0]
                err = (qs.get("error") or [""])[0]
                if not hmac.compare_digest(got_state, parent.expected_state):
                    self.send_response(400)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(b"CSRF state mismatch rejected.")
                    return
                if err:
                    parent.error = err
                    parent._event.set()
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(b"OAuth authorization error.")
                    return
                if not code:
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(b"Missing authorization code.")
                    return
                parent.received_code = code
                parent._event.set()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(b"<html><body><h3>Axon OS Sign-In Complete.</h3><p>You may close this tab.</p></body></html>")

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._server.server_address[1])
        self.redirect_uri = f"http://127.0.0.1:{self.port}/oauth/callback"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def start(self) -> "LoopbackOAuthCallbackServer":
        self._thread.start()
        return self

    def wait_for_code(self, timeout_s: float = 30.0) -> str:
        if not self._event.wait(timeout=timeout_s):
            raise TimeoutError("OAuth callback timed out")
        if self.error:
            raise RuntimeError(f"OAuth callback error: {self.error}")
        assert self.received_code
        return self.received_code

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def __enter__(self) -> "LoopbackOAuthCallbackServer":
        return self.start()

    def __exit__(self, *args: Any) -> None:
        self.close()


# ==========================================================================
# 2. Sealed 0o600 Encrypted Persistent OAuth Token Keyring
# ==========================================================================
def _derive_subkeys(passphrase: str, salt: bytes) -> tuple[bytes, bytes]:
    master = hashlib.pbkdf2_hmac("sha256", passphrase.encode("utf-8"), salt, PBKDF2_ITERS, dklen=32)
    enc_key = hmac.new(master, b"axon-oauth-enc-v1", hashlib.sha256).digest()
    mac_key = hmac.new(master, b"axon-oauth-mac-v1", hashlib.sha256).digest()
    return enc_key, mac_key


def _ctr_xor(enc_key: bytes, nonce: bytes, data: bytes) -> bytes:
    out = bytearray(len(data))
    blk = 0
    pos = 0
    while pos < len(data):
        ks = hashlib.sha256(enc_key + nonce + blk.to_bytes(8, "big")).digest()
        chunk = data[pos : pos + len(ks)]
        for i, b in enumerate(chunk):
            out[pos + i] = b ^ ks[i]
        pos += len(chunk)
        blk += 1
    return bytes(out)


class SealedOAuthKeyring:
    """0o600 encrypted Encrypt-then-MAC persistent token store (zero plaintext on disk)."""

    def __init__(self, path: str | Path, passphrase: str) -> None:
        if not passphrase:
            raise ValueError("passphrase must be non-empty")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._passphrase = passphrase
        self._lock = threading.RLock()

    def _read_all_unlocked(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        env = json.loads(self.path.read_text(encoding="utf-8"))
        if env.get("schema") != KEYRING_SCHEMA:
            raise ValueError("SealedKeyringDenied: schema mismatch")
        salt = base64.b64decode(env["salt_b64"])
        nonce = base64.b64decode(env["nonce_b64"])
        ct = base64.b64decode(env["ciphertext_b64"])
        tag = env["mac_hex"]
        enc_key, mac_key = _derive_subkeys(self._passphrase, salt)
        expected = hmac.new(mac_key, KEYRING_SCHEMA.encode("ascii") + salt + nonce + ct, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, tag):
            raise PermissionError("SealedKeyringDenied: MAC verification failed (wrong passphrase or tamper)")
        pt = _ctr_xor(enc_key, nonce, ct)
        return json.loads(pt.decode("utf-8"))

    def _write_all_unlocked(self, records: dict[str, Any]) -> None:
        salt = secrets.token_bytes(16)
        nonce = secrets.token_bytes(16)
        enc_key, mac_key = _derive_subkeys(self._passphrase, salt)
        pt = json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ct = _ctr_xor(enc_key, nonce, pt)
        tag = hmac.new(mac_key, KEYRING_SCHEMA.encode("ascii") + salt + nonce + ct, hashlib.sha256).hexdigest()
        env = {
            "schema": KEYRING_SCHEMA,
            "kdf": f"pbkdf2-hmac-sha256-{PBKDF2_ITERS}",
            "salt_b64": base64.b64encode(salt).decode("ascii"),
            "nonce_b64": base64.b64encode(nonce).decode("ascii"),
            "ciphertext_b64": base64.b64encode(ct).decode("ascii"),
            "mac_hex": tag,
        }
        tmp = self.path.parent / f".{self.path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, json.dumps(env, indent=2).encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        os.chmod(tmp, 0o600)
        os.replace(tmp, self.path)
        os.chmod(self.path, 0o600)

    def save_token(self, handle: str, token_dict: dict[str, Any], allowed_hosts: list[str]) -> None:
        if not handle or not allowed_hosts:
            raise ValueError("handle and allowed_hosts must be non-empty")
        with self._lock:
            records = self._read_all_unlocked()
            records[handle] = {
                "token": dict(token_dict),
                "allowed_hosts": list(allowed_hosts),
                "updated_ts": time.time(),
            }
            self._write_all_unlocked(records)

    def load_token(self, handle: str) -> dict[str, Any]:
        with self._lock:
            records = self._read_all_unlocked()
            if handle not in records:
                raise KeyError(f"Unknown keyring handle `{handle}`")
            return dict(records[handle])

    def inject_into_vault(self, handle: str, vault: HostPinnedCredentialVault) -> None:
        rec = self.load_token(handle)
        tok = rec["token"].get("access_token") or rec["token"].get("secret") or ""
        if not tok:
            raise ValueError(f"Keyring handle `{handle}` missing access_token/secret")
        vault.register(handle, str(tok), rec["allowed_hosts"])


# ==========================================================================
# 3. Background PIM Sync Daemon (`omni-pim-syncd`) + Meeting/VIP Alerts
# ==========================================================================
def is_host_on_ac_power(power_supply_dir: str | Path = "/sys/class/power_supply") -> bool:
    root = Path(power_supply_dir)
    if not root.is_dir():
        return True
    saw_sys_battery = False
    saw_mains_online = False
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        scope_p = entry / "scope"
        scope = scope_p.read_text(encoding="utf-8", errors="ignore").strip().lower() if scope_p.is_file() else ""
        if scope == "device":
            continue
        type_p = entry / "type"
        kind = type_p.read_text(encoding="utf-8", errors="ignore").strip().lower() if type_p.is_file() else ""
        if kind == "battery":
            saw_sys_battery = True
        elif kind in ("mains", "usb"):
            on_p = entry / "online"
            if on_p.is_file() and on_p.read_text(encoding="utf-8", errors="ignore").strip() == "1":
                saw_mains_online = True
    return (not saw_sys_battery) or saw_mains_online


class PimSyncDaemon:
    """Periodic background PIM pull-sync daemon with Focus-Mode VIP & Meeting alerts."""

    def __init__(
        self,
        engine: PimSyncEngine,
        interval_s: float = 60.0,
        focus_mode: str = "co_pilot",
        vip_senders: Optional[set[str]] = None,
        require_ac_power: bool = True,
    ) -> None:
        self.engine = engine
        self.interval_s = max(0.05, float(interval_s))
        self.focus_mode = focus_mode
        self.vip_senders = {s.lower().strip() for s in (vip_senders or set())}
        self.require_ac_power = require_ac_power
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.RLock()
        self._seen_keys: set[str] = set()
        self.alerts: list[dict[str, Any]] = []
        self.sync_ticks = 0

    def sync_once(self) -> dict[str, Any]:
        if self.require_ac_power and not is_host_on_ac_power():
            return {"ok": True, "skipped": "on_battery", "new_alerts": []}
        pulled_accounts = 0
        errors: list[str] = []
        for acct in self.engine.list_accounts():
            try:
                self.engine.pull_sync(acct["account_id"])
                pulled_accounts += 1
            except Exception as e:
                errors.append(f"{acct['account_id']}: {e}")

        new_alerts: list[dict[str, Any]] = []
        for item in self.engine.list_items(limit=200):
            key = item["item_key"]
            if key in self._seen_keys:
                continue
            self._seen_keys.add(key)
            payload = item.get("payload") or {}
            res = item["resource"]
            if res == "mail":
                sender = str(payload.get("from") or "").lower()
                is_vip = any(v in sender for v in self.vip_senders)
                if self.focus_mode == "deep_work" and not is_vip:
                    continue
                new_alerts.append({
                    "kind": "vip_email" if is_vip else "email",
                    "priority": "high" if is_vip else "normal",
                    "title": str(payload.get("subject") or "New Mail"),
                    "from": str(payload.get("from") or ""),
                    "item_key": key,
                })
            elif res == "calendar":
                new_alerts.append({
                    "kind": "meeting_reminder",
                    "priority": "high",
                    "title": str(payload.get("title") or "Upcoming Event"),
                    "start": str(payload.get("start") or ""),
                    "item_key": key,
                })

        with self._lock:
            self.sync_ticks += 1
            self.alerts.extend(new_alerts)
        return {"ok": True, "pulled_accounts": pulled_accounts, "errors": errors, "new_alerts": new_alerts}

    def start(self) -> "PimSyncDaemon":
        if self._thread and self._thread.is_alive():
            return self
        self._stop.clear()

        def _loop() -> None:
            while not self._stop.is_set():
                self.sync_once()
                self._stop.wait(self.interval_s)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5.0)
            self._thread = None


# ==========================================================================
# 4. Hermetic Self-Test (PKCE + CSRF + 0o600 Keyring + Daemon Focus/VIP)
# ==========================================================================
def run_self_test() -> dict[str, Any]:
    issued_access = secrets.token_hex(16)
    issued_refresh = secrets.token_hex(16)
    rotated_access = secrets.token_hex(16)

    class MockOAuthServer(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(n).decode("utf-8")
            form = dict(urllib.parse.parse_qsl(raw))
            if form.get("grant_type") == "authorization_code":
                assert form.get("code") == "auth-code-99" and form.get("code_verifier")
                resp = {"access_token": issued_access, "refresh_token": issued_refresh, "expires_in": 3600}
            elif form.get("grant_type") == "refresh_token":
                assert form.get("refresh_token") == issued_refresh
                resp = {"access_token": rotated_access, "refresh_token": issued_refresh, "expires_in": 3600}
            else:
                self.send_response(400)
                self.end_headers()
                return
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    oauth_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockOAuthServer)
    oauth_port = int(oauth_srv.server_address[1])
    threading.Thread(target=oauth_srv.serve_forever, daemon=True).start()

    try:
        # 1. RFC 7636 PKCE + Loopback Callback + CSRF rejection + Refresh rotation
        pkce = generate_pkce_pair()
        state = secrets.token_hex(16)
        auth_url = build_authorize_url("google", "axon-desktop", "http://127.0.0.1:9999/oauth/callback", state, pkce["code_challenge"])
        assert "code_challenge_method=S256" in auth_url and pkce["code_challenge"] in auth_url

        with LoopbackOAuthCallbackServer(expected_state=state) as cb:
            # Wrong state must be rejected with HTTP 400
            try:
                urllib.request.urlopen(f"{cb.redirect_uri}?code=evil&state=wrong-state", timeout=5)
                raise AssertionError("CSRF state mismatch was not rejected!")
            except urllib.error.HTTPError as e:
                assert e.code == 400
            # Valid state delivers code
            with urllib.request.urlopen(f"{cb.redirect_uri}?code=auth-code-99&state={state}", timeout=5) as r:
                assert r.status == 200
            got_code = cb.wait_for_code(timeout_s=5.0)
            assert got_code == "auth-code-99"

        tok_url = f"http://127.0.0.1:{oauth_port}/token"
        tok1 = exchange_pkce_code(tok_url, "axon-desktop", got_code, pkce["code_verifier"], cb.redirect_uri)
        assert tok1["access_token"] == issued_access
        tok2 = refresh_access_token(tok_url, "axon-desktop", tok1["refresh_token"])
        assert tok2["access_token"] == rotated_access

        # 2. SealedOAuthKeyring 0o600 ciphertext + tamper/wrong-passphrase rejection + Vault injection
        with tempfile.TemporaryDirectory(prefix="axon_oauth_daemon_") as td:
            base = Path(td)
            kr_path = base / "oauth_keyring.enc"
            passphrase = secrets.token_hex(12)
            kr = SealedOAuthKeyring(kr_path, passphrase)
            kr.save_token("vh_google_main", tok2, ["gmail.googleapis.com", "127.0.0.1"])
            assert stat.S_IMODE(os.stat(kr_path).st_mode) == 0o600
            raw_disk = kr_path.read_text(encoding="utf-8")
            assert rotated_access not in raw_disk, "plaintext token leaked to disk!"
            assert kr.load_token("vh_google_main")["token"]["access_token"] == rotated_access

            # Wrong passphrase fails closed
            bad_kr = SealedOAuthKeyring(kr_path, "wrong-passphrase")
            try:
                bad_kr.load_token("vh_google_main")
                raise AssertionError("wrong passphrase was accepted!")
            except PermissionError:
                pass

            # Inject into HostPinnedCredentialVault
            vault = HostPinnedCredentialVault()
            kr.inject_into_vault("vh_google_main", vault)
            assert vault.resolve_for_url("vh_google_main", "https://gmail.googleapis.com/gmail/v1/users/me") == rotated_access

            # 1-byte tamper detected fail-closed
            tampered_path = base / "tampered.enc"
            env = json.loads(raw_disk)
            ct_b = bytearray(base64.b64decode(env["ciphertext_b64"]))
            ct_b[0] ^= 0xFF
            env["ciphertext_b64"] = base64.b64encode(bytes(ct_b)).decode("ascii")
            tampered_path.write_text(json.dumps(env), encoding="utf-8")
            try:
                SealedOAuthKeyring(tampered_path, passphrase).load_token("vh_google_main")
                raise AssertionError("tampered keyring was accepted!")
            except PermissionError:
                pass

            # 3. Background PimSyncDaemon Focus-Mode VIP & Meeting alerts
            md_root = base / "pim_local"
            (md_root / "mail" / "cur").mkdir(parents=True)
            (md_root / "calendar").mkdir(parents=True)
            (md_root / "mail" / "cur" / "vip.eml").write_text(
                "From: ceo@corp.local\nTo: me@corp.local\nSubject: Urgent Launch\n\nShip now.\n",
                encoding="utf-8",
            )
            (md_root / "mail" / "cur" / "noise.eml").write_text(
                "From: promo@newsletter.local\nTo: me@corp.local\nSubject: Weekly Sale\n\nBuy.\n",
                encoding="utf-8",
            )
            (md_root / "calendar" / "standup.ics").write_text(
                "BEGIN:VCALENDAR\r\nBEGIN:VEVENT\r\nUID:m-1\r\nSUMMARY:Arch Review\r\nDTSTART:20261222T150000Z\r\nDTEND:20261222T153000Z\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n",
                encoding="utf-8",
            )
            eng = PimSyncEngine(base / "daemon.sqlite", vault=vault)
            eng.register_account("loc1", "local_maildir", "Local", "me@corp.local", {"root": str(md_root)})
            daemon = PimSyncDaemon(
                eng,
                interval_s=0.08,
                focus_mode="deep_work",
                vip_senders={"ceo@corp.local"},
                require_ac_power=False,
            )
            daemon.start()
            time.sleep(0.22)
            daemon.stop()
            assert daemon.sync_ticks >= 1
            kinds = [a["kind"] for a in daemon.alerts]
            assert "vip_email" in kinds and "meeting_reminder" in kinds and "email" not in kinds, daemon.alerts
            eng.close()

        return {"ok": True, "schema": SCHEMA_ID, "pkce_verified": True, "keyring_0600_verified": True, "daemon_alerts": len(daemon.alerts)}
    finally:
        oauth_srv.shutdown()
        oauth_srv.server_close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon OS OAuth2 PKCE + Sealed Keyring + Background PIM Sync Daemon")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        print("OMNI_PIM_OAUTH_DAEMON_PASS")
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
