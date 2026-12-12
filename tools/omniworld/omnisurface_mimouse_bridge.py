#!/usr/bin/env python3
"""OmniSurface MiMouseSDK Bridge — Layer 1 Config & CLI + Layer 2 GPL-isolated sidecar facade.

Strictly CPU/GPU-0 only. Refuses GPU-1 tokens, frozen baselines, and mimouse.pem.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Safety guards
FORBIDDEN_GPU1_TOKENS = frozenset({"cuda:1", "gpu1", "gpu-1", "cere-t4", ":18307", ":18308", "prod-t4", "cuda1"})
FROZEN_BASELINES = frozenset({"axon_tools_perf_baseline.json", "trainbench_baseline.json", "trainbench_track_b_baseline.json"})
NEVER_READ = frozenset({"mimouse.pem"})
DEFAULT_CONFIG_PATH = Path("/home/cklaus/.config/mimouse/config.toml")
BACKUP_SUFFIX = ".last-good"

def _assert_safe_text(text: str) -> None:
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in text.lower():
            raise PermissionError(f"GPU-1 token refused: {tok}")
    for f in FROZEN_BASELINES:
        if f in text:
            raise PermissionError(f"Frozen baseline refused: {f}")

def _assert_safe_path(p: Path) -> None:
    for tok in NEVER_READ:
        if p.name == tok or str(p).endswith(tok):
            raise PermissionError(f"Refusing to read credential file: {p}")
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in str(p).lower():
            raise PermissionError(f"GPU-1 path token refused: {tok}")

# ── Config dataclass ──────────────────────────────────────────────────────────
@dataclass
class ClientConfig:
    hostname: str
    position: str
    ips: list[str] = field(default_factory=list)
    range_pct: list[int] | None = None
    activate_on_startup: bool = True
    port: int = 4242

@dataclass
class AgentConfig:
    idle_timeout: int = 3600
    self_grants: dict[str, str] = field(default_factory=dict)
    peers: list[dict[str, Any]] = field(default_factory=list)

@dataclass
class MiMouseConfig:
    port: int = 4242
    clipboard: bool = False
    max_file_size: int = 52428800
    release_double_tap_ctrl: bool = False
    notify_switch: bool = True
    idle_inhibit: bool = True
    release_bind: list[str] = field(default_factory=list)
    clients: list[ClientConfig] = field(default_factory=list)
    authorized_fingerprints: dict[str, str] = field(default_factory=dict)
    agent: AgentConfig = field(default_factory=AgentConfig)

def validate_config(cfg: dict[str, Any]) -> list[str]:
    errs = []
    p = cfg.get("port")
    if p is not None and (isinstance(p, bool) or not isinstance(p, int) or not (1 <= p <= 65535)):
        errs.append("port must be 1..65535")
    if cfg.get("clipboard") is not None and not isinstance(cfg["clipboard"], bool):
        errs.append("clipboard must be bool")
    mfs = cfg.get("max_file_size")
    if mfs is not None and (isinstance(mfs, bool) or not isinstance(mfs, int) or mfs < 1):
        errs.append("max_file_size must be >= 1")
    for f in ("release_double_tap_ctrl", "notify_switch", "idle_inhibit"):
        if cfg.get(f) is not None and not isinstance(cfg[f], bool):
            errs.append(f"{f} must be bool")
    rb = cfg.get("release_bind")
    if rb is not None and not (isinstance(rb, list) and all(isinstance(x, str) for x in rb)):
        errs.append("release_bind must be list[str]")
    for cl in cfg.get("clients", []):
        pos = cl.get("position")
        if pos not in ("left", "right", "top", "bottom"):
            errs.append(f"client position invalid: {pos}")
        rng = cl.get("range")
        if rng is not None:
            if not (isinstance(rng, list) and len(rng) == 2
                    and all(not isinstance(v, bool) and isinstance(v, int) and 0 <= v <= 100 for v in rng)
                    and rng[0] < rng[1]):
                errs.append("range must be [start, end] ints in 0..100 with start < end")
    af = cfg.get("authorized_fingerprints")
    if af is not None and not isinstance(af, dict):
        errs.append("authorized_fingerprints must be dict")
    ag = cfg.get("agent")
    if ag is not None and isinstance(ag, dict):
        it = ag.get("idle_timeout")
        if it is not None and (isinstance(it, bool) or not isinstance(it, int) or not (1 <= it <= 86400)):
            errs.append("agent.idle_timeout must be 1..86400")
        gs = ag.get("self")
        if gs is not None and isinstance(gs, dict):
            for gv in gs.values():
                if gv not in ("allow", "deny"):
                    errs.append(f"agent.self grant invalid: {gv}")
        gp = ag.get("peers")
        if gp is not None and isinstance(gp, dict):
            for peer_grants in gp.values():
                if isinstance(peer_grants, dict):
                    for pv in peer_grants.values():
                        if pv not in ("allow", "deny"):
                            errs.append(f"agent.peers grant invalid: {pv}")
    return errs

# ── Deterministic TOML serializer ─────────────────────────────────────────────
def serialize_mimouse_toml(cfg: dict[str, Any]) -> str:
    lines = []
    for k, v in sorted(cfg.items()):
        if k in ("agent", "clients", "authorized_fingerprints"):
            continue
        lines.append(f"{k} = {_toml_val(v)}")
    if isinstance(cfg.get("authorized_fingerprints"), dict) and cfg["authorized_fingerprints"]:
        lines.append("\n[authorized_fingerprints]")
        for fp, name in sorted(cfg["authorized_fingerprints"].items()):
            lines.append(f"{json.dumps(str(fp))} = {_toml_val(str(name))}")
    if isinstance(cfg.get("agent"), dict) and cfg["agent"]:
        ag = cfg["agent"]
        top_ag = {k: v for k, v in ag.items() if k not in ("self", "peers")}
        if top_ag:
            lines.append("\n[agent]")
            for k, v in sorted(top_ag.items()):
                lines.append(f"{k} = {_toml_val(v)}")
        if isinstance(ag.get("self"), dict) and ag["self"]:
            lines.append("\n[agent.self]")
            for k2, v2 in sorted(ag["self"].items()):
                lines.append(f"{k2} = {_toml_val(v2)}")
        if isinstance(ag.get("peers"), dict) and ag["peers"]:
            for fp, pgrants in sorted(ag["peers"].items()):
                if isinstance(pgrants, dict) and pgrants:
                    lines.append(f"\n[agent.peers.{json.dumps(str(fp))}]")
                    for k2, v2 in sorted(pgrants.items()):
                        lines.append(f"{k2} = {_toml_val(v2)}")
    for cl in cfg.get("clients", []):
        lines.append("\n[[clients]]")
        for k, v in sorted(cl.items()):
            lines.append(f"{k} = {_toml_val(v)}")
    return "\n".join(lines).lstrip("\n") + "\n"

def _toml_val(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, list):
        return "[" + ", ".join(_toml_val(x) for x in v) + "]"
    if isinstance(v, dict):
        items = ", ".join(f"{json.dumps(k)} = {_toml_val(x)}" for k, x in sorted(v.items()))
        return "{" + items + "}"
    return json.dumps(v)

# ── MiMouseSDK class ──────────────────────────────────────────────────────────
class MiMouseSDK:
    def __init__(self, config_path: Path = DEFAULT_CONFIG_PATH):
        self.config_path = config_path
        self._backups: dict[str, str] = {}

    def load_config(self) -> dict[str, Any]:
        if not self.config_path.exists():
            return {}
        _assert_safe_path(self.config_path)
        text = self.config_path.read_text(encoding="utf-8")
        _assert_safe_text(text)
        return tomllib.loads(text)

    def update_config(self, patch: dict[str, Any], dry_run: bool = False) -> dict[str, Any]:
        _assert_safe_path(self.config_path)
        _assert_safe_text(json.dumps(patch, sort_keys=True))
        cfg = self.load_config()
        _deep_merge(cfg, patch)
        errs = validate_config(cfg)
        if errs:
            return {"ok": False, "errors": errs}
        new_text = serialize_mimouse_toml(cfg)
        _assert_safe_text(new_text)
        old_text = self.config_path.read_text(encoding="utf-8") if self.config_path.exists() else ""
        diff = "".join(difflib.unified_diff(old_text.splitlines(keepends=True), new_text.splitlines(keepends=True), fromfile="a/config.toml", tofile="b/config.toml"))
        if dry_run:
            return {"ok": True, "dry_run": True, "diff": diff, "preview_config": new_text, "config": cfg}
        import hashlib, time
        backup_id = hashlib.sha256(f"{self.config_path}{time.time_ns()}".encode()).hexdigest()[:16]
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        if self.config_path.exists():
            backup_path = self.config_path.with_suffix(self.config_path.suffix + BACKUP_SUFFIX)
            backup_path.write_text(old_text, encoding="utf-8")
            os.chmod(backup_path, 0o600)
        self._backups[backup_id] = old_text
        tmp_fd, tmp_path = tempfile.mkstemp(dir=str(self.config_path.parent), suffix=".toml.tmp")
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
            f.write(new_text)
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, self.config_path)
        return {"ok": True, "written": True, "diff": diff, "backup_id": backup_id, "config": cfg}

    def rollback_config(self, backup_id: str = "") -> dict[str, Any]:
        if backup_id and backup_id in self._backups:
            text = self._backups[backup_id]
        else:
            backup_path = self.config_path.with_suffix(self.config_path.suffix + BACKUP_SUFFIX)
            if not backup_path.exists():
                return {"ok": False, "error": "no backup found"}
            text = backup_path.read_text(encoding="utf-8")
        tmp_fd, tmp_path = tempfile.mkstemp(dir=str(self.config_path.parent), suffix=".toml.tmp")
        with os.fdopen(tmp_fd, "w") as f:
            f.write(text)
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, self.config_path)
        return {"ok": True, "rolled_back": True, "config": text}

    def upsert_client(self, hostname: str, position: str, ips: list[str] | None = None, range_pct: list[int] | None = None, activate_on_startup: bool = True, port: int = 4242, dry_run: bool = False) -> dict[str, Any]:
        _assert_safe_text(hostname)
        cfg = self.load_config()
        clients = cfg.get("clients", [])
        for c in clients:
            if c.get("hostname") == hostname:
                c["position"] = position
                if ips is not None: c["ips"] = ips
                if range_pct is not None: c["range"] = range_pct
                c["activate_on_startup"] = activate_on_startup
                c["port"] = port
                break
        else:
            cl: dict[str, Any] = {"hostname": hostname, "position": position, "activate_on_startup": activate_on_startup, "port": port}
            if ips is not None: cl["ips"] = ips
            if range_pct is not None: cl["range"] = range_pct
            clients.append(cl)
        cfg["clients"] = clients
        return self.update_config(cfg, dry_run=dry_run)

    def set_agent_grants(self, target: str = "self", input_g: str | None = None, screen_g: str | None = None, clipboard_g: str | None = None, idle_timeout: int | None = None, dry_run: bool = False) -> dict[str, Any]:
        cfg = self.load_config()
        ag = cfg.setdefault("agent", {})
        if target == "self":
            gs = ag.setdefault("self", {})
            if input_g: gs["input"] = input_g
            if screen_g: gs["screen"] = screen_g
            if clipboard_g: gs["clipboard"] = clipboard_g
        if idle_timeout is not None:
            ag["idle_timeout"] = idle_timeout
        return self.update_config(cfg, dry_run=dry_run)

    def probe_status(self) -> dict[str, Any]:
        binary_path = shutil.which("mimouse")
        version = ""
        binary_found = binary_path is not None
        if binary_found:
            try:
                r = subprocess.run([binary_path, "--version"], capture_output=True, text=True, timeout=2)
                version = r.stdout.strip()
            except Exception:
                version = "unknown"
        cfg = self.load_config()
        edge_map: dict[str, list[str]] = {"left": [], "right": [], "top": [], "bottom": []}
        for cl in cfg.get("clients", []):
            pos = cl.get("position", "left")
            if pos in edge_map:
                edge_map[pos].append(cl.get("hostname", ""))
        return {"ok": True, "binary_found": binary_found, "binary_path": binary_path or "", "version": version, "license": "GPL-3.0-or-later (sidecar-isolated)", "config_path": str(self.config_path), "config": cfg, "edge_map": edge_map}

# ── Helpers ───────────────────────────────────────────────────────────────────
def _deep_merge(base: dict, patch: dict) -> None:
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v

_sdk_instance: MiMouseSDK | None = None

def get_mimouse_sdk() -> MiMouseSDK:
    global _sdk_instance
    if _sdk_instance is None:
        _sdk_instance = MiMouseSDK()
    return _sdk_instance

# ── Self-test ─────────────────────────────────────────────────────────────────
def _self_test() -> dict[str, Any]:
    wrong = 0
    with tempfile.TemporaryDirectory() as td:
        cfg_path = Path(td) / "config.toml"
        sdk = MiMouseSDK(config_path=cfg_path)

        # 1. TOML round-trip (matching real MiMouse config.toml schema)
        sample = {"port": 4242, "clipboard": True, "max_file_size": 1024, "release_double_tap_ctrl": False, "notify_switch": True, "idle_inhibit": True, "release_bind": ["KeyA", "KeyS"], "clients": [{"hostname": "pc1", "position": "left", "range": [0, 50], "activate_on_startup": True, "port": 4242}], "authorized_fingerprints": {"aa:bb": "PC1"}, "agent": {"idle_timeout": 300, "self": {"input": "allow", "screen": "allow", "clipboard": "deny"}, "peers": {"aa:bb": {"screen": "allow"}}}}
        text = serialize_mimouse_toml(sample)
        parsed = tomllib.loads(text)
        if parsed.get("port") != 4242: wrong += 1
        if parsed.get("clipboard") is not True: wrong += 1
        if len(parsed.get("clients", [])) != 1: wrong += 1
        if parsed.get("agent", {}).get("peers", {}).get("aa:bb", {}).get("screen") != "allow": wrong += 1

        # 2. Seed initial file, dry_run Ghost diff, write + REAL rollback verification
        cfg_path.write_text(text, encoding="utf-8")
        res = sdk.update_config({"port": 5000}, dry_run=True)
        if not res.get("ok") or not res.get("dry_run") or "5000" not in res.get("diff", ""): wrong += 1

        w = sdk.update_config({"port": 5000})
        if not w.get("written") or sdk.load_config().get("port") != 5000: wrong += 1
        bid = w.get("backup_id", "")
        rb = sdk.rollback_config(bid)
        if not rb.get("ok") or sdk.load_config().get("port") != 4242: wrong += 1

        # 4. upsert_client edge map
        u = sdk.upsert_client("testhost", "right", ips=["10.0.0.1"])
        st = sdk.probe_status()
        if "testhost" not in st["edge_map"].get("right", []): wrong += 1

        # 5. set_agent_grants
        g = sdk.set_agent_grants(target="self", input_g="allow", screen_g="deny")
        if not g.get("ok"): wrong += 1

        # 6. GPU-1 refusal
        try:
            _assert_safe_text("use cuda:1 for training")
            wrong += 1
        except PermissionError:
            pass

        # 7. pem refusal
        pem_path = Path(td) / "mimouse.pem"
        pem_path.write_text("secret")
        try:
            _assert_safe_path(pem_path)
            wrong += 1
        except PermissionError:
            pass

    return {"self_test_pass": wrong == 0, "wrong_count": wrong}

# ── CLI ───────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="MiMouseSDK Bridge")
    parser.add_argument("--self-test", action="store_true", help="Run self-test")
    args = parser.parse_args()
    if args.self_test:
        result = _self_test()
        print(json.dumps(result))
        sys.exit(0 if result["self_test_pass"] else 1)
    else:
        sdk = get_mimouse_sdk()
        status = sdk.probe_status()
        print(json.dumps(status, indent=2, default=str))

if __name__ == "__main__":
    main()
