#!/usr/bin/env python3
"""
Fleet Networking, Context Optimization & Observability Suite
(#144-#146, #151-#160, #191-#197, #199-#200).

Components:
  Context & Prefix Hygiene (#144-#146):
    - #144 SubagentContextIsolator
    - #145 CrossClientPrefixNormalizer
    - #146 DifferentialGitDiffSummarizer

  Fleet WireGuard Mesh, Telemetry & Elastic Scheduling (#151-#160):
    - #151 TailscaleMeshPeerRegistry
    - #152 NvmlUdpHeartbeat
    - #153 KvPrefixAwareFleetScorer
    - #154 CrossHostSpecPipeline
    - #155 ZstdArtifactSyncPlanner
    - #156 DynamicPowerCapGovernor
    - #157 CudaMps5090Profile
    - #158 PrefillDecodeDisaggregator
    - #159 IdleOpportunisticTrainScheduler
    - #160 GcpSpotPriceArbitrageur

  Observability, Diagnostics & RL Meta-Router (#191-#197, #199-#200):
    - #191 WaterfallFlamegraphRenderer
    - #192 PerfRegressionBisector
    - #193 FusenTopDashboard (--fusen-top)
    - #194 PromptCacheMissDiffer
    - #195 ParetoSolveFrontierTracker
    - #196 ShadowCanaryReplayer
    - #197 TokenWasteAuditDigest
    - #199 ThermalAcousticThrottleGuard
    - #200 RlMetaRouterPolicyCompiler

SAFETY INVARIANTS:
  - Strictly READ-ONLY against live `nvidia-smi`, `tailscale status`,
    `:18495`, `:18496`, `:18497`, `pipeline_spans.jsonl`, and `turnrefs-*.jsonl`.
  - NEVER mutates power limits, restarts services, runs `gcloud`, or touches
    live GPU 1 production `:18307` (`cere-t4.service`) unless explicitly invoked
    with `dry_run=False` by an operator.
  - Strictly respects the `evo` judge blackout window `07:25Z-09:55Z` UTC.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request
import zlib
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

try:
    import zstandard as _zstd  # type: ignore

    _HAS_ZSTD = True
except Exception:  # pragma: no cover
    _zstd = None
    _HAS_ZSTD = False


DEFAULT_PIPELINE_SPANS_PATH = Path(
    "/var/lib/axon-forge/telemetry/pipeline_spans.jsonl"
)
DEFAULT_TURNREFS_DIR = Path("/root/.claude-code-router/training-data")
DEFAULT_FUSEN_STATS_URL = "http://127.0.0.1:18496/v1/fusen/stats"
DEFAULT_WEIGHTLAB_HEALTHZ_URL = "http://127.0.0.1:18495/healthz"
DEFAULT_VENUS_HEALTHZ_URL = "http://127.0.0.1:18497/healthz"
LIVE_GPU1_PROD_PORT = 18307

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{16,}\b")),
    ("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_\-]{20,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key_pem", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
)


def _scrub_secrets(text: str) -> str:
    out = text
    for name, pat in SECRET_PATTERNS:
        out = pat.sub(f"[REDACTED:{name}]", out)
    return out


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4.0))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_evo_blackout_utc(dt: datetime | None = None) -> bool:
    """Return True during the hard `07:25Z-09:55Z` evo judge blackout window."""
    now = dt.astimezone(timezone.utc) if dt is not None else datetime.now(timezone.utc)
    mins = now.hour * 60 + now.minute
    return (7 * 60 + 25) <= mins < (9 * 60 + 55)


def _http_get_json(url: str, timeout_s: float = 2.0) -> tuple[bool, int, dict[str, Any], float]:
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            data = json.loads(raw) if raw.strip() else {}
            return True, int(resp.status), data, lat_ms
    except Exception as exc:
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return False, 0, {"error": str(exc)}, lat_ms


def sample_live_nvidia_smi() -> list[dict[str, Any]]:
    """Read-only `nvidia-smi` probe returning structured per-GPU telemetry."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,temperature.gpu,power.draw,power.limit,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, text=True, timeout=3.0, stderr=subprocess.DEVNULL)
    except Exception:
        return []
    gpus: list[dict[str, Any]] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 8:
            continue
        try:
            gpus.append(
                {
                    "gpu_index": int(parts[0]),
                    "name": parts[1],
                    "temp_c": float(parts[2]),
                    "power_w": float(parts[3]),
                    "power_limit_w": float(parts[4]),
                    "vram_used_mb": float(parts[5]),
                    "vram_total_mb": float(parts[6]),
                    "util_pct": float(parts[7]),
                }
            )
        except ValueError:
            continue
    return gpus


# ---------------------------------------------------------------------------
# #144 SubagentContextIsolator
# ---------------------------------------------------------------------------


@dataclass
class IsolatedSubagentBrief:
    brief_text: str
    original_est_tokens: int
    brief_est_tokens: int
    max_token_budget: int
    within_2k_budget: bool
    reduction_pct: float
    stripped_bloat_items: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SubagentContextIsolator:
    """#144: Strips parent bloat into a crisp <2K-token brief for read-only subagents."""

    _BLOAT_BLOCK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
        ("base64_blob", re.compile(r"[A-Za-z0-9+/]{160,}={0,2}")),
        ("raw_tool_stdout", re.compile(r"<tool_output>.*?</tool_output>", re.DOTALL)),
        ("verbose_diff_dump", re.compile(r"```diff\n.{400,}?```", re.DOTALL)),
        ("stack_trace", re.compile(r"Traceback \(most recent call last\):(?:\n.*?){4,}\n\w+Error:.*")),
        ("system_preamble", re.compile(r"<system-reminder>.*?</system-reminder>", re.DOTALL)),
    )

    def __init__(self, max_tokens: int = 1800) -> None:
        if max_tokens >= 2000:
            raise ValueError("SubagentContextIsolator max_tokens must stay strictly < 2000")
        self.max_tokens = max_tokens

    def isolate(
        self,
        parent_messages: Sequence[dict[str, Any]] | str,
        objective: str,
        target_files: Sequence[str] = (),
        constraints: Sequence[str] = (),
    ) -> IsolatedSubagentBrief:
        if isinstance(parent_messages, str):
            raw_parent = parent_messages
        else:
            raw_parent = "\n".join(
                f"[{m.get('role', 'msg')}] {m.get('content', '')}" for m in parent_messages
            )

        orig_tokens = _estimate_tokens(raw_parent)
        stripped_names: list[str] = []
        cleaned = _scrub_secrets(raw_parent)

        for label, pat in self._BLOAT_BLOCK_PATTERNS:
            if pat.search(cleaned):
                stripped_names.append(label)
                cleaned = pat.sub(f"[omitted:{label}]", cleaned)

        # Deduplicate lines and retain compact high-signal excerpts
        seen_lines: set[str] = set()
        signal_lines: list[str] = []
        for ln in cleaned.splitlines():
            s = ln.strip()
            if not s or len(s) > 280 or s in seen_lines:
                continue
            if s.startswith("[omitted:"):
                continue
            seen_lines.add(s)
            signal_lines.append(s)

        sections = [
            "## Subagent Read-Only Brief",
            f"Objective: {_scrub_secrets(objective).strip()}",
        ]
        if target_files:
            sections.append("Target Files:\n" + "\n".join(f"- {f}" for f in target_files[:12]))
        if constraints:
            sections.append("Constraints:\n" + "\n".join(f"- {c}" for c in constraints[:8]))

        header_text = "\n\n".join(sections)
        remaining_chars = max(0, (self.max_tokens * 4) - len(header_text) - 80)
        context_excerpt = "\n".join(signal_lines)
        if len(context_excerpt) > remaining_chars:
            stripped_names.append("tail_truncation")
            context_excerpt = context_excerpt[: max(0, remaining_chars - 24)].rstrip() + "\n...[truncated]"

        brief = f"{header_text}\n\nKey Context:\n{context_excerpt}".strip()
        # Hard cap safeguard strictly < 2000 tokens
        hard_char_cap = self.max_tokens * 4
        if len(brief) > hard_char_cap:
            brief = brief[: hard_char_cap - 15].rstrip() + "\n...[capped]"

        brief_tokens = _estimate_tokens(brief)
        red_pct = (
            round((1.0 - brief_tokens / float(max(orig_tokens, 1))) * 100.0, 2)
            if orig_tokens > 0
            else 0.0
        )
        return IsolatedSubagentBrief(
            brief_text=brief,
            original_est_tokens=orig_tokens,
            brief_est_tokens=brief_tokens,
            max_token_budget=self.max_tokens,
            within_2k_budget=brief_tokens < 2000,
            reduction_pct=max(0.0, red_pct),
            stripped_bloat_items=sorted(set(stripped_names)),
        )


# ---------------------------------------------------------------------------
# #145 CrossClientPrefixNormalizer
# ---------------------------------------------------------------------------


@dataclass
class NormalizedPrefixResult:
    canonical_prefix: str
    prefix_sha256: str
    client_detected: str
    stripped_volatile_fields: list[str]
    est_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CrossClientPrefixNormalizer:
    """#145: Normalizes Claude Code / MiCode / OMP system + repo-map prefixes to identical SHA-256."""

    _CLIENT_HEADERS: tuple[tuple[str, re.Pattern[str]], ...] = (
        ("claude_code", re.compile(r"(?im)^\s*(?:You are Claude Code|Claude Code CLI|Anthropic Claude Code)[^\n]*\n?")),
        ("micode", re.compile(r"(?im)^\s*(?:You are MiCode|MiCode Agent|MiCode IDE)[^\n]*\n?")),
        ("omp", re.compile(r"(?im)^\s*(?:You are OMP|Oh-My-Pi|OMP Multi-Agent|OpenHands)[^\n]*\n?")),
    )

    _VOLATILE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
        ("iso_timestamp", re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b")),
        ("date_line", re.compile(r"(?im)^\s*(?:Current date|Today's date|Date|Timestamp)\s*[:=].*$")),
        ("session_id", re.compile(r"(?im)^\s*(?:Session(?:\s*ID)?|Request(?:\s*ID)?|Client(?:\s*Version)?|Trace(?:\s*ID)?)\s*[:=].*$")),
        ("uuid", re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")),
        ("client_tag", re.compile(r"(?im)^\s*(?:Client|Harness|Agent-Name|Editor)\s*[:=].*$")),
    )

    def normalize(
        self,
        system_prompt: str,
        repo_map: Sequence[str] | str | None = None,
        client_kind: str = "auto",
    ) -> NormalizedPrefixResult:
        text = system_prompt.replace("\r\n", "\n").replace("\r", "\n")
        detected = client_kind
        stripped: list[str] = []

        for cname, pat in self._CLIENT_HEADERS:
            if pat.search(text):
                if detected == "auto":
                    detected = cname
                text = pat.sub("", text)
                stripped.append(f"client_header:{cname}")

        if detected == "auto":
            detected = "generic"

        for field_name, pat in self._VOLATILE_PATTERNS:
            if pat.search(text):
                text = pat.sub("", text)
                stripped.append(field_name)

        # Normalize whitespace & collapse duplicate blank lines
        clean_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        canonical_sys = "\n".join(clean_lines)

        # Canonicalize repo map (strip leading ./, normalize slashes, sort lexicographically)
        repo_entries: list[str] = []
        if isinstance(repo_map, str):
            raw_entries = [e.strip() for e in repo_map.replace("\r\n", "\n").splitlines() if e.strip()]
        elif repo_map is not None:
            raw_entries = [str(e).strip() for e in repo_map if str(e).strip()]
        else:
            raw_entries = []

        for entry in raw_entries:
            norm = entry.replace("\\", "/")
            norm = re.sub(r"^(?:[-*]\s*)", "", norm)
            norm = re.sub(r"^\./", "", norm)
            repo_entries.append(norm)
        repo_entries = sorted(set(repo_entries))

        canonical = "AXON_CANONICAL_PREFIX_V1\n[SYSTEM]\n" + canonical_sys
        if repo_entries:
            canonical += "\n[REPO_MAP]\n" + "\n".join(repo_entries)

        return NormalizedPrefixResult(
            canonical_prefix=canonical,
            prefix_sha256=_sha256_text(canonical),
            client_detected=detected,
            stripped_volatile_fields=sorted(set(stripped)),
            est_tokens=_estimate_tokens(canonical),
        )


# ---------------------------------------------------------------------------
# #146 DifferentialGitDiffSummarizer
# ---------------------------------------------------------------------------


@dataclass
class CompactDiffSummary:
    stat_block: str
    compact_hunks: str
    combined_summary: str
    files_changed: int
    insertions: int
    deletions: int
    original_chars: int
    compact_chars: int
    compression_ratio_x: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DifferentialGitDiffSummarizer:
    """#146: Compacts verbose unified `git diff` into `--stat` + minimal `-U1` hunks."""

    def __init__(self, context_lines: int = 1, max_hunk_lines: int = 120) -> None:
        self.context_lines = max(0, context_lines)
        self.max_hunk_lines = max_hunk_lines

    def summarize(self, diff_text: str) -> CompactDiffSummary:
        orig_chars = len(diff_text)
        lines = diff_text.splitlines()

        file_sections: list[tuple[str, list[str]]] = []
        cur_file: str | None = None
        cur_lines: list[str] = []

        for ln in lines:
            if ln.startswith("diff --git "):
                if cur_file is not None:
                    file_sections.append((cur_file, cur_lines))
                m = re.search(r" b/(.+)$", ln)
                cur_file = m.group(1) if m else ln.split()[-1]
                cur_lines = [ln]
            else:
                if cur_file is None and ln.startswith("+++ b/"):
                    cur_file = ln[6:].strip()
                cur_lines.append(ln)
        if cur_file is not None:
            file_sections.append((cur_file, cur_lines))

        stat_rows: list[str] = []
        hunk_out: list[str] = []
        total_ins = 0
        total_del = 0

        for fname, flines in file_sections:
            ins = sum(1 for l in flines if l.startswith("+") and not l.startswith("+++"))
            dels = sum(1 for l in flines if l.startswith("-") and not l.startswith("---"))
            total_ins += ins
            total_del += dels
            stat_rows.append(f" {fname} | +{ins} -{dels}")

            # Extract hunks and trim context to +/- context_lines around +/- edits
            hunk_out.append(f"--- {fname}")
            hunk_body: list[str] = []
            hunk_header = ""

            def _flush_hunk(header: str, body: list[str]) -> None:
                if not body:
                    return
                changed_idxs = [
                    i
                    for i, b in enumerate(body)
                    if (b.startswith("+") or b.startswith("-"))
                ]
                if not changed_idxs:
                    return
                keep = [False] * len(body)
                for idx in changed_idxs:
                    lo = max(0, idx - self.context_lines)
                    hi = min(len(body), idx + self.context_lines + 1)
                    for k in range(lo, hi):
                        keep[k] = True
                hunk_out.append(header)
                emitted = 0
                prev_kept = True
                for i, b in enumerate(body):
                    if keep[i]:
                        if not prev_kept:
                            hunk_out.append(" ...")
                        hunk_out.append(b)
                        emitted += 1
                        if emitted >= self.max_hunk_lines:
                            hunk_out.append(" ...[hunk capped]")
                            break
                        prev_kept = True
                    else:
                        prev_kept = False

            for l in flines:
                if l.startswith("@@ "):
                    _flush_hunk(hunk_header, hunk_body)
                    hunk_header = l
                    hunk_body = []
                elif hunk_header and (l.startswith(" ") or l.startswith("+") or l.startswith("-")):
                    hunk_body.append(l)
            _flush_hunk(hunk_header, hunk_body)

        stat_block = "\n".join(stat_rows)
        compact_hunks = "\n".join(hunk_out)
        combined = f"[DIFF --STAT] ({len(file_sections)} files, +{total_ins}/-{total_del})\n{stat_block}\n\n[MINIMAL -U{self.context_lines} HUNKS]\n{compact_hunks}".strip()
        comp_chars = len(combined)
        ratio = round(orig_chars / float(max(comp_chars, 1)), 2)

        return CompactDiffSummary(
            stat_block=stat_block,
            compact_hunks=compact_hunks,
            combined_summary=combined,
            files_changed=len(file_sections),
            insertions=total_ins,
            deletions=total_del,
            original_chars=orig_chars,
            compact_chars=comp_chars,
            compression_ratio_x=ratio,
        )


# ---------------------------------------------------------------------------
# #151 TailscaleMeshPeerRegistry
# ---------------------------------------------------------------------------


@dataclass
class TailscaleMeshPeer:
    alias: str
    hostname: str
    tailscale_ip: str
    online: bool
    direct_wireguard: bool
    cur_addr: str
    relay: str
    direct_service_urls: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TailscaleMeshPeerRegistry:
    """#151: Discovers live direct WireGuard peers via `tailscale status --json`."""

    KNOWN_FLEET_IPS: dict[str, tuple[str, dict[str, int]]] = {
        "100.119.214.115": ("megapc-wsl", {"vllm_5090": 11435, "ollama": 11434}),
        "100.108.15.122": ("evo", {"cere_or_judge": 18400, "weightlab_remote": 18495}),
        "100.81.228.80": ("megapc", {"ollama_win": 11434}),
    }

    def __init__(
        self,
        status_cmd_fn: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self._status_cmd_fn = status_cmd_fn or self._default_tailscale_status

    @staticmethod
    def _default_tailscale_status() -> dict[str, Any]:
        out = subprocess.check_output(
            ["tailscale", "status", "--json"],
            text=True,
            timeout=4.0,
            stderr=subprocess.DEVNULL,
        )
        return json.loads(out)

    def discover_peers(self) -> dict[str, Any]:
        raw = self._status_cmd_fn()
        self_node = raw.get("Self") or {}
        self_ips = self_node.get("TailscaleIPs") or []
        self_ipv4 = next((ip for ip in self_ips if "." in ip), "")

        peers: list[TailscaleMeshPeer] = []
        fleet_by_alias: dict[str, TailscaleMeshPeer] = {}

        for peer_info in (raw.get("Peer") or {}).values():
            ips = peer_info.get("TailscaleIPs") or []
            ipv4 = next((ip for ip in ips if "." in ip), "")
            if not ipv4:
                continue
            hostname = str(peer_info.get("HostName") or "")
            online = bool(peer_info.get("Online", False))
            cur_addr = str(peer_info.get("CurAddr") or "")
            relay = str(peer_info.get("Relay") or "")
            direct = bool(cur_addr)

            if ipv4 in self.KNOWN_FLEET_IPS:
                alias, ports = self.KNOWN_FLEET_IPS[ipv4]
                urls = {svc: f"http://{ipv4}:{port}" for svc, port in ports.items()}
            else:
                alias = hostname.lower() or ipv4
                urls = {}

            peer_obj = TailscaleMeshPeer(
                alias=alias,
                hostname=hostname,
                tailscale_ip=ipv4,
                online=online,
                direct_wireguard=direct,
                cur_addr=cur_addr,
                relay=relay,
                direct_service_urls=urls,
            )
            peers.append(peer_obj)
            if ipv4 in self.KNOWN_FLEET_IPS:
                fleet_by_alias[alias] = peer_obj

        return {
            "self_hostname": self_node.get("HostName", ""),
            "self_tailscale_ip": self_ipv4,
            "total_peers": len(peers),
            "online_peers": sum(1 for p in peers if p.online),
            "direct_wireguard_peers": sum(1 for p in peers if p.online and p.direct_wireguard),
            "fleet_peers": {k: v.to_dict() for k, v in fleet_by_alias.items()},
            "autossh_replaced": bool(
                "megapc-wsl" in fleet_by_alias
                and fleet_by_alias["megapc-wsl"].online
                and "evo" in fleet_by_alias
                and fleet_by_alias["evo"].online
            ),
        }


# ---------------------------------------------------------------------------
# #152 NvmlUdpHeartbeat + #153 KvPrefixAwareFleetScorer
# ---------------------------------------------------------------------------


@dataclass
class NodeHeartbeatPacket:
    node_id: str
    gpu_index: int
    temp_c: float
    power_w: float
    vram_used_mb: float
    vram_total_mb: float
    util_pct: float
    queue_depth: int
    max_queue: int
    tok_s: float
    prefix_hashes: list[str]
    ts_unix_ms: int
    healthy: bool = True

    def encode_datagram(self) -> bytes:
        payload = {
            "s": "axon.hb/1",
            "n": self.node_id,
            "g": self.gpu_index,
            "t": round(self.temp_c, 1),
            "p": round(self.power_w, 1),
            "vu": round(self.vram_used_mb, 1),
            "vt": round(self.vram_total_mb, 1),
            "u": round(self.util_pct, 1),
            "q": self.queue_depth,
            "mq": self.max_queue,
            "ts": round(self.tok_s, 1),
            "ph": self.prefix_hashes[:8],
            "ms": self.ts_unix_ms,
            "ok": self.healthy,
        }
        return json.dumps(payload, separators=(",", ":")).encode("utf-8")

    @classmethod
    def decode_datagram(cls, raw: bytes) -> "NodeHeartbeatPacket":
        d = json.loads(raw.decode("utf-8"))
        if d.get("s") != "axon.hb/1":
            raise ValueError(f"Unknown heartbeat schema: {d.get('s')!r}")
        return cls(
            node_id=str(d["n"]),
            gpu_index=int(d["g"]),
            temp_c=float(d["t"]),
            power_w=float(d["p"]),
            vram_used_mb=float(d["vu"]),
            vram_total_mb=float(d["vt"]),
            util_pct=float(d["u"]),
            queue_depth=int(d["q"]),
            max_queue=int(d["mq"]),
            tok_s=float(d["ts"]),
            prefix_hashes=list(d.get("ph") or []),
            ts_unix_ms=int(d["ms"]),
            healthy=bool(d.get("ok", True)),
        )


class NvmlUdpHeartbeat:
    """#152: Lightweight <512B UDP heartbeat emitter/receiver for GPU fleet state."""

    def __init__(self, ttl_s: float = 5.0) -> None:
        self.ttl_s = ttl_s
        self.registry: dict[str, NodeHeartbeatPacket] = {}

    def ingest_datagram(self, raw: bytes) -> NodeHeartbeatPacket:
        pkt = NodeHeartbeatPacket.decode_datagram(raw)
        self.registry[f"{pkt.node_id}:gpu{pkt.gpu_index}"] = pkt
        return pkt

    def send_udp(self, pkt: NodeHeartbeatPacket, host: str, port: int) -> int:
        data = pkt.encode_datagram()
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            return sock.sendto(data, (host, port))

    def active_nodes(self, now_ms: int | None = None) -> list[NodeHeartbeatPacket]:
        now = int(time.time() * 1000) if now_ms is None else now_ms
        cutoff = now - int(self.ttl_s * 1000)
        return [p for p in self.registry.values() if p.ts_unix_ms >= cutoff and p.healthy]


@dataclass
class FleetNodeScore:
    node_key: str
    score: float
    prefix_hit: float
    queue_free: float
    tok_s_norm: float
    temp_c: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class KvPrefixAwareFleetScorer:
    """#153: `score = 0.6*prefix_hit + 0.3*queue_free + 0.1*tok_s` router scorer."""

    def __init__(
        self,
        w_prefix: float = 0.6,
        w_queue: float = 0.3,
        w_toks: float = 0.1,
        max_temp_c: float = 84.0,
    ) -> None:
        self.w_prefix = w_prefix
        self.w_queue = w_queue
        self.w_toks = w_toks
        self.max_temp_c = max_temp_c

    def score_nodes(
        self,
        nodes: Sequence[NodeHeartbeatPacket],
        request_prefix_hash: str,
        partial_prefix_hits: dict[str, float] | None = None,
    ) -> list[FleetNodeScore]:
        eligible = [n for n in nodes if n.healthy and n.temp_c < self.max_temp_c]
        if not eligible:
            return []
        max_tok_s = max((n.tok_s for n in eligible), default=1.0)
        max_tok_s = max(max_tok_s, 1e-6)
        partial = partial_prefix_hits or {}

        scored: list[FleetNodeScore] = []
        for n in eligible:
            key = f"{n.node_id}:gpu{n.gpu_index}"
            if request_prefix_hash in n.prefix_hashes:
                prefix_hit = 1.0
            else:
                prefix_hit = min(1.0, max(0.0, float(partial.get(key, 0.0))))
            queue_free = max(0.0, min(1.0, 1.0 - (n.queue_depth / float(max(n.max_queue, 1)))))
            tok_s_norm = max(0.0, min(1.0, n.tok_s / max_tok_s))
            total = (
                self.w_prefix * prefix_hit
                + self.w_queue * queue_free
                + self.w_toks * tok_s_norm
            )
            scored.append(
                FleetNodeScore(
                    node_key=key,
                    score=round(total, 6),
                    prefix_hit=round(prefix_hit, 4),
                    queue_free=round(queue_free, 4),
                    tok_s_norm=round(tok_s_norm, 4),
                    temp_c=n.temp_c,
                )
            )
        scored.sort(key=lambda s: -s.score)
        return scored


# ---------------------------------------------------------------------------
# #154 CrossHostSpecPipeline
# ---------------------------------------------------------------------------


class CrossHostSpecPipeline:
    """#154: Cross-host speculative decoding pipeline planner (drafter -> verifier over WireGuard)."""

    @staticmethod
    def expected_accepted_tokens(alpha: float, gamma: int) -> float:
        alpha = min(max(alpha, 0.0), 0.999)
        if gamma <= 0:
            return 1.0
        return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)

    def plan(
        self,
        drafter_node: str,
        verifier_node: str,
        draft_tok_ms: float,
        verify_step_ms: float,
        acceptance_rate: float,
        tailscale_rtt_ms: float,
        candidate_gammas: Sequence[int] = (2, 3, 4, 5, 6, 8),
        min_speedup: float = 1.05,
    ) -> dict[str, Any]:
        baseline_tok_s = 1000.0 / max(verify_step_ms, 0.1)
        best: dict[str, Any] | None = None
        for g in candidate_gammas:
            exp_toks = self.expected_accepted_tokens(acceptance_rate, g)
            step_ms = g * draft_tok_ms + tailscale_rtt_ms + verify_step_ms
            eff_tok_s = (exp_toks * 1000.0) / max(step_ms, 0.1)
            speedup = eff_tok_s / baseline_tok_s
            cand = {
                "gamma": g,
                "expected_tokens_per_step": round(exp_toks, 3),
                "step_latency_ms": round(step_ms, 2),
                "effective_tok_s": round(eff_tok_s, 2),
                "speedup_x": round(speedup, 3),
            }
            if best is None or cand["speedup_x"] > best["speedup_x"]:
                best = cand

        assert best is not None
        enabled = bool(best["speedup_x"] >= min_speedup)
        return {
            "drafter_node": drafter_node,
            "verifier_node": verifier_node,
            "tailscale_rtt_ms": tailscale_rtt_ms,
            "baseline_verifier_tok_s": round(baseline_tok_s, 2),
            "spec_enabled": enabled,
            "recommended_gamma": best["gamma"] if enabled else 0,
            "best_candidate": best,
            "reason": "speedup_above_threshold" if enabled else "rtt_overhead_exceeds_gain",
        }


# ---------------------------------------------------------------------------
# #155 ZstdArtifactSyncPlanner
# ---------------------------------------------------------------------------


class ZstdArtifactSyncPlanner:
    """#155: Delta Zstd checkpoint/LoRA sync planner across Tailscale mesh peers."""

    def __init__(self, level: int = 6) -> None:
        self.level = level

    def compress_bytes(self, data: bytes) -> tuple[bytes, str]:
        if _HAS_ZSTD:
            cctx = _zstd.ZstdCompressor(level=self.level)
            return cctx.compress(data), "zstd"
        return zlib.compress(data, level=min(self.level, 9)), "zlib"

    def decompress_bytes(self, data: bytes, codec: str = "zstd") -> bytes:
        if codec == "zstd" and _HAS_ZSTD:
            dctx = _zstd.ZstdDecompressor()
            return dctx.decompress(data)
        return zlib.decompress(data)

    def plan_sync(
        self,
        local_manifest: dict[str, tuple[str, int]],
        remote_manifest: dict[str, tuple[str, int]],
        target_peer_ip: str,
        target_dir: str,
        est_compression_ratio: float = 2.4,
        link_mbps: float = 800.0,
    ) -> dict[str, Any]:
        """Compare `{rel_path: (sha256, nbytes)}` manifests and plan minimal Zstd delta sync."""
        changed: list[str] = []
        skipped: list[str] = []
        raw_bytes = 0
        for path, (sha, sz) in sorted(local_manifest.items()):
            rem = remote_manifest.get(path)
            if rem is not None and rem[0] == sha:
                skipped.append(path)
            else:
                changed.append(path)
                raw_bytes += sz
        est_wire_bytes = int(math.ceil(raw_bytes / max(est_compression_ratio, 1.0)))
        est_transfer_s = round((est_wire_bytes * 8.0) / (link_mbps * 1e6), 4)
        cmd = (
            f"tar -cf - {' '.join(changed)} | zstd -{self.level} -T0 "
            f"| ssh {target_peer_ip} 'zstd -d | tar -xf - -C {target_dir}'"
            if changed
            else "# no-op: remote manifest already matches local SHA-256"
        )
        return {
            "codec": "zstd" if _HAS_ZSTD else "zlib",
            "compression_level": self.level,
            "changed_files": changed,
            "skipped_unchanged_files": skipped,
            "raw_delta_bytes": raw_bytes,
            "est_wire_bytes": est_wire_bytes,
            "est_transfer_s": est_transfer_s,
            "dry_run_command": cmd,
        }


# ---------------------------------------------------------------------------
# #156 DynamicPowerCapGovernor
# ---------------------------------------------------------------------------


class DynamicPowerCapGovernor:
    """#156: Dynamic 225W <-> 325W GPU power cap policy with thermal hysteresis (dry-run default)."""

    def __init__(
        self,
        min_watts: int = 225,
        mid_watts: int = 275,
        max_watts: int = 325,
        dry_run: bool = True,
    ) -> None:
        self.min_watts = min_watts
        self.mid_watts = mid_watts
        self.max_watts = max_watts
        self.dry_run = dry_run

    def recommend(
        self,
        gpu_index: int,
        util_pct: float,
        queue_depth: int,
        temp_c: float,
        current_limit_w: float,
        idle_seconds: float = 0.0,
    ) -> dict[str, Any]:
        if temp_c >= 78.0:
            target = self.min_watts
            mode = "THERMAL_ECO_CAP"
        elif queue_depth > 0 or (util_pct >= 40.0 and temp_c < 74.0):
            target = self.max_watts
            mode = "INTERACTIVE_BURST"
        elif util_pct >= 15.0 or (74.0 <= temp_c < 78.0):
            target = self.mid_watts
            mode = "BALANCED_STEADY"
        elif idle_seconds >= 60.0 or (util_pct < 15.0 and queue_depth == 0):
            target = self.min_watts
            mode = "IDLE_ECO_SAVINGS"
        else:
            target = int(round(current_limit_w))
            mode = "HOLD"

        delta_w = target - int(round(current_limit_w))
        cmd = f"nvidia-smi -i {gpu_index} -pl {target}"
        return {
            "gpu_index": gpu_index,
            "mode": mode,
            "current_limit_w": int(round(current_limit_w)),
            "target_limit_w": target,
            "delta_w": delta_w,
            "command": cmd,
            "dry_run": self.dry_run,
            "applied": False,
        }


# ---------------------------------------------------------------------------
# #157 CudaMps5090Profile
# ---------------------------------------------------------------------------


class CudaMps5090Profile:
    """#157: Safe CUDA MPS partitioning for RTX 5090 (32 GB) co-hosting Whisper/Chatterbox + vLLM."""

    TOTAL_VRAM_GB = 32.0

    def build_profile(
        self,
        audio_reserved_vram_gb: float = 5.5,
        audio_sm_pct: int = 25,
        cuda_overhead_gb: float = 1.5,
    ) -> dict[str, Any]:
        if audio_reserved_vram_gb < 5.0:
            raise ValueError("audio_reserved_vram_gb must be >= 5.0 GB for Whisper+Chatterbox safety")
        if audio_sm_pct < 20 or audio_sm_pct > 50:
            raise ValueError("audio_sm_pct must be in [20, 50]")
        llm_vram_gb = round(self.TOTAL_VRAM_GB - audio_reserved_vram_gb - cuda_overhead_gb, 2)
        llm_sm_pct = 100 - audio_sm_pct
        return {
            "gpu_model": "RTX 5090 (32 GB)",
            "mps_pipe_directory": "/tmp/nvidia-mps-5090",
            "mps_log_directory": "/var/log/nvidia-mps-5090",
            "audio_partition": {
                "services": ["whisper", "chatterbox"],
                "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": str(audio_sm_pct),
                "CUDA_MPS_PINNED_DEVICE_MEM_LIMIT": f"0={int(audio_reserved_vram_gb * 1024)}M",
                "reserved_vram_gb": audio_reserved_vram_gb,
            },
            "llm_partition": {
                "services": ["vllm_fp8", "cere_drafter"],
                "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": str(llm_sm_pct),
                "CUDA_MPS_PINNED_DEVICE_MEM_LIMIT": f"0={int(llm_vram_gb * 1024)}M",
                "budget_vram_gb": llm_vram_gb,
            },
            "total_allocated_vram_gb": round(audio_reserved_vram_gb + llm_vram_gb, 2),
            "headroom_gb": cuda_overhead_gb,
            "audio_sla_protected": True,
        }


# ---------------------------------------------------------------------------
# #158 PrefillDecodeDisaggregator
# ---------------------------------------------------------------------------


class PrefillDecodeDisaggregator:
    """#158: GPU 0 (prefill) <-> GPU 1 (decode) disaggregation planner & KV transfer model."""

    def plan_request(
        self,
        prompt_tokens: int,
        expected_output_tokens: int,
        kv_bytes_per_token: int = 131072,  # ~128 KB/tok for 32-layer GQA FP16
        pcie_bw_gb_s: float = 48.0,  # PCIe Gen5 x16 effective unidirectional
        gpu0_prefill_tok_s: float = 18000.0,
        gpu1_decode_tok_s: float = 110.0,
        gpu1_prod_protected: bool = True,
    ) -> dict[str, Any]:
        kv_bytes = prompt_tokens * kv_bytes_per_token
        kv_mb = kv_bytes / (1024.0 * 1024.0)
        kv_transfer_ms = (kv_bytes / (pcie_bw_gb_s * 1e9)) * 1000.0
        prefill_ms = (prompt_tokens / max(gpu0_prefill_tok_s, 1.0)) * 1000.0
        decode_ms = (expected_output_tokens / max(gpu1_decode_tok_s, 1.0)) * 1000.0
        # Colocated interference penalty: long prefill stalls concurrent decode streams
        disaggregate = bool(prompt_tokens >= 2048 and kv_transfer_ms < prefill_ms * 0.6)
        return {
            "prompt_tokens": prompt_tokens,
            "expected_output_tokens": expected_output_tokens,
            "route_mode": "DISAGGREGATED_GPU0_PREFILL_TO_GPU1_DECODE" if disaggregate else "COLOCATED",
            "prefill_gpu": 0,
            "decode_gpu": 1,
            "gpu1_prod_port_18307_untouched": gpu1_prod_protected,
            "kv_cache_mb": round(kv_mb, 2),
            "est_prefill_ms": round(prefill_ms, 2),
            "est_kv_transfer_ms": round(kv_transfer_ms, 2),
            "est_ttft_ms": round(prefill_ms + (kv_transfer_ms if disaggregate else 0.0), 2),
            "est_decode_ms": round(decode_ms, 2),
        }


# ---------------------------------------------------------------------------
# #159 IdleOpportunisticTrainScheduler
# ---------------------------------------------------------------------------


class IdleOpportunisticTrainScheduler:
    """#159: Schedules background WeightLab training strictly during idle GPU gaps."""

    def __init__(
        self,
        min_idle_s: float = 45.0,
        max_util_pct: float = 15.0,
        max_temp_c: float = 72.0,
    ) -> None:
        self.min_idle_s = min_idle_s
        self.max_util_pct = max_util_pct
        self.max_temp_c = max_temp_c

    def decide(
        self,
        gpu_util_pct: float,
        gpu_temp_c: float,
        seconds_since_last_interactive: float,
        pending_train_jobs: int,
        target_host: str = "gpumaster",
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        if target_host == "evo" and is_evo_blackout_utc(now_utc):
            return {"action": "DEFER", "reason": "evo_blackout_0725Z_0955Z"}
        if pending_train_jobs <= 0:
            return {"action": "IDLE", "reason": "no_pending_jobs"}
        if seconds_since_last_interactive < self.min_idle_s:
            return {
                "action": "PREEMPT_OR_WAIT",
                "reason": "interactive_traffic_recent",
                "wait_s": round(self.min_idle_s - seconds_since_last_interactive, 1),
            }
        if gpu_util_pct > self.max_util_pct:
            return {"action": "WAIT", "reason": f"gpu_busy_util_{gpu_util_pct:.1f}pct"}
        if gpu_temp_c >= self.max_temp_c:
            return {"action": "WAIT", "reason": f"thermal_headroom_low_{gpu_temp_c:.1f}C"}
        return {
            "action": "LAUNCH_BACKGROUND_TRAIN",
            "reason": "idle_window_open",
            "target_host": target_host,
            "max_slice_s": 300,
            "preemptible": True,
        }


# ---------------------------------------------------------------------------
# #160 GcpSpotPriceArbitrageur
# ---------------------------------------------------------------------------


@dataclass
class SpotGpuOffer:
    provider: str
    zone: str
    gpu_type: str
    hourly_usd: float
    tok_s: float
    preemption_prob_hr: float = 0.05


class GcpSpotPriceArbitrageur:
    """#160: Arbitrages local electricity cost vs GCP Spot GPU $/M-tokens."""

    def __init__(
        self,
        local_kwh_usd: float = 0.14,
        local_power_w: float = 325.0,
        local_tok_s: float = 120.0,
        checkpoint_restart_overhead_min: float = 3.0,
    ) -> None:
        self.local_kwh_usd = local_kwh_usd
        self.local_power_w = local_power_w
        self.local_tok_s = local_tok_s
        self.checkpoint_restart_overhead_min = checkpoint_restart_overhead_min

    def evaluate(
        self,
        backlog_tokens: int,
        local_queue_wait_min: float,
        sla_deadline_min: float,
        offers: Sequence[SpotGpuOffer],
    ) -> dict[str, Any]:
        local_hourly_usd = (self.local_power_w / 1000.0) * self.local_kwh_usd
        local_cost_per_mtok = (local_hourly_usd / (self.local_tok_s * 3600.0)) * 1e6
        local_job_min = (backlog_tokens / max(self.local_tok_s, 1.0)) / 60.0
        local_total_min = local_queue_wait_min + local_job_min

        ranked_offers: list[dict[str, Any]] = []
        for off in offers:
            # Effective throughput discounted by preemption + checkpoint reload penalty
            eff_factor = max(
                0.2,
                1.0 - off.preemption_prob_hr * (self.checkpoint_restart_overhead_min / 60.0),
            )
            eff_tok_s = off.tok_s * eff_factor
            cost_per_mtok = (off.hourly_usd / (eff_tok_s * 3600.0)) * 1e6
            job_min = (backlog_tokens / max(eff_tok_s, 1.0)) / 60.0
            ranked_offers.append(
                {
                    "provider": off.provider,
                    "zone": off.zone,
                    "gpu_type": off.gpu_type,
                    "hourly_usd": off.hourly_usd,
                    "eff_tok_s": round(eff_tok_s, 1),
                    "cost_per_mtok_usd": round(cost_per_mtok, 4),
                    "est_job_min": round(job_min, 2),
                }
            )
        ranked_offers.sort(key=lambda r: r["cost_per_mtok_usd"])

        if local_total_min <= sla_deadline_min:
            decision = "LOCAL_GPU"
            chosen = {"provider": "local", "cost_per_mtok_usd": round(local_cost_per_mtok, 4)}
        elif ranked_offers:
            decision = "GCP_SPOT_BURST"
            chosen = ranked_offers[0]
        else:
            decision = "DEFER_OFFPEAK"
            chosen = {"provider": "local_deferred", "cost_per_mtok_usd": round(local_cost_per_mtok, 4)}

        return {
            "decision": decision,
            "local_hourly_electricity_usd": round(local_hourly_usd, 4),
            "local_cost_per_mtok_usd": round(local_cost_per_mtok, 4),
            "local_est_total_min": round(local_total_min, 2),
            "sla_deadline_min": sla_deadline_min,
            "chosen": chosen,
            "ranked_spot_offers": ranked_offers,
        }


# ---------------------------------------------------------------------------
# #191 WaterfallFlamegraphRenderer
# ---------------------------------------------------------------------------


class WaterfallFlamegraphRenderer:
    """#191: Reads live `pipeline_spans.jsonl` and renders ASCII + JSON latency flamegraph."""

    def load_spans(
        self, spans_path: str | Path = DEFAULT_PIPELINE_SPANS_PATH, max_lines: int = 5000
    ) -> list[dict[str, Any]]:
        path = Path(spans_path)
        if not path.exists():
            return []
        spans: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    spans.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return spans[-max_lines:]

    def render(
        self,
        spans: Sequence[dict[str, Any]],
        trace_id: str | None = None,
        bar_width: int = 36,
    ) -> dict[str, Any]:
        if not spans:
            return {
                "total_spans": 0,
                "trace_id": trace_id,
                "ascii_flamegraph": "(no spans)",
                "stage_stats": {},
                "trace_spans": [],
            }

        by_trace: dict[str, list[dict[str, Any]]] = defaultdict(list)
        stage_durs: dict[str, list[float]] = defaultdict(list)
        for sp in spans:
            tid = str(sp.get("trace_id") or "unknown")
            by_trace[tid].append(sp)
            key = f"{sp.get('component', '?')}.{sp.get('stage', '?')}"
            stage_durs[key].append(float(sp.get("duration_ms") or 0.0))

        # Pick requested trace_id or the most recent multi-span trace
        if trace_id and trace_id in by_trace:
            chosen_tid = trace_id
        else:
            multi = [t for t, lst in by_trace.items() if len(lst) >= 2]
            chosen_tid = multi[-1] if multi else list(by_trace.keys())[-1]

        trace_spans = by_trace[chosen_tid]
        total_ms = sum(float(s.get("duration_ms") or 0.0) for s in trace_spans)
        total_ms_safe = max(total_ms, 0.001)

        ascii_lines = [
            f"Waterfall Flamegraph | trace={chosen_tid} | spans={len(trace_spans)} | total={total_ms:.2f}ms",
            "-" * (bar_width + 44),
        ]
        cursor_ms = 0.0
        structured_trace: list[dict[str, Any]] = []
        for s in trace_spans:
            dur = float(s.get("duration_ms") or 0.0)
            start_col = int((cursor_ms / total_ms_safe) * bar_width)
            span_cols = max(1, int(round((dur / total_ms_safe) * bar_width)))
            end_col = min(bar_width, start_col + span_cols)
            bar = "." * start_col + "#" * max(1, end_col - start_col) + "." * max(0, bar_width - end_col)
            label = f"{s.get('component', '?')}.{s.get('stage', '?')}"
            pct = (dur / total_ms_safe) * 100.0
            ascii_lines.append(f"[{bar}] {dur:7.2f}ms ({pct:5.1f}%) {label}")
            structured_trace.append(
                {
                    "label": label,
                    "offset_ms": round(cursor_ms, 3),
                    "duration_ms": round(dur, 3),
                    "pct_of_trace": round(pct, 2),
                    "status": s.get("status", "ok"),
                    "cache_hit": bool(s.get("cache_hit", False)),
                }
            )
            cursor_ms += dur

        stage_stats: dict[str, dict[str, float]] = {}
        for k, vals in sorted(stage_durs.items(), key=lambda kv: -sum(kv[1]))[:15]:
            vs = sorted(vals)
            stage_stats[k] = {
                "count": len(vs),
                "p50_ms": round(vs[len(vs) // 2], 3),
                "p95_ms": round(vs[min(len(vs) - 1, int(len(vs) * 0.95))], 3),
                "total_ms": round(sum(vs), 2),
            }

        return {
            "total_spans": len(spans),
            "unique_traces": len(by_trace),
            "trace_id": chosen_tid,
            "trace_total_ms": round(total_ms, 3),
            "trace_spans": structured_trace,
            "stage_stats": stage_stats,
            "ascii_flamegraph": "\n".join(ascii_lines),
        }


# ---------------------------------------------------------------------------
# #192 PerfRegressionBisector
# ---------------------------------------------------------------------------


@dataclass
class PerfSample:
    commit: str
    tok_s: float
    ttft_ms: float


class PerfRegressionBisector:
    """#192: Automated `git bisect` harness for >3% tok/s or TTFT regressions."""

    def __init__(self, regression_threshold_pct: float = 3.0) -> None:
        self.regression_threshold_pct = regression_threshold_pct

    def is_regressed(self, baseline: PerfSample, candidate: PerfSample) -> tuple[bool, dict[str, float]]:
        tok_s_drop_pct = ((baseline.tok_s - candidate.tok_s) / max(baseline.tok_s, 1e-6)) * 100.0
        ttft_inc_pct = ((candidate.ttft_ms - baseline.ttft_ms) / max(baseline.ttft_ms, 1e-6)) * 100.0
        regressed = bool(
            tok_s_drop_pct > self.regression_threshold_pct
            or ttft_inc_pct > self.regression_threshold_pct
        )
        return regressed, {
            "tok_s_drop_pct": round(tok_s_drop_pct, 2),
            "ttft_increase_pct": round(ttft_inc_pct, 2),
        }

    def bisect_commits(
        self,
        commits_oldest_to_newest: Sequence[str],
        eval_commit_fn: Callable[[str], PerfSample],
    ) -> dict[str, Any]:
        """Binary search commit history in O(log N) steps to isolate first regressed commit."""
        if len(commits_oldest_to_newest) < 2:
            raise ValueError("Need at least 2 commits (good..bad) to bisect")
        baseline = eval_commit_fn(commits_oldest_to_newest[0])
        lo = 0
        hi = len(commits_oldest_to_newest) - 1
        history: list[dict[str, Any]] = []

        bad_sample = eval_commit_fn(commits_oldest_to_newest[hi])
        bad_reg, bad_deltas = self.is_regressed(baseline, bad_sample)
        history.append({"commit": bad_sample.commit, "regressed": bad_reg, **bad_deltas})
        if not bad_reg:
            return {
                "culprit_commit": None,
                "steps": len(history),
                "baseline": asdict(baseline),
                "history": history,
            }

        while lo + 1 < hi:
            mid = (lo + hi) // 2
            samp = eval_commit_fn(commits_oldest_to_newest[mid])
            reg, deltas = self.is_regressed(baseline, samp)
            history.append({"commit": samp.commit, "regressed": reg, **deltas})
            if reg:
                hi = mid
            else:
                lo = mid

        return {
            "culprit_commit": commits_oldest_to_newest[hi],
            "last_good_commit": commits_oldest_to_newest[lo],
            "steps": len(history),
            "threshold_pct": self.regression_threshold_pct,
            "baseline": asdict(baseline),
            "history": history,
            "git_bisect_commands": [
                f"git bisect start {commits_oldest_to_newest[-1]} {commits_oldest_to_newest[0]}",
                f"git bisect run python3 bench_gate.py --threshold-pct {self.regression_threshold_pct}",
            ],
        }


# ---------------------------------------------------------------------------
# #193 FusenTopDashboard (--fusen-top)
# ---------------------------------------------------------------------------


class FusenTopDashboard:
    """#193: Live `--fusen-top` terminal dashboard (nvidia-smi + :18496 + :18495 + :18497)."""

    def __init__(
        self,
        fusen_stats_url: str = DEFAULT_FUSEN_STATS_URL,
        weightlab_healthz_url: str = DEFAULT_WEIGHTLAB_HEALTHZ_URL,
        venus_healthz_url: str = DEFAULT_VENUS_HEALTHZ_URL,
        gpu_sampler_fn: Callable[[], list[dict[str, Any]]] | None = None,
        http_get_fn: Callable[[str, float], tuple[bool, int, dict[str, Any], float]] | None = None,
    ) -> None:
        self.fusen_stats_url = fusen_stats_url
        self.weightlab_healthz_url = weightlab_healthz_url
        self.venus_healthz_url = venus_healthz_url
        self.gpu_sampler_fn = gpu_sampler_fn or sample_live_nvidia_smi
        self.http_get_fn = http_get_fn or _http_get_json

    def collect_snapshot(self) -> dict[str, Any]:
        gpus = self.gpu_sampler_fn()
        f_ok, f_code, f_data, f_ms = self.http_get_fn(self.fusen_stats_url, 2.0)
        w_ok, w_code, w_data, w_ms = self.http_get_fn(self.weightlab_healthz_url, 2.0)
        v_ok, v_code, v_data, v_ms = self.http_get_fn(self.venus_healthz_url, 2.0)
        return {
            "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "gpus": gpus,
            "fusen_router_18496": {"ok": f_ok, "status": f_code, "latency_ms": f_ms, "data": f_data},
            "weightlab_daemon_18495": {"ok": w_ok, "status": w_code, "latency_ms": w_ms, "data": w_data},
            "venus_bridge_18497": {"ok": v_ok, "status": v_code, "latency_ms": v_ms, "data": v_data},
        }

    def render_dashboard(self, snapshot: dict[str, Any] | None = None) -> str:
        snap = snapshot or self.collect_snapshot()
        lines = [
            "================================================================================",
            f" FUSEN-TOP LIVE DASHBOARD | {snap['ts_utc']}",
            "================================================================================",
            " [GPUs (nvidia-smi)]",
        ]
        if snap["gpus"]:
            for g in snap["gpus"]:
                vram_pct = (g["vram_used_mb"] / max(g["vram_total_mb"], 1.0)) * 100.0
                lines.append(
                    f"  GPU {g['gpu_index']} ({g['name'][:34]:34s}) | "
                    f"{g['temp_c']:4.0f}C | {g['power_w']:5.1f}/{g['power_limit_w']:.0f}W | "
                    f"VRAM {g['vram_used_mb']:.0f}/{g['vram_total_mb']:.0f}MiB ({vram_pct:4.1f}%) | "
                    f"Util {g['util_pct']:3.0f}%"
                )
        else:
            lines.append("  (no GPUs reported)")

        # :18496 Fusen Router
        f = snap["fusen_router_18496"]
        st = (f["data"].get("stats") or {}) if f["ok"] else {}
        lines.append(
            f" [:18496 Fusen Router]   {'UP' if f['ok'] else 'DOWN'} ({f['latency_ms']}ms) | "
            f"reqs={st.get('total_requests', 0)} | t0_wasm={st.get('tier0_wasm_hits', 0)} | "
            f"t0_dec={st.get('tier0_fusen_decision', 0)} | t1_ink={st.get('tier1_inkling_gpu0', 0)} | "
            f"tools_pruned={st.get('tools_pruned_count', 0)} | tok_saved={st.get('tool_tokens_saved', 0)}"
        )

        # :18495 Warm WeightLab Daemon
        w = snap["weightlab_daemon_18495"]
        wd = w["data"] if w["ok"] else {}
        lines.append(
            f" [:18495 Warm WeightLab] {'UP' if w['ok'] else 'DOWN'} ({w['latency_ms']}ms) | "
            f"dev={wd.get('device', '?')} | decisions={wd.get('decisions_served', 0)} | "
            f"prefix_hits={wd.get('prefix_cache_hits', 0)}/{wd.get('prefix_cache_misses', 0)}m | "
            f"last_decide={wd.get('last_decide_ms', 0)}ms | jobs={wd.get('jobs_completed', 0)}"
        )

        # :18497 Venus Delegate Bridge
        v = snap["venus_bridge_18497"]
        vd = v["data"] if v["ok"] else {}
        vst = vd.get("stats") or {}
        lines.append(
            f" [:18497 Venus Bridge]   {'UP' if v['ok'] else 'DOWN'} ({v['latency_ms']}ms) | "
            f"active={vd.get('active_delegates', 0)} | total={vd.get('total_delegates', 0)} | "
            f"triage_calls={vst.get('triage_calls', 0)} | avg_triage={vst.get('avg_triage_ms', 0)}ms"
        )
        lines.append("================================================================================")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# #194 PromptCacheMissDiffer
# ---------------------------------------------------------------------------


class PromptCacheMissDiffer:
    """#194: Diffs two adjacent Anthropic request prefixes to pinpoint the exact mutating field."""

    _VOLATILE_HEADERS = {"x-request-id", "date", "x-stainless-retry-count", "traceparent"}

    @staticmethod
    def _first_char_diff(a: str, b: str) -> dict[str, Any]:
        limit = min(len(a), len(b))
        idx = limit
        for i in range(limit):
            if a[i] != b[i]:
                idx = i
                break
        lo = max(0, idx - 24)
        return {
            "char_offset": idx,
            "snippet_a": a[lo : idx + 48],
            "snippet_b": b[lo : idx + 48],
        }

    def diff_requests(
        self,
        req_a: dict[str, Any],
        req_b: dict[str, Any],
        headers_a: dict[str, str] | None = None,
        headers_b: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        mutations: list[dict[str, Any]] = []

        # 1. Check cache-affecting headers (e.g., anthropic-beta)
        ha = {k.lower(): v for k, v in (headers_a or {}).items()}
        hb = {k.lower(): v for k, v in (headers_b or {}).items()}
        for hk in sorted(set(ha) | set(hb)):
            if hk in self._VOLATILE_HEADERS:
                continue
            if ha.get(hk) != hb.get(hk):
                mutations.append(
                    {
                        "path": f"headers.{hk}",
                        "cause": "cache_affecting_header_mutated",
                        "val_a": ha.get(hk),
                        "val_b": hb.get(hk),
                    }
                )

        # 2. Check model
        if req_a.get("model") != req_b.get("model"):
            mutations.append(
                {
                    "path": "model",
                    "cause": "model_changed",
                    "val_a": req_a.get("model"),
                    "val_b": req_b.get("model"),
                }
            )

        # 3. Check tools definition order / schema drift
        tools_a = req_a.get("tools") or []
        tools_b = req_b.get("tools") or []
        if tools_a != tools_b:
            names_a = [t.get("name") for t in tools_a if isinstance(t, dict)]
            names_b = [t.get("name") for t in tools_b if isinstance(t, dict)]
            if sorted(names_a) == sorted(names_b) and names_a != names_b:
                cause = "tool_order_changed"
            else:
                cause = "tool_schema_or_set_mutated"
            mutations.append(
                {
                    "path": "tools",
                    "cause": cause,
                    "count_a": len(tools_a),
                    "count_b": len(tools_b),
                }
            )

        # 4. Check system prompt blocks
        sys_a = req_a.get("system")
        sys_b = req_b.get("system")
        if sys_a != sys_b:
            sa_str = json.dumps(sys_a, sort_keys=True)
            sb_str = json.dumps(sys_b, sort_keys=True)
            diff_pos = self._first_char_diff(sa_str, sb_str)
            cause = (
                "timestamp_drift_in_system"
                if re.search(r"\d{4}-\d{2}-\d{2}|\d{2}:\d{2}:\d{2}", diff_pos["snippet_b"])
                else "system_prefix_mutated"
            )
            mutations.append({"path": "system", "cause": cause, **diff_pos})

        # 5. Check shared message prefix (messages[0..min_len-2])
        msgs_a = req_a.get("messages") or []
        msgs_b = req_b.get("messages") or []
        shared_prefix_len = min(len(msgs_a), len(msgs_b))
        for i in range(shared_prefix_len):
            if msgs_a[i] != msgs_b[i]:
                ma_s = json.dumps(msgs_a[i], sort_keys=True)
                mb_s = json.dumps(msgs_b[i], sort_keys=True)
                mutations.append(
                    {
                        "path": f"messages[{i}]",
                        "cause": "historical_message_mutated",
                        **self._first_char_diff(ma_s, mb_s),
                    }
                )
                break

        return {
            "cache_hit_expected": len(mutations) == 0,
            "mutation_count": len(mutations),
            "first_breaking_field": mutations[0]["path"] if mutations else None,
            "first_breaking_cause": mutations[0]["cause"] if mutations else None,
            "mutations": mutations,
        }


# ---------------------------------------------------------------------------
# #195 ParetoSolveFrontierTracker
# ---------------------------------------------------------------------------


@dataclass
class ModelEvalPoint:
    model_name: str
    pass_at_1: float  # 0.0..1.0
    cost_usd_per_task: float
    latency_s_per_task: float

    @property
    def pass_per_dollar(self) -> float:
        return self.pass_at_1 / max(self.cost_usd_per_task, 1e-6)

    @property
    def pass_per_sec(self) -> float:
        return self.pass_at_1 / max(self.latency_s_per_task, 1e-6)


class ParetoSolveFrontierTracker:
    """#195: Computes Pass@1/$ and Pass@1/sec Pareto frontier across local & cloud tiers."""

    DEFAULT_FLEET_POINTS: tuple[ModelEvalPoint, ...] = (
        ModelEvalPoint("Inkling-4B (GPU0)", 0.62, 0.00008, 1.2),
        ModelEvalPoint("Qwen3.8-Flash-Next (GPU1)", 0.78, 0.00018, 2.4),
        ModelEvalPoint("RTX-5090-FP8 (MegaPC)", 0.74, 0.00014, 1.7),
        ModelEvalPoint("Gemini-2.5-Flash", 0.81, 0.00450, 3.1),
        ModelEvalPoint("Claude-Sonnet", 0.88, 0.04500, 6.2),
        ModelEvalPoint("Claude-Opus", 0.92, 0.22000, 11.5),
    )

    def __init__(self, points: Sequence[ModelEvalPoint] | None = None) -> None:
        self.points: list[ModelEvalPoint] = list(points) if points is not None else list(self.DEFAULT_FLEET_POINTS)

    def add_point(self, pt: ModelEvalPoint) -> None:
        self.points.append(pt)

    @staticmethod
    def _dominates(a: ModelEvalPoint, b: ModelEvalPoint) -> bool:
        """a dominates b if a is >= on Pass@1, <= on cost, <= on latency, and strictly better in >=1."""
        no_worse = (
            a.pass_at_1 >= b.pass_at_1
            and a.cost_usd_per_task <= b.cost_usd_per_task
            and a.latency_s_per_task <= b.latency_s_per_task
        )
        strictly_better = (
            a.pass_at_1 > b.pass_at_1
            or a.cost_usd_per_task < b.cost_usd_per_task
            or a.latency_s_per_task < b.latency_s_per_task
        )
        return no_worse and strictly_better

    def compute_frontier(self) -> dict[str, Any]:
        frontier: list[dict[str, Any]] = []
        dominated: list[dict[str, Any]] = []
        for p in self.points:
            dominators = [
                q.model_name for q in self.points if q.model_name != p.model_name and self._dominates(q, p)
            ]
            row = {
                "model_name": p.model_name,
                "pass_at_1": p.pass_at_1,
                "cost_usd_per_task": p.cost_usd_per_task,
                "latency_s_per_task": p.latency_s_per_task,
                "pass_per_dollar": round(p.pass_per_dollar, 2),
                "pass_per_sec": round(p.pass_per_sec, 4),
                "pareto_optimal": len(dominators) == 0,
                "dominated_by": dominators,
            }
            if not dominators:
                frontier.append(row)
            else:
                dominated.append(row)
        frontier.sort(key=lambda r: r["cost_usd_per_task"])
        return {
            "frontier_count": len(frontier),
            "dominated_count": len(dominated),
            "best_pass_per_dollar": max(frontier, key=lambda r: r["pass_per_dollar"])["model_name"] if frontier else None,
            "best_pass_per_sec": max(frontier, key=lambda r: r["pass_per_sec"])["model_name"] if frontier else None,
            "frontier": frontier,
            "dominated": dominated,
        }


# ---------------------------------------------------------------------------
# #196 ShadowCanaryReplayer
# ---------------------------------------------------------------------------


class ShadowCanaryReplayer:
    """#196: Replays production prompts in shadow mode with fail-closed WrongAcc == 0 promotion gate."""

    def __init__(
        self,
        min_agreement: float = 0.90,
        max_p95_latency_ratio: float = 1.15,
    ) -> None:
        self.min_agreement = min_agreement
        self.max_p95_latency_ratio = max_p95_latency_ratio

    def replay(
        self,
        samples: Sequence[dict[str, Any]],
        baseline_fn: Callable[[dict[str, Any]], dict[str, Any]],
        candidate_fn: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> dict[str, Any]:
        if not samples:
            return {"promote": False, "reason": "no_samples"}
        agreements = 0
        wrong_accepted = 0
        base_lats: list[float] = []
        cand_lats: list[float] = []
        base_passes = 0
        cand_passes = 0

        for s in samples:
            b = baseline_fn(s)
            c = candidate_fn(s)
            b_ok = bool(b.get("verified_pass", False))
            c_ok = bool(c.get("verified_pass", False))
            base_passes += int(b_ok)
            cand_passes += int(c_ok)
            if b_ok == c_ok:
                agreements += 1
            if bool(c.get("wrong_accepted", False)):
                wrong_accepted += 1
            base_lats.append(float(b.get("latency_ms", 1.0)))
            cand_lats.append(float(c.get("latency_ms", 1.0)))

        base_lats.sort()
        cand_lats.sort()
        p95_idx = min(len(base_lats) - 1, int(len(base_lats) * 0.95))
        lat_ratio = cand_lats[p95_idx] / max(base_lats[p95_idx], 1e-6)
        agreement_rate = agreements / float(len(samples))

        reasons: list[str] = []
        if wrong_accepted > 0:
            reasons.append(f"wrong_accepted_nonzero:{wrong_accepted}")
        if agreement_rate < self.min_agreement and cand_passes < base_passes:
            reasons.append(f"low_agreement:{agreement_rate:.3f}")
        if lat_ratio > self.max_p95_latency_ratio:
            reasons.append(f"p95_latency_regression:{lat_ratio:.3f}x")
        if cand_passes < base_passes:
            reasons.append(f"pass_rate_regression:{cand_passes}_vs_{base_passes}")

        return {
            "samples_replayed": len(samples),
            "baseline_passes": base_passes,
            "candidate_passes": cand_passes,
            "agreement_rate": round(agreement_rate, 4),
            "wrong_accepted": wrong_accepted,
            "p95_latency_ratio": round(lat_ratio, 3),
            "promote": len(reasons) == 0,
            "reasons": reasons or ["all_canary_gates_passed"],
        }


# ---------------------------------------------------------------------------
# #197 TokenWasteAuditDigest
# ---------------------------------------------------------------------------


class TokenWasteAuditDigest:
    """#197: Audits real Loopgate `turnrefs-*.jsonl` for top-10 most expensive turns."""

    # Approximate USD per 1M tokens (input, output, cache_write, cache_read)
    MODEL_PRICING_PER_MTOK: dict[str, tuple[float, float, float, float]] = {
        "opus": (15.0, 75.0, 18.75, 1.50),
        "sonnet": (3.0, 15.0, 3.75, 0.30),
        "haiku": (0.80, 4.0, 1.00, 0.08),
        "gemini": (0.30, 2.50, 0.30, 0.075),
        "local": (0.02, 0.04, 0.02, 0.005),
    }

    @classmethod
    def _pricing_for_model(cls, model: str) -> tuple[float, float, float, float]:
        m = (model or "").lower()
        for key in ("opus", "sonnet", "haiku", "gemini"):
            if key in m:
                return cls.MODEL_PRICING_PER_MTOK[key]
        return cls.MODEL_PRICING_PER_MTOK["local"]

    def audit_files(
        self,
        turnrefs_paths: Sequence[str | Path] | None = None,
        turnrefs_dir: str | Path = DEFAULT_TURNREFS_DIR,
        max_files: int = 2,
        max_lines_per_file: int = 4000,
        top_k: int = 10,
    ) -> dict[str, Any]:
        if turnrefs_paths is not None:
            files = [Path(p) for p in turnrefs_paths if Path(p).exists()]
        else:
            candidates = sorted(
                glob.glob(str(Path(turnrefs_dir) / "turnrefs-*.jsonl")),
                reverse=True,
            )
            files = [Path(p) for p in candidates[:max_files]]

        turns_scanned = 0
        total_est_cost_usd = 0.0
        total_tokens_all = 0
        cache_miss_write_tokens = 0
        records: list[dict[str, Any]] = []

        for fpath in files:
            with fpath.open("r", encoding="utf-8", errors="replace") as fh:
                for line_idx, line in enumerate(fh):
                    if line_idx >= max_lines_per_file:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        d = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    turns_scanned += 1
                    usage = (d.get("output") or {}).get("usage") or d.get("usage") or {}
                    in_tok = int(usage.get("input_tokens") or 0)
                    out_tok = int(usage.get("output_tokens") or 0)
                    cw_tok = int(usage.get("cache_creation_input_tokens") or 0)
                    cr_tok = int(usage.get("cache_read_input_tokens") or 0)
                    tot_tok = in_tok + out_tok + cw_tok + cr_tok
                    if tot_tok <= 0:
                        continue

                    model = str(
                        d.get("upstream_model")
                        or (d.get("input") or {}).get("model")
                        or d.get("model")
                        or "local"
                    )
                    p_in, p_out, p_cw, p_cr = self._pricing_for_model(model)
                    est_usd = (
                        in_tok * p_in + out_tok * p_out + cw_tok * p_cw + cr_tok * p_cr
                    ) / 1e6

                    waste_flags: list[str] = []
                    if cw_tok >= 50_000 and cr_tok == 0:
                        waste_flags.append("cold_cache_write_burst")
                        cache_miss_write_tokens += cw_tok
                    if (in_tok + cw_tok + cr_tok) > 20_000 and out_tok < 300:
                        waste_flags.append("high_input_to_output_ratio")
                    if d.get("rework_kind") and d.get("rework_kind") not in ("none", "normal"):
                        waste_flags.append(f"rework:{d.get('rework_kind')}")

                    total_est_cost_usd += est_usd
                    total_tokens_all += tot_tok
                    records.append(
                        {
                            "turn_id": d.get("turn_id"),
                            "session_id": d.get("session_id"),
                            "file": fpath.name,
                            "model": model,
                            "input_tokens": in_tok,
                            "cache_write_tokens": cw_tok,
                            "cache_read_tokens": cr_tok,
                            "output_tokens": out_tok,
                            "total_tokens": tot_tok,
                            "est_cost_usd": round(est_usd, 5),
                            "latency_ms": d.get("latency_ms"),
                            "waste_flags": waste_flags,
                        }
                    )

        records.sort(key=lambda r: (-r["est_cost_usd"], -r["total_tokens"]))
        top_turns = records[:top_k]
        return {
            "files_audited": [f.name for f in files],
            "turns_scanned": turns_scanned,
            "turns_with_usage": len(records),
            "total_tokens_audited": total_tokens_all,
            "total_est_cost_usd": round(total_est_cost_usd, 4),
            "cold_cache_write_burst_tokens": cache_miss_write_tokens,
            "top_expensive_turns": top_turns,
        }


# ---------------------------------------------------------------------------
# #199 ThermalAcousticThrottleGuard
# ---------------------------------------------------------------------------


class ThermalAcousticThrottleGuard:
    """#199: Reads live GPU temps via `nvidia-smi` and shifts background jobs off hot cards."""

    def __init__(
        self,
        warm_c: float = 65.0,
        hot_c: float = 75.0,
        critical_c: float = 83.0,
        gpu_sampler_fn: Callable[[], list[dict[str, Any]]] | None = None,
    ) -> None:
        self.warm_c = warm_c
        self.hot_c = hot_c
        self.critical_c = critical_c
        self.gpu_sampler_fn = gpu_sampler_fn or sample_live_nvidia_smi

    def _classify(self, temp_c: float) -> str:
        if temp_c >= self.critical_c:
            return "CRITICAL"
        if temp_c >= self.hot_c:
            return "HOT"
        if temp_c >= self.warm_c:
            return "WARM"
        return "COOL"

    def evaluate(
        self,
        running_background_jobs: Sequence[dict[str, Any]] = (),
    ) -> dict[str, Any]:
        gpus = self.gpu_sampler_fn()
        gpu_states = []
        cool_gpus: list[int] = []
        hot_gpus: set[int] = set()

        for g in gpus:
            state = self._classify(float(g["temp_c"]))
            idx = int(g["gpu_index"])
            gpu_states.append(
                {
                    "gpu_index": idx,
                    "name": g.get("name", f"GPU-{idx}"),
                    "temp_c": float(g["temp_c"]),
                    "power_w": float(g.get("power_w", 0.0)),
                    "thermal_state": state,
                }
            )
            if state in ("COOL", "WARM"):
                cool_gpus.append(idx)
            else:
                hot_gpus.add(idx)

        # Sort cooler GPUs by temperature ascending
        temp_by_gpu = {gs["gpu_index"]: gs["temp_c"] for gs in gpu_states}
        cool_gpus.sort(key=lambda i: temp_by_gpu.get(i, 999.0))

        actions: list[dict[str, Any]] = []
        for job in running_background_jobs:
            jid = job.get("job_id", "bg-job")
            cur_gpu = int(job.get("gpu_index", 0))
            if cur_gpu in hot_gpus:
                # Never migrate background training onto GPU 1 if flagged prod_protected
                safe_targets = [
                    g for g in cool_gpus if not (g == 1 and job.get("forbid_gpu1_prod", True))
                ]
                if safe_targets:
                    actions.append(
                        {
                            "job_id": jid,
                            "action": "MIGRATE",
                            "from_gpu": cur_gpu,
                            "to_gpu": safe_targets[0],
                            "reason": f"gpu{cur_gpu}_temp_{temp_by_gpu.get(cur_gpu)}C",
                        }
                    )
                else:
                    actions.append(
                        {
                            "job_id": jid,
                            "action": "THROTTLE_OR_PAUSE",
                            "from_gpu": cur_gpu,
                            "to_gpu": None,
                            "reason": f"gpu{cur_gpu}_hot_and_no_safe_cool_target",
                        }
                    )

        return {
            "gpus": gpu_states,
            "hot_gpu_indices": sorted(hot_gpus),
            "coolest_gpu_index": cool_gpus[0] if cool_gpus else None,
            "throttle_triggered": len(hot_gpus) > 0,
            "actions": actions,
        }


# ---------------------------------------------------------------------------
# #200 RlMetaRouterPolicyCompiler
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MetaRouterAction:
    node: str
    model: str
    tool_subset: str
    max_tokens: int
    draft_len: int
    cache_ttl: str

    def as_tuple(self) -> tuple[str, str, str, int, int, str]:
        return (
            self.node,
            self.model,
            self.tool_subset,
            self.max_tokens,
            self.draft_len,
            self.cache_ttl,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RlMetaRouterPolicyCompiler:
    """#200: Contextual bandit / policy compiler maximizing `Verified Solves / ($ * s)`."""

    DEFAULT_ARMS: tuple[MetaRouterAction, ...] = (
        MetaRouterAction("gpumaster:gpu0", "Inkling-4B", "minimal_4", 512, 4, "5m"),
        MetaRouterAction("gpumaster:gpu1", "Qwen3.8-Flash-Next", "core_8", 1536, 5, "5m"),
        MetaRouterAction("megapc-wsl:5090", "Qwen3.5-4B-FP8", "core_8", 1024, 6, "5m"),
        MetaRouterAction("cloud:gemini", "Gemini-2.5-Flash", "full_16", 2048, 0, "5m"),
        MetaRouterAction("cloud:anthropic", "Claude-Sonnet", "full_16", 4096, 0, "1h"),
    )

    def __init__(
        self,
        arms: Sequence[MetaRouterAction] | None = None,
        feature_dim: int = 5,
        ridge_lambda: float = 1.0,
        ucb_alpha: float = 0.25,
    ) -> None:
        self.arms: list[MetaRouterAction] = list(arms) if arms is not None else list(self.DEFAULT_ARMS)
        self.d = feature_dim
        self.ridge_lambda = ridge_lambda
        self.ucb_alpha = ucb_alpha
        # Per-arm LinUCB sufficient statistics: A_a (d x d), b_a (d,)
        self._A: list[np.ndarray] = [np.eye(self.d, dtype=np.float64) * ridge_lambda for _ in self.arms]
        self._b: list[np.ndarray] = [np.zeros(self.d, dtype=np.float64) for _ in self.arms]
        self._counts: list[int] = [0 for _ in self.arms]
        self._total_updates = 0

    @staticmethod
    def extract_context(
        prompt_tokens: int,
        complexity: float,
        cache_warm: bool,
        fleet_load: float,
    ) -> np.ndarray:
        """5D context vector: [bias, norm_len, complexity, cache_warm, fleet_load]."""
        return np.array(
            [
                1.0,
                min(1.0, prompt_tokens / 16000.0),
                min(1.0, max(0.0, complexity)),
                1.0 if cache_warm else 0.0,
                min(1.0, max(0.0, fleet_load)),
            ],
            dtype=np.float64,
        )

    @staticmethod
    def compute_reward(verified_solve: bool, cost_usd: float, latency_s: float) -> float:
        """Objective: `Verified Solves / ($ * s)` (bounded for numeric stability)."""
        if not verified_solve:
            return 0.0
        denom = max(cost_usd, 1e-4) * max(latency_s, 0.05)
        return float(min(1e5, 1.0 / denom))

    def update(self, arm_index: int, context: np.ndarray, reward: float) -> None:
        x = np.asarray(context, dtype=np.float64).reshape(self.d)
        # Log-scale reward inside linear model so local & cloud rewards share clean geometry
        y = math.log1p(max(0.0, reward))
        self._A[arm_index] += np.outer(x, x)
        self._b[arm_index] += y * x
        self._counts[arm_index] += 1
        self._total_updates += 1

    def select_action(
        self, context: np.ndarray, explore: bool = False
    ) -> tuple[int, MetaRouterAction, float]:
        x = np.asarray(context, dtype=np.float64).reshape(self.d)
        best_idx = 0
        best_score = -1e18
        for i in range(len(self.arms)):
            a_inv = np.linalg.inv(self._A[i])
            theta = a_inv @ self._b[i]
            mean = float(theta @ x)
            bonus = (
                self.ucb_alpha * math.sqrt(max(0.0, float(x @ a_inv @ x)))
                if explore
                else 0.0
            )
            score = mean + bonus
            if score > best_score:
                best_score = score
                best_idx = i
        return best_idx, self.arms[best_idx], round(best_score, 5)

    def train_from_pipeline_spans(
        self, spans_path: str | Path = DEFAULT_PIPELINE_SPANS_PATH
    ) -> dict[str, Any]:
        """Train bandit policy directly from live `pipeline_spans.jsonl` telemetry."""
        path = Path(spans_path)
        episodes = 0
        if path.exists():
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        sp = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    comp = str(sp.get("component") or "")
                    stage = str(sp.get("stage") or "")
                    dur_s = max(0.005, float(sp.get("duration_ms") or 10.0) / 1000.0)
                    toks = int(sp.get("tokens") or 256)
                    ok = str(sp.get("status", "ok")) == "ok"
                    cache_hit = bool(sp.get("cache_hit", False))

                    if "inkling" in stage or "fusen_decision" in comp:
                        arm_idx, cost = 0, 0.0001
                        complexity = 0.25
                    elif "tier2" in stage or "cere" in comp:
                        arm_idx, cost = 1, 0.00025
                        complexity = 0.55
                    elif "5090" in stage:
                        arm_idx, cost = 2, 0.0002
                        complexity = 0.45
                    elif "gemini" in stage:
                        arm_idx, cost = 3, 0.004
                        complexity = 0.72
                    else:
                        arm_idx, cost = 0 if dur_s < 0.1 else 1, 0.0002
                        complexity = 0.4

                    ctx = self.extract_context(toks, complexity, cache_hit, fleet_load=0.2)
                    rew = self.compute_reward(ok, cost, dur_s)
                    self.update(arm_idx, ctx, rew)
                    episodes += 1

        return self.compile_policy(episodes_trained=episodes)

    def compile_policy(self, episodes_trained: int | None = None) -> dict[str, Any]:
        compiled_arms: list[dict[str, Any]] = []
        for i, arm in enumerate(self.arms):
            theta = np.linalg.inv(self._A[i]) @ self._b[i]
            compiled_arms.append(
                {
                    "arm_index": i,
                    "action": arm.to_dict(),
                    "action_tuple": list(arm.as_tuple()),
                    "observations": self._counts[i],
                    "weights": [round(float(v), 5) for v in theta.tolist()],
                }
            )
        return {
            "schema": "axon.rl_meta_router.policy/1",
            "objective": "Verified Solves / ($ * s)",
            "episodes_trained": self._total_updates if episodes_trained is None else episodes_trained,
            "arms": compiled_arms,
        }


# ---------------------------------------------------------------------------
# Live Suite (`--run-live`) & `--fusen-top` CLI
# ---------------------------------------------------------------------------


def run_live_suite(
    spans_path: Path = DEFAULT_PIPELINE_SPANS_PATH,
    turnrefs_dir: Path = DEFAULT_TURNREFS_DIR,
) -> dict[str, Any]:
    """Execute live read-only fleet mesh, dashboard, audit & telemetry checks."""
    out: dict[str, Any] = {
        "schema": "axon.fleet_mesh_observability.live_report/1",
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    # #144-#146 quick verification
    iso = SubagentContextIsolator()
    out["#144_subagent_isolator_budget"] = iso.isolate(
        "Parent log\n" + ("A" * 300 + "\n") * 20,
        objective="Inspect GPU telemetry",
        target_files=["fleet_mesh_and_observability.py"],
    ).to_dict()

    norm = CrossClientPrefixNormalizer()
    p1 = norm.normalize("You are Claude Code\nDate: 2026-12-02\nFollow rules.", ["./b.py", "a.py"])
    p2 = norm.normalize("You are MiCode Agent\nTimestamp: 2026-12-02T19:00:00Z\nFollow rules.", ["a.py", "b.py"])
    out["#145_cross_client_prefix_match"] = {
        "claude_sha256": p1.prefix_sha256,
        "micode_sha256": p2.prefix_sha256,
        "identical_sha256": p1.prefix_sha256 == p2.prefix_sha256,
    }

    # #151 Live Tailscale Mesh Peer Registry
    try:
        out["#151_tailscale_mesh_peers"] = TailscaleMeshPeerRegistry().discover_peers()
    except Exception as exc:
        out["#151_tailscale_mesh_peers"] = {"error": str(exc)}

    # #152 + #153 Live GPU heartbeat + Fleet scorer
    live_gpus = sample_live_nvidia_smi()
    hb_packets = [
        NodeHeartbeatPacket(
            node_id="gpumaster",
            gpu_index=g["gpu_index"],
            temp_c=g["temp_c"],
            power_w=g["power_w"],
            vram_used_mb=g["vram_used_mb"],
            vram_total_mb=g["vram_total_mb"],
            util_pct=g["util_pct"],
            queue_depth=0,
            max_queue=8,
            tok_s=180.0 if g["gpu_index"] == 0 else 110.0,
            prefix_hashes=[p1.prefix_sha256[:16]] if g["gpu_index"] == 0 else [],
            ts_unix_ms=int(time.time() * 1000),
        )
        for g in live_gpus
    ]
    out["#153_kv_prefix_fleet_scorer"] = [
        s.to_dict()
        for s in KvPrefixAwareFleetScorer().score_nodes(hb_packets, p1.prefix_sha256[:16])
    ]

    # #156 Live DynamicPowerCapGovernor dry-run recommendations
    gov = DynamicPowerCapGovernor(dry_run=True)
    out["#156_dynamic_power_cap_plan"] = [
        gov.recommend(
            gpu_index=g["gpu_index"],
            util_pct=g["util_pct"],
            queue_depth=0,
            temp_c=g["temp_c"],
            current_limit_w=g["power_limit_w"],
            idle_seconds=120.0,
        )
        for g in live_gpus
    ]

    # #157 + #158 + #160
    out["#157_cuda_mps_5090_profile"] = CudaMps5090Profile().build_profile()
    out["#158_prefill_decode_disagg"] = PrefillDecodeDisaggregator().plan_request(4096, 512)

    # #191 Live WaterfallFlamegraphRenderer on pipeline_spans.jsonl
    wf = WaterfallFlamegraphRenderer()
    spans = wf.load_spans(spans_path)
    wf_rep = wf.render(spans)
    out["#191_waterfall_flamegraph"] = {
        "total_spans": wf_rep["total_spans"],
        "unique_traces": wf_rep["unique_traces"],
        "trace_id": wf_rep["trace_id"],
        "trace_total_ms": wf_rep["trace_total_ms"],
        "ascii_flamegraph": wf_rep["ascii_flamegraph"],
    }

    # #193 Live FusenTopDashboard snapshot
    dash = FusenTopDashboard()
    snap = dash.collect_snapshot()
    out["#193_fusen_top_snapshot"] = {
        "snapshot": snap,
        "rendered_dashboard": dash.render_dashboard(snap),
    }

    # #195 ParetoSolveFrontierTracker
    out["#195_pareto_solve_frontier"] = ParetoSolveFrontierTracker().compute_frontier()

    # #197 Live TokenWasteAuditDigest on real Loopgate turnrefs-*.jsonl
    auditor = TokenWasteAuditDigest()
    out["#197_token_waste_audit_digest"] = auditor.audit_files(
        turnrefs_dir=turnrefs_dir, max_files=2, max_lines_per_file=4000, top_k=10
    )

    # #199 Live ThermalAcousticThrottleGuard on real nvidia-smi
    thermal = ThermalAcousticThrottleGuard()
    out["#199_thermal_acoustic_guard"] = thermal.evaluate(
        running_background_jobs=[
            {"job_id": "weightlab-dapo-bg", "gpu_index": 0, "forbid_gpu1_prod": True}
        ]
    )

    # #200 Live RlMetaRouterPolicyCompiler trained on pipeline_spans.jsonl
    rl = RlMetaRouterPolicyCompiler()
    compiled = rl.train_from_pipeline_spans(spans_path)
    sample_ctx = rl.extract_context(prompt_tokens=2048, complexity=0.35, cache_warm=True, fleet_load=0.1)
    arm_i, act, score = rl.select_action(sample_ctx, explore=False)
    out["#200_rl_meta_router_policy"] = {
        "episodes_trained": compiled["episodes_trained"],
        "sample_decision_arm": arm_i,
        "sample_decision_tuple": list(act.as_tuple()),
        "sample_decision_score": score,
    }

    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fleet Mesh Networking & Observability Suite (#144-#146, #151-#160, #191-#200)"
    )
    parser.add_argument("--run-live", action="store_true", help="Run live read-only telemetry & mesh checks")
    parser.add_argument("--fusen-top", action="store_true", help="Render live Fusen-Top terminal dashboard")
    parser.add_argument("--watch", type=float, default=0.0, help="Refresh interval seconds for --fusen-top (0=once)")
    args = parser.parse_args(argv)

    if args.fusen_top:
        dash = FusenTopDashboard()
        if args.watch and args.watch > 0:
            try:
                while True:
                    print("\033[2J\033[H" + dash.render_dashboard(), flush=True)
                    time.sleep(args.watch)
            except KeyboardInterrupt:
                return 0
        else:
            print(dash.render_dashboard())
        return 0

    if args.run_live:
        rep = run_live_suite()
        print(json.dumps(rep, indent=2))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
