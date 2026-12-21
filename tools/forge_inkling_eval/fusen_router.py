#!/usr/bin/env python3
"""
Fusen Meta-Model Router (`fusen`, `fusen-fast`, `fusen-max`, `fusen-local` + `claude-fusen*`).

Single selectable virtual model endpoint fronted by Loopgate (`:3456`) for
MiCode, OMP, Claude Code, and Codex. Automatically orchestrates the full Axon
Cortex Cascade behind one model ID so clients never have to switch models:

  Tier 0 (<1 ms, $0):   SemanticMemoCache (#26) + 0-token `.wasm` Forge Primitives (#6, #14, #33)
  Tier 1 (~50 ms TTFT): Local GPU 0 `Inkling-2-Mini` (:18485, native /v1/messages & /v1/chat/completions)
  Tier 2 (4.8 s P95):   Local `Qwen3.8-Flash-Next` via Loopgate `claude-qwen` (NEVER modifies GPU 1!)
  Tier 3 (Frontier):    `claude-sonnet-5-5` / `claude-opus-5-5` via Loopgate (:3456) with automatic
                        prompt/tool canonicalization (#8), stale tool-output compaction (#28),
                        session USD circuit-breaker (#30), and `X-Axon-Trace-Id` waterfall spans (#50).

Hard Safety Invariants:
  - `fusen-local` / `claude-fusen-local` NEVER sends traffic to paid cloud APIs ($0 cloud guarantee).
  - Outbound calls to Loopgate (:3456) ALWAYS rewrite `model` to a concrete upstream model
    (`claude-qwen` / `claude-sonnet-5-5` / `claude-opus-5-5`) + set `X-Fusen-Upstream: 1`
    so proxy routing loops are impossible.
  - GPU 1 `prod-cere-t4` config/service is never touched or modified.
"""

from __future__ import annotations

import argparse
import ast
import base64
import binascii
import collections
from collections import OrderedDict
import concurrent.futures
import copy
import email.parser
import email.policy
import gzip
import hashlib
import http.client
import importlib.util
import io
import json
import math
import os
import re
import socket
import socketserver
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
AXON_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fleet_governor as fg  # noqa: E402
import loopgate_cost_shield as lcs  # noqa: E402
import loopgate_cost_shield_v2 as lcs2  # noqa: E402
import loopgate_optimizer as lgo  # noqa: E402
import megabrain_harvest as mbh  # noqa: E402
import pipeline_telemetry as ptel  # noqa: E402

# ---------------------------------------------------------------------------
# OmniWorld unified engine singleton (process-wide, thread-safe)
# ---------------------------------------------------------------------------
_omniworld_state: "Any | None" = None
_omnisurface_os_bridge: "Any | None" = None
_multiworld_registry: "Any | None" = None
_async_interrupt_bus: "Any | None" = None
_innervoice_dreamer: "Any | None" = None
_rpg_7day_store: "Any | None" = None

_omniworld_lock = threading.RLock()
_LIVE_SCENE_EDITOR: "Any | None" = None
_AVATAR_CREATOR: "Any | None" = None
_PROGRESSIVE_STREAMER: "Any | None" = None
_MEL_VOICE_ENGINE: "Any | None" = None
_BROWSER_RECORDER: "Any | None" = None
_AETHERGATE_SESSION: "dict[str, Any] | None" = None


def _get_aethergate_session() -> dict[str, Any]:
    """Thread-safe unified Aethergate gameplay session (Survival Base Builder + Epistemic Rumors + WFC Dungeons + Ghost Futures)."""
    global _AETHERGATE_SESSION
    with _omniworld_lock:
        if _AETHERGATE_SESSION is None:
            _ensure_omniworld_path()
            from cereworld_embodied_mind_and_survival import BlueprintRegistry, BaseBuilderSystem, CATALOG_BLUEPRINTS  # type: ignore[import-not-found]
            from cereworld_epistemic_rumors_and_bandit import EpistemicRumorReputationEngine  # type: ignore[import-not-found]
            from cereworld_pcg_suite import WFCDungeonGenerator  # type: ignore[import-not-found]
            from cereworld_aha_frontier_systems import CounterfactualGhostEngine  # type: ignore[import-not-found]
            reg = BlueprintRegistry()
            for bp_id in CATALOG_BLUEPRINTS:
                reg.discover("player_1", bp_id, source="aethergate_starter")
            builder = BaseBuilderSystem(reg)
            builder.territory_owner["plot_alpha"] = "player_1"
            rumors = EpistemicRumorReputationEngine(
                town_factions={"sanctum": "emerald_order", "ironhaven_bazaar": "merchant_guild", "duskmarket_arena": "shadow_syndicate"},
                town_links={
                    "ironhaven_bazaar": [("sanctum", 8.0), ("duskmarket_arena", 12.0)],
                    "sanctum": [("ironhaven_bazaar", 8.0), ("duskmarket_arena", 9.0)],
                    "duskmarket_arena": [("sanctum", 9.0), ("ironhaven_bazaar", 12.0)],
                },
                alliance_matrix={
                    "emerald_order": {"emerald_order": 1.0, "merchant_guild": 0.85, "shadow_syndicate": -0.75},
                    "merchant_guild": {"merchant_guild": 1.0, "emerald_order": 0.85, "shadow_syndicate": -0.80},
                    "shadow_syndicate": {"shadow_syndicate": 1.0, "emerald_order": -0.75, "merchant_guild": -0.80},
                },
            )
            _AETHERGATE_SESSION = {
                "builder": builder,
                "rumors": rumors,
                "dungeon_gen": WFCDungeonGenerator(),
                "ghost_eng": CounterfactualGhostEngine(),
                "inventory": {"stone": 40, "obsidian": 30, "wood": 32, "crystal_glass": 24, "emerald_shard": 16},
                "gold": 250,
                "hp": 100,
                "stamina": 100,
                "dungeon_clears": 0,
                "courier_seq": 0,
                "active_couriers": [],
                "quest": "Explore Aethergate: build a survival base, drive to the Bazaar, or enter the North Rift Dungeon",
            }
        return _AETHERGATE_SESSION


def _aethergate_snapshot(sess: dict[str, Any]) -> dict[str, Any]:
    rumors = sess["rumors"]
    stances = {t: rumors.evaluate_town_stance(t, "player_1") for t in ("sanctum", "ironhaven_bazaar", "duskmarket_arena")}
    return {
        "ok": True,
        "hp": sess["hp"],
        "stamina": sess["stamina"],
        "gold": sess["gold"],
        "inventory": dict(sess["inventory"]),
        "base_stats": sess["builder"].base_stats(),
        "town_stances": stances,
        "active_couriers": list(sess["active_couriers"][-6:]),
        "dungeon_clears": sess["dungeon_clears"],
        "quest": sess["quest"],
    }


def _get_live_scene_editor() -> Any:
    """Lazy thread-safe singleton for the Tier-3 LiveSceneEditor."""
    global _LIVE_SCENE_EDITOR
    with _omniworld_lock:
        if _LIVE_SCENE_EDITOR is None:
            _ensure_omniworld_path()
            from cereworld_game_engine_tier3 import LiveSceneEditor  # type: ignore[import-not-found]
            _LIVE_SCENE_EDITOR = LiveSceneEditor()
        return _LIVE_SCENE_EDITOR


def _get_avatar_creator() -> Any:
    """Lazy thread-safe singleton for the 360-degree Avatar Library & PlayerCharacterCreator."""
    global _AVATAR_CREATOR
    with _omniworld_lock:
        if _AVATAR_CREATOR is None:
            _ensure_omniworld_path()
            from cereworld_3d_avatar_creator import AvatarDataFactoryLibrary, PlayerCharacterCreator  # type: ignore[import-not-found]
            _AVATAR_CREATOR = PlayerCharacterCreator(AvatarDataFactoryLibrary())
        return _AVATAR_CREATOR


def _get_progressive_streamer() -> Any:
    """Lazy thread-safe singleton for ProgressiveCharacterStreamer (distance/FOV-gated LOD streaming)."""
    global _PROGRESSIVE_STREAMER
    with _omniworld_lock:
        if _PROGRESSIVE_STREAMER is None:
            _ensure_omniworld_path()
            from cereworld_progressive_streamer import ProgressiveCharacterStreamer  # type: ignore[import-not-found]
            _PROGRESSIVE_STREAMER = ProgressiveCharacterStreamer(library=_get_avatar_creator().library)
        return _PROGRESSIVE_STREAMER


def _get_mel_voice_engine() -> Any:
    """Lazy thread-safe singleton for Mel's Live Voice Studio & Persistent Thought Journal."""
    global _MEL_VOICE_ENGINE
    with _omniworld_lock:
        if _MEL_VOICE_ENGINE is None:
            _ensure_omniworld_path()
            from cereworld_mel_voice_and_journal import MelVoiceConversationEngine  # type: ignore[import-not-found]
            _MEL_VOICE_ENGINE = MelVoiceConversationEngine()
        return _MEL_VOICE_ENGINE


def _get_browser_recorder() -> Any:
    """Lazy thread-safe singleton for the Local Browser Flight Recorder."""
    global _BROWSER_RECORDER
    with _omniworld_lock:
        if _BROWSER_RECORDER is None:
            _ensure_omniworld_path()
            from cereworld_browser_recorder import BrowserSessionRecorder  # type: ignore[import-not-found]
            _BROWSER_RECORDER = BrowserSessionRecorder()
        return _BROWSER_RECORDER


_DEFAULT_ART_COMPRESSION_GATE38_PATH = Path("/var/lib/axon-forge/benchmarks/gameworldbench/worldbench_gate38_art_compression.json")
_DEFAULT_ART_COMPRESSION_PARETO_PATH = Path("/var/lib/axon-forge/telemetry/cereworld_art_compression_pareto.json")

# Route table for AAA Blockbuster endpoints registered by make_handler:
#   GET  /v1/worlds/<wid>/cold-open?player=<pid>   and POST /v1/worlds/<wid>/cold-open
#   GET  /v1/worlds/<wid>/async-presence           and POST /v1/worlds/<wid>/async-presence (action=signpost|appraise|ghost)
#   GET  /v1/worlds/<wid>/builds?player=<pid>      and POST /v1/worlds/<wid>/builds (action=unlock|respec|loadout|transmog)
#   GET  /v1/worlds/<wid>/guidance
#   GET  /v1/worlds/<wid>/boss-choreography?hp_pct=100
#   GET  /v1/worlds/<wid>/companions?player=<pid>  and POST /v1/worlds/<wid>/companions (action=recruit|banter)
#   GET  /v1/worlds/<wid>/media-capture?player=<pid> and POST /v1/worlds/<wid>/media-capture
#   GET  /v1/housing/<owner_id>                    and POST /v1/housing/<owner_id>
#   GET  /v1/profile/<player_id>/wardrobe          and POST /v1/profile/<player_id>/wardrobe (action=unlock|equip)
#   GET  /v1/season/track?player=<pid>             and POST /v1/season/track (claim tier)
#   GET  /v1/art-compression/status


def _get_aaa_blockbuster_store():
    _ensure_omniworld_path()
    from cereworld_aaa_blockbuster_systems import get_blockbuster_store
    return get_blockbuster_store()


def _get_layer2_store():
    _ensure_omniworld_path()
    from cereworld_aaa_layer2_polish_endgame import get_layer2_store
    return get_layer2_store()


def _get_layer3_store():
    _ensure_omniworld_path()
    from cereworld_aaa_layer3_world_commerce import get_layer3_store
    return get_layer3_store()


def _get_layer4_store():
    _ensure_omniworld_path()
    from cereworld_aaa_layer4_traversal_engine import get_layer4_store
    return get_layer4_store()


def _get_layer5_store():
    _ensure_omniworld_path()
    from cereworld_aaa_layer5_netcode_compliance import get_layer5_store
    return get_layer5_store()


def _get_layer5_netcode():
    _ensure_omniworld_path()
    from cereworld_aaa_layer5_netcode_compliance import get_layer5_netcode
    return get_layer5_netcode()


def _get_layer6_store():
    _ensure_omniworld_path()
    from cereworld_aaa_layer6_ecology_sdk_cinematics import get_layer6_store
    return get_layer6_store()


def _get_layer6_ecology():
    _ensure_omniworld_path()
    from cereworld_aaa_layer6_ecology_sdk_cinematics import get_layer6_ecology
    return get_layer6_ecology()


def _get_art_compression_module():
    _ensure_omniworld_path()
    import cereworld_art_compression_archevolve as caca
    return caca


def _ensure_omniworld_path() -> None:
    _omni_dir = str(Path(__file__).resolve().parent.parent / "omniworld")
    if _omni_dir not in sys.path:
        sys.path.insert(0, _omni_dir)


def _get_rpg_7day_store():
    """Lazily return the process-wide RPG7DayStore singleton."""
    global _rpg_7day_store
    with _omniworld_lock:
        if _rpg_7day_store is None:
            _ensure_omniworld_path()
            from cereworld_rpg_7day_engine import RPG7DayStore  # type: ignore[import-not-found]
            _rpg_7day_store = RPG7DayStore()
        return _rpg_7day_store


def _get_omniworld_state():
    """Lazily return the process-wide UnifiedMerkleWorldState singleton."""
    global _omniworld_state
    with _omniworld_lock:
        if _omniworld_state is None:
            _ensure_omniworld_path()
            from cereworld_unified_engine import UnifiedMerkleWorldState  # type: ignore[import-not-found]
            _omniworld_state = UnifiedMerkleWorldState()
        return _omniworld_state


def _get_omnisurface_os_bridge():
    global _omnisurface_os_bridge
    with _omniworld_lock:
        if _omnisurface_os_bridge is None:
            _ensure_omniworld_path()
            from omnisurface_os_bridge import OmniSurfaceOSBridge  # type: ignore[import-not-found]
            _omnisurface_os_bridge = OmniSurfaceOSBridge()
        return _omnisurface_os_bridge


def _get_multiworld_registry():
    global _multiworld_registry
    with _omniworld_lock:
        if _multiworld_registry is None:
            _ensure_omniworld_path()
            from cereworld_sensory_synergy_engine import MultiWorldRegistry  # type: ignore[import-not-found]
            _multiworld_registry = MultiWorldRegistry()
        return _multiworld_registry


def _get_async_interrupt_bus():
    global _async_interrupt_bus
    with _omniworld_lock:
        if _async_interrupt_bus is None:
            _ensure_omniworld_path()
            from cereworld_sensory_synergy_engine import AsyncInterruptBus  # type: ignore[import-not-found]
            _async_interrupt_bus = AsyncInterruptBus()
        return _async_interrupt_bus


def _get_innervoice_dreamer():
    global _innervoice_dreamer
    with _omniworld_lock:
        if _innervoice_dreamer is None:
            _ensure_omniworld_path()
            import torch as _torch
            from cereworld_innervoice_dreamer import CereWorldInnerVoiceDreamer  # type: ignore[import-not-found]
            dev = "cuda:0" if _torch.cuda.is_available() else "cpu"
            _innervoice_dreamer = CereWorldInnerVoiceDreamer(device=dev)
        return _innervoice_dreamer


_BUCKET1_ORACLES_MOD: Any = None


_MUSE_GRAD_CACHE: dict[str, Any] = {"ts": 0.0, "graduated": False, "info": {}}


def _is_muse_graduated_global() -> bool:
    """Fail-soft 60s-cached global Muse graduation check (Phase-2 auto-retire; FUSEN_FORCE_MUSE=1 overrides)."""
    if os.environ.get("FUSEN_FORCE_MUSE", "0") == "1":
        return False
    now_t = time.monotonic()
    if (now_t - float(_MUSE_GRAD_CACHE.get("ts") or 0.0)) < 60.0 and _MUSE_GRAD_CACHE.get("ts"):
        return bool(_MUSE_GRAD_CACHE.get("graduated", False))
    grad = False
    info: dict[str, Any] = {}
    try:
        import micode_first_runner as _mfr  # type: ignore[import-not-found]
        rp = Path("/var/lib/axon-forge/telemetry/micode_first_receipts.jsonl")
        info = _mfr.evaluate_muse_graduation(rp, "")
        grad = bool(info.get("graduated", False))
    except Exception:
        grad = False
    _MUSE_GRAD_CACHE["ts"] = now_t
    _MUSE_GRAD_CACHE["graduated"] = grad
    _MUSE_GRAD_CACHE["info"] = info
    return grad


def _get_bucket1_oracles() -> Any:
    """Lazy fail-soft loader for the 90-capability Bucket-1 live deterministic oracles facade."""
    global _BUCKET1_ORACLES_MOD
    if _BUCKET1_ORACLES_MOD is None:
        try:
            _ensure_omniworld_path()
            import bucket1_live_oracles as _b1  # type: ignore[import-not-found]
            _BUCKET1_ORACLES_MOD = _b1
        except Exception:
            _BUCKET1_ORACLES_MOD = False
    return None if _BUCKET1_ORACLES_MOD is False else _BUCKET1_ORACLES_MOD


_RESEARCH_TKG_TRIGGER_KEYWORDS = frozenset({
    "paper", "arxiv", "sota", "state of the art", "latest", "2025", "2026",
    "architecture", "benchmark", "recipe", "grpo", "dapo", "muon", "householder",
    "sigreg", "jepa", "world model", "diffusion", "mamba", "flashattention",
    "quantization", "fp4", "fp8", "speculative", "verifier", "prm", "vla",
    "spiking", "protein", "genomic", "fintech", "medtech", "cybersecurity",
    "semiconductor", "robotics", "autonomous", "research", "technique",
    "transformer", "lora", "moe",
})

_RESEARCH_TKG_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "have", "been",
    "they", "said", "their", "what", "when", "where", "which", "who",
    "how", "why", "all", "any", "can", "you", "your", "are", "was",
    "were", "is", "not", "but", "our", "its", "use", "using",
})

_THEOREM_TKG_TRIGGER_KEYWORDS = (
    "theorem", "lemma", "proof", "bound", "inequality", "convergence",
    "isometry", "eigenvalue", "spectral", "lipschitz", "convex", "martingale",
    "lean4", "lean 4", "formal", "corollary", "proposition", "induction",
    "cauchy", "jensen", "procrustes", "orthogonal", "householder",
    "contraction", "lyapunov",
)

_THEOREM_TKG_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "have", "been",
    "they", "said", "their", "what", "when", "where", "which", "who",
    "how", "why", "all", "any", "can", "you", "your", "are", "was",
    "were", "is", "not", "but", "our", "its", "use", "using", "prove",
    "show", "given", "then", "let", "assume", "suppose", "such", "that",
})


def query_research_tkg(
    prompt: str,
    *,
    db_path: Path | None = None,
    limit: int = 4,
    force: bool = False,
) -> tuple[str, int, float]:
    """Fail-open Research TKG FTS5 lookup. Returns (grounding_block, hit_count, elapsed_ms)."""
    if not prompt or not prompt.strip():
        return "", 0, 0.0

    pl = prompt.lower()
    if not force and not any(kw in pl for kw in _RESEARCH_TKG_TRIGGER_KEYWORDS):
        return "", 0, 0.0

    raw_tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]{2,31}", prompt)
    seen: set[str] = set()
    tokens: list[str] = []
    for t in raw_tokens:
        tl = t.lower()
        if tl in _RESEARCH_TKG_STOPWORDS:
            continue
        if tl not in seen:
            seen.add(tl)
            tokens.append(t)
        if len(tokens) >= 8:
            break
    if not tokens:
        return "", 0, 0.0

    fts_query = " OR ".join(f'"{t}"' for t in tokens)

    db = db_path or Path(os.environ.get("AXON_RESEARCH_TKG_DB", str(DEFAULT_RESEARCH_TKG_DB)))
    if not db.is_file():
        return "", 0, 0.0

    t0 = time.monotonic()
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=0.2)
        pcols = {str(r[1]) for r in conn.execute("PRAGMA table_info(papers)").fetchall()}
        dense_expr = "COALESCE(p.dense_summary, '')" if "dense_summary" in pcols else "''"
        rows = conn.execute(
            f"SELECT p.paper_id, p.published, p.hf_upvotes, p.title, p.code_urls_json, p.summary, {dense_expr} "
            "FROM papers_fts f "
            "JOIN papers p ON p.paper_id = f.paper_id "
            "WHERE papers_fts MATCH ? "
            "ORDER BY (bm25(papers_fts) - 0.15 * COALESCE(p.priority_score, 0.0)) ASC "
            "LIMIT ?",
            (fts_query, limit),
        ).fetchall()
    except Exception:
        return "", 0, 0.0
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    if not rows:
        return "", 0, round((time.monotonic() - t0) * 1000, 2)

    elapsed_ms = round((time.monotonic() - t0) * 1000, 2)
    lines: list[str] = ["[RESEARCH TKG GROUNDING]"]
    for row in rows:
        paper_id = str(row[0] or "")
        published = str(row[1] or "")[:10]
        upvotes = int(row[2] or 0)
        title = str(row[3] or "")
        code_urls_raw = row[4]
        summary = str(row[5] or "")[:180]
        dense_summary = str(row[6] or "").strip()

        if dense_summary:
            lines.append(f"- ({published}) {dense_summary}")
            continue

        code_url = ""
        if isinstance(code_urls_raw, str) and code_urls_raw:
            try:
                urls = json.loads(code_urls_raw)
                if isinstance(urls, list) and urls:
                    code_url = str(urls[0])
            except Exception:
                pass
        elif isinstance(code_urls_raw, (list, tuple)) and code_urls_raw:
            code_url = str(code_urls_raw[0])

        line = f"- {paper_id} ({published}) ▲{upvotes}: {title}"
        if code_url:
            line += f" [{code_url}]"
        if summary:
            line += f" — {summary}"
        lines.append(line)

    block = "\n".join(lines)[:1200]
    return block, len(rows), elapsed_ms


def query_theorem_tkg(
    prompt: str,
    *,
    db_path: Path | None = None,
    limit: int = 3,
    force: bool = False,
) -> tuple[str, int, float]:
    """Fail-open Layer-1 Theorem & Proof Strategy TKG FTS5 lookup.

    Returns (grounding_block, hit_count, elapsed_ms). Never raises: any error
    (missing DB, locking, malformed FTS query) degrades to ("", 0, 0.0).
    """
    if not prompt or not prompt.strip():
        return "", 0, 0.0

    pl = prompt.lower()
    if not force and not any(kw in pl for kw in _THEOREM_TKG_TRIGGER_KEYWORDS):
        return "", 0, 0.0

    raw_tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]{2,31}", prompt)
    seen: set[str] = set()
    tokens: list[str] = []
    for t in raw_tokens:
        tl = t.lower()
        if tl in _THEOREM_TKG_STOPWORDS:
            continue
        if tl not in seen:
            seen.add(tl)
            tokens.append(t)
        if len(tokens) >= 8:
            break
    if not tokens:
        return "", 0, 0.0

    fts_query = " OR ".join(f'"{t}"' for t in tokens)

    db = db_path or Path(os.environ.get("AXON_THEOREM_TKG_DB", str(DEFAULT_THEOREM_TKG_DB)))
    if not db.is_file():
        return "", 0, 0.0

    t0 = time.monotonic()
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=0.2)
        rows = conn.execute(
            "SELECT t.theorem_id, t.paper_id, t.kind, t.hypotheses, t.conclusion, t.proof_strategy, t.lean4_status "
            "FROM theorems_fts f "
            "JOIN theorems t ON t.theorem_id = f.theorem_id "
            "WHERE theorems_fts MATCH ? "
            "ORDER BY (bm25(theorems_fts) - 0.1 * COALESCE(t.priority_score, 0.0)) ASC "
            "LIMIT ?",
            (fts_query, limit),
        ).fetchall()
    except Exception:
        return "", 0, 0.0
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    if not rows:
        return "", 0, round((time.monotonic() - t0) * 1000, 2)

    elapsed_ms = round((time.monotonic() - t0) * 1000, 2)
    lines: list[str] = ["[THEOREM TKG GROUNDING]"]
    for row in rows:
        theorem_id = str(row[0] or "")
        paper_id = str(row[1] or "")
        kind = str(row[2] or "theorem")
        hypotheses = str(row[3] or "")[:120]
        conclusion = str(row[4] or "")[:120]
        proof_strategy = str(row[5] or "")[:120]
        lean4_status = str(row[6] or "")
        line = f"- {theorem_id} [{kind}] (paper {paper_id})"
        if hypotheses:
            line += f"\n    hypotheses: {hypotheses}"
        if conclusion:
            line += f"\n    conclusion: {conclusion}"
        if proof_strategy:
            line += f"\n    strategy: {proof_strategy}"
        if lean4_status:
            line += f"\n    lean4: {lean4_status}"
        lines.append(line)

    block = "\n".join(lines)[:850]
    return block, len(rows), elapsed_ms


def inject_research_tkg_grounding_into_body(
    body: dict[str, Any],
    *,
    api_shape: str = "openai",
    db_path: Path | None = None,
    theorem_db_path: Path | None = None,
    force: bool = False,
    disable: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Inject [RESEARCH TKG GROUNDING] and [THEOREM TKG GROUNDING] into the LAST USER message when relevant.

    The system prompt is NEVER mutated, so the shared KV prefix-cache is preserved.
    Never mutates the caller's dict."""
    meta: dict[str, Any] = {"hits": 0, "ms": 0.0, "theorem_hits": 0, "theorem_ms": 0.0}
    if disable or os.environ.get("AXON_RESEARCH_TKG_ENABLE", "1") == "0":
        return body, meta

    messages = body.get("messages")
    if not isinstance(messages, list):
        return body, meta

    # Find the LAST role=="user" message and extract its text
    last_user_idx = -1
    for i, m in enumerate(messages):
        if isinstance(m, dict) and str(m.get("role") or "").strip().lower() == "user":
            last_user_idx = i
    if last_user_idx < 0:
        return body, meta

    last_user_msg = messages[last_user_idx]
    if not isinstance(last_user_msg, dict):
        return body, meta

    c = last_user_msg.get("content")
    user_text = ""
    if isinstance(c, str):
        user_text = c
    elif isinstance(c, list):
        parts: list[str] = []
        for b in c:
            if isinstance(b, dict) and b.get("type") == "text":
                parts.append(str(b.get("text", "")))
        user_text = " ".join(parts)

    if not user_text.strip():
        return body, meta

    # Idempotency: check the last user message text (NOT the system prompt)
    _has_research_block = "[RESEARCH TKG GROUNDING]" in user_text
    _has_theorem_block = "[THEOREM TKG GROUNDING]" in user_text
    if _has_research_block and _has_theorem_block:
        return body, meta

    # Research TKG grounding
    r_block, r_hits, r_ms = "", 0, 0.0
    if not _has_research_block:
        r_block, r_hits, r_ms = query_research_tkg(user_text, db_path=db_path, force=force)
    meta["hits"] = r_hits
    meta["ms"] = r_ms

    # Theorem TKG grounding (Layer-1 Theorem & Proof Strategy TKG)
    t_block, t_hits, t_ms = "", 0, 0.0
    if not _has_theorem_block:
        t_block, t_hits, t_ms = query_theorem_tkg(user_text, db_path=theorem_db_path, force=force)
    meta["theorem_hits"] = t_hits
    meta["theorem_ms"] = t_ms

    # Bucket-1 218K TKG FTS5 grounding (fail-soft, read-only, system prompt untouched)
    b1_block, b1_hits, b1_ms = "", 0, 0.0
    if "[BUCKET1 TKG-200K GROUNDING]" not in user_text:
        _b1 = _get_bucket1_oracles()
        if _b1 is not None:
            try:
                b1_block, b1_hits, b1_ms = _b1.query_cere_tkg_200k(user_text, limit=2)
            except Exception:
                b1_block, b1_hits, b1_ms = "", 0, 0.0
    meta["tkg_200k_hits"] = b1_hits
    meta["tkg_200k_ms"] = b1_ms

    # Build the combined grounding block (research first, then theorem, then Bucket-1 200K TKG)
    parts: list[str] = []
    if r_hits > 0 and r_block:
        parts.append(r_block)
    if t_hits > 0 and t_block:
        parts.append(t_block)
    if b1_hits > 0 and b1_block:
        parts.append(b1_block)
    if not parts:
        return body, meta
    block = "\n\n".join(parts)

    # Shallow-copy messages list + last user message dict so caller's dict is never mutated.
    # Append the grounding block to the last user message; system prompt stays untouched.
    new_body = dict(body)
    new_msgs = list(messages)
    m_copy = dict(last_user_msg)
    if isinstance(c, str):
        m_copy["content"] = c + "\n\n" + block
    elif isinstance(c, list):
        m_copy["content"] = list(c) + [{"type": "text", "text": "\n\n" + block}]
    else:
        m_copy["content"] = block
    new_msgs[last_user_idx] = m_copy
    new_body["messages"] = new_msgs

    return new_body, meta



try:  # Wave 5 Pillar B (#417/#418/#427) — graceful when the module is absent
    from fusen_wave5_routing import (
        COMPLEXITY_FAST,
        COMPLEXITY_SYNTH,
        DualGpuThompsonRouter,
        LocalShareAutoPromoter,
    )

    _WAVE5_IMPORT_ERROR: Exception | None = None
except Exception as _exc:  # pragma: no cover - degraded mode
    DualGpuThompsonRouter = None  # type: ignore[assignment]
    LocalShareAutoPromoter = None  # type: ignore[assignment]
    COMPLEXITY_FAST = "fast_edit_verify"
    COMPLEXITY_SYNTH = "multi_file_synthesis"
    _WAVE5_IMPORT_ERROR = _exc

try:  # Wave 6 live wiring (#566/#610) — optional; never crash startup if absent
    from wave6_fusen_weightlab_ops import EpsilonGreedyModeDispatcher, EvoOffPeakScheduler, _as_utc

    _WAVE6_IMPORT_ERROR: Exception | None = None
except Exception as _exc:  # pragma: no cover - degraded mode
    EpsilonGreedyModeDispatcher = None  # type: ignore[assignment,misc]
    EvoOffPeakScheduler = None  # type: ignore[assignment,misc]
    _WAVE6_IMPORT_ERROR = _exc

try:  # Wave 6 O551 — shared-prefix canonicalization (never crash startup if absent)
    from shared_prefix_fanout import canonicalize_anthropic_payload as _shared_prefix_canonicalize
    from shared_prefix_fanout import handle_fanout_request

    _SHARED_PREFIX_IMPORT_ERROR: Exception | None = None
except Exception as _exc:  # pragma: no cover - degraded mode
    _shared_prefix_canonicalize = None  # type: ignore[assignment]

    def handle_fanout_request(body: dict, **_kw: Any) -> tuple[int, dict]:  # type: ignore[misc]
        return 503, {"error": "shared_prefix_fanout unavailable"}
    _SHARED_PREFIX_IMPORT_ERROR = _exc

try:  # optional trained selector (#566)
    from mode_ab_bench_and_selector import ModeSelectorModel
except Exception:  # pragma: no cover - degraded mode
    ModeSelectorModel = None  # type: ignore[assignment,misc]

DEFAULT_MODE_SELECTOR_PATH = "/var/lib/axon-forge/mode_selector_model.json"
WAVE6_EXPLORE_EPSILON = 0.05

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18496
DEFAULT_GPU0_URL = "http://127.0.0.1:18309"
DEFAULT_DECISION_URL = "http://127.0.0.1:18495"
DEFAULT_AGY_BRIDGE_URL = "http://127.0.0.1:18498"
DEFAULT_CEREWORLD_GRAFT_URL = "http://127.0.0.1:18499/v1/cereworld_graft/rank"
DEFAULT_GPU0_TOKEN_FILE = Path("/etc/cere-inkling-dev/qwen4.token")
DEFAULT_MEGAPC_URL = "http://127.0.0.1:18355"
DEFAULT_MEGAPC_MODEL = "qwen3.5:35b"
DEFAULT_MEGAPC_VISION_MODEL = "qwen2.5vl:7b"
DEFAULT_MEGAPC_VISION_FALLBACK_MODEL = "gemma4:e4b"
DEFAULT_MEGAPC_VLLM_URL = "http://100.119.214.115:11435"
DEFAULT_MEGAPC_VLLM_MODEL = "Qwen4-35B-A3B"
DEFAULT_MUSE_LOCAL_URL = "http://127.0.0.1:18315"
DEFAULT_MUSE_LOCAL_MODEL = "glimmer_1_5"
DEFAULT_WHISPER_URL = "http://100.119.214.115:8882/v1/audio/transcriptions"
DEFAULT_TTS_URL = "http://100.119.214.115:8881/v1/audio/speech"
DEFAULT_EVO_URL = "http://127.0.0.1:18351"
DEFAULT_GCP_URL = "http://127.0.0.1:18360"
DEFAULT_GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
DEFAULT_GEMINI_ENV_FILE = Path("/etc/axon-fusen/gemini.env")
DEFAULT_GEMINI_FLASH_MODEL = "gemini-3.8-flash"
DEFAULT_GEMINI_PRO_MODEL = "gemini-3.1-pro-preview"
GEMINI_UPSTREAM_MODEL_MAP: dict[str, str] = {
    "gemini-2.5-flash": DEFAULT_GEMINI_FLASH_MODEL,
    "gemini-2.5-pro": DEFAULT_GEMINI_PRO_MODEL,
    "claude-gemini-flash": DEFAULT_GEMINI_FLASH_MODEL,
    "claude-gemini-pro": DEFAULT_GEMINI_PRO_MODEL,
    "gemini-flash": DEFAULT_GEMINI_FLASH_MODEL,
    "gemini-pro": DEFAULT_GEMINI_PRO_MODEL,
}
EVO_BLACKOUT_TZ = ZoneInfo("America/New_York")
EVO_BLACKOUT_START_ET = (3, 50)  # 03:50 AM America/New_York
EVO_BLACKOUT_END_ET = (7, 5)     # 07:05 AM America/New_York
DEFAULT_LOOPGATE_URL = "http://127.0.0.1:3456"
DEFAULT_FORGE_INTEL = AXON_ROOT / "target" / "debug" / "forge-intel"
DEFAULT_ROUTING_LOG = Path("/var/lib/axon-forge/telemetry/fusen_routing.jsonl")
DEFAULT_MEMO_DB = Path("/var/lib/axon-forge/telemetry/fusen_memo.sqlite")
DEFAULT_RESEARCH_TKG_DB = Path("/var/lib/axon-forge/kg/research_tkg.sqlite")
DEFAULT_THEOREM_TKG_DB = Path("/var/lib/axon-forge/kg/theorem_tkg.sqlite")
DEFAULT_OPS_MAX_TOKENS = 512
DEFAULT_LONG_CONTEXT_CHARS = 120_000
DEFAULT_GPU0_MAX_CHARS = 160_000   # ~40K tokens; GPU 0 Inkling-2-Mini has 1M ctx
DEFAULT_QWEN_MAX_CHARS = 520_000   # ~130K tokens; GPU 1 Qwen3.8-Flash-Next has 262K ctx
# Domain-aware escalation: systems/security/compiler turns may ride local GPU 1 Qwen up to
# 1.25x the normal Qwen ceiling (650K chars) instead of stalling on slow frontier Claude.
DEFAULT_DOMAIN_QWEN_HEADROOM = 1.25
DEFAULT_POST_CRITIC_THRESHOLD = 0.72
DEFAULT_STALL_TIMEOUT_S = 90.0
DEFAULT_NOISE_STRIP_MIN_CHARS = 1500
DEFAULT_REREAD_MIN_CHARS = 800
DEFAULT_SCHEMA_MINIFY_DESC_CHARS = 200
FRONTIER_INPUT_USD_PER_TOKEN = 3.0 / 1_000_000.0
FRONTIER_OUTPUT_USD_PER_TOKEN = 15.0 / 1_000_000.0
GEMINI_FLASH_INPUT_USD_PER_TOKEN = 0.15 / 1_000_000.0
REREAD_DEDUP_STUB = "[fusen: identical content deduplicated — see latest turn]"

FUSEN_MODELS = [
    {
        "id": "fusen",
        "display_name": "Fusen (Auto-Cascade)",
        "description": "Fusen World unified intelligence: WASM -> GPU0/GPU1/5090/Evo Qwen4-35B-A3B -> Frontier auto-cascade",
        "mode": "auto",
    },
    {
        "id": "fusen-fast",
        "display_name": "Fusen Fast (Local-First)",
        "description": "Aggressive local-first speed lane (WASM + GPU0/GPU1/5090 Qwen4-35B-A3B; frontier only on failure)",
        "mode": "fast",
    },
    {
        "id": "fusen-max",
        "display_name": "Fusen Max (Deep Architecture)",
        "description": "Frontier-first deep reasoning with prompt canonicalization, stale-tool compaction, and circuit-breaker",
        "mode": "max",
    },
    {
        "id": "fusen-local",
        "display_name": "Fusen Local ($0 Private Fleet)",
        "description": "100% private $0 cloud spend: WASM -> GPU0 Qwen4-35B-A3B -> GPU1 Qwen4-35B-A3B -> RTX 5090 Qwen4-35B-A3B",
        "mode": "local",
    },
    {
        "id": "claude-fusen",
        "display_name": "Fusen (Auto-Cascade)",
        "description": "Claude Code picker alias for Fusen auto-cascade meta-model",
        "mode": "auto",
    },
    {
        "id": "claude-fusen-fast",
        "display_name": "Fusen Fast (Local-First)",
        "description": "Claude Code picker alias for Fusen Fast local-first lane",
        "mode": "fast",
    },
    {
        "id": "claude-fusen-max",
        "display_name": "Fusen Max (Deep Architecture)",
        "description": "Claude Code picker alias for Fusen Max frontier-first lane",
        "mode": "max",
    },
    {
        "id": "claude-fusen-local",
        "display_name": "Fusen Local ($0 Private Fleet)",
        "description": "Claude Code picker alias for Fusen Local ($0 private fleet)",
        "mode": "local",
    },
    {
        "id": "cereworld",
        "display_name": "CereWorld (Local-First)",
        "description": "CereWorld CereOmniMoE backbone (grafted experts + MTP distillation)",
        "mode": "local",
    },
    {
        "id": "cereworld-max",
        "display_name": "CereWorld Max (Deep Architecture)",
        "description": "CereWorld Max deep architecture lane on CereOmniMoE",
        "mode": "max",
    },
    {
        "id": "claude-cereworld",
        "display_name": "CereWorld (Claude Picker)",
        "description": "Claude Code picker alias for CereWorld",
        "mode": "local",
    },
    {
        "id": "claude-fusen-cereworld",
        "display_name": "CereWorld (Fusen Picker)",
        "description": "Claude Code picker alias for CereWorld local lane",
        "mode": "local",
    },
    {
        "id": "fusen-decision",
        "display_name": "Fusen Decision (1-Token Calibrated)",
        "description": "Jev-style single-forward-pass 1-token calibrated Bool/Choice/Score decision engine on warm GPU 0 (RLCD calibrated)",
        "mode": "decision",
    },
    {
        "id": "claude-fusen-decision",
        "display_name": "Fusen Decision (1-Token Calibrated)",
        "description": "Claude Code picker alias for 1-token calibrated Fusen Decision engine",
        "mode": "decision",
    },
    {
        "id": "gemini-2.5-pro",
        "display_name": "Google Gemini 2.5 Pro (via Loopgate)",
        "description": "Google Gemini 2.5 Pro routed through Fusen/Loopgate",
        "mode": "gemini-pro",
    },
    {
        "id": "gemini-2.5-flash",
        "display_name": "Google Gemini 2.5 Flash (via Loopgate)",
        "description": "Google Gemini 2.5 Flash routed through Fusen/Loopgate",
        "mode": "gemini-flash",
    },
    {
        "id": "claude-gemini-pro",
        "display_name": "Google Gemini 2.5 Pro (Claude Picker)",
        "description": "Claude Code picker alias for Google Gemini 2.5 Pro",
        "mode": "gemini-pro",
    },
    {
        "id": "claude-gemini-flash",
        "display_name": "Google Gemini 2.5 Flash (Claude Picker)",
        "description": "Claude Code picker alias for Google Gemini 2.5 Flash",
        "mode": "gemini-flash",
    },
    {"id": "muse-1.5", "display_name": "Muse Glimmer 1.5-30B (Local)", "description": "Meta Muse Glimmer 1.5 30B NVFP4 local $0 coding & vision specialist", "mode": "muse"},
    {"id": "muse-glimmer-1.5", "display_name": "Muse Glimmer 1.5-30B (Local)", "description": "Meta Muse Glimmer 1.5 30B NVFP4 local $0 coding & vision specialist", "mode": "muse"},
    {"id": "fusen-muse", "display_name": "Fusen Muse (Local)", "description": "Fusen routing to local $0 Muse Glimmer 1.5 30B NVFP4 specialist", "mode": "muse"},
    {"id": "claude-fusen-muse", "display_name": "Claude Fusen Muse (Local)", "description": "Claude Fusen routing to local $0 Muse Glimmer 1.5 30B NVFP4 specialist", "mode": "muse"},
]

_FUSEN_MODE_RE = re.compile(r"^(?:claude-)?fusen(?:-(fast|max|local|decision|plan))?$", re.IGNORECASE)
_GEMINI_MODEL_RE = re.compile(r"^(?:claude-)?gemini(?:-(?:2\.5-)?(pro|flash))?$", re.IGNORECASE)

# Explicit per-tier capability table so agentic tool-bearing requests never silently
# fail over to a 0-tool-call tier, and incompatible `output_config.effort` values are
# normalized before hitting local servers.
TIER_CAPABILITIES: dict[str, dict[str, Any]] = {
    "tier_1_gpu0_inkling": {"supports_tools": True, "max_ctx_tokens": 262144, "supports_effort_high": False},
    "tier_1_inkling_gpu0": {"supports_tools": True, "max_ctx_tokens": 262144, "supports_effort_high": False},
    "tier_1_inkling_local_only": {"supports_tools": True, "max_ctx_tokens": 262144, "supports_effort_high": False},
    "tier_2_qwen_local": {"supports_tools": True, "max_ctx_tokens": 262144, "supports_effort_high": False},
    "tier_2_megapc_5090_vllm": {"supports_tools": True, "max_ctx_tokens": 131072, "supports_effort_high": False},
    "tier_2_megapc_5090_vllm_hedged": {"supports_tools": True, "max_ctx_tokens": 131072, "supports_effort_high": False},
    "tier_2_megapc_5090": {"supports_tools": True, "max_ctx_tokens": 65536, "supports_effort_high": False},
    "tier_2_megapc_5090_vision": {"supports_tools": False, "max_ctx_tokens": 32768, "supports_effort_high": False},
    "tier_2_cere_evo": {"supports_tools": True, "max_ctx_tokens": 131072, "supports_effort_high": False},
    "tier_2_5_gemini_flash_longctx": {"supports_tools": True, "max_ctx_tokens": 1000000, "supports_effort_high": True},
    "tier_3_gemini": {"supports_tools": True, "max_ctx_tokens": 1000000, "supports_effort_high": True},
    "tier_3_frontier": {"supports_tools": True, "max_ctx_tokens": 200000, "supports_effort_high": True},
    "tier_3_agy_neon": {"supports_tools": True, "max_ctx_tokens": 200000, "supports_effort_high": True},
    # tier_2_muse_local hard context budget = 32768 (muse-glimmer-15.service /v1/chat/completions).
    # Declaring 131072 here would allow `max_tokens` overflows on large contexts and trigger an
    # HTTP 400 "input length + max_tokens exceeds max context length (32768)". Cap to 32768.
    "tier_2_muse_local": {"supports_tools": True, "max_ctx_tokens": 32768, "supports_effort_high": True},
}


class _EvoBlackoutError(RuntimeError):
    """Raised when an Evo route is blocked inside the 03:50-07:05 AM ET blackout window."""


def resolve_gemini_upstream_model(model_or_mode: str) -> str:
    """Map client Gemini aliases (e.g. `gemini-2.5-flash`) to live upstream Gemini targets."""
    raw = (model_or_mode or "").strip()
    low = raw.lower()
    if low in GEMINI_UPSTREAM_MODEL_MAP:
        return GEMINI_UPSTREAM_MODEL_MAP[low]
    if low in (DEFAULT_GEMINI_FLASH_MODEL, DEFAULT_GEMINI_PRO_MODEL):
        return low
    return raw or DEFAULT_GEMINI_FLASH_MODEL


def is_evo_blackout_et(now: datetime | None = None) -> tuple[bool, dict[str, Any]]:
    """Return `(in_blackout, meta)` for AMD Evo hard blackout [03:50, 07:05) America/New_York."""
    if now is None:
        dt_et = datetime.now(EVO_BLACKOUT_TZ)
    elif now.tzinfo is None:
        dt_et = now.replace(tzinfo=timezone.utc).astimezone(EVO_BLACKOUT_TZ)
    else:
        dt_et = now.astimezone(EVO_BLACKOUT_TZ)
    hhmm = (dt_et.hour, dt_et.minute)
    in_blackout = EVO_BLACKOUT_START_ET <= hhmm < EVO_BLACKOUT_END_ET
    return in_blackout, {
        "in_blackout": in_blackout,
        "now_et": dt_et.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "window_et": "03:50-07:05 America/New_York",
    }


_ET_ZONE = ZoneInfo("America/New_York")
DEFAULT_OAUTH_POOL_DB = Path("/root/.trainloop/oauth-credentials.db")


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _fmt_et(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.astimezone(_ET_ZONE).strftime("%Y-%m-%d %I:%M %p %Z")


def read_oauth_pool_quota(
    db_path: Path | str | None = None,
    *,
    now_utc: datetime | None = None,
    high_5h_pct: float = 85.0,
    high_7d_pct: float = 90.0,
) -> dict[str, Any]:
    """Read-only OAuth pool headroom, usage windows (5h/7d %), and reset timestamps from LoopGate SQLite."""
    now = now_utc or datetime.now(timezone.utc)
    env_db = os.environ.get("FUSEN_OAUTH_POOL_DB") or os.environ.get("OAUTH_CREDENTIALS_FILE") or ""
    if db_path is not None:
        p = Path(db_path)
    elif env_db:
        p = Path(env_db[:-5] + ".db") if env_db.endswith(".json") else Path(env_db)
    else:
        p = DEFAULT_OAUTH_POOL_DB

    empty = {
        "schema": "fusen.oauth.quota/1",
        "available": False,
        "ts_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ts_et": _fmt_et(now),
        "active_accounts": 0,
        "ready_accounts": 0,
        "cooling_accounts": 0,
        "exhausted_accounts": 0,
        "best_5h_pct": None,
        "best_7d_pct": None,
        "max_5h_pct": None,
        "max_7d_pct": None,
        "earliest_reset_iso": None,
        "earliest_reset_et": None,
        "pressure": "unknown",
        "recommend_local": False,
        "accounts": [],
    }
    if not p.exists():
        return empty

    conn = None
    try:
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=1.0)
        rows = conn.execute(
            "SELECT id, state, enabled, cooldown_until, ext FROM accounts WHERE provider = 'anthropic-oauth'"
        ).fetchall()
    except Exception:
        return empty
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    accounts_out: list[dict[str, Any]] = []
    ready_5h: list[float] = []
    ready_7d: list[float] = []
    all_5h: list[float] = []
    all_7d: list[float] = []
    reset_candidates: list[datetime] = []
    constrained_resets: list[datetime] = []
    ready_cnt = 0
    cooling_cnt = 0
    exhausted_cnt = 0

    for acc_id, state, enabled, cd_raw, ext_raw in rows:
        if not enabled or state not in ("active", "cooling"):
            continue
        try:
            ext = json.loads(ext_raw) if isinstance(ext_raw, str) and ext_raw else {}
        except Exception:
            ext = {}
        if not isinstance(ext, dict) or ext.get("superseded_by"):
            continue
        exp_dt = _parse_iso_utc(ext.get("expires_at"))
        if exp_dt is not None and exp_dt <= now:
            continue
        # Skip ancient stale rows (no expires_at and no recent 200 usage poll or recent verification)
        uw = ext.get("usage_window") if isinstance(ext.get("usage_window"), dict) else {}
        uw_ok = bool(uw and uw.get("last_poll_status") == 200)
        uw_dt = _parse_iso_utc(uw.get("last_poll_at") or uw.get("fetched_at")) if uw_ok else None
        uw_fresh = bool(uw_ok and (uw_dt is None or (now - uw_dt).total_seconds() <= 3600))
        if exp_dt is None and not uw_fresh:
            ver_dt = _parse_iso_utc(ext.get("verified_at"))
            if ver_dt is None or (now - ver_dt).total_seconds() > 8 * 3600:
                continue

        cd_dt = _parse_iso_utc(cd_raw)
        is_cooling = bool(state == "cooling" and cd_dt is not None and cd_dt > now)
        p5 = uw.get("five_hour_pct")
        p7 = uw.get("seven_day_pct")
        p5_f = float(p5) if isinstance(p5, (int, float)) and not isinstance(p5, bool) else None
        p7_f = float(p7) if isinstance(p7, (int, float)) and not isinstance(p7, bool) else None
        r5_dt = _parse_iso_utc(uw.get("five_hour_reset"))
        r7_dt = _parse_iso_utc(uw.get("seven_day_reset"))

        is_exhausted = bool((p5_f is not None and p5_f >= 98.0) or (p7_f is not None and p7_f >= 98.0))
        is_ready = (not is_cooling) and (not is_exhausted)
        if is_cooling:
            cooling_cnt += 1
            if cd_dt is not None:
                constrained_resets.append(cd_dt)
        elif is_exhausted:
            exhausted_cnt += 1
            if p5_f is not None and p5_f >= 98.0 and r5_dt is not None and r5_dt > now:
                constrained_resets.append(r5_dt)
            if p7_f is not None and p7_f >= 98.0 and r7_dt is not None and r7_dt > now:
                constrained_resets.append(r7_dt)
        else:
            ready_cnt += 1
            ready_5h.append(p5_f if p5_f is not None else 0.0)
            if p7_f is not None:
                ready_7d.append(p7_f)

        if p5_f is not None:
            all_5h.append(p5_f)
        if p7_f is not None:
            all_7d.append(p7_f)
        if r5_dt is not None and r5_dt > now:
            reset_candidates.append(r5_dt)
        elif r7_dt is not None and r7_dt > now:
            reset_candidates.append(r7_dt)

        accounts_out.append({
            "id": str(acc_id),
            "state": "cooling" if is_cooling else ("exhausted" if is_exhausted else "ready"),
            "ready": is_ready,
            "five_hour_pct": p5_f,
            "five_hour_reset_iso": r5_dt.isoformat() if r5_dt else None,
            "five_hour_reset_et": _fmt_et(r5_dt),
            "seven_day_pct": p7_f,
            "seven_day_reset_iso": r7_dt.isoformat() if r7_dt else None,
            "seven_day_reset_et": _fmt_et(r7_dt),
            "cooldown_until_iso": cd_dt.isoformat() if is_cooling and cd_dt else None,
            "cooldown_until_et": _fmt_et(cd_dt) if is_cooling and cd_dt else None,
            "expires_at_iso": exp_dt.isoformat() if exp_dt else None,
            "expires_at_et": _fmt_et(exp_dt),
        })

    active_cnt = len(accounts_out)
    best_5h = min(ready_5h) if ready_5h else (min(all_5h) if all_5h else None)
    best_7d = min(ready_7d) if ready_7d else (min(all_7d) if all_7d else None)
    max_5h = max(all_5h) if all_5h else None
    max_7d = max(all_7d) if all_7d else None
    earliest_reset = (
        min(constrained_resets)
        if (ready_cnt == 0 and constrained_resets)
        else (min(reset_candidates) if reset_candidates else None)
    )

    if active_cnt == 0 or ready_cnt == 0:
        pressure = "exhausted"
    elif (best_5h is not None and best_5h >= high_5h_pct) or (best_7d is not None and best_7d >= high_7d_pct):
        pressure = "high"
    elif (best_5h is not None and best_5h >= 65.0) or (best_7d is not None and best_7d >= 75.0):
        pressure = "moderate"
    else:
        pressure = "healthy"

    return {
        "schema": "fusen.oauth.quota/1",
        "available": True,
        "ts_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ts_et": _fmt_et(now),
        "active_accounts": active_cnt,
        "ready_accounts": ready_cnt,
        "cooling_accounts": cooling_cnt,
        "exhausted_accounts": exhausted_cnt,
        "best_5h_pct": round(best_5h, 1) if best_5h is not None else None,
        "best_7d_pct": round(best_7d, 1) if best_7d is not None else None,
        "max_5h_pct": round(max_5h, 1) if max_5h is not None else None,
        "max_7d_pct": round(max_7d, 1) if max_7d is not None else None,
        "earliest_reset_iso": earliest_reset.isoformat() if earliest_reset else None,
        "earliest_reset_et": _fmt_et(earliest_reset),
        "pressure": pressure,
        "recommend_local": pressure in ("exhausted", "high"),
        "accounts": accounts_out,
    }


def oauth_quota_to_headers(quota: dict[str, Any] | None) -> dict[str, str]:
    if not quota or not quota.get("available"):
        return {}
    hdrs: dict[str, str] = {
        "X-Loopgate-OAuth-Pool-Ready": f"{int(quota.get('ready_accounts') or 0)}/{int(quota.get('active_accounts') or 0)}",
        "X-Loopgate-OAuth-Pressure": str(quota.get("pressure") or "unknown"),
    }
    if quota.get("best_5h_pct") is not None:
        hdrs["X-Loopgate-OAuth-5h-Pct"] = str(quota["best_5h_pct"])
    if quota.get("best_7d_pct") is not None:
        hdrs["X-Loopgate-OAuth-7d-Pct"] = str(quota["best_7d_pct"])
    if quota.get("earliest_reset_iso"):
        hdrs["X-Loopgate-OAuth-Next-Reset"] = str(quota["earliest_reset_iso"])
    return hdrs


def cere_loop_gear_enabled() -> bool:
    """Gate X-Cere-Loop-Gear behind FUSEN_CERE_LOOP_GEAR_ENABLED=1 (default 0 for Qwen4)."""
    return os.environ.get("FUSEN_CERE_LOOP_GEAR_ENABLED", "0").strip() == "1"


_CERED_OPENAI_TOP_KEYS = frozenset({
    "chat_template_kwargs",
    "ebnf",
    "frequency_penalty",
    "ignore_eos",
    "logit_bias",
    "logprobs",
    "max_completion_tokens",
    "max_tokens",
    "messages",
    "min_p",
    "min_tokens",
    "model",
    "n",
    "parallel_tool_calls",
    "presence_penalty",
    "regex",
    "repetition_penalty",
    "response_format",
    "seed",
    "separate_reasoning",
    "stop",
    "stop_token_ids",
    "stream",
    "stream_options",
    "temperature",
    "thinking_budget",
    "tool_choice",
    "tools",
    "top_k",
    "top_logprobs",
    "top_p",
    "metadata",
    "prompt_cache_key",
    "prompt_cache_retention",
    "safety_identifier",
    "user",
})

CERED_MAX_TOKENS = 32768  # cered hard max_tokens limit; requests above clamp to avoid HTTP 400
CERED_DEFAULT_MAX_TOKENS = 32768  # match hard cap — local thinking models (cereworld) need full budget for write/edit JSON tool calls
# Hard output-token cap for the local Muse-Glimmer-1.5 endpoint (`muse-glimmer-15.service` on :18315
# uses `--context 32768`). Combined input+output must fit 32768; we cap output at 8192 so a
# `max_tokens` lifted by `CERED_DEFAULT_MAX_TOKENS` (32768) cannot overflow the KV budget.
MUSE_LOCAL_MAX_TOKENS = 8192

_CERED_MSG_KEYS_BY_ROLE: dict[str, frozenset[str]] = {
    "system": frozenset({"role", "content", "name"}),
    "developer": frozenset({"role", "content", "name"}),
    "user": frozenset({"role", "content", "name"}),
    "assistant": frozenset({"role", "content", "name", "reasoning_content", "tool_calls"}),
    "tool": frozenset({"role", "content", "name", "tool_call_id"}),
}

_BASH_TOOL_ALIASES = frozenset({"bash", "shell", "run_command", "execute_bash"})
_BASH_COMMAND_KEY_ALIASES = ("cmd", "script", "shell_command", "bash", "code")


def canonicalize_tool_arguments(fn_name: str, raw_args: Any) -> str:
    """Canonicalise assistant tool-call arguments to a deterministic JSON string.

    * dict  -> shallow copy; map bash aliases; json.dumps(sort_keys=True)
    * str   -> try json.loads (with ```json fence retry); if dict, apply bash alias map;
               if plain command string for a bash-like tool, wrap as {"command": ...};
               else return "{}"
    * other -> "{}"
    """
    is_bash = str(fn_name).lower() in _BASH_TOOL_ALIASES

    def _map_bash_alias(d: dict[str, Any]) -> dict[str, Any]:
        if is_bash and "command" not in d:
            for k in _BASH_COMMAND_KEY_ALIASES:
                if k in d:
                    d = dict(d)
                    d["command"] = d.pop(k)
                    break
        return d

    def _dump(d: dict[str, Any]) -> str:
        out = json.dumps(_map_bash_alias(d), sort_keys=True, separators=(",", ":"))
        _b1 = _get_bucket1_oracles()
        if _b1 is not None:
            try:
                _p_ok, _c_ok = _b1.validate_json_tool_args_bucket1(out)
                if not (_p_ok and _c_ok):
                    return "{}"
            except Exception:
                pass
        return out

    if isinstance(raw_args, dict):
        return _dump(raw_args)

    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return "{}"
        # Try direct JSON parse
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return _dump(parsed)
        except (json.JSONDecodeError, ValueError):
            pass
        # Try stripping markdown ```json ... ``` fences
        if s.startswith("```") and s.endswith("```"):
            inner = s.strip("`").strip()
            if inner.startswith("json"):
                inner = inner[4:].strip()
            try:
                parsed = json.loads(inner)
                if isinstance(parsed, dict):
                    return _dump(parsed)
            except (json.JSONDecodeError, ValueError):
                pass
        # Plain command string for bash-like tool
        if is_bash:
            return json.dumps({"command": s}, sort_keys=True, separators=(",", ":"))
        return "{}"

    return "{}"


def _flatten_content_parts_to_text(parts: list[Any]) -> str:
    chunks: list[str] = []
    for p in parts:
        if isinstance(p, str):
            chunks.append(p)
        elif isinstance(p, dict):
            if p.get("type") == "text" and isinstance(p.get("text"), str):
                chunks.append(p["text"])
            elif isinstance(p.get("text"), str):
                chunks.append(p["text"])
    return "".join(chunks)


def _sanitize_cered_content_parts(parts: list[Any]) -> list[dict[str, Any]]:
    clean_parts: list[dict[str, Any]] = []
    for p in parts:
        if isinstance(p, str):
            clean_parts.append({"type": "text", "text": p})
            continue
        if not isinstance(p, dict):
            continue
        ptype = str(p.get("type") or "").strip()
        if ptype == "text":
            clean_parts.append({"type": "text", "text": str(p.get("text") or "")})
        elif ptype == "image_url" and isinstance(p.get("image_url"), dict):
            iu = p["image_url"]
            url_val = iu.get("url")
            if isinstance(url_val, str) and url_val:
                clean_iu: dict[str, Any] = {"url": url_val}
                if iu.get("detail") == "auto":
                    clean_iu["detail"] = "auto"
                clean_parts.append({"type": "image_url", "image_url": clean_iu})
        elif ptype == "file" and isinstance(p.get("file"), dict):
            clean_parts.append({"type": "file", "file": dict(p["file"])})
    return clean_parts


def _sanitize_cered_openai_messages(messages: Any) -> list[dict[str, Any]]:
    if not isinstance(messages, list):
        return []
    out: list[dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user").strip()
        if role not in _CERED_MSG_KEYS_BY_ROLE:
            role = "user"
        allowed = _CERED_MSG_KEYS_BY_ROLE[role]
        cm: dict[str, Any] = {"role": role}
        if isinstance(m.get("name"), str) and m["name"]:
            cm["name"] = m["name"]
        if role == "tool":
            cm["tool_call_id"] = str(m.get("tool_call_id") or "")
        if role == "assistant":
            rc = m.get("reasoning_content")
            if not isinstance(rc, str) or not rc:
                r_alt = m.get("reasoning")
                if isinstance(r_alt, str) and r_alt:
                    rc = r_alt
            if isinstance(rc, str) and rc:
                cm["reasoning_content"] = rc
            tcs = m.get("tool_calls")
            if isinstance(tcs, list) and tcs:
                clean_tcs: list[dict[str, Any]] = []
                for idx, tc in enumerate(tcs):
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    fn_name = str(fn.get("name") or "").strip()
                    if not fn_name:
                        continue
                    raw_args = fn.get("arguments")
                    args_str = canonicalize_tool_arguments(fn_name, raw_args)
                    clean_tc: dict[str, Any] = {
                        "id": str(tc.get("id") or f"call_{idx}"),
                        "type": "function",
                        "function": {"name": fn_name, "arguments": args_str},
                    }
                    if isinstance(tc.get("index"), int) and tc["index"] >= 0:
                        clean_tc["index"] = tc["index"]
                    clean_tcs.append(clean_tc)
                if clean_tcs:
                    cm["tool_calls"] = clean_tcs
        content = m.get("content")
        if role in ("system", "developer", "assistant"):
            if isinstance(content, list):
                cm["content"] = _flatten_content_parts_to_text(content)
            elif content is None:
                cm["content"] = None if (role == "assistant" and cm.get("tool_calls")) else ""
            else:
                cm["content"] = str(content)
        else:
            # user / tool: string or clean parts array (no cache_control / unsupported keys)
            if isinstance(content, list):
                parts = _sanitize_cered_content_parts(content)
                if parts and any(p.get("type") != "text" for p in parts):
                    cm["content"] = parts
                else:
                    cm["content"] = _flatten_content_parts_to_text(parts) if parts else ""
            elif content is None:
                cm["content"] = ""
            else:
                cm["content"] = str(content)
        # Enforce strict key whitelist per role
        cm = {k: v for k, v in cm.items() if k in allowed}
        out.append(cm)
    return out


def _sanitize_cered_openai_tools(tools: Any) -> list[dict[str, Any]] | None:
    if not isinstance(tools, list) or not tools:
        return None
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for t in tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else None
        if not fn:
            continue
        name = str(fn.get("name") or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        clean_fn: dict[str, Any] = {"name": name}
        if isinstance(fn.get("description"), str):
            clean_fn["description"] = fn["description"]
        if isinstance(fn.get("parameters"), dict):
            clean_fn["parameters"] = fn["parameters"]
        if isinstance(fn.get("strict"), bool):
            clean_fn["strict"] = fn["strict"]
        out.append({"type": "function", "function": clean_fn})
        if len(out) >= 128:
            break
    return out if out else None


def sanitize_qwen4_payload(
    body: dict[str, Any],
    *,
    target_model: str,
    api_shape: str = "openai",
) -> dict[str, Any]:
    """Sanitize request payload for CERE Qwen4 (`cered` validate.rs strict subset) so 400s never fire on failover."""
    has_tools = bool(body.get("tools"))
    if api_shape == "openai":
        payload = {k: v for k, v in body.items() if k in _CERED_OPENAI_TOP_KEYS}
        if "messages" in payload:
            payload["messages"] = _sanitize_cered_openai_messages(payload["messages"])
        if "tools" in payload:
            clean_tools = _sanitize_cered_openai_tools(payload["tools"])
            if clean_tools:
                payload["tools"] = clean_tools
            else:
                payload.pop("tools", None)
                payload.pop("tool_choice", None)
        if "stream_options" in payload:
            if payload.get("stream") is True and isinstance(payload["stream_options"], dict):
                so = {k: v for k, v in payload["stream_options"].items() if k in ("include_usage", "include_obfuscation")}
                if so:
                    payload["stream_options"] = so
                else:
                    payload.pop("stream_options", None)
            else:
                payload.pop("stream_options", None)
        for tok_k in ("max_tokens", "max_completion_tokens"):
            if tok_k in payload:
                val = payload[tok_k]
                if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                    payload.pop(tok_k, None)
                elif val > CERED_MAX_TOKENS:
                    payload[tok_k] = CERED_MAX_TOKENS
                elif has_tools and 1024 <= val < CERED_MAX_TOKENS:
                    # lift mid-sized caps so thinking + large tool-call arguments do not truncate
                    # (tiny canary/probe caps < 1024 preserved)
                    payload[tok_k] = CERED_MAX_TOKENS
        if "max_tokens" not in payload and "max_completion_tokens" not in payload:
            payload["max_tokens"] = CERED_DEFAULT_MAX_TOKENS
        # Universal cered invariant: thinking_budget REQUIRES chat_template_kwargs.enable_thinking = True
        if "thinking_budget" in payload:
            _ctk = dict(payload.get("chat_template_kwargs") or {}) if isinstance(payload.get("chat_template_kwargs"), dict) else {}
            if _ctk.get("enable_thinking") is False:
                payload.pop("thinking_budget", None)
            else:
                _ctk["enable_thinking"] = True
                payload["chat_template_kwargs"] = _ctk
                payload.setdefault("separate_reasoning", False)
        # Ensure cered populates content (not just reasoning_content) when thinking is enabled
        if isinstance(payload.get("chat_template_kwargs"), dict) and payload["chat_template_kwargs"].get("enable_thinking") is True and "separate_reasoning" not in payload:
            payload["separate_reasoning"] = False
    else:
        payload = {k: v for k, v in body.items() if k not in ("reasoning", "reasoning_effort", "store")}
        if payload.get("max_tokens") is None:
            payload["max_tokens"] = CERED_DEFAULT_MAX_TOKENS
        else:
            _mt = payload["max_tokens"]
            if isinstance(_mt, int) and not isinstance(_mt, bool):
                if _mt > CERED_MAX_TOKENS:
                    payload["max_tokens"] = CERED_MAX_TOKENS
                elif has_tools and 1024 <= _mt < CERED_MAX_TOKENS:
                    # lift mid-sized caps so thinking + large tool-call arguments do not truncate
                    payload["max_tokens"] = CERED_MAX_TOKENS

        # cered's chat template fails to render (400 template_error) when Anthropic
        # `output_config.effort` (low/medium/high) is forwarded from claude-code; dropping
        # it returns HTTP 200 cleanly while preserving non-effort fields (e.g. `format`).
        # Clean a copy; never mutate caller body.
        oc = payload.get("output_config")
        if isinstance(oc, dict):
            oc_clean = dict(oc)
            oc_clean.pop("effort", None)
            if oc_clean:
                payload["output_config"] = oc_clean
            else:
                payload.pop("output_config", None)

        # `cered` rejects deferred tools (claude-code defer_loading) and inline mid-conversation
        # system/developer messages (chat template_error). Clean a copy; never mutate caller body.
        tools = payload.get("tools")
        if isinstance(tools, list):
            clean_tools: list[Any] = []
            for t in tools:
                if isinstance(t, dict):
                    clean_t = dict(t)
                    clean_t.pop("defer_loading", None)
                    clean_tools.append(clean_t)
                else:
                    clean_tools.append(t)
            payload["tools"] = clean_tools

        messages = payload.get("messages")
        if isinstance(messages, list):
            kept_messages: list[Any] = []
            inline_system_texts: list[str] = []
            for m in messages:
                if isinstance(m, dict) and str(m.get("role") or "").strip().lower() in ("system", "developer"):
                    content = m.get("content")
                    if isinstance(content, list):
                        text = _flatten_content_parts_to_text(content).strip()
                    elif isinstance(content, str):
                        text = content.strip()
                    else:
                        text = ""
                    if text:
                        inline_system_texts.append(text)
                else:
                    kept_messages.append(m)
            if inline_system_texts:
                existing_sys = payload.get("system")
                if isinstance(existing_sys, str) and existing_sys.strip():
                    payload["system"] = existing_sys + "\n" + "\n".join(inline_system_texts)
                elif isinstance(existing_sys, list):
                    sys_copy = list(existing_sys)
                    for text in inline_system_texts:
                        sys_copy.append({"type": "text", "text": text})
                    payload["system"] = sys_copy
                else:
                    payload["system"] = "\n".join(inline_system_texts)
            payload["messages"] = kept_messages

    payload["model"] = target_model
    effort = str(body.get("reasoning_effort") or "").strip().lower()
    if not effort and isinstance(body.get("reasoning"), dict):
        effort = str(body["reasoning"].get("effort") or "").strip().lower()
    if effort in ("none", "off", "minimal"):
        ctk = (
            dict(payload.get("chat_template_kwargs") or {})
            if isinstance(payload.get("chat_template_kwargs"), dict)
            else {}
        )
        ctk.setdefault("enable_thinking", False)
        payload["chat_template_kwargs"] = ctk
    return payload


def _sanitize_cered_body(
    body: dict[str, Any],
    *,
    is_openai: bool = True,
    target_model: str | None = None,
) -> dict[str, Any]:
    """Thin backward-compatible wrapper over :func:`sanitize_qwen4_payload`.

    Preserves the historical ``_sanitize_cered_body(body, is_openai=...)`` calling
    convention: ``is_openai=True`` maps to ``api_shape="openai"``, ``is_openai=False``
    maps to ``api_shape="anthropic"``. ``target_model`` defaults to the body's model.
    """
    return sanitize_qwen4_payload(
        body,
        target_model=target_model or str(body.get("model") or "Qwen4-35B-A3B"),
        api_shape="openai" if is_openai else "anthropic",
    )


def filter_qwen_tee_headers(
    incoming_headers: dict[str, str],
    *,
    loop_gear_enabled: bool | None = None,
) -> dict[str, str]:
    """Filter client headers before forwarding to GPU-1 Qwen4 tee (strip loop-gear unless enabled)."""
    enabled = cere_loop_gear_enabled() if loop_gear_enabled is None else bool(loop_gear_enabled)
    drop_hdrs = {"authorization", "x-api-key"}
    if not enabled:
        drop_hdrs.update({"x-cere-loop-gear", "x-cere-diag-code"})
    return {k: v for k, v in incoming_headers.items() if k.lower() not in drop_hdrs}


def tier_supports_tools(tier_name: str) -> bool:
    cap = TIER_CAPABILITIES.get(tier_name)
    if cap is None:
        return True
    return bool(cap.get("supports_tools", True))


def tier_supports_effort_high(tier_name: str) -> bool:
    cap = TIER_CAPABILITIES.get(tier_name)
    if cap is None:
        return False
    return bool(cap.get("supports_effort_high", False))


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


_ARCH_DEPLOYMENTS_KEY_SLOTS = (
    "qwen4_35b_gdn_band4",
    "qwen4_35b_gdn_l38",
    "eco_fusen_router_bandit",
    "goedel_prm_linearize",
    "uitars_vla_action_head",
)


def _arch_deployments_health_summary(
    manifest_path: Path = Path("/var/lib/axon-forge/arch_deployments/active_arch_deployments.json"),
) -> dict[str, Any]:
    """Fail-open health probe for active architecture deployments.

    Reads *manifest_path* without ever raising.  Returns a summary dict with
    ``present``, ``active_slots_count``, ``updated_utc``, and ``key_slots``
    (slot → version) for the five key slots tracked by the router.
    """
    result: dict[str, Any] = {
        "present": False,
        "active_slots_count": 0,
        "updated_utc": "",
        "key_slots": {},
    }
    try:
        if not manifest_path.is_file():
            return result
        raw = manifest_path.read_text(encoding="utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            return result
        result["present"] = True
        result["updated_utc"] = str(data.get("updated_utc", ""))
        slots = data.get("slots") or data.get("active_slots") or {}
        if isinstance(slots, dict):
            result["active_slots_count"] = len(slots)
            for key_slot in _ARCH_DEPLOYMENTS_KEY_SLOTS:
                entry = slots.get(key_slot)
                if isinstance(entry, dict):
                    result["key_slots"][key_slot] = str(entry.get("version", ""))
                elif entry is not None:
                    result["key_slots"][key_slot] = str(entry)
        elif isinstance(slots, list):
            result["active_slots_count"] = len(slots)
            for item in slots:
                if isinstance(item, dict):
                    name = item.get("name") or item.get("slot") or ""
                    if name in _ARCH_DEPLOYMENTS_KEY_SLOTS:
                        result["key_slots"][name] = str(item.get("version", ""))
    except Exception:
        pass
    return result


try:  # Pillar 1 #201-#210 opt-in hooks (clean stdlib module; never fatal)
    import hotpath_cutover_p201_210 as _p1
except Exception:  # pragma: no cover
    _p1 = None

_P1_SLICER: Any = None
_P1_TTL: Any = None
_P1_PRECOMPACT: Any = None
_P1_MULTIHEAD: Any = None


def _p1_singleton(name: str, factory: Any) -> Any:
    g = globals()
    if g.get(name) is None and _p1 is not None:
        g[name] = factory()
    return g.get(name)


def p1_plan_turn(body: dict[str, Any]) -> int:
    """#205: 1-based turn index of a fusen-plan session (assistant messages + 1)."""
    return 1 + sum(1 for m in (body.get("messages") or []) if isinstance(m, dict) and m.get("role") == "assistant")


def p1_preprocess_body(body: dict[str, Any], incoming_headers: dict[str, str] | None = None) -> tuple[dict[str, Any], dict[str, int]]:
    """#204 AST slicer + #209 local pre-compactor + #208 auto-1h TTL (each env opt-in; no-op when off)."""
    info = {"tokens_saved": 0, "compacted": 0, "ttl_upgraded": 0}
    if _p1 is None or not isinstance(body, dict):
        return body, info
    try:
        slicer = _p1_singleton("_P1_SLICER", _p1.AstSurgicalSlicerMiddleware)
        if slicer is not None and slicer.enabled:
            res = slicer.process(body.get("messages") or [])
            if res["sliced"]:
                body = {**body, "messages": res["messages"]}
                info["tokens_saved"] = int(res["tokens_saved"])
        comp = _p1_singleton("_P1_PRECOMPACT", _p1.LocalPreCompactorMiddleware)
        if comp is not None and comp.enabled:
            rep_ = comp.maybe_compact(body)
            if rep_["compacted"]:
                body = rep_["body"]
                info["compacted"] = 1
        up = _p1_singleton("_P1_TTL", _p1.DynamicCacheTtlUpgrader)
        if up is not None and up.enabled:
            turns = p1_plan_turn(body)
            elapsed = float((incoming_headers or {}).get("x-fusen-session-elapsed-s") or 0.0)
            new_body = up.upgrade_body(body, turns, elapsed)
            if new_body is not body:
                body = new_body
                info["ttl_upgraded"] = 1
    except Exception:
        pass
    return body, info


def p1_multihead_decide(prompt: str, context: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """#210: single decide_multihead RPC (opt-in via FUSEN_P210_ENABLED); None when disabled."""
    cli = _p1_singleton("_P1_MULTIHEAD", _p1.MultiheadDecisionClient) if _p1 is not None else None
    if cli is None or not cli.enabled:
        return None
    return cli.decide(prompt, context)


def smallmodel_shadow_route(prompt: str, *, force: bool = False) -> dict[str, Any] | None:
    """Opt-in sub-5ms `axon-small-router` JEPA->Jev->Escalate route hint (FUSEN_SMALLMODEL_SHADOW=1)."""
    if not force and os.environ.get("FUSEN_SMALLMODEL_SHADOW", "0") != "1":
        return None
    try:
        import axon_smallmodel_infer as _sm_infer

        if os.environ.get("FUSEN_SMALLMODEL_CASCADE", "0") == "1":
            return _sm_infer.decide_cascade(
                "axon-small-router",
                prompt[:1024],
                ["fast_local", "deep_escalation"],
                jepa_confidence_threshold=0.90,
                jev_confidence_threshold=0.70,
            )
        return _sm_infer.shadow_route_hint(prompt)
    except Exception:
        return None


_COMP_MATH_BUDGET_RE = re.compile(
    r"\b(?:aime|olympiad|putnam|imo|lean\s*4|theorem|lemma|prove\s+that|induction|diophantine"
    r"|combinatorics|polynomial|eigenvalue|integral|differential\s+equation)\b",
    flags=re.IGNORECASE,
)
_STEM_CODE_BUDGET_RE = re.compile(
    r"\b(?:multiple\s+choice|def\s+\w+\s*\(|class\s+\w+|traceback|exception|refactor|debug"
    r"|algorithm|complexity|physics|chemistry|biology|circuit|quantum|thermodynamics)\b",
    flags=re.IGNORECASE,
)
_MCQ_OPTIONS_RE = re.compile(r"\([a-j]\)\s+.+\([b-j]\)", flags=re.IGNORECASE | re.DOTALL)
_LONG_FORMAT_RE = re.compile(
    r"\b(?:write|essay|story|paragraph|bullet|section|json|format|constraint)\b",
    flags=re.IGNORECASE,
)


def classify_problem_token_budget(
    prompt: str,
    phase: str,
    domain: str,
    has_tools: bool = False,
) -> dict[str, Any]:
    """Classify problem type & difficulty -> (tier, soft_think_budget, hard_max_tokens, answer_reserve) in <0.1ms."""
    raw = prompt or ""
    low = raw.lower()
    if (
        _COMP_MATH_BUDGET_RE.search(low)
        or "\\frac{" in low
        or "\\dfrac{" in low
        or "\\sum_" in low
        or "\\int_" in low
        or "\\boxed{" in low
        or phase == "plan_arch"
    ):
        return {
            "tier": "competition_math_arch",
            "soft_think_budget": 16384,
            "hard_max_tokens": 32768,
            "answer_reserve": 1024,
        }
    if has_tools:
        return {
            "tier": "tool_agent",
            "soft_think_budget": 4096,
            "hard_max_tokens": 16384,
            "answer_reserve": 1024,
        }
    if domain == "systems_security_compiler":
        if len(raw) >= 24000:
            return {
                "tier": "systems_security_deep",
                "soft_think_budget": 8192,
                "hard_max_tokens": 32768,
                "answer_reserve": 4096,
            }
        if len(raw) >= 8000:
            return {
                "tier": "systems_security_deep",
                "soft_think_budget": 6144,
                "hard_max_tokens": 16384,
                "answer_reserve": 2048,
            }
        return {
            "tier": "systems_security_deep",
            "soft_think_budget": 4096,
            "hard_max_tokens": 12288,
            "answer_reserve": 2048,
        }
    if (
        _STEM_CODE_BUDGET_RE.search(low)
        or _MCQ_OPTIONS_RE.search(low)
        or phase == "edit_refactor"
    ):
        return {
            "tier": "stem_code_edit",
            "soft_think_budget": 3072,
            "hard_max_tokens": 8192,
            "answer_reserve": 512,
        }
    if phase == "ops_parse_commit" or (len(low) < 160 and not _LONG_FORMAT_RE.search(low)):
        return {
            "tier": "ops_short_qa",
            "soft_think_budget": 512,
            "hard_max_tokens": 2048,
            "answer_reserve": 256,
        }
    return {
        "tier": "format_general",
        "soft_think_budget": 1536,
        "hard_max_tokens": 4096,
        "answer_reserve": 512,
    }


def _parse_fusen_mode_py(model_id: str) -> str:
    """Map `(claude-)?fusen(-fast|-max|-local)?`, `(claude-)?cereworld-*`, or `(claude-)?gemini-*` -> routing mode."""
    mg = _GEMINI_MODEL_RE.match((model_id or "").strip())
    if mg:
        tier = (mg.group(1) or "pro").lower()
        return f"gemini-{tier}"
    
    clean_id = (model_id or "").strip().lower()
    # CereWorld / CereOmniMoE family explicit resolution
    if clean_id in ("cereworld", "claude-cereworld", "cereworld-local", "claude-fusen-cereworld"):
        return "local"
    if clean_id == "cereworld-fast":
        return "fast"
    if clean_id == "cereworld-max":
        return "max"
    if clean_id in ("muse-1.5", "muse-glimmer-1.5", "fusen-muse", "claude-fusen-muse"):
        return "muse"

    m = _FUSEN_MODE_RE.match(clean_id)
    if not m:
        return "auto"
    return (m.group(1) or "auto").lower()


_DOMAIN_SYSTEMS_RE = re.compile(
    r"\b(?:compiler|llvm|rustc|axon|kernel|cuda|blackwell|sm120|nvfp4|security|exploit|vulnerability"
    r"|pentest|harness|micode|rsi|editswap|weightlab|loopgate|fusen|reverse[\s-]+engineering"
    r"|syscall|ebpf|assembly|wasm|avx2|avx512|avx512f|simd|evex|zmm|microkernel|rdna|gfx1151"
    r"|kfd|aql|cwsr|ssrf|injection|lto|raft|consensus|deadlock|cryptography|modular)\b",
    re.IGNORECASE,
)
_DOMAIN_WEB_RE = re.compile(
    r"\b(?:react|next\.?js|css|html|tailwind|vue|svelte|frontend|landing\s+page|express|fastapi|django"
    r"|crud|rest\s+api|dashboard|ui\s+component|typescript\s+app|sql\s+query)\b",
    re.IGNORECASE,
)


def _classify_escalation_domain_py(prompt: str) -> str:
    """Pure classifier: `systems_security_compiler` | `web_app_dev` | `general`.

    Frontier Claude shows 27-73 s slowdowns on systems/security/compiler/harness/RSI/CUDA/kernel
    prompts, while normal web/app dev escalations to Sonnet stay fast. Systems keywords win ties.
    """
    text = prompt or ""
    if _DOMAIN_SYSTEMS_RE.search(text):
        return "systems_security_compiler"
    if _DOMAIN_WEB_RE.search(text):
        return "web_app_dev"
    return "general"


# Lever #3: Optional native C/LLVM-LTO acceleration via `axon-polyglot` (opt-out via
# `FUSEN_DISABLE_POLYGLOT_ACCEL=1`; 100% identical pure-Python fallback if unavailable).
_POLYGLOT_ACCEL: Any = None
parse_fusen_mode = _parse_fusen_mode_py
classify_escalation_domain = _classify_escalation_domain_py
score_prompt_complexity: Callable[..., float] | None = None
try:
    if os.environ.get("FUSEN_DISABLE_POLYGLOT_ACCEL", "").strip().lower() not in ("1", "true", "yes", "on"):
        import fusen_polyglot_accel as _fpa

        _POLYGLOT_ACCEL = _fpa.get_default_accel()
        if _POLYGLOT_ACCEL.is_accelerated():
            _polyglot_parse_mode = _POLYGLOT_ACCEL.parse_fusen_mode

            def _parse_fusen_mode_accel(model_id: str) -> str:
                clean_id = (model_id or "").strip().lower()
                if clean_id in ("cereworld", "claude-cereworld", "cereworld-local", "claude-fusen-cereworld"):
                    return "local"
                if clean_id == "cereworld-fast":
                    return "fast"
                if clean_id == "cereworld-max":
                    return "max"
                if clean_id in ("muse-1.5", "muse-glimmer-1.5", "fusen-muse", "claude-fusen-muse"):
                    return "muse"
                return _polyglot_parse_mode(model_id)

            parse_fusen_mode = _parse_fusen_mode_accel
            classify_escalation_domain = _POLYGLOT_ACCEL.classify_escalation_domain
        score_prompt_complexity = _POLYGLOT_ACCEL.score_complexity
except Exception:  # pragma: no cover - degraded mode
    _POLYGLOT_ACCEL = None


def _load_gemini_api_key() -> str:
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    if DEFAULT_GEMINI_ENV_FILE.is_file():
        for ln in DEFAULT_GEMINI_ENV_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "=" in ln and not ln.strip().startswith("#"):
                k, v = ln.split("=", 1)
                if k.strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY") and v.strip():
                    return v.strip().strip('"').strip("'")
    return ""


def _has_image_blocks(body: dict[str, Any]) -> bool:
    """Detect Anthropic (`type == 'image'`) or OpenAI (`type == 'image_url'`/`input_image`) image blocks."""
    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, list):
            for b in c:
                if isinstance(b, dict) and b.get("type") in ("image", "image_url", "input_image"):
                    return True
    return False


def _convert_image_block_to_openai(b: dict[str, Any]) -> dict[str, Any] | None:
    """Convert an Anthropic `image` block or OpenAI `image_url` block into OpenAI `image_url` format."""
    btype = b.get("type")
    if btype == "image_url":
        iu = b.get("image_url")
        if isinstance(iu, str):
            return {"type": "image_url", "image_url": {"url": iu}}
        if isinstance(iu, dict) and iu.get("url"):
            return {"type": "image_url", "image_url": dict(iu)}
        return None
    if btype == "input_image":
        url = b.get("image_url") or b.get("url")
        if isinstance(url, str) and url:
            return {"type": "image_url", "image_url": {"url": url}}
        return None
    if btype == "image":
        src = b.get("source")
        if isinstance(src, dict):
            stype = src.get("type", "base64")
            if stype == "base64" and src.get("data"):
                media_type = str(src.get("media_type") or "image/png")
                data = str(src.get("data"))
                return {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{data}"}}
            if stype == "url" and src.get("url"):
                return {"type": "image_url", "image_url": {"url": str(src["url"])}}
        if isinstance(b.get("url"), str):
            return {"type": "image_url", "image_url": {"url": str(b["url"])}}
    return None


def _flatten_tool_result_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, dict):
                parts.append(json.dumps(item, ensure_ascii=False))
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def _anthropic_to_openai_tools(body: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert Anthropic `tools[]` (or passthrough OpenAI `tools[]`) into OpenAI function tools."""
    raw_tools = body.get("tools")
    if not isinstance(raw_tools, list) or not raw_tools:
        return []
    out: list[dict[str, Any]] = []
    for t in raw_tools:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            out.append(t)
            continue
        name = str(t.get("name") or "").strip()
        if not name:
            continue
        fn_obj: dict[str, Any] = {
            "name": name,
            "parameters": t.get("input_schema") if isinstance(t.get("input_schema"), dict) else {"type": "object", "properties": {}},
        }
        desc = t.get("description")
        if isinstance(desc, str) and desc:
            fn_obj["description"] = desc
        out.append({"type": "function", "function": fn_obj})
    return out


def _anthropic_to_openai_tool_choice(body: dict[str, Any]) -> Any:
    tc = body.get("tool_choice")
    if tc is None:
        return None
    if isinstance(tc, str):
        return tc
    if isinstance(tc, dict):
        t = str(tc.get("type") or "").lower()
        if t == "auto":
            return "auto"
        if t == "any":
            return "required"
        if t == "none":
            return "none"
        if t == "tool" and tc.get("name"):
            return {"type": "function", "function": {"name": str(tc["name"])}}
        if t == "function" and isinstance(tc.get("function"), dict):
            return tc
    return None


def _anthropic_to_openai_messages(body: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Convert Anthropic `/v1/messages` payload (`system` + `messages[]`) into OpenAI `messages[]`,
    faithfully preserving image blocks (`image` -> OpenAI `image_url` data URI), assistant
    `tool_use` blocks -> OpenAI `tool_calls`, and user `tool_result` blocks -> `role: "tool"`.
    Inline system/developer messages are folded into a single leading system message (index 0)
    so no `role: "system"` appears after conversation messages (cered chat template requirement).
    """
    out: list[dict[str, Any]] = []

    def _ensure_leading_system(text: str) -> None:
        text = text.strip()
        if not text:
            return
        if out and out[0].get("role") == "system":
            existing = str(out[0].get("content") or "").strip()
            out[0]["content"] = (existing + "\n" + text) if existing else text
        else:
            out.insert(0, {"role": "system", "content": text})

    sys_p = body.get("system")
    if isinstance(sys_p, str):
        _ensure_leading_system(sys_p)
    elif isinstance(sys_p, list):
        txt = "\n".join(str(b.get("text", "")) for b in sys_p if isinstance(b, dict) and b.get("type") == "text")
        _ensure_leading_system(txt)

    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", "user")).strip().lower()
        c = m.get("content")

        # claude-code sometimes injects inline system/developer messages mid-conversation;
        # fold them into the leading system message rather than leaving them in messages[].
        if role in ("system", "developer"):
            if isinstance(c, list):
                parts = [str(b.get("text", "")) for b in c if isinstance(b, dict) and b.get("type") == "text"]
                txt = "\n".join(p for p in parts if p)
            elif isinstance(c, str):
                txt = c
            else:
                txt = ""
            _ensure_leading_system(txt)
            continue

        if isinstance(c, str):
            out.append({"role": role, "content": c})
        elif isinstance(c, list):
            if role == "assistant":
                text_parts: list[str] = []
                oai_tcs: list[dict[str, Any]] = []
                for idx, b in enumerate(c):
                    if not isinstance(b, dict):
                        continue
                    btype = b.get("type")
                    if btype == "text":
                        text_parts.append(str(b.get("text", "")))
                    elif btype == "tool_use":
                        tc_id = str(b.get("id") or f"call_{uuid.uuid4().hex[:12]}")
                        tc_name = str(b.get("name") or "")
                        tc_input = b.get("input")
                        args_str = tc_input if isinstance(tc_input, str) else json.dumps(tc_input if tc_input is not None else {}, ensure_ascii=False)
                        oai_tcs.append({
                            "id": tc_id,
                            "index": idx,
                            "type": "function",
                            "function": {"name": tc_name, "arguments": args_str},
                        })
                msg_obj: dict[str, Any] = {"role": "assistant", "content": "\n".join(text_parts) if text_parts else (None if oai_tcs else "")}
                if oai_tcs:
                    msg_obj["tool_calls"] = oai_tcs
                out.append(msg_obj)
                continue

            # User message: emit `tool_result` blocks as OpenAI `role: "tool"` messages
            tool_results = [b for b in c if isinstance(b, dict) and b.get("type") == "tool_result"]
            other_blocks = [b for b in c if isinstance(b, dict) and b.get("type") != "tool_result"]
            for tr in tool_results:
                out.append({
                    "role": "tool",
                    "tool_call_id": str(tr.get("tool_use_id") or ""),
                    "content": _flatten_tool_result_content(tr.get("content")),
                })
            if not other_blocks:
                continue

            has_img = any(
                b.get("type") in ("image", "image_url", "input_image")
                for b in other_blocks
            )
            if has_img:
                mm_parts: list[dict[str, Any]] = []
                for b in other_blocks:
                    btype = b.get("type")
                    if btype == "text":
                        mm_parts.append({"type": "text", "text": str(b.get("text", ""))})
                    elif btype in ("image", "image_url", "input_image"):
                        conv = _convert_image_block_to_openai(b)
                        if conv is not None:
                            mm_parts.append(conv)
                out.append({"role": role, "content": mm_parts})
            else:
                parts = [str(b.get("text", "")) for b in other_blocks if b.get("type") == "text"]
                if parts:
                    out.append({"role": role, "content": "\n".join(parts)})
    return out


def _normalize_gemini_schema(obj: Any) -> Any:
    """Recursively converts Gemini JSON Schema uppercase type strings to lowercase JSON Schema strings."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == "type" and isinstance(v, str):
                out[k] = v.lower()
            elif k in ("properties", "$defs", "definitions", "items") and isinstance(v, (dict, list)):
                out[k] = _normalize_gemini_schema(v)
            else:
                out[k] = _normalize_gemini_schema(v)
        return out
    elif isinstance(obj, list):
        return [_normalize_gemini_schema(item) for item in obj]
    return obj


def _extract_function_responses(
    parts: list[Any],
    messages: list[dict[str, Any]],
    id_map: dict[str, str],
) -> None:
    """Appends tool response messages for each functionResponse part in parts."""
    for part in parts:
        if not isinstance(part, dict) or "functionResponse" not in part:
            continue
        fr = part.get("functionResponse")
        if not isinstance(fr, dict):
            continue
        name = str(fr.get("name", "")).strip()
        payload = json.dumps(fr.get("response", {}), separators=(",", ":"))
        rid = fr.get("id")
        if rid:
            tool_call_id = str(id_map.get(str(rid), str(rid)))
        elif name:
            tool_call_id = str(id_map.get(name, f"toolu_{name}"))
        else:
            tool_call_id = f"toolu_{uuid.uuid4().hex[:20]}"
        messages.append({"role": "tool", "tool_call_id": tool_call_id, "content": payload})


def _convert_gemini_tool_calls(
    parts: list[Any],
    id_map: dict[str, str],
) -> list[dict[str, Any]]:
    """Converts Gemini functionCall parts into an OpenAI tool_calls list, tracking id_map."""
    tool_calls: list[dict[str, Any]] = []
    for part in parts:
        if not isinstance(part, dict) or "functionCall" not in part:
            continue
        fc = part.get("functionCall")
        if not isinstance(fc, dict) or not fc.get("name"):
            continue
        name = str(fc["name"])
        tid = f"toolu_{name}"
        id_map[name] = tid
        args = fc.get("args") or {}
        tool_calls.append({
            "id": tid,
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(args, separators=(",", ":")),
            },
        })
    return tool_calls


def _convert_gemini_parts(
    parts: list[Any],
    role: str,
    messages: list[dict[str, Any]],
    id_map: dict[str, str],
) -> None:
    """Converts a Gemini contents block parts to OpenAI messages, appending text and tool responses."""
    text_out: list[str] = []
    tool_calls: list[dict[str, Any]] = []

    for p in parts:
        if not isinstance(p, dict) or "text" not in p:
            continue
        txt = p.get("text")
        if isinstance(txt, str):
            text_out.append(txt)
        elif txt is not None:
            text_out.append(str(txt))

    _extract_function_responses(parts, messages, id_map)
    tool_calls = _convert_gemini_tool_calls(parts, id_map)

    joined = "\n".join(text_out)
    if joined:
        messages.append({"role": role, "content": joined})
    if tool_calls:
        for tc in tool_calls:
            messages.append({
                "role": role,
                "content": None,
                "tool_calls": [tc],
            })


def gemini_request_to_openai(body: dict[str, Any], requested_model: str) -> dict[str, Any]:
    """Converts a Gemini generateContent request payload to an OpenAI chat completions request."""
    messages: list[dict[str, Any]] = []

    sys_instr = body.get("systemInstruction") or body.get("system_instruction")
    if sys_instr and isinstance(sys_instr, dict) and "parts" in sys_instr:
        sys_text = "".join(p.get("text", "") for p in sys_instr["parts"] if isinstance(p, dict) and p.get("text"))
        if sys_text:
            messages.append({"role": "system", "content": sys_text})

    contents = body.get("contents") or []
    id_map: dict[str, str] = {}
    for content in contents:
        if not isinstance(content, dict):
            continue
        role = content.get("role", "user").lower()
        if role == "model":
            role = "assistant"
        elif role != "assistant":
            role = "user"

        parts = content.get("parts", [])
        _convert_gemini_parts(parts, role, messages, id_map)

    tools = body.get("tools") or []
    openai_tools: list[dict[str, Any]] = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        decls = t.get("functionDeclarations") or t.get("function_declarations")
        if isinstance(decls, list):
            for decl in decls:
                if isinstance(decl, dict):
                    openai_tools.append({
                        "type": "function",
                        "function": {
                            "name": decl.get("name", ""),
                            "description": decl.get("description", ""),
                            "parameters": _normalize_gemini_schema(decl.get("parameters", {}))
                        }
                    })

    gen_config = body.get("generationConfig") or body.get("generation_config") or {}
    temperature = gen_config.get("temperature")
    top_p = gen_config.get("topP") or gen_config.get("top_p")
    max_tokens = gen_config.get("maxOutputTokens") or gen_config.get("max_output_tokens")
    stop = gen_config.get("stopSequences") or gen_config.get("stop_sequences")

    openai_body: dict[str, Any] = {
        "model": "cereworld" if not requested_model.startswith("fusen") and not requested_model.startswith("cereworld") else requested_model,
        "messages": messages
    }
    if openai_tools:
        openai_body["tools"] = openai_tools
    if temperature is not None:
        openai_body["temperature"] = temperature
    if top_p is not None:
        openai_body["top_p"] = top_p
    if max_tokens is not None:
        openai_body["max_tokens"] = max_tokens
    if stop:
        openai_body["stop"] = stop

    return openai_body


def openai_response_to_gemini(oai_obj: dict[str, Any], requested_model: str) -> dict[str, Any]:
    """Converts an OpenAI chat completion response to a Gemini generateContent response."""
    choices = oai_obj.get("choices") or []
    parts = []
    finish_reason = "STOP"

    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message", {})
        content = msg.get("content")
        if content:
            parts.append({"text": content})

        tool_calls = msg.get("tool_calls") or []
        for tc in tool_calls:
            fn = tc.get("function", {})
            raw_args = fn.get("arguments")
            if isinstance(raw_args, dict):
                parsed_args = raw_args
            else:
                try:
                    parsed_args = json.loads(raw_args or "{}")
                except (ValueError, TypeError):
                    parsed_args = {}
            parts.append({
                "functionCall": {
                    "name": fn.get("name", ""),
                    "args": parsed_args
                }
            })

        oai_finish = choices[0].get("finish_reason")
        if oai_finish in ("length", "max_tokens"):
            finish_reason = "MAX_TOKENS"
        elif oai_finish == "stop":
            finish_reason = "STOP"

    usage = oai_obj.get("usage", {})
    gem_usage = {
        "promptTokenCount": usage.get("prompt_tokens", 0),
        "candidatesTokenCount": usage.get("completion_tokens", 0),
        "totalTokenCount": usage.get("total_tokens", 0)
    }

    return {
        "candidates": [
            {
                "content": {
                    "parts": parts,
                    "role": "model"
                },
                "finishReason": finish_reason
            }
        ],
        "usageMetadata": gem_usage,
        "modelVersion": oai_obj.get("model", requested_model)
    }


def parse_gemini_rest_path(path: str) -> tuple[str | None, str | None]:
    """Parses a Gemini REST API path and returns (model, action) or (None, None)."""
    path = path.split("?")[0]
    
    match = re.match(r"^/v1(beta)?/models/([^:]+):([a-zA-Z]+)$", path)
    if match:
        model = match.group(2)
        action = match.group(3)
        if action in ("generateContent", "streamGenerateContent", "countTokens"):
            return model, action
    return None, None


def _parse_multipart_audio(raw_body: bytes, content_type: str) -> tuple[bytes, str, dict[str, str]]:
    """Parse `multipart/form-data` Whisper upload using stdlib email parser (Python 3.12+ safe)."""
    header_blob = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
    msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(header_blob + raw_body)
    audio_bytes = b""
    filename = "audio.wav"
    fields: dict[str, str] = {}
    if msg.is_multipart():
        for part in msg.iter_parts():
            name = part.get_param("name", header="content-disposition") or ""
            fname = part.get_filename()
            payload = part.get_payload(decode=True) or b""
            if name == "file" or fname:
                audio_bytes = payload
                if fname:
                    filename = fname
            elif name:
                fields[name] = payload.decode("utf-8", errors="ignore").strip()
    return audio_bytes, filename, fields


def _build_multipart_audio(audio_bytes: bytes, filename: str, fields: dict[str, str]) -> tuple[str, bytes]:
    """Construct a standards-compliant `multipart/form-data` request body for `/v1/audio/transcriptions`."""
    boundary = f"----FusenWhisperBoundary{uuid.uuid4().hex[:16]}"
    chunks: list[bytes] = []
    safe_fname = re.sub(r'["\r\n\\]', "_", filename or "audio.wav")
    chunks.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{safe_fname}"\r\n'
            f"Content-Type: application/octet-stream\r\n\r\n"
        ).encode("utf-8")
        + audio_bytes
        + b"\r\n"
    )
    for k, v in fields.items():
        if v is None or v == "":
            continue
        safe_k = re.sub(r'["\r\n\\]', "_", str(k))
        chunks.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{safe_k}"\r\n\r\n'
                f"{v}\r\n"
            ).encode("utf-8")
        )
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return f"multipart/form-data; boundary={boundary}", b"".join(chunks)


class _UpstreamOverloadedError(RuntimeError):
    """#148: Raised when an upstream returns HTTP 429 or 529 to trigger immediate fast-failover."""

    def __init__(self, status: int, detail: str = "") -> None:
        super().__init__(f"upstream overloaded HTTP {status}: {detail[:160]}")
        self.status = int(status)
        self.detail = detail


class _StreamStallError(TimeoutError):
    """#149: Raised when a streaming upstream stalls beyond the token-velocity stall timeout."""


class _KeepAlivePool:
    """
    #133: Thread-safe persistent HTTP/HTTPS keep-alive connection pool backed by
    `http.client.HTTPConnection` / `HTTPSConnection`. Eliminates per-turn TCP handshakes
    for Loopgate (:3456), GPU 0 (:18485), Decision (:18495), and MegaPC vLLM (:11435),
    automatically reconnecting on stale sockets / broken pipe / RemoteDisconnected.
    """

    _RETRYABLE_ERRORS = (
        http.client.RemoteDisconnected,
        http.client.BadStatusLine,
        http.client.CannotSendRequest,
        http.client.ResponseNotReady,
        BrokenPipeError,
        ConnectionResetError,
        ConnectionAbortedError,
    )

    def __init__(self, max_per_host: int = 8, max_idle_s: float = 60.0) -> None:
        self.max_per_host = max(1, int(max_per_host))
        self.max_idle_s = float(max_idle_s)
        self._lock = threading.Lock()
        self._pools: dict[tuple[str, str, int], collections.deque[tuple[http.client.HTTPConnection, float]]] = {}
        self._hits = 0
        self._misses = 0
        self._reconnects = 0

    @staticmethod
    def parse_url(url: str) -> tuple[str, str, int, str]:
        p = urllib.parse.urlsplit(url)
        scheme = (p.scheme or "http").lower()
        host = p.hostname or "127.0.0.1"
        port = p.port or (443 if scheme == "https" else 80)
        path = p.path or "/"
        if p.query:
            path = f"{path}?{p.query}"
        return scheme, host, port, path

    def _new_conn(self, scheme: str, host: str, port: int, timeout_s: float) -> http.client.HTTPConnection:
        if scheme == "https":
            return http.client.HTTPSConnection(host, port, timeout=timeout_s)
        return http.client.HTTPConnection(host, port, timeout=timeout_s)

    def acquire(self, scheme: str, host: str, port: int, timeout_s: float) -> tuple[http.client.HTTPConnection, bool]:
        key = (scheme, host, port)
        now = time.monotonic()
        with self._lock:
            q = self._pools.get(key)
            while q:
                conn, ts = q.pop()
                if (now - ts) > self.max_idle_s or conn.sock is None:
                    try:
                        conn.close()
                    except Exception:
                        pass
                    continue
                conn.timeout = timeout_s
                try:
                    conn.sock.settimeout(timeout_s)
                except Exception:
                    try:
                        conn.close()
                    except Exception:
                        pass
                    continue
                self._hits += 1
                return conn, True
            self._misses += 1
        return self._new_conn(scheme, host, port, timeout_s), False

    def release(self, scheme: str, host: str, port: int, conn: http.client.HTTPConnection) -> None:
        if conn is None or conn.sock is None:
            self.discard(conn)
            return
        key = (scheme, host, port)
        now = time.monotonic()
        with self._lock:
            q = self._pools.setdefault(key, collections.deque())
            if len(q) >= self.max_per_host:
                old, _ = q.popleft()
                try:
                    old.close()
                except Exception:
                    pass
            q.append((conn, now))

    @staticmethod
    def discard(conn: http.client.HTTPConnection | None) -> None:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def open_stream(
        self,
        method: str,
        url: str,
        body: bytes | None,
        headers: dict[str, str],
        timeout_s: float = 180.0,
    ) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse, tuple[str, str, int]]:
        scheme, host, port, path = self.parse_url(url)
        origin = (scheme, host, port)
        req_hdrs = dict(headers)
        if not any(k.lower() == "connection" for k in req_hdrs):
            req_hdrs["Connection"] = "keep-alive"
        if body is not None and not any(k.lower() == "content-length" for k in req_hdrs):
            req_hdrs["Content-Length"] = str(len(body))

        last_exc: Exception | None = None
        for attempt in range(2):
            conn, reused = self.acquire(scheme, host, port, timeout_s)
            try:
                if conn.sock is None:
                    conn.connect()
                    try:
                        conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    except OSError:
                        pass
                conn.request(method, path, body=body, headers=req_hdrs)
                resp = conn.getresponse()
                return conn, resp, origin
            except self._RETRYABLE_ERRORS as exc:
                self.discard(conn)
                last_exc = exc
                if attempt == 0 and reused:
                    with self._lock:
                        self._reconnects += 1
                    continue
                raise
            except OSError as exc:
                self.discard(conn)
                last_exc = exc
                if attempt == 0 and reused:
                    with self._lock:
                        self._reconnects += 1
                    continue
                raise
            except Exception:
                self.discard(conn)
                raise
        assert last_exc is not None
        raise last_exc

    def request_bytes(
        self,
        method: str,
        url: str,
        body: bytes | None,
        headers: dict[str, str],
        timeout_s: float = 180.0,
    ) -> tuple[int, dict[str, str], bytes]:
        conn, resp, origin = self.open_stream(method, url, body, headers, timeout_s=timeout_s)
        try:
            raw = resp.read()
            resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
            status = int(resp.status)
            will_close = bool(resp.will_close)
        except Exception:
            self.discard(conn)
            raise
        if will_close:
            self.discard(conn)
        else:
            self.release(*origin, conn)
        return status, resp_hdrs, raw

    def stats(self) -> dict[str, int]:
        with self._lock:
            pooled = sum(len(q) for q in self._pools.values())
            return {
                "hits": self._hits,
                "misses": self._misses,
                "reconnects": self._reconnects,
                "pooled": pooled,
            }

    def close_all(self) -> None:
        with self._lock:
            for q in self._pools.values():
                while q:
                    conn, _ = q.popleft()
                    try:
                        conn.close()
                    except Exception:
                        pass
            self._pools.clear()


class _AsyncJsonlFlusher:
    """
    #139: Async non-blocking JSONL telemetry & span flusher.
    Queues JSONL lines in memory so hot requests never block on disk I/O, flushing on a
    daemon thread every `flush_interval_s` (500ms) or immediately when >= `batch_size` (32)
    entries are queued. Exposes `flush()` for deterministic tests and graceful shutdown.
    """

    def __init__(self, path: Path, flush_interval_s: float = 0.5, batch_size: int = 32) -> None:
        self.path = Path(path)
        self.flush_interval_s = max(0.02, float(flush_interval_s))
        self.batch_size = max(1, int(batch_size))
        self._lock = threading.Lock()
        self._queue: list[str] = []
        self._wake = threading.Event()
        self._stop = threading.Event()
        self.flushed_entries = 0
        self.flush_batches = 0
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"fusen-jsonl-flusher-{self.path.name}",
            daemon=True,
        )
        self._thread.start()

    def enqueue(self, entry: dict[str, Any]) -> None:
        line = json.dumps(entry, sort_keys=True) + "\n"
        should_wake = False
        with self._lock:
            self._queue.append(line)
            if len(self._queue) >= self.batch_size:
                should_wake = True
        if should_wake:
            self._wake.set()

    def flush(self) -> int:
        with self._lock:
            if not self._queue:
                return 0
            batch = self._queue
            self._queue = []
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write("".join(batch))
            with self._lock:
                self.flushed_entries += len(batch)
                self.flush_batches += 1
            return len(batch)
        except Exception:
            return 0

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(self.flush_interval_s)
            self._wake.clear()
            self.flush()

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self.flush()


_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")
_BUILD_PROGRESS_LINE_RE = re.compile(
    r"^\s*(?:Compiling|Downloading|Checking|Fetching|Updating|Fresh|Building|Locking|Adding)\s+\S+"
)
_STACK_FRAME_RE = re.compile(
    r'^\s*(?:at\s+\S+|File\s+"[^"]+",\s+line\s+\d+|#\d+\s+0x[0-9a-fA-F]+|\d+:\s+0x[0-9a-fA-F]+)'
)


def _strip_noise_from_text(text: str) -> str:
    """Strip ANSI codes, \\r progress overwrites, repetitive build lines, and duplicate stack frames."""
    cleaned = _ANSI_ESCAPE_RE.sub("", text)
    cleaned = cleaned.replace("\r\n", "\n")

    # Collapse \r progress bar updates per line (keep final terminal state after last \r)
    raw_lines = cleaned.split("\n")
    norm_lines: list[str] = []
    for ln in raw_lines:
        if "\r" in ln:
            parts = [p for p in ln.split("\r") if p]
            norm_lines.append(parts[-1] if parts else "")
        else:
            norm_lines.append(ln)

    # Collapse repetitive `Compiling ...` / build lines (runs of >=3)
    build_collapsed: list[str] = []
    i = 0
    n = len(norm_lines)
    while i < n:
        if _BUILD_PROGRESS_LINE_RE.match(norm_lines[i]):
            j = i + 1
            while j < n and _BUILD_PROGRESS_LINE_RE.match(norm_lines[j]):
                j += 1
            run_len = j - i
            if run_len >= 3:
                build_collapsed.append(norm_lines[i])
                build_collapsed.append(f"... [fusen: {run_len - 2} repetitive build lines stripped] ...")
                build_collapsed.append(norm_lines[j - 1])
            else:
                build_collapsed.extend(norm_lines[i:j])
            i = j
        else:
            build_collapsed.append(norm_lines[i])
            i += 1

    # Deduplicate consecutive repeated stack frames (both 2-line Python frames and 1-line frames/lines)
    deduped: list[str] = []
    i = 0
    m = len(build_collapsed)
    while i < m:
        # Check 2-line repeated traceback frame (`File "...", line N` + code line)
        if (
            i + 3 < m
            and _STACK_FRAME_RE.match(build_collapsed[i])
            and build_collapsed[i] == build_collapsed[i + 2]
            and build_collapsed[i + 1] == build_collapsed[i + 3]
        ):
            pair = (build_collapsed[i], build_collapsed[i + 1])
            reps = 1
            j = i + 2
            while j + 1 < m and (build_collapsed[j], build_collapsed[j + 1]) == pair:
                reps += 1
                j += 2
            deduped.append(pair[0])
            deduped.append(pair[1])
            deduped.append(f"  ... [fusen: repeated frame x{reps}] ...")
            i = j
            continue

        # Check 1-line consecutive identical stack frames (>=2) or identical generic lines (>=4)
        j = i + 1
        while j < m and build_collapsed[j] == build_collapsed[i]:
            j += 1
        run_len = j - i
        is_frame = bool(_STACK_FRAME_RE.match(build_collapsed[i]))
        if (is_frame and run_len >= 2) or (not is_frame and run_len >= 4 and build_collapsed[i].strip()):
            deduped.append(build_collapsed[i])
            deduped.append(f"  ... [fusen: repeated line x{run_len}] ...")
        else:
            deduped.extend(build_collapsed[i:j])
        i = j

    return "\n".join(deduped)


def strip_tool_output_noise(
    messages: list[dict[str, Any]],
    min_chars: int = DEFAULT_NOISE_STRIP_MIN_CHARS,
) -> tuple[list[dict[str, Any]], int]:
    """
    #141: Oversized Tool-Output Noise Stripper.
    Strips ANSI escape sequences, \\r progress bars, repetitive `Compiling ...` lines, and
    consecutive duplicate stack frames from `tool_result` blocks (and OpenAI `tool` messages)
    larger than `min_chars` (default 1,500 chars). Returns `(cleaned_messages, bytes_stripped)`.
    """
    if not isinstance(messages, list):
        return messages, 0
    bytes_stripped = 0
    out_msgs: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            out_msgs.append(msg)
            continue
        role = msg.get("role")
        content = msg.get("content")
        if role == "tool" and isinstance(content, str) and len(content) > min_chars:
            cleaned = _strip_noise_from_text(content)
            diff = max(0, len(content.encode("utf-8")) - len(cleaned.encode("utf-8")))
            if diff > 0:
                bytes_stripped += diff
                new_msg = dict(msg)
                new_msg["content"] = cleaned
                out_msgs.append(new_msg)
                continue
        if isinstance(content, list):
            changed = False
            new_blocks: list[Any] = []
            for blk in content:
                if isinstance(blk, dict) and blk.get("type") == "tool_result":
                    tc = blk.get("content")
                    if isinstance(tc, str) and len(tc) > min_chars:
                        cleaned = _strip_noise_from_text(tc)
                        diff = max(0, len(tc.encode("utf-8")) - len(cleaned.encode("utf-8")))
                        if diff > 0:
                            bytes_stripped += diff
                            nb = dict(blk)
                            nb["content"] = cleaned
                            new_blocks.append(nb)
                            changed = True
                            continue
                    elif isinstance(tc, list):
                        sub_changed = False
                        new_sub: list[Any] = []
                        for sb in tc:
                            if isinstance(sb, dict) and sb.get("type") == "text":
                                st = sb.get("text")
                                if isinstance(st, str) and len(st) > min_chars:
                                    cleaned = _strip_noise_from_text(st)
                                    diff = max(0, len(st.encode("utf-8")) - len(cleaned.encode("utf-8")))
                                    if diff > 0:
                                        bytes_stripped += diff
                                        nsb = dict(sb)
                                        nsb["text"] = cleaned
                                        new_sub.append(nsb)
                                        sub_changed = True
                                        continue
                            new_sub.append(sb)
                        if sub_changed:
                            nb = dict(blk)
                            nb["content"] = new_sub
                            new_blocks.append(nb)
                            changed = True
                            continue
                new_blocks.append(blk)
            if changed:
                new_msg = dict(msg)
                new_msg["content"] = new_blocks
                out_msgs.append(new_msg)
                continue
        out_msgs.append(msg)
    return out_msgs, bytes_stripped


def suppress_duplicate_rereads(
    messages: list[dict[str, Any]],
    min_chars: int = DEFAULT_REREAD_MIN_CHARS,
    keep_oldest: bool = False,
) -> tuple[list[dict[str, Any]], int, int]:
    """
    #142: Delta-Only Re-Read Suppression.
    Hashes large `tool_result` / file-dump blocks (>800 chars) across conversation turns.
    Whenever an identical SHA-256 block appeared in an earlier turn, replaces the older duplicate
    with `[fusen: identical content deduplicated — see latest turn]` while keeping the latest turn intact.
    Returns `(new_messages, suppressed_count, bytes_saved)`.
    """
    if not isinstance(messages, list) or len(messages) < 2:
        return messages, 0, 0

    # Collect all candidate slots in chronological order: (msg_idx, blk_idx, sub_idx, text, digest)
    slots: list[tuple[int, int | None, int | None, str, str]] = []
    latest_by_digest: dict[str, int] = {}

    for m_idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content")
        if isinstance(content, str) and len(content) > min_chars and role in ("tool", "user"):
            dig = hashlib.sha256(content.encode("utf-8")).hexdigest()
            latest_by_digest[dig] = len(slots)
            slots.append((m_idx, None, None, content, dig))
        elif isinstance(content, list):
            for b_idx, blk in enumerate(content):
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "tool_result":
                    tc = blk.get("content")
                    if isinstance(tc, str) and len(tc) > min_chars:
                        dig = hashlib.sha256(tc.encode("utf-8")).hexdigest()
                        latest_by_digest[dig] = len(slots)
                        slots.append((m_idx, b_idx, None, tc, dig))
                    elif isinstance(tc, list):
                        for s_idx, sb in enumerate(tc):
                            if isinstance(sb, dict) and sb.get("type") == "text":
                                st = sb.get("text")
                                if isinstance(st, str) and len(st) > min_chars:
                                    dig = hashlib.sha256(st.encode("utf-8")).hexdigest()
                                    latest_by_digest[dig] = len(slots)
                                    slots.append((m_idx, b_idx, s_idx, st, dig))
                elif btype == "text":
                    txt = blk.get("text")
                    if isinstance(txt, str) and len(txt) > min_chars:
                        dig = hashlib.sha256(txt.encode("utf-8")).hexdigest()
                        latest_by_digest[dig] = len(slots)
                        slots.append((m_idx, b_idx, None, txt, dig))

    earliest_by_digest: dict[str, int] = {}
    for slot_idx, (_, _, _, _, dig) in enumerate(slots):
        earliest_by_digest.setdefault(dig, slot_idx)
    anchor_by_digest = earliest_by_digest if keep_oldest else latest_by_digest

    to_replace: dict[tuple[int, int | None, int | None], str] = {}
    bytes_saved = 0
    stub_bytes = len(REREAD_DEDUP_STUB.encode("utf-8"))
    for slot_idx, (m_idx, b_idx, s_idx, txt, dig) in enumerate(slots):
        if anchor_by_digest.get(dig) != slot_idx:
            to_replace[(m_idx, b_idx, s_idx)] = txt
            bytes_saved += max(0, len(txt.encode("utf-8")) - stub_bytes)

    if not to_replace:
        return messages, 0, 0

    out_msgs = copy.deepcopy(messages)
    for (m_idx, b_idx, s_idx) in to_replace:
        msg = out_msgs[m_idx]
        if b_idx is None:
            msg["content"] = REREAD_DEDUP_STUB
        else:
            blk = msg["content"][b_idx]
            if blk.get("type") == "tool_result":
                if s_idx is None:
                    blk["content"] = REREAD_DEDUP_STUB
                else:
                    blk["content"][s_idx]["text"] = REREAD_DEDUP_STUB
            elif blk.get("type") == "text":
                blk["text"] = REREAD_DEDUP_STUB
    return out_msgs, len(to_replace), bytes_saved


def apply_extended_cache_ttl(
    body: dict[str, Any],
    incoming_headers: dict[str, str] | None = None,
) -> tuple[dict[str, Any], int]:
    """
    #143: Anthropic Extended-TTL 1-Hour Prompt Cache Support.
    When `FUSEN_CACHE_TTL_1H=1` or header `X-Fusen-Cache-Ttl: 1h` is set, upgrades top-level
    `system` and `tools` `cache_control` blocks to `{"type": "ephemeral", "ttl": "1h"}`.
    Returns `(updated_body, upgraded_count)`.
    """
    hdrs = incoming_headers or {}
    hdr_val = (hdrs.get("x-fusen-cache-ttl") or hdrs.get("X-Fusen-Cache-Ttl") or "").strip().lower()
    enabled = os.environ.get("FUSEN_CACHE_TTL_1H") == "1" or hdr_val == "1h"
    if not enabled:
        return body, 0

    out = dict(body)
    upgraded = 0
    ttl_cc = {"type": "ephemeral", "ttl": "1h"}

    sys_val = out.get("system")
    if isinstance(sys_val, str) and sys_val.strip():
        out["system"] = [{"type": "text", "text": sys_val, "cache_control": dict(ttl_cc)}]
        upgraded += 1
    elif isinstance(sys_val, list) and sys_val:
        new_sys = [dict(b) if isinstance(b, dict) else b for b in sys_val]
        sys_found = False
        for b in new_sys:
            if isinstance(b, dict) and isinstance(b.get("cache_control"), dict):
                b["cache_control"] = {**b["cache_control"], **ttl_cc}
                upgraded += 1
                sys_found = True
        if not sys_found and isinstance(new_sys[-1], dict):
            new_sys[-1]["cache_control"] = dict(ttl_cc)
            upgraded += 1
        out["system"] = new_sys

    tools_val = out.get("tools")
    if isinstance(tools_val, list) and tools_val:
        new_tools = [dict(t) if isinstance(t, dict) else t for t in tools_val]
        tool_found = False
        for t in new_tools:
            if isinstance(t, dict) and isinstance(t.get("cache_control"), dict):
                t["cache_control"] = {**t["cache_control"], **ttl_cc}
                upgraded += 1
                tool_found = True
        if not tool_found and isinstance(new_tools[-1], dict):
            new_tools[-1]["cache_control"] = dict(ttl_cc)
            upgraded += 1
        out["tools"] = new_tools

    return out, upgraded


_FENCED_EXAMPLE_RE = re.compile(r"```[\s\S]*?```", re.MULTILINE)
_TRAILING_EXAMPLE_RE = re.compile(r"(?:\n|\s)(?:Examples?|Usage\s+example|e\.g\.):[\s\S]*$", re.IGNORECASE)
_MULTI_WS_RE = re.compile(r"[ \t\r\n]+")


# #821 — deterministic prefix canonicalization (sorted keys + volatile timestamp
# normalization) for cache-key / prefix views only. Never mutates the input body.
PREFIX_CANON_STATS: dict[str, int] = {
    "prefix_canonicalized_count": 0,
    "prefix_keys_sorted_count": 0,
    "body_hash": 0,
    "tool_order_changed": 0,
    "semantic_key_changes": 0,
    "reused_hits": 0,
    "reused_misses": 0,
    "evicted": 0,
}
_PREFIX_CANON_LOCK = threading.Lock()
_PREFIX_REUSE_LRU_MAX = 128
_PREFIX_REUSE_LRU: "collections.OrderedDict[str, bool]" = collections.OrderedDict()
_PREFIX_REUSE_KEY_TO_BLOBS: "dict[str, str]" = {}
_PREVIOUS_SEMANTIC_KEY: str = ""


def _record_prefix_reuse(semantic_key: str, cache_hit: bool) -> None:
    """LRU cache tracking for canonical prefix reuse. Evicts oldest when > 128 keys."""
    global _PREFIX_REUSE_LRU, _PREFIX_REUSE_KEY_TO_BLOBS
    with _PREFIX_CANON_LOCK:
        if semantic_key in _PREFIX_REUSE_LRU:
            _PREFIX_REUSE_LRU.move_to_end(semantic_key)
            if cache_hit:
                PREFIX_CANON_STATS["reused_hits"] += 1
            else:
                PREFIX_CANON_STATS["reused_misses"] += 1
        else:
            PREFIX_CANON_STATS["reused_misses"] += 1
        _PREFIX_REUSE_LRU[semantic_key] = cache_hit
        while len(_PREFIX_REUSE_LRU) > _PREFIX_REUSE_LRU_MAX:
            old_key, _ = _PREFIX_REUSE_LRU.popitem(last=False)
            _PREFIX_REUSE_KEY_TO_BLOBS.pop(old_key, None)
            PREFIX_CANON_STATS["evicted"] += 1


def _get_prefix_reuse_lru_stats() -> dict[str, Any]:
    with _PREFIX_CANON_LOCK:
        return {
            "size": len(_PREFIX_REUSE_LRU),
            "max": _PREFIX_REUSE_LRU_MAX,
            "hits": PREFIX_CANON_STATS["reused_hits"],
            "misses": PREFIX_CANON_STATS["reused_misses"],
            "evictions": PREFIX_CANON_STATS["evicted"],
        }
_CODE_FENCE_RE = re.compile(r"```[\s\S]*?(?:```|$)")
_VOLATILE_TS_RES = (
    re.compile(r"(?im)^(\s*(?:current\s+(?:time|date(?:\s*/\s*time)?)|today(?:'s date)?|date|now|timestamp)\s*[:=]\s*).+$"),
    re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?\b"),
)
_TS_PLACEHOLDER = "<TS>"


def _sort_keys_recursive(node: Any) -> tuple[Any, int]:
    if isinstance(node, dict):
        n = 1 if list(node.keys()) != sorted(node.keys(), key=str) else 0
        out = {}
        for k in sorted(node.keys(), key=str):
            v, c = _sort_keys_recursive(node[k])
            out[k] = v
            n += c
        return out, n
    if isinstance(node, list):
        res, n = [], 0
        for v in node:
            v2, c = _sort_keys_recursive(v)
            res.append(v2)
            n += c
        return res, n
    return node, 0


def _normalize_volatile_ts(text: str) -> str:
    """Replace wall-clock timestamps outside fenced code blocks."""
    parts: list[str] = []
    last = 0
    for m in _CODE_FENCE_RE.finditer(text):
        parts.append(_ts_sub(text[last:m.start()]))
        parts.append(m.group(0))
        last = m.end()
    parts.append(_ts_sub(text[last:]))
    return "".join(parts)


def _ts_sub(seg: str) -> str:
    seg = _VOLATILE_TS_RES[0].sub(lambda m: m.group(1) + _TS_PLACEHOLDER, seg)
    return _VOLATILE_TS_RES[1].sub(_TS_PLACEHOLDER, seg)


def _normalize_system_ts(system: Any) -> Any:
    if isinstance(system, str):
        return _normalize_volatile_ts(system)
    if isinstance(system, list):
        out = []
        for b in system:
            if isinstance(b, dict) and isinstance(b.get("text"), str):
                b = dict(b)
                b["text"] = _normalize_volatile_ts(b["text"])
            out.append(b)
        return out
    return system


def _compute_body_hash(body: dict[str, Any]) -> str:
    """Compute SHA-256 body hash excluding volatile timestamp fields."""
    filtered = copy.deepcopy(body)
    for k in ("timestamp", "ts_utc", "created_at", "ts"):
        if k in filtered:
            filtered.pop(k)
    return hashlib.sha256(json.dumps(filtered, sort_keys=True).encode("utf-8")).hexdigest()


def _compute_semantic_prefix_key(body: dict[str, Any]) -> str:
    """Compute a stable hash over canonicalized tool name signatures and normalized system block types."""
    canon = canonicalize_prefix_view(body)
    tools = canon.get("tools") or []
    system = canon.get("system") or ""
    parts: list[str] = []
    for t in tools:
        fn_name = None
        if isinstance(t, dict):
            if isinstance(t.get("function"), dict):
                fn_name = t["function"].get("name")
            elif "name" in t:
                fn_name = t.get("name")
            else:
                fn_name = None
        parts.append(f"tool:{fn_name}")
    if isinstance(system, str):
        sys_type = "str"
    elif isinstance(system, list):
        sys_type = "list:" + ",".join(str(type(b).__name__) for b in system)
    else:
        sys_type = str(type(system).__name__)
    parts.append(f"sys:{sys_type}")
    stable_text = "|".join(parts)
    return hashlib.sha256(stable_text.encode("utf-8")).hexdigest()


def canonicalize_prefix_view(body: dict[str, Any], stats: dict[str, int] | None = None) -> dict[str, Any]:
    """Pure, deterministic cache-key view of a request prefix (tools + system).

    Recursively sorts JSON object keys in tool definitions and system blocks and
    normalizes volatile timestamps in the system prompt (outside code fences).
    Messages (user code) are NOT included or modified. Returns
    ``{"tools": ..., "system": ..., "serialized": str, "key": sha256hex, "semantic_key": semantic_hash}``.
    """
    tools, n1 = _sort_keys_recursive(copy.deepcopy(body.get("tools") or []))
    sys_raw = body.get("system") or ""
    if not sys_raw and isinstance(body.get("messages"), list):
        # OpenAI /v1/chat/completions: system prompt lives in messages with
        # role "system" or "developer". Extract leading system/developer
        # message contents so prefix canonicalization is deterministic.
        sys_parts: list[str] = []
        for msg in body["messages"]:
            if not isinstance(msg, dict):
                break
            role = msg.get("role")
            if role not in ("system", "developer"):
                break
            content = msg.get("content")
            if isinstance(content, str):
                sys_parts.append(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        sys_parts.append(part.get("text", ""))
            elif content is not None:
                sys_parts.append(str(content))
        sys_raw = "\n".join(sys_parts) if sys_parts else ""
    system, n2 = _sort_keys_recursive(copy.deepcopy(sys_raw))
    system = _normalize_system_ts(system)
    serialized = json.dumps({"system": system, "tools": tools}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    key = hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    # Compute semantic prefix key
    parts: list[str] = []
    for t in tools:
        fn_name = None
        if isinstance(t, dict):
            if isinstance(t.get("function"), dict):
                fn_name = t["function"].get("name")
            elif "name" in t:
                fn_name = t.get("name")
            else:
                fn_name = None
        parts.append(f"tool:{fn_name}")
    if isinstance(system, str):
        sys_type = "str"
    elif isinstance(system, list):
        sys_type = "list:" + ",".join(str(type(b).__name__) for b in system)
    else:
        sys_type = str(type(system).__name__)
    parts.append(f"sys:{sys_type}")
    stable_text = "|".join(parts)
    semantic_key = hashlib.sha256(stable_text.encode("utf-8")).hexdigest()

    # #818 — body hash excluding volatile timestamps
    body_hash = _compute_body_hash(body)

    target = PREFIX_CANON_STATS if stats is None else stats
    with _PREFIX_CANON_LOCK:
        target["prefix_canonicalized_count"] = target.get("prefix_canonicalized_count", 0) + 1
        target["prefix_keys_sorted_count"] = target.get("prefix_keys_sorted_count", 0) + n1 + n2
        target["body_hash"] = target.get("body_hash", 0) + 1

    # #819 — track semantic key changes vs previous call
    global _PREVIOUS_SEMANTIC_KEY
    if _PREVIOUS_SEMANTIC_KEY and _PREVIOUS_SEMANTIC_KEY != semantic_key:
        target["semantic_key_changes"] = target.get("semantic_key_changes", 0) + 1
    _PREVIOUS_SEMANTIC_KEY = semantic_key

    return {"tools": tools, "system": system, "serialized": serialized,
            "key": key, "semantic_key": semantic_key, "body_hash": body_hash}


def _minify_desc_text(desc: str, threshold: int = DEFAULT_SCHEMA_MINIFY_DESC_CHARS) -> str:
    if not isinstance(desc, str) or len(desc) <= threshold:
        return desc
    s = _FENCED_EXAMPLE_RE.sub("", desc)
    s = _TRAILING_EXAMPLE_RE.sub("", s)
    s = _MULTI_WS_RE.sub(" ", s).strip()
    return s or _MULTI_WS_RE.sub(" ", desc).strip()


def _minify_schema_node(node: Any, threshold: int) -> Any:
    if not isinstance(node, dict):
        return node
    out = dict(node)
    if "description" in out and isinstance(out["description"], str) and len(out["description"]) > threshold:
        out["description"] = _minify_desc_text(out["description"], threshold)
    if "examples" in out:
        out.pop("examples", None)
    if isinstance(out.get("properties"), dict):
        out["properties"] = {
            k: _minify_schema_node(v, threshold) for k, v in out["properties"].items()
        }
    if isinstance(out.get("items"), dict):
        out["items"] = _minify_schema_node(out["items"], threshold)
    for comb in ("anyOf", "oneOf", "allOf"):
        if isinstance(out.get(comb), list):
            out[comb] = [_minify_schema_node(item, threshold) for item in out[comb]]
    return out


def minify_tool_schemas(
    tools: list[dict[str, Any]],
    desc_threshold: int = DEFAULT_SCHEMA_MINIFY_DESC_CHARS,
) -> tuple[list[dict[str, Any]], int]:
    """
    #147: Tool JSON Schema Minifier.
    Strips redundant verbose whitespace and examples from tool/property descriptions (>200 chars)
    while strictly preserving tool names, `required` fields, property names, and JSON Schema types.
    Returns `(minified_tools, bytes_minified)`.
    """
    if not isinstance(tools, list) or not tools:
        return tools, 0
    orig_bytes = len(json.dumps(tools, ensure_ascii=False).encode("utf-8"))
    out_tools: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            out_tools.append(tool)
            continue
        nt = copy.deepcopy(tool)
        if isinstance(nt.get("description"), str) and len(nt["description"]) > desc_threshold:
            nt["description"] = _minify_desc_text(nt["description"], desc_threshold)
        if isinstance(nt.get("input_schema"), dict):
            nt["input_schema"] = _minify_schema_node(nt["input_schema"], desc_threshold)
        if isinstance(nt.get("function"), dict):
            fn = nt["function"]
            if isinstance(fn.get("description"), str) and len(fn["description"]) > desc_threshold:
                fn["description"] = _minify_desc_text(fn["description"], desc_threshold)
            if isinstance(fn.get("parameters"), dict):
                fn["parameters"] = _minify_schema_node(fn["parameters"], desc_threshold)
        out_tools.append(nt)
    new_bytes = len(json.dumps(out_tools, ensure_ascii=False).encode("utf-8"))
    return out_tools, max(0, orig_bytes - new_bytes)


class ThreadingUnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    """#140: Multi-threaded HTTP server over AF_UNIX Unix Domain Socket."""

    daemon_threads = True
    allow_reuse_address = True

    def server_bind(self) -> None:
        sock_path = str(self.server_address)
        Path(sock_path).parent.mkdir(parents=True, exist_ok=True)
        try:
            if os.path.exists(sock_path):
                os.unlink(sock_path)
        except OSError:
            pass
        super().server_bind()
        self.server_name = "unix"
        self.server_port = 0


def create_unix_http_server(socket_path: str | Path, engine: FusenRouterEngine) -> ThreadingUnixHTTPServer:
    """#140: Bind an AF_UNIX HTTP server serving the exact same `make_handler(engine)`."""
    return ThreadingUnixHTTPServer(str(socket_path), make_handler(engine))


class _SingleflightGate:
    """
    #90: In-flight singleflight deduplication for identical concurrent non-streaming requests.
    Coalesces concurrent duplicate calls so only one upstream inference runs and all waiters
    receive the exact result cleanly.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._inflight: dict[str, tuple[threading.Event, dict[str, Any]]] = {}

    def execute(self, key: str, fn: Callable[[], Any]) -> tuple[Any, bool]:
        with self._lock:
            existing = self._inflight.get(key)
            if existing is not None:
                ev, box = existing
                is_leader = False
            else:
                ev = threading.Event()
                box = {}
                self._inflight[key] = (ev, box)
                is_leader = True

        if not is_leader:
            ev.wait(timeout=240.0)
            if "error" in box:
                raise box["error"]
            if "result" in box:
                return box["result"], True
            return fn(), False

        try:
            res = fn()
            box["result"] = res
            return res, False
        except Exception as exc:
            box["error"] = exc
            raise
        finally:
            ev.set()
            with self._lock:
                self._inflight.pop(key, None)


class FleetLoadBalancer:
    """
    #61, #62, #63, #68: Multi-node health & queue-depth load balancer with:
      - Background 5-second health & queue-depth poller (#61, #68)
      - Rendezvous consistent-hash session prefix affinity (#62)
      - Active-stream accounting for speculative parallel hedging (#63)
    """

    def __init__(
        self,
        nodes: dict[str, tuple[str, dict[str, str]]],
        poll_interval_s: float = 5.0,
        overload_threshold: int = 2,
    ) -> None:
        self._nodes = dict(nodes)
        self.poll_interval_s = float(poll_interval_s)
        self.overload_threshold = int(overload_threshold)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._state: dict[str, dict[str, Any]] = {
            name: {
                "healthy": True,
                "latency_ms": 0.0,
                "active_streams": 0,
                "queue_depth": 0,
                "last_checked": 0.0,
                "error": None,
            }
            for name in self._nodes
        }

    def start_poller(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll_loop, name="fusen-fleet-poller", daemon=True)
        self._thread.start()

    def stop_poller(self) -> None:
        self._stop.set()

    def _poll_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.poll_once()
            except Exception:
                pass
            self._stop.wait(self.poll_interval_s)

    def poll_once(self) -> dict[str, dict[str, Any]]:
        for name, (url, hdrs) in self._nodes.items():
            t0 = time.perf_counter()
            ok = False
            err: str | None = None
            queue_depth = 0
            try:
                req = urllib.request.Request(url, headers=hdrs, method="GET")
                with urllib.request.urlopen(req, timeout=1.5) as r:
                    ok = 200 <= r.status < 300
                    raw = r.read(4096).decode("utf-8", errors="ignore")
                    if ok and raw.startswith("{"):
                        try:
                            j = json.loads(raw)
                            queue_depth = int(j.get("queue_depth") or j.get("num_requests_waiting") or 0)
                            state_str = str(j.get("state") or "").strip().lower()
                            if state_str in ("stopped", "stopping", "error", "unavailable"):
                                ok = False
                                err = f"state={state_str}"
                            elif j.get("ready") is False:
                                ok = False
                                err = "ready=false"
                        except Exception:
                            pass
            except Exception as exc:
                err = str(exc)[:100]
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            with self._lock:
                st = self._state.setdefault(name, {})
                st["healthy"] = ok
                st["latency_ms"] = lat_ms
                st["queue_depth"] = queue_depth
                st["last_checked"] = time.time()
                st["error"] = err
        return self.snapshot()

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {k: dict(v) for k, v in self._state.items()}

    def set_node_health(self, name: str, healthy: bool, latency_ms: float = 0.0, queue_depth: int = 0) -> None:
        with self._lock:
            st = self._state.setdefault(
                name,
                {"healthy": healthy, "latency_ms": latency_ms, "active_streams": 0, "queue_depth": queue_depth, "last_checked": time.time(), "error": None},
            )
            st["healthy"] = healthy
            st["latency_ms"] = latency_ms
            st["queue_depth"] = queue_depth
            st["last_checked"] = time.time()

    @contextmanager
    def track_stream(self, name: str):
        with self._lock:
            st = self._state.setdefault(
                name,
                {"healthy": True, "latency_ms": 0.0, "active_streams": 0, "queue_depth": 0, "last_checked": 0.0, "error": None},
            )
            st["active_streams"] = int(st.get("active_streams", 0)) + 1
        try:
            yield
        finally:
            with self._lock:
                st = self._state.get(name)
                if st is not None:
                    st["active_streams"] = max(0, int(st.get("active_streams", 0)) - 1)

    def active_streams(self, name: str) -> int:
        with self._lock:
            return int(self._state.get(name, {}).get("active_streams", 0))

    def is_healthy(self, name: str) -> bool:
        with self._lock:
            return bool(self._state.get(name, {}).get("healthy", False))

    def is_available(self, name: str) -> bool:
        """True when node is healthy (unknown nodes count healthy) and below the overload threshold."""
        with self._lock:
            st = self._state.get(name, {})
            if not st.get("healthy", True):
                return False
            load = int(st.get("active_streams", 0)) + int(st.get("queue_depth", 0))
            return load < self.overload_threshold

    def should_hedge(self, primary: str = "gpu0_inkling", hedge: str = "megapc_5090_vllm") -> bool:
        """#63: True when primary GPU has >= overload_threshold active streams and hedge node is healthy."""
        with self._lock:
            p_st = self._state.get(primary, {})
            h_st = self._state.get(hedge, {})
            return (
                int(p_st.get("active_streams", 0)) >= self.overload_threshold
                and bool(h_st.get("healthy", False))
            )

    def select_backend_for_session(self, session_key: str, candidates: list[str]) -> str:
        """
        #62: Rendezvous (Highest Random Weight) consistent-hash session prefix affinity.
        Sticks a session prefix to the same healthy, non-overloaded node to maximize KV prefix cache hits.
        """
        if not candidates:
            return "gpu0_inkling"
        with self._lock:
            healthy = [c for c in candidates if self._state.get(c, {}).get("healthy", True)]
            pool = healthy or list(candidates)
            underloaded = [
                c
                for c in pool
                if int(self._state.get(c, {}).get("active_streams", 0))
                + int(self._state.get(c, {}).get("queue_depth", 0))
                < self.overload_threshold
            ]
            active_pool = underloaded or pool

        if not session_key:
            return active_pool[0]

        def _hrw_score(node: str) -> int:
            digest = hashlib.sha256(f"{session_key}::{node}".encode("utf-8")).digest()
            return int.from_bytes(digest[:8], "big")

        return max(active_pool, key=_hrw_score)


def extract_last_user_text(body: dict[str, Any]) -> str:
    msgs = body.get("messages") or []
    for m in reversed(msgs):
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                parts = [
                    str(b.get("text", ""))
                    for b in c
                    if isinstance(b, dict) and b.get("type") == "text"
                ]
                return "\n".join(p for p in parts if p)
    return ""


def _text_of_content(c: Any) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(
            str(b.get("text", "")) for b in c if isinstance(b, dict) and b.get("type", "text") == "text" and b.get("text")
        )
    return ""


def _hdr_ci(hdrs: dict[str, Any] | None, name: str) -> str:
    """Case-insensitive header lookup returning a stripped string ('' when absent)."""
    if not hdrs:
        return ""
    want = name.lower()
    for k, v in hdrs.items():
        if str(k).lower() == want and v is not None:
            return str(v).strip()
    return ""


# Pillar 4: Adaptive 3-Gear Escalation (`X-Cere-Loop-Gear` 1 | 2 | 3)
_LOOP_GEAR_FAILURE_RE = re.compile(
    r"(?:Traceback\b|AssertionError\b|error\[E\d*|\bFAILED\b|SyntaxError\b|TypeError\b|panicked at\b|test result: FAILED)"
)
_LOOP_GEAR_CODING_HINT_RE = re.compile(
    r"(?:```|\.(?:py|rs|ts|tsx|js|jsx|cu|cuh|cpp|cc|h|hpp|go|java|sh|toml|yaml|json)\b|"
    r"\b(?:src|crates|tools|lib|bin|tests?)/|"
    r"\b(?:implement|write|fix|debug|refactor|optimize|compile|build|test|parse|function|class|def|fn|struct|impl|sql|regex|algorithm"
    r"|callers?|references?|usages?|grep|symbol|stacktrace|patch|diff|merge|rebase)\b)",
    re.I,
)


def _extract_block_text_recursive(content: Any) -> str:
    """Extract text from user/tool content including Anthropic `tool_result` blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for b in content:
            if isinstance(b, dict):
                btype = b.get("type")
                if btype == "text" and b.get("text"):
                    parts.append(str(b["text"]))
                elif btype == "tool_result":
                    inner = _extract_block_text_recursive(b.get("content"))
                    if inner:
                        parts.append(inner)
                elif b.get("text"):
                    parts.append(str(b["text"]))
            elif isinstance(b, str):
                parts.append(b)
        return "\n".join(p for p in parts if p)
    if isinstance(content, dict) and "content" in content:
        return _extract_block_text_recursive(content.get("content"))
    return ""


def _extract_latest_user_or_tool_text(body: dict[str, Any]) -> str:
    """Extract text from the trailing user/tool turn(s) since the last assistant turn."""
    msgs = body.get("messages") or []
    if not isinstance(msgs, list) or not msgs:
        return ""
    trailing: list[str] = []
    for m in reversed(msgs):
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "").lower()
        if role == "assistant":
            if trailing:
                break
            continue
        if role in ("user", "tool"):
            txt = _extract_block_text_recursive(m.get("content"))
            if txt:
                trailing.append(txt)
    if trailing:
        trailing.reverse()
        return "\n".join(trailing)
    return ""


def _is_thinking_disabled(body: dict[str, Any]) -> bool:
    """Return True when the request explicitly selects Direct / no-thinking mode."""
    ctk = body.get("chat_template_kwargs")
    if isinstance(ctk, dict) and ctk.get("enable_thinking") is False:
        return True
    if body.get("enable_thinking") is False:
        return True
    thinking = body.get("thinking")
    if isinstance(thinking, dict) and str(thinking.get("type") or "").strip().lower() in (
        "disabled",
        "off",
        "none",
    ):
        return True
    if str(body.get("reasoning_effort") or "").strip().lower() in ("none", "off", "minimal"):
        return True
    return False


def _is_trivial_direct_turn(latest_text: str, body: dict[str, Any]) -> bool:
    """Heuristic for trivial non-coding turns that run best at Gear 1 (T=1 stock parity)."""
    stripped = (latest_text or "").strip()
    if not stripped:
        return True
    if len(stripped) > 64:
        return False
    if "\n" in stripped:
        return False
    if _LOOP_GEAR_CODING_HINT_RE.search(stripped):
        return False
    if body.get("tools"):
        return False
    return True


def select_cere_loop_gear(
    body: dict[str, Any],
    incoming_headers: dict[str, str] | None = None,
    prompt: str | None = None,
) -> tuple[int, str]:
    """Compute adaptive CERE loop gear `(1 | 2 | 3, reason)` for `loopgate_qwen` / `qwen_tee_url`.

    - Gear 1 (`T=1`): explicit `X-Cere-Loop-Gear: 1`, `enable_thinking == false`, or trivial turns
      (100% stock speed & Direct parity).
    - Gear 2 (`T=2`): standard thinking coding turns.
    - Gear 3 (`T=3 + LoopCD ω=0.15`): explicit `X-Cere-Loop-Gear: 3`, `X-Fusen-Retry: 1`, or
      test/compiler failure feedback (`Traceback`, `AssertionError`, `error[E`, `FAILED`) in
      the latest user or tool turn.
    """
    explicit = _hdr_ci(incoming_headers, "x-cere-loop-gear")
    if explicit in ("1", "2", "3"):
        return int(explicit), "explicit_header"

    if _is_thinking_disabled(body):
        return 1, "direct_no_thinking"

    retry_hdr = _hdr_ci(incoming_headers, "x-fusen-retry").lower()
    if retry_hdr in ("1", "true", "yes"):
        return 3, "fusen_retry_header"

    latest_turn = _extract_latest_user_or_tool_text(body) or (prompt or "")
    if _LOOP_GEAR_FAILURE_RE.search(latest_turn):
        return 3, "failure_feedback_escalation"

    if _is_trivial_direct_turn(latest_turn, body):
        return 1, "trivial_turn"

    return 2, "standard_thinking"


# Twist #1: Task-Mode Header Routing Policy (`X-Cere-Loop-Gear` + `X-Cere-Diag-Code`)
LOOPED_V5_TASK_MODES: tuple[str, ...] = (
    "direct",
    "standard",
    "repair",
    "hard_single_shot",
    "in_repo",
)


def select_looped_v5_headers(
    mode: str = "standard",
    diag_code: int | None = None,
    in_repo: bool = False,
    *,
    hard_gear: int = 3,
) -> dict[str, str]:
    """Build clean Looped-Qwen3.8-Coder-v5 task-mode routing headers.

    Policy (Twist #1):
      - `direct`: Gear 1 (`T=1`, 100% Direct parity, never emits `X-Cere-Diag-Code`).
      - `standard` / `repair`: Gear 2 (`T=2`) + `X-Cere-Diag-Code` when `1 <= diag_code <= 63`.
      - `hard_single_shot`: Gear 2 or 3 (`hard_gear` clamped to `{2, 3}`, default `3`)
        + `X-Cere-Diag-Code` when `1 <= diag_code <= 63`.
      - `in_repo` (or `in_repo=True` on non-direct/non-hard modes): Gear 2 (`T=2`,
        RepoMem `tau=0.45` active) + `X-Cere-Diag-Code` when `1 <= diag_code <= 63`.
    """
    norm = (mode or "standard").strip().lower().replace("-", "_").replace(" ", "_")
    if norm in ("direct", "no_thinking", "fast_direct"):
        return {"X-Cere-Loop-Gear": "1"}

    if norm in ("hard_single_shot", "hard", "frontier", "single_shot_hard"):
        gear = 3 if int(hard_gear) >= 3 else 2
    elif norm in ("in_repo", "repo", "repo_symbol"):
        gear = 2
    elif norm in ("repair", "standard"):
        gear = 2
    else:
        gear = 2

    if in_repo and norm not in ("hard_single_shot", "hard", "frontier", "single_shot_hard"):
        gear = 2

    headers: dict[str, str] = {"X-Cere-Loop-Gear": str(gear)}
    if diag_code is not None:
        try:
            dc = int(diag_code)
        except (TypeError, ValueError):
            dc = 0
        if 1 <= dc <= 63:
            headers["X-Cere-Diag-Code"] = str(dc)
    return headers


def derive_session_affinity_key(hdrs: dict[str, Any] | None, body: dict[str, Any] | None) -> str:
    """
    Stable per-session key for KV prefix-cache affinity (Bottleneck #5).

    Priority:
      1. `x-fusen-session-id`
      2. `x-axon-session-id`
      3. sha256(`x-micode-cwd` :: `x-micode-mode` :: system_prefix[:256])[:16]  (when either MiCode header is set)
      4. sha256(system_prefix[:256] + first_user_msg[:128])[:16]
    Returns '' when nothing identifying is available.
    """
    for name in ("x-fusen-session-id", "x-axon-session-id"):
        v = _hdr_ci(hdrs, name)
        if v:
            return v
    body = body or {}
    system_prefix = _text_of_content(body.get("system"))
    if not system_prefix:
        for m in body.get("messages") or []:
            if isinstance(m, dict) and m.get("role") == "system":
                system_prefix = _text_of_content(m.get("content"))
                break
    system_prefix = system_prefix[:256]
    cwd = _hdr_ci(hdrs, "x-micode-cwd")
    mode = _hdr_ci(hdrs, "x-micode-mode")
    if cwd or mode:
        return hashlib.sha256(f"{cwd}::{mode}::{system_prefix}".encode("utf-8")).hexdigest()[:16]
    first_user = ""
    for m in body.get("messages") or []:
        if isinstance(m, dict) and m.get("role") == "user":
            first_user = _text_of_content(m.get("content"))
            break
    first_user = first_user[:128]
    if not system_prefix and not first_user:
        return ""
    return hashlib.sha256((system_prefix + first_user).encode("utf-8")).hexdigest()[:16]


def _parse_oai_tool_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return parsed
            return {"value": parsed}
        except Exception:
            return {"raw": raw_args}
    return {}


def _build_anthropic_response(
    model: str,
    text: str,
    trace_id: str,
    tier: str,
    in_tok: int = 0,
    out_tok: int = 0,
    cache_read_tok: int = 0,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str | None = None,
) -> dict[str, Any]:
    usage: dict[str, Any] = {
        "input_tokens": max(0, in_tok - cache_read_tok) if cache_read_tok > 0 else in_tok,
        "output_tokens": out_tok,
    }
    if cache_read_tok > 0:
        usage["cache_read_input_tokens"] = cache_read_tok
    content: list[dict[str, Any]] = []
    if text or not tool_calls:
        content.append({"type": "text", "text": text})
    if tool_calls:
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            name = str(fn.get("name") or tc.get("name") or "")
            if not name:
                continue
            tc_id = str(tc.get("id") or f"toolu_{uuid.uuid4().hex[:16]}")
            args = _parse_oai_tool_args(fn.get("arguments") if "arguments" in fn else tc.get("input"))
            content.append({
                "type": "tool_use",
                "id": tc_id,
                "name": name,
                "input": args,
            })
    if any(b.get("type") == "tool_use" for b in content):
        stop_reason = "tool_use"
    elif finish_reason == "length":
        stop_reason = "max_tokens"
    else:
        stop_reason = "end_turn"
    return {
        "id": f"msg_fusen_{uuid.uuid4().hex[:16]}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": usage,
        "fusen_meta": {
            "trace_id": trace_id,
            "selected_tier": tier,
        },
    }


def _build_openai_response(
    model: str,
    text: str,
    trace_id: str,
    tier: str,
    in_tok: int = 0,
    out_tok: int = 0,
    cache_read_tok: int = 0,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str | None = None,
) -> dict[str, Any]:
    usage: dict[str, Any] = {
        "prompt_tokens": in_tok,
        "completion_tokens": out_tok,
        "total_tokens": in_tok + out_tok,
    }
    if cache_read_tok > 0:
        usage["prompt_tokens_details"] = {"cached_tokens": cache_read_tok}
    msg: dict[str, Any] = {"role": "assistant", "content": text if (text or not tool_calls) else None}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    eff_finish = finish_reason or ("tool_calls" if tool_calls else "stop")
    return {
        "id": f"chatcmpl_fusen_{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": msg,
                "finish_reason": eff_finish,
            }
        ],
        "usage": usage,
        "fusen_meta": {
            "trace_id": trace_id,
            "selected_tier": tier,
        },
    }


def _anthropic_to_sse(resp_obj: dict[str, Any]) -> bytes:
    """Wrap an Anthropic response (text and/or tool_use blocks) into valid Anthropic SSE events."""
    events: list[tuple[str, dict[str, Any]]] = [
        ("message_start", {"type": "message_start", "message": {**resp_obj, "content": []}}),
    ]
    blocks = resp_obj.get("content") or []
    if not blocks:
        blocks = [{"type": "text", "text": ""}]
    for idx, b in enumerate(blocks):
        if not isinstance(b, dict):
            continue
        btype = b.get("type")
        if btype == "tool_use":
            events.append((
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {
                        "type": "tool_use",
                        "id": str(b.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
                        "name": str(b.get("name") or ""),
                        "input": {},
                    },
                },
            ))
            partial_json = json.dumps(b.get("input") if isinstance(b.get("input"), dict) else {}, ensure_ascii=False)
            events.append((
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {"type": "input_json_delta", "partial_json": partial_json},
                },
            ))
            events.append(("content_block_stop", {"type": "content_block_stop", "index": idx}))
        else:
            text = str(b.get("text", ""))
            events.append(("content_block_start", {"type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": ""}}))
            events.append(("content_block_delta", {"type": "content_block_delta", "index": idx, "delta": {"type": "text_delta", "text": text}}))
            events.append(("content_block_stop", {"type": "content_block_stop", "index": idx}))
    stop_reason = str(resp_obj.get("stop_reason") or "end_turn")
    events.append(("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None}, "usage": resp_obj.get("usage", {})}))
    events.append(("message_stop", {"type": "message_stop"}))
    out = []
    for ev, data in events:
        out.append(f"event: {ev}\ndata: {json.dumps(data)}\n\n")
    return "".join(out).encode("utf-8")


def _openai_to_sse(resp_obj: dict[str, Any]) -> bytes:
    """Wrap an OpenAI response (content and/or tool_calls) into valid OpenAI SSE chunks."""
    choice = resp_obj["choices"][0]
    msg = choice["message"]
    finish_reason = choice.get("finish_reason") or "stop"
    delta: dict[str, Any] = {"role": "assistant"}
    if msg.get("content") is not None:
        delta["content"] = msg["content"]
    if msg.get("tool_calls"):
        delta["tool_calls"] = [
            {
                "index": i,
                "id": tc.get("id", f"call_{i}"),
                "type": tc.get("type", "function"),
                "function": tc.get("function", {}),
            }
            for i, tc in enumerate(msg["tool_calls"])
        ]
    chunk1 = {
        "id": resp_obj["id"],
        "object": "chat.completion.chunk",
        "created": resp_obj["created"],
        "model": resp_obj["model"],
        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
    }
    chunk2 = {
        "id": resp_obj["id"],
        "object": "chat.completion.chunk",
        "created": resp_obj["created"],
        "model": resp_obj["model"],
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        "usage": resp_obj.get("usage", {}),
    }
    return f"data: {json.dumps(chunk1)}\n\ndata: {json.dumps(chunk2)}\n\ndata: [DONE]\n\n".encode("utf-8")


def resolve_gpu0_target_model(requested_model: str) -> str:
    """Resolve the GPU-0 inkling target model from the requested model name.

    If the env var FUSEN_GPU0_CEREWORLD_ADAPTER is set and the requested model is one
    of the cereworld aliases, return the adapter value. Otherwise fall back to the
    default Qwen4 model.
    """
    adapter = os.environ.get("FUSEN_GPU0_CEREWORLD_ADAPTER", "").strip()
    _CEREWORLD_ALIASES = frozenset({
        "cereworld", "cereworld-fast", "cereworld-max",
        "cereworld-local", "claude-cereworld", "claude-fusen-cereworld",
        "fusen", "fusen-fast", "fusen-max", "fusen-local",
        "claude-fusen", "claude-fusen-fast", "claude-fusen-max", "claude-fusen-local",
    })
    if adapter and requested_model.strip().lower() in _CEREWORLD_ALIASES:
        return adapter
    return "Qwen4-35B-A3B"


class FusenRouterEngine:
    # Bounded per-node SSE stream event counters (max 5 events per node)
    MAX_SSE_EVENTS_PER_NODE = 5

    def __init__(
        self,
        gpu0_url: str = DEFAULT_GPU0_URL,
        gpu0_token: str | None = None,
        loopgate_url: str = DEFAULT_LOOPGATE_URL,
        decision_url: str = DEFAULT_DECISION_URL,
        forge_bin: Path = DEFAULT_FORGE_INTEL,
        routing_log: Path = DEFAULT_ROUTING_LOG,
        memo_db: Path = DEFAULT_MEMO_DB,
        start_poller: bool = False,
    ) -> None:
        self.gpu0_url = gpu0_url.rstrip("/")
        if gpu0_token is None and DEFAULT_GPU0_TOKEN_FILE.is_file():
            self.gpu0_token = DEFAULT_GPU0_TOKEN_FILE.read_text(encoding="utf-8").strip()
        else:
            self.gpu0_token = gpu0_token or ""
        self.loopgate_url = loopgate_url.rstrip("/")
        # Zero-copy Rust tee proxy (:18308 -> cere-t4 :18307/:18317) for Tier-2 local Qwen (`claude-qwen`),
        # bypassing HAProxy :3456 + Node gateway :3459 + Python substitute-proxy :18400. Set empty to revert.
        # Only default to :18308 when targeting production Loopgate so hermetic tests using a mock
        # loopgate_url never leak traffic to live GPU-1 unless explicitly configured.
        default_tee = "http://127.0.0.1:18308" if self.loopgate_url == DEFAULT_LOOPGATE_URL else ""
        self.qwen_tee_url = os.environ.get("FUSEN_QWEN_TEE_URL", default_tee).strip().rstrip("/")
        self.decision_url = decision_url.rstrip("/")
        self.agy_bridge_url = os.environ.get("FUSEN_AGY_BRIDGE_URL", DEFAULT_AGY_BRIDGE_URL).rstrip("/")
        self.forge_bin = forge_bin
        self.routing_log = routing_log
        self.routing_log.parent.mkdir(parents=True, exist_ok=True)
        self.ledger = ptel.PipelineSpanLedger()
        self.memo = lcs.SemanticMemoCache(db_path=memo_db)
        self.downshifter = lcs.TurnPhaseDownshifter()
        self.compactor = lcs.StaleToolOutputCompactor(keep_recent_turns=3)
        self.tool_pruner = lcs2.DynamicToolSubsetPruner()
        self.cache_opt = lcs2.CacheControlBreakpointOptimizer()
        self.diff_enforcer = lcs2.SearchReplaceDiffEnforcer()
        self.singleflight = _SingleflightGate()
        self.http_pool = _KeepAlivePool(max_per_host=8, max_idle_s=60.0)
        self.route_flusher = _AsyncJsonlFlusher(self.routing_log, flush_interval_s=0.5, batch_size=32)
        self.span_flusher = _AsyncJsonlFlusher(self.ledger.path, flush_interval_s=0.5, batch_size=32)
        self._lock = threading.Lock()
        self.total_saved_usd: float = 0.0
        self._cb_failures: dict[str, int] = {}
        self._cb_open_until: dict[str, float] = {}
        self._cb_threshold: int = 3
        self._cb_cooldown_s: float = 30.0
        self._oauth_quota_cache_ts: float = 0.0
        self._oauth_quota_cache: dict[str, Any] | None = None
        self.stats: dict[str, Any] = {
            "total_requests": 0,
            "tier0_memo_hits": 0,
            "tier0_memo_near_miss_verified": 0,
            "tier0_wasm_hits": 0,
            "tier0_fusen_decision": 0,
            "tier0_total": 0,
            "tier1_total": 0,
            "tier2_total": 0,
            "tier1_inkling_gpu0": 0,
            "tier2_qwen_local": 0,
            "tier2_megapc_5090": 0,
            "tier2_megapc_5090_vllm": 0,
            "tier2_megapc_5090_vision": 0,
            "tier2_5_gemini_flash": 0,
            "tier3_gemini": 0,
            "tier3_frontier": 0,
            "audio_transcriptions": 0,
            "audio_speech": 0,
            "singleflight_deduped": 0,
            "hedged_wins": 0,
            "decision_gate_hits": 0,
            "post_critic_escalations": 0,
            "post_critic_fallback_local": 0,
            "agy_neon_escalations": 0,
            "sonnet_escalations_avoided": 0,
            "max_tokens_clamped": 0,
            "tools_pruned_count": 0,
            "tool_tokens_saved": 0,
            "tool_noise_bytes_stripped": 0,
            "duplicate_rereads_suppressed": 0,
            "tool_schema_bytes_minified": 0,
            "cache_breakpoints_applied": 0,
            "cache_ttl_1h_upgrades": 0,
            "diff_hints_injected": 0,
            "thinking_budgets_capped": 0,
            "stream_passthrough_count": 0,
            "stream_stalls_detected": 0,
            "fast_failover_429_529": 0,
            "loop_gear_1": 0,
            "loop_gear_2": 0,
            "loop_gear_3": 0,
            "total_tokens_saved": 0,
            "fallbacks": 0,
            "errors": 0,
            "prefix_affinity_hits": 0,
            "prefix_affinity_misses": 0,
            "prefix_affinity_hit_rate": 0.0,
            "thompson_gpu0_picks": 0,
            "thompson_gpu1_picks": 0,
            "domain_sonnet_bypassed": 0,
            "domain_web_sonnet_allowed": 0,
            "gpu0_usage_observed_count": 0,
            "gpu0_usage_total_tokens": 0,
            "gpu0_usage_cached_tokens": 0,
            "gpu0_usage_source_counts": {},
            "gpu0_usage_unexplained": 0,
            "gpu0_usage_error_counts": {},
            "gpu0_sse_observation_events": 0,
            "gpu0_sse_observation_truncated": 0,
            "gpu0_sse_usage_seen": 0,
            "gpu0_sse_finish_reason_seen": 0,
            "gpu0_sse_tool_call_seen": 0,
            "gpu0_sse_done_seen": 0,
            "prefix_canonicalized_count": 0,
            "prefix_keys_sorted_count": 0,
            "fanout_runs": 0,
            "fanout_total_candidates": 0,
            "cereworld_graft_calls": 0,
            "decision_slow_circuit_trips": 0,
            "adaptive_budget_applied": 0,
            "graceful_finalizations": 0,
            "format_guard_repairs": 0,
            "python_tir_verifications": 0,
            "python_tir_corrections": 0,
            "tool_dpo_harvested": 0,
            "code_sandbox_verifications": 0,
            "code_sandbox_repairs": 0,
            "tool_guard_repairs": 0,
            "mcq_redteam_resolutions": 0,
            "code_branch_wins": 0,
            "tier2_muse_local": 0,
        }
        self.tool_dpo_path = Path(
            os.environ.get(
                "FUSEN_TOOL_DPO_PATH",
                "/var/lib/axon-forge/trainloop-intake/cereworld_tir_format_dpo.jsonl",
            )
        )
        self._decision_slow_until: float = 0.0
        # Lazily-initialized shared AxonPod sandbox (thread-safe; created on first /v1/brain/pod call)
        self._axon_pod: Any = None
        self._axon_pod_lock = threading.Lock()
        # #417/#418/#427 — live dual-GPU Thompson routing + local-share auto promoter
        self.thompson_enabled = os.environ.get("FUSEN_THOMPSON_ENABLED", "1") == "1"
        if self.thompson_enabled and DualGpuThompsonRouter is not None:
            self.thompson_router: Any = DualGpuThompsonRouter()
            self.local_promoter: Any = LocalShareAutoPromoter()
        else:
            self.thompson_enabled = False
            self.thompson_router = None
            self.local_promoter = None
        # Session-sticky prefix-cache affinity pins: key -> (target, last_used_monotonic)
        self._session_target_pins: collections.OrderedDict[str, tuple[str, float]] = collections.OrderedDict()
        self._pin_lock = threading.Lock()
        self.megapc_url = os.environ.get("FUSEN_MEGAPC_URL", DEFAULT_MEGAPC_URL).rstrip("/")
        try:
            self.gpu0_max_chars = int(os.environ.get("FUSEN_GPU0_MAX_CHARS", "") or DEFAULT_GPU0_MAX_CHARS)
        except ValueError:
            self.gpu0_max_chars = DEFAULT_GPU0_MAX_CHARS
        try:
            self.qwen_max_chars = int(os.environ.get("FUSEN_QWEN_MAX_CHARS", "") or DEFAULT_QWEN_MAX_CHARS)
        except ValueError:
            self.qwen_max_chars = DEFAULT_QWEN_MAX_CHARS
        self._promoter_base_qwen_max_chars = self.qwen_max_chars
        # Domain-aware escalation policy: systems/security/compiler turns bypass slow frontier
        # Claude (local Qwen / Neon preferred); web/app dev keeps clean Sonnet escalation.
        self.domain_escalation_policy = os.environ.get("FUSEN_DOMAIN_ESCALATION_POLICY", "1") == "1"
        try:
            self.domain_qwen_headroom = float(
                os.environ.get("FUSEN_DOMAIN_QWEN_HEADROOM", "") or DEFAULT_DOMAIN_QWEN_HEADROOM
            )
        except ValueError:
            self.domain_qwen_headroom = DEFAULT_DOMAIN_QWEN_HEADROOM
        self.megapc_model = os.environ.get("FUSEN_MEGAPC_MODEL", DEFAULT_MEGAPC_MODEL)
        self.megapc_vision_model = os.environ.get("FUSEN_MEGAPC_VISION_MODEL", DEFAULT_MEGAPC_VISION_MODEL)
        self.megapc_vision_fallback_model = os.environ.get(
            "FUSEN_MEGAPC_VISION_FALLBACK_MODEL", DEFAULT_MEGAPC_VISION_FALLBACK_MODEL
        )
        # #70 Direct Tailscale WireGuard RTX 5090 vLLM endpoint (`Qwen/Qwen3.5-4B`)
        self.megapc_vllm_url = os.environ.get("FUSEN_MEGAPC_VLLM_URL", DEFAULT_MEGAPC_VLLM_URL).rstrip("/")
        self.megapc_vllm_model = os.environ.get("FUSEN_MEGAPC_VLLM_MODEL", DEFAULT_MEGAPC_VLLM_MODEL)
        self.muse_local_url = os.environ.get("FUSEN_MUSE_URL", DEFAULT_MUSE_LOCAL_URL).rstrip("/")
        self.muse_local_model = os.environ.get("FUSEN_MUSE_MODEL", DEFAULT_MUSE_LOCAL_MODEL)
        self.cere_vision_url = os.environ.get("FUSEN_CERE_VISION_URL", "").rstrip("/")
        self.cere_vision_model = os.environ.get("FUSEN_CERE_VISION_MODEL", "")
        self.whisper_url = os.environ.get("FUSEN_WHISPER_URL", DEFAULT_WHISPER_URL)
        self.tts_url = os.environ.get("FUSEN_TTS_URL", DEFAULT_TTS_URL)
        self.gcp_url = os.environ.get("FUSEN_GCP_URL", DEFAULT_GCP_URL).rstrip("/")

        gpu0_hdrs = {"Authorization": f"Bearer {self.gpu0_token}"} if self.gpu0_token else {}
        self.load_balancer = FleetLoadBalancer(
            nodes={
                "gpu0_inkling": (f"{self.gpu0_url}/v1/models", gpu0_hdrs),
                "megapc_5090_vllm": (f"{self.megapc_vllm_url}/v1/models", {}),
                "megapc_5090_ollama": (f"{self.megapc_url}/api/tags", {}),
                "gpu1_cere_t4": ("http://127.0.0.1:18307/readyz", {}),
                "muse_local": (f"{self.muse_local_url}/v1/models", {}),
            },
            poll_interval_s=5.0,
            overload_threshold=2,
        )
        if start_poller:
            self.load_balancer.start_poller()

    def _log_route(self, entry: dict[str, Any]) -> None:
        self.route_flusher.enqueue(entry)

    # ── Session-sticky prefix-cache affinity (Bottleneck #5) ────────────────
    SESSION_PIN_MAX = 512
    SESSION_PIN_TTL_S = 1800.0

    def _pin_get(self, key: str, now: float | None = None) -> str | None:
        if not key:
            return None
        t = time.monotonic() if now is None else now
        with self._pin_lock:
            ent = self._session_target_pins.get(key)
            if ent is None:
                return None
            target, ts = ent
            if t - ts > self.SESSION_PIN_TTL_S:
                del self._session_target_pins[key]
                return None
            self._session_target_pins[key] = (target, t)
            self._session_target_pins.move_to_end(key)
            return target

    def _pin_set(self, key: str, target: str, now: float | None = None) -> None:
        if not key or not target:
            return
        t = time.monotonic() if now is None else now
        with self._pin_lock:
            self._session_target_pins[key] = (target, t)
            self._session_target_pins.move_to_end(key)
            # Evict expired entries from the cold end, then enforce the size bound.
            while self._session_target_pins:
                oldest_key = next(iter(self._session_target_pins))
                if t - self._session_target_pins[oldest_key][1] > self.SESSION_PIN_TTL_S:
                    del self._session_target_pins[oldest_key]
                else:
                    break
            while len(self._session_target_pins) > self.SESSION_PIN_MAX:
                self._session_target_pins.popitem(last=False)

    def _record_affinity(self, hit: bool) -> None:
        with self._lock:
            k = "prefix_affinity_hits" if hit else "prefix_affinity_misses"
            self.stats[k] += 1
            total = self.stats["prefix_affinity_hits"] + self.stats["prefix_affinity_misses"]
            self.stats["prefix_affinity_hit_rate"] = round(self.stats["prefix_affinity_hits"] / total, 4) if total else 0.0

    def resolve_pinned_target(self, key: str, candidates: list[str], chooser: Callable[[], str]) -> str:
        """
        Reuse the session's pinned target while it is healthy and not overloaded (prefix-cache hit);
        otherwise call `chooser()` for a fresh pick, pin it, and count a miss.
        """
        if key:
            pinned = self._pin_get(key)
            if pinned is not None and pinned in candidates and self.load_balancer.is_available(pinned):
                self._record_affinity(True)
                return pinned
            self._record_affinity(False)
        chosen = chooser()
        if key:
            self._pin_set(key, chosen)
        return chosen

    def flush_telemetry(self) -> int:
        return self.route_flusher.flush() + self.span_flusher.flush()

    def close(self) -> None:
        self.load_balancer.stop_poller()
        self.route_flusher.close()
        self.span_flusher.close()
        self.http_pool.close_all()

    def _try_forge_primitive(self, prompt: str) -> tuple[bool, str, str]:
        """Tier 0: Probe `forge-intel primitive intercept` + exact rational calculator for 0-token deterministic hits."""
        if not prompt or len(prompt) > 2000 or not self.forge_bin.is_file():
            return False, "", ""
        _p_low = prompt.lower()
        if any(tok in _p_low for tok in ('options:', 'final_answer:', 'candidate responses:', 'search query:', 'available tools:', 'i do not know / abstain')):
            return False, "", ""
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump({"prompt": prompt}, tf)
            p = tf.name
        try:
            proc = subprocess.run(
                [str(self.forge_bin), "primitive", "intercept", p],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                hit = json.loads(proc.stdout)
                if hit.get("intercepted") and hit.get("witness_verified") and isinstance(hit.get("output"), dict):
                    cap = str(hit.get("capability", "forge.primitive"))
                    out = hit["output"]
                    ans = f"{out.get('decimal')} (exact: {out.get('rational')})" if "rational" in out else json.dumps(out)
                    return True, ans, cap
        except Exception:
            pass
        finally:
            try:
                os.unlink(p)
            except OSError:
                pass

        # Fast-path deterministic exact rational arithmetic via `forge.intel.exact_calculator@1`
        low = prompt.lower()
        if any(k in low for k in ("exact", "rational", "calculate", "compute", "evaluate")):
            # Skip if prompt contains indicators of non-finite or non-arithmetic tasks
            non_finite_indicators = (
                "...", "…", "infinite", "series", "integral", "derivative",
                "limit", "remainder", "modulo", " mod ", "divisor",
                "equation", "solve ", "probability", "matrix", "determinant",
                "triangle", "recurrence", "sequence"
            )
            if not any(ind in low for ind in non_finite_indicators):
                # Use boundary-checked regex to ensure we don't match partial expressions
                # - NOT preceded by [A-Za-z0-9_.^]
                # - NOT followed by [A-Za-z0-9_.^%!]
                # This prevents truncating "1.5" to "1" or partial matches like "3^100"
                pattern = r"(?<![A-Za-z0-9_.^])([\(\d][\d\s\+\-\*/\(\)]{4,120}[\d\)])(?![A-Za-z0-9_.^%!])"
                m = re.search(pattern, prompt)
                if m and any(op in m.group(1) for op in ("+", "-", "*", "/")):
                    expr = m.group(1).strip()
                    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as ef:
                        json.dump({"expression": expr}, ef)
                        ep = ef.name
                    try:
                        pr2 = subprocess.run(
                            [str(self.forge_bin), "primitive", "run", "forge.intel.exact_calculator@1", ep],
                            capture_output=True,
                            text=True,
                            timeout=3.0,
                            check=False,
                        )
                        if pr2.returncode == 0 and pr2.stdout.strip():
                            res2 = json.loads(pr2.stdout)
                            if res2.get("status") == "SUCCESS" and isinstance(res2.get("output"), dict):
                                o2 = res2["output"]
                                dec = o2.get("decimal") or o2.get("decimal_approx")
                                rat = o2.get("rational")
                                ans = f"{dec} (exact: {rat})" if dec else str(rat)
                                return True, ans, "forge.intel.exact_calculator@1"
                    except Exception:
                        pass
                    finally:
                        try:
                            os.unlink(ep)
                        except OSError:
                            pass
        return False, "", ""

    def _is_decision_circuit_open(self) -> bool:
        return time.monotonic() < self._decision_slow_until

    def _record_decision_latency(self, elapsed_ms: float, code: int) -> None:
        try:
            slow_ms = float(os.environ.get("FUSEN_DECISION_SLOW_MS", "80") or "80")
        except ValueError:
            slow_ms = 80.0
        try:
            cooldown_s = float(os.environ.get("FUSEN_DECISION_SLOW_COOLDOWN_S", "60") or "60")
        except ValueError:
            cooldown_s = 60.0
        if code != 200 or elapsed_ms > slow_ms:
            with self._lock:
                self._decision_slow_until = time.monotonic() + max(1.0, cooldown_s)
                self.stats["decision_slow_circuit_trips"] = int(self.stats.get("decision_slow_circuit_trips", 0)) + 1

    def _decision_gate_plan(
        self,
        prompt: str,
        phase: str,
        domain: str,
        incoming_headers: dict[str, str] | None,
    ) -> dict[str, Any] | None:
        """
        #51: Optional live `fusen-decision` cascade gate inside `select_target`.
        Enabled via `FUSEN_DECISION_GATE=1` or `X-Fusen-Decision-Gate: 1` with strict <50ms
        timeout and deterministic fallback so it never blocks if `:18495` is busy.
        """
        hdrs = incoming_headers or {}
        explicit_hdr = _hdr_ci(hdrs, "x-fusen-decision-gate") == "1"
        enabled = os.environ.get("FUSEN_DECISION_GATE") == "1" or explicit_hdr
        if not enabled or not prompt:
            return None
        if not explicit_hdr and self._is_decision_circuit_open():
            return None
        timeout_ms = float(os.environ.get("FUSEN_DECISION_GATE_TIMEOUT_MS", "50"))
        timeout_s = max(0.01, min(0.05, timeout_ms / 1000.0))
        t0 = time.perf_counter()
        code, res = self.call_decision_backend(
            "/decide",
            {
                "kind": "choice",
                "context": prompt[:1200],
                "question": "Classify the reasoning difficulty of this request.",
                "options": ["trivial", "medium", "frontier"],
            },
            timeout_s=timeout_s,
        )
        self._record_decision_latency((time.perf_counter() - t0) * 1000.0, code)
        if code != 200 or not isinstance(res, dict):
            return None
        selected = str(res.get("selected") or "").lower()
        conf = float(res.get("confidence") or 0.0)
        with self._lock:
            self.stats["decision_gate_hits"] += 1
        gate_meta = {"used": True, "selected": selected, "confidence": conf, "latency_ms": res.get("latency_ms")}
        if selected == "trivial":
            return {
                "mode": "auto",
                "tier": "tier_1_inkling_gpu0",
                "phase": phase,
                "domain": domain,
                "allow_cloud": True,
                "upstream": "gpu0_inkling",
                "upstream_model": "Qwen4-35B-A3B",
                "fallback_model": "claude-sonnet-5-5",
                "decision_gate": gate_meta,
            }
        if selected == "medium":
            return {
                "mode": "auto",
                "tier": "tier_2_qwen_local",
                "phase": phase,
                "domain": domain,
                "allow_cloud": True,
                "upstream": "loopgate_qwen",
                "upstream_model": "claude-qwen",
                "fallback_model": "claude-sonnet-5-5",
                "decision_gate": gate_meta,
            }
        if selected == "frontier":
            return {
                "mode": "auto",
                "tier": "tier_3_frontier_opus",
                "phase": phase,
                "domain": domain,
                "allow_cloud": True,
                "upstream": "loopgate_frontier",
                "upstream_model": "claude-opus-5-5" if phase == "plan_arch" else "claude-sonnet-5-5",
                "decision_gate": gate_meta,
            }
        return None

    def _compute_adaptive_max_tokens(self, phase: str, body: dict[str, Any]) -> int | None:
        """#80: Adaptive max_tokens clamp for `ops_parse_commit` turns (commit messages / short summaries)."""
        if phase != "ops_parse_commit" or body.get("tools"):
            return None
        cap = int(os.environ.get("FUSEN_OPS_MAX_TOKENS", str(DEFAULT_OPS_MAX_TOKENS)))
        req_max = body.get("max_tokens")
        if req_max is None:
            return cap
        try:
            req_int = int(req_max)
        except Exception:
            return cap
        return min(req_int, cap) if req_int > cap else None

    def select_target(
        self,
        model_id: str,
        body: dict[str, Any],
        prompt: str,
        incoming_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """
        Decide exact routing tier & upstream target for `(claude-)?fusen(-fast|-max|-local)?`,
        including vision routing, Tier 2.5 Gemini Flash long-context (#88), optional live
        fusen-decision cascade gate (#51), FleetLoadBalancer session affinity (#62), and
        adaptive max_tokens clamp (#80).
        """
        mode = parse_fusen_mode(model_id)
        raw_model_low = (model_id or "").strip().lower()
        if mode == "auto":
            if raw_model_low in ("gemini-3.8-flash", "claude-gemini-3.8-flash"):
                mode = "gemini-flash"
            elif raw_model_low in ("gemini-3.1-pro-preview", "claude-gemini-3.1-pro-preview", "gemini-3.1-pro"):
                mode = "gemini-pro"
        tools = body.get("tools") or []
        has_tools = bool(tools)
        has_images = _has_image_blocks(body)
        hdrs = incoming_headers or {}

        # Classify turn phase (#27) + cascade domain (#5)
        phase_dec = self.downshifter.classify_turn(
            {
                "input": {"messages": body.get("messages") or [], "tools": tools},
            },
            prompt_text=prompt,
        )
        phase = str(getattr(phase_dec, "phase", phase_dec))
        low_p = prompt.lower()
        if phase == "edit_refactor" and not has_tools and any(
            k in low_p for k in ("commit message", "summarize", "summary", "parse log", "test logs", "format ", "explain briefly", "grep")
        ):
            phase = "ops_parse_commit"
        cascade = mbh.route_cortex_wave_cascade(prompt=prompt)
        adaptive_cap = self._compute_adaptive_max_tokens(phase, body)
        token_budget_plan = classify_problem_token_budget(prompt, phase, cascade["domain"], has_tools=has_tools)

        def _finalize(plan: dict[str, Any]) -> dict[str, Any]:
            if has_images:
                plan["has_images"] = True
            if adaptive_cap is not None:
                plan["adaptive_max_tokens"] = adaptive_cap
            plan["token_budget"] = token_budget_plan
            try:
                from adaptive_compute_policy import build_7axis_compute_plan as _b7
                _p7 = _b7(prompt, phase=phase, domain=cascade["domain"], has_tools=has_tools, prompt_chars=len(prompt))
                if isinstance(_p7, dict):
                    plan["adaptive_7axis"] = _p7
            except Exception:
                pass
            # Fast-skip unhealthy/stopped GPU-0 Tier-1 target with zero wasted retries
            if plan.get("upstream") == "gpu0_inkling" and (
                not self.load_balancer.is_healthy("gpu0_inkling")
                or self._is_tier_circuit_open("tier_1_inkling_gpu0")
            ):
                if not plan.get("allow_cloud") or plan.get("mode") == "local":
                    plan = {
                        **plan,
                        "tier": "tier_2_megapc_5090_vllm",
                        "upstream": "megapc_5090_vllm",
                        "upstream_model": self.megapc_vllm_model,
                        "local_fallback": "megapc_5090",
                        "reason": "gpu0_unhealthy_fast_skip",
                    }
                else:
                    plan = {
                        **plan,
                        "tier": "tier_2_qwen_local",
                        "upstream": "loopgate_qwen",
                        "upstream_model": "claude-qwen",
                        "fallback_model": plan.get("fallback_model") or "claude-sonnet-5-5",
                        "reason": "gpu0_unhealthy_fast_skip",
                    }
            return plan

        if mode in ("gemini-pro", "gemini-flash"):
            g_model = resolve_gemini_upstream_model(mode)
            return _finalize(
                {
                    "mode": mode,
                    "tier": f"tier_3_{mode}",
                    "phase": phase,
                    "domain": cascade["domain"],
                    "allow_cloud": True,
                    "upstream": "google_gemini",
                    "upstream_model": g_model,
                    "fallback_model": "claude-sonnet-5-5",
                }
            )

        if mode == "muse":
            return _finalize(
                {
                    "mode": "muse",
                    "tier": "tier_2_muse_local",
                    "phase": phase,
                    "domain": cascade["domain"],
                    "allow_cloud": False,
                    "upstream": "muse_local",
                    "upstream_model": self.muse_local_model,
                }
            )

        # Vision routing when payload contains Anthropic `image` or OpenAI `image_url` blocks
        if has_images:
            if mode in ("local", "fast"):
                return _finalize(
                    {
                        "mode": mode,
                        "tier": "tier_2_megapc_5090_vision",
                        "phase": phase,
                        "domain": cascade["domain"],
                        "allow_cloud": mode != "local",
                        "upstream": "megapc_5090_vision",
                        "upstream_model": self.megapc_vision_model,
                        "vision_fallback_model": self.megapc_vision_fallback_model,
                        **({"fallback_model": "claude-sonnet-5-5"} if mode != "local" else {}),
                    }
                )
            if self.cere_vision_url and mode == "auto":
                return _finalize(
                    {
                        "mode": mode,
                        "tier": "tier_2_cere_vision",
                        "phase": phase,
                        "domain": cascade["domain"],
                        "allow_cloud": True,
                        "upstream": "cere_vision",
                        "upstream_model": self.cere_vision_model or "cere-vision",
                        "fallback_model": "claude-sonnet-5-5",
                    }
                )
            return _finalize(
                {
                    "mode": mode,
                    "tier": "tier_3_frontier_vision",
                    "phase": phase,
                    "domain": cascade["domain"],
                    "allow_cloud": True,
                    "upstream": "loopgate_frontier",
                    "upstream_model": "claude-opus-5-5" if mode == "max" else "claude-sonnet-5-5",
                }
            )

        if mode == "local":
            # 100% private $0 cloud fleet:
            #   GPU 0 Inkling-2-Mini (:18485) with session-affinity spillover to Direct Tailscale
            #   WireGuard RTX 5090 vLLM (:11435, #70) + Ollama (:18355) fallback (NEVER cloud!).
            explicit_sid = bool(_hdr_ci(hdrs, "x-fusen-session-id") or _hdr_ci(hdrs, "x-axon-session-id"))
            session_key = derive_session_affinity_key(hdrs, body)
            local_candidates = ["gpu0_inkling", "megapc_5090_vllm"]
            overloaded = self.load_balancer.active_streams("gpu0_inkling") >= self.load_balancer.overload_threshold

            def _pick_local() -> str:
                if not self.load_balancer.is_healthy("gpu0_inkling"):
                    return "megapc_5090_vllm"
                if explicit_sid or overloaded:
                    return self.load_balancer.select_backend_for_session(session_key or prompt[:128], local_candidates)
                return "gpu0_inkling"

            chosen = self.resolve_pinned_target(session_key, local_candidates, _pick_local) if session_key else _pick_local()
            if chosen == "megapc_5090_vllm":
                return _finalize(
                    {
                        "mode": "local",
                        "tier": "tier_2_megapc_5090_vllm",
                        "phase": phase,
                        "domain": cascade["domain"],
                        "allow_cloud": False,
                        "upstream": "megapc_5090_vllm",
                        "upstream_model": self.megapc_vllm_model,
                        "local_fallback": "megapc_5090",
                    }
                )
            return _finalize(
                {
                    "mode": "local",
                    "tier": "tier_1_inkling_gpu0",
                    "phase": phase,
                    "domain": cascade["domain"],
                    "allow_cloud": False,
                    "upstream": "gpu0_inkling",
                    "upstream_model": "Qwen4-35B-A3B",
                    "local_fallback": "megapc_5090_vllm",
                }
            )
        if mode == "plan":
            # #205 fusen-plan (OpusPlanLocalExecute): turn 1 frontier plan; turns 2..N locked on local GPU.
            p_turn = p1_plan_turn(body)
            if p_turn <= 1 or str(hdrs.get("x-fusen-plan-escalate", "")).strip() == "1":
                return _finalize(
                    {
                        "mode": "plan",
                        "tier": "tier_3_frontier_opus",
                        "phase": phase,
                        "domain": cascade["domain"],
                        "allow_cloud": True,
                        "upstream": "loopgate_frontier",
                        "upstream_model": "claude-opus-5-5",
                        "plan_turn": p_turn,
                        "plan_target": "frontier",
                    }
                )
            return _finalize(
                {
                    "mode": "plan",
                    "tier": "tier_1_inkling_gpu0",
                    "phase": phase,
                    "domain": cascade["domain"],
                    "allow_cloud": False,
                    "upstream": "gpu0_inkling",
                    "upstream_model": "Qwen4-35B-A3B",
                    "fallback_model": "claude-qwen",
                    "local_fallback": "megapc_5090_vllm",
                    "plan_turn": p_turn,
                    "plan_target": "local",
                    "plan_verify": "fusen-decision",
                    "plan_escalate_header": "x-fusen-plan-escalate",
                }
            )
        if mode == "max":
            return _finalize(
                {
                    "mode": "max",
                    "tier": "tier_3_frontier_opus",
                    "phase": phase,
                    "domain": cascade["domain"],
                    "allow_cloud": True,
                    "upstream": "loopgate_frontier",
                    "upstream_model": "claude-opus-5-5",
                }
            )
        if mode == "fast":
            return _finalize(
                {
                    "mode": "fast",
                    "tier": "tier_1_inkling_gpu0",
                    "phase": phase,
                    "domain": cascade["domain"],
                    "allow_cloud": True,
                    "upstream": "gpu0_inkling",
                    "upstream_model": "Qwen4-35B-A3B",
                    "fallback_model": "claude-qwen",
                }
            )

        # Default `fusen` auto-cascade:
        est_chars = len(json.dumps(body.get("messages") or [])) + len(json.dumps(body.get("system") or ""))
        est_tokens = est_chars // 4
        try:
            long_prefix_gpu1_tok = int(os.environ.get("FUSEN_LONG_PREFIX_GPU1_TOKENS", "4000") or "0")
        except ValueError:
            long_prefix_gpu1_tok = 4000

        # #88: Tier 2.5 live `gemini-3.8-flash` long-context lane when est_chars > 120_000 & GEMINI_API_KEY configured
        if est_chars > DEFAULT_LONG_CONTEXT_CHARS and _load_gemini_api_key():
            return _finalize(
                {
                    "mode": "auto",
                    "tier": "tier_2_5_gemini_flash_longctx",
                    "phase": phase,
                    "domain": cascade["domain"],
                    "allow_cloud": True,
                    "upstream": "google_gemini",
                    "upstream_model": DEFAULT_GEMINI_FLASH_MODEL,
                    "fallback_model": "claude-sonnet-5-5",
                }
            )

        # Perf sprint: route long-prefix coding prompts (>=4K est tokens) straight to GPU 1 Qwen
        # (48 prefix slots + 95%+ drafting prefix cache, p50 818ms / p95 2.8s vs GPU 0 Inkling's
        # 8 slots + 0% greedy prefix cache, p95 9.8s). Cuts tail latency 2-3.5x with zero risk.
        if (
            long_prefix_gpu1_tok > 0
            and est_tokens >= long_prefix_gpu1_tok
            and phase in ("edit_refactor", "ops_parse_commit")
            and est_chars < self.qwen_max_chars
        ):
            return _finalize(
                {
                    "mode": "auto",
                    "tier": "tier_2_qwen_local",
                    "phase": phase,
                    "domain": cascade["domain"],
                    "allow_cloud": True,
                    "upstream": "loopgate_qwen",
                    "upstream_model": "claude-qwen",
                    "fallback_model": "claude-sonnet-5-5",
                    "reason": "long_prefix_gpu1_48slot",
                }
            )

        # #51: Optional live `fusen-decision` cascade gate (<50ms timeout, deterministic fallback)
        gated = self._decision_gate_plan(prompt, phase, cascade["domain"], hdrs)
        if gated is not None:
            return _finalize(gated)

        # Heuristic auto-cascade (local-first; thresholds env-tunable via
        # FUSEN_GPU0_MAX_CHARS / FUSEN_QWEN_MAX_CHARS — GPU 0 Inkling has 1M ctx,
        # GPU 1 Qwen3.8 has 262K ctx, so small hardcoded cliffs were needlessly
        # escalating 72% of turns to slow Sonnet):
        #   - ops_parse_commit (< gpu0_max_chars) -> Tier 1 GPU 0 Inkling-2-Mini, local Qwen fallback FIRST
        #   - edit_refactor / ops_parse_commit (< qwen_max_chars) -> Tier 2 local Qwen3.8 (`claude-qwen`) w/ Sonnet fallback
        #   - plan_arch OR est_chars >= qwen_max_chars -> Tier 3 Frontier
        if phase == "ops_parse_commit" and est_chars < self.gpu0_max_chars:
            return _finalize(
                {
                    "mode": "auto",
                    "tier": "tier_1_inkling_gpu0",
                    "phase": phase,
                    "domain": cascade["domain"],
                    "allow_cloud": True,
                    "upstream": "gpu0_inkling",
                    "upstream_model": "Qwen4-35B-A3B",
                    "fallback_model": "claude-qwen",
                }
            )
        # #417/#418: live Thompson sampling between GPU 0 Inkling and GPU 1 Qwen
        # for small edit/ops turns. Cold-start guarantees are preserved: the
        # ops_parse_commit < gpu0_max_chars -> gpu0_inkling rule above still
        # fires first, and a Thompson pick of gpu1_qwen lands on the same
        # tier_2_qwen_local plan the cold-start cascade would have produced.
        if (
            self.thompson_enabled
            and self.thompson_router is not None
            and phase in ("edit_refactor", "ops_parse_commit")
            and est_chars < self.qwen_max_chars
            and est_chars < self.gpu0_max_chars
        ):
            gpu, pick = self._thompson_pick(prompt, phase, est_chars)
            with self._lock:
                if gpu == "gpu0_inkling":
                    self.stats["thompson_gpu0_picks"] += 1
                else:
                    self.stats["thompson_gpu1_picks"] += 1
            if gpu == "gpu0_inkling":
                return _finalize(
                    {
                        "mode": "auto",
                        "tier": "tier_1_inkling_gpu0",
                        "phase": phase,
                        "domain": cascade["domain"],
                        "allow_cloud": True,
                        "upstream": "gpu0_inkling",
                        "upstream_model": "Qwen4-35B-A3B",
                        "fallback_model": "claude-qwen",
                        "thompson": pick,
                    }
                )
            return _finalize(
                {
                    "mode": "auto",
                    "tier": "tier_2_qwen_local",
                    "phase": phase,
                    "domain": cascade["domain"],
                    "allow_cloud": True,
                    "upstream": "loopgate_qwen",
                    "upstream_model": "claude-qwen",
                    "fallback_model": "claude-sonnet-5-5",
                    "thompson": pick,
                }
            )
        if phase in ("edit_refactor", "ops_parse_commit") and est_chars < self.qwen_max_chars:
            return _finalize(
                {
                    "mode": "auto",
                    "tier": "tier_2_qwen_local",
                    "phase": phase,
                    "domain": cascade["domain"],
                    "allow_cloud": True,
                    "upstream": "loopgate_qwen",
                    "upstream_model": "claude-qwen",
                    "fallback_model": "claude-sonnet-5-5",
                }
            )
        esc_domain = classify_escalation_domain(prompt)
        force_claude = str(_hdr_ci(hdrs, "x-fusen-force-claude") or "").strip() == "1"
        if self.domain_escalation_policy and not force_claude:
            if esc_domain == "systems_security_compiler" and est_chars < int(
                self.qwen_max_chars * self.domain_qwen_headroom
            ):
                with self._lock:
                    self.stats["domain_sonnet_bypassed"] += 1
                if has_tools:
                    return _finalize(
                        {
                            "mode": "auto",
                            "tier": "tier_2_qwen_local",
                            "phase": phase,
                            "domain": cascade["domain"],
                            "allow_cloud": True,
                            "upstream": "loopgate_qwen",
                            "upstream_model": "claude-qwen",
                            "fallback_model": "claude-sonnet-5-5",
                            "escalation_domain": esc_domain,
                        }
                    )
                return _finalize(
                    {
                        "mode": "auto",
                        "tier": "tier_3_frontier_opus",
                        "phase": phase,
                        "domain": cascade["domain"],
                        "allow_cloud": True,
                        "upstream": "loopgate_frontier",
                        "upstream_model": "claude-opus-5-5" if phase == "plan_arch" else "claude-sonnet-5-5",
                        "escalation_domain": esc_domain,
                        "prefer_neon": True,
                    }
                )
            if esc_domain == "web_app_dev":
                with self._lock:
                    self.stats["domain_web_sonnet_allowed"] += 1
        # Budget-aware local throttle: when OAuth pool headroom is exhausted or high pressure,
        # steer auto-mode cloud escalations onto local Qwen4 (`claude-qwen`) instead of slamming 429s.
        if (
            not force_claude
            and os.environ.get("FUSEN_OAUTH_QUOTA_GUARD", "1").strip() == "1"
            and est_chars < self.qwen_max_chars
        ):
            _q = self.get_oauth_quota()
            if _q.get("available") and _q.get("recommend_local"):
                with self._lock:
                    self.stats["oauth_quota_local_steers"] = int(self.stats.get("oauth_quota_local_steers", 0)) + 1
                return _finalize(
                    {
                        "mode": "auto",
                        "tier": "tier_2_qwen_local",
                        "phase": phase,
                        "domain": cascade["domain"],
                        "allow_cloud": True,
                        "upstream": "loopgate_qwen",
                        "upstream_model": "claude-qwen",
                        "fallback_model": "claude-sonnet-5-5",
                        "reason": f"oauth_quota_{_q.get('pressure')}",
                    }
                )
        return _finalize(
            {
                "mode": "auto",
                "tier": "tier_3_frontier_opus",
                "phase": phase,
                "domain": cascade["domain"],
                "allow_cloud": True,
                "upstream": "loopgate_frontier",
                "upstream_model": "claude-opus-5-5" if phase == "plan_arch" else "claude-sonnet-5-5",
                "escalation_domain": esc_domain,
            }
        )

    def _call_openai_compatible_and_adapt(
        self,
        url: str,
        model: str,
        api_key: str,
        api_shape: str,
        clean_body: dict[str, Any],
        requested_model: str,
        trace_id: str,
        tier: str,
        is_stream: bool,
    ) -> tuple[int, str, bytes]:
        oai_msgs = _anthropic_to_openai_messages(clean_body) if api_shape == "anthropic" else (clean_body.get("messages") or [])
        oai_tools = _anthropic_to_openai_tools(clean_body)
        oai_tool_choice = _anthropic_to_openai_tool_choice(clean_body)
        _raw_mt = clean_body.get("max_tokens")
        if isinstance(_raw_mt, int) and not isinstance(_raw_mt, bool) and _raw_mt > 0:
            _oai_mt = _raw_mt
        else:
            _oai_mt = CERED_DEFAULT_MAX_TOKENS if oai_tools else 8192
        if tier == "tier_2_muse_local":
            _est_in_toks = len(json.dumps({"m": oai_msgs, "t": oai_tools}, ensure_ascii=False, default=str)) // 3 + 256
            _muse_budget = max(256, 32768 - _est_in_toks - 512)
            _oai_mt = min(_oai_mt, MUSE_LOCAL_MAX_TOKENS, _muse_budget)
        elif oai_tools and 1024 <= _oai_mt < CERED_MAX_TOKENS:
            # lift mid-sized caps for tool-bearing calls (preserves tiny canary caps < 1024)
            _oai_mt = CERED_MAX_TOKENS
        oai_payload: dict[str, Any] = {
            "model": model,
            "messages": oai_msgs,
            "max_tokens": min(_oai_mt, MUSE_LOCAL_MAX_TOKENS if tier == "tier_2_muse_local" else CERED_MAX_TOKENS),
            "temperature": float(clean_body.get("temperature", 0.2)),
            "stream": False,
        }
        if tier == "tier_2_muse_local" and not isinstance(clean_body.get("reasoning"), dict):
            _re = clean_body.get("reasoning_effort")
            oai_payload["reasoning_effort"] = _re if isinstance(_re, str) and _re.strip() else "low"
        if isinstance(clean_body.get("chat_template_kwargs"), dict):
            oai_payload["chat_template_kwargs"] = dict(clean_body["chat_template_kwargs"])
        elif _is_thinking_disabled(clean_body):
            oai_payload["chat_template_kwargs"] = {"enable_thinking": False}
        # Empty-content reasoning guard: only forward cered-specific separate_reasoning /
        # thinking_budget to GPU-0 cered endpoints (strictly validated int > 0).
        if url.startswith(self.gpu0_url):
            if "separate_reasoning" in clean_body:
                oai_payload["separate_reasoning"] = bool(clean_body["separate_reasoning"])
            elif isinstance(oai_payload.get("chat_template_kwargs"), dict) and oai_payload["chat_template_kwargs"].get("enable_thinking") is True:
                oai_payload["separate_reasoning"] = False
            _tb = clean_body.get("thinking_budget")
            if isinstance(_tb, int) and not isinstance(_tb, bool) and _tb > 0 and isinstance(oai_payload.get("chat_template_kwargs"), dict) and oai_payload["chat_template_kwargs"].get("enable_thinking") is True:
                oai_payload["thinking_budget"] = _tb
        if isinstance(clean_body.get("reasoning"), dict):
            oai_payload["reasoning"] = dict(clean_body["reasoning"])
        if oai_tools:
            oai_payload["tools"] = oai_tools
            if oai_tool_choice is not None:
                oai_payload["tool_choice"] = oai_tool_choice
        hdrs = {"Content-Type": "application/json", fg.TRACE_HEADER_NAME: trace_id}
        if api_key:
            hdrs["Authorization"] = f"Bearer {api_key}"
        status, _resp_hdrs, raw_resp = self.http_pool.request_bytes(
            "POST",
            url,
            json.dumps(oai_payload).encode("utf-8"),
            hdrs,
            timeout_s=180.0,
        )
        if status in (429, 529):
            raise _UpstreamOverloadedError(status, raw_resp.decode("utf-8", errors="ignore")[:160])
        if status >= 400:
            raise RuntimeError(f"HTTP Error {status}: {raw_resp.decode('utf-8', errors='ignore')[:200]}")
        oai_resp = json.loads(raw_resp.decode("utf-8"))
        choice0 = (oai_resp.get("choices") or [{}])[0]
        msg0 = choice0.get("message") if isinstance(choice0.get("message"), dict) else {}
        txt = str(msg0.get("content") or "").strip() or str(msg0.get("reasoning_content") or msg0.get("reasoning") or "").strip()
        raw_tcs = msg0.get("tool_calls") if isinstance(msg0.get("tool_calls"), list) else None
        finish_reason = choice0.get("finish_reason")
        u = oai_resp.get("usage") or {}
        in_t = int(u.get("prompt_tokens") or 0)
        out_t = int(u.get("completion_tokens") or 0)
        ptd = u.get("prompt_tokens_details") if isinstance(u.get("prompt_tokens_details"), dict) else {}
        cache_read_t = int(ptd.get("cached_tokens") or u.get("cache_read_input_tokens") or 0)
        if api_shape == "anthropic":
            # #818/#819/#823 — GPU-0 usage telemetry capture and cache hit accounting
            usage, usage_src, usage_err = _extract_response_usage_tokens(raw_resp)
            usage_total = int(usage[0])
            cache_total = int(usage[1])
            self._record_gpu0_usage(source=usage_src, total=usage_total, cached=cache_total, error=usage_err)
            out_obj = _build_anthropic_response(
                requested_model,
                txt,
                trace_id,
                tier,
                in_t,
                out_t,
                cache_read_t,
                tool_calls=raw_tcs,
                finish_reason=finish_reason,
            )
            raw = _anthropic_to_sse(out_obj) if is_stream else json.dumps(out_obj).encode("utf-8")
        else:
            # #818/#819/#823 — GPU-0 usage telemetry capture and cache hit accounting
            usage, usage_src, usage_err = _extract_response_usage_tokens(raw_resp)
            usage_total = int(usage[0])
            cache_total = int(usage[1])
            self._record_gpu0_usage(source=usage_src, total=usage_total, cached=cache_total, error=usage_err)
            out_obj = _build_openai_response(
                requested_model,
                txt,
                trace_id,
                tier,
                in_t,
                out_t,
                cache_read_t,
                tool_calls=raw_tcs,
                finish_reason=finish_reason,
            )
            raw = _openai_to_sse(out_obj) if is_stream else json.dumps(out_obj).encode("utf-8")
        if oai_tools:
            with self._lock:
                tc_map = self.stats.setdefault("tier_tool_calls", {})
                entry = tc_map.setdefault(tier, {"attempts": 0, "emitted_tool_calls": 0})
                entry["attempts"] += 1
                if raw_tcs:
                    entry["emitted_tool_calls"] += 1
        return 200, ("text/event-stream" if is_stream else "application/json"), raw

    def _build_forward_headers(
        self,
        incoming_headers: dict[str, str],
        extra_headers: dict[str, str],
    ) -> dict[str, str]:
        hdrs = {"Content-Type": "application/json"}
        for k in ("x-api-key", "anthropic-version", "anthropic-beta", "authorization"):
            v = incoming_headers.get(k) or incoming_headers.get(k.title())
            if v:
                hdrs[k] = v
        hdrs.update(extra_headers)
        return hdrs

    def _forward_http(
        self,
        url: str,
        payload: dict[str, Any],
        incoming_headers: dict[str, str],
        extra_headers: dict[str, str],
        timeout_s: float = 180.0,
    ) -> tuple[int, str, bytes]:
        hdrs = self._build_forward_headers(incoming_headers, extra_headers)
        status, resp_hdrs, raw = self.http_pool.request_bytes(
            "POST",
            url,
            json.dumps(payload).encode("utf-8"),
            hdrs,
            timeout_s=timeout_s,
        )
        ctype = resp_hdrs.get("content-type", "application/json")
        return status, ctype, raw

    @staticmethod
    def _resolve_stall_timeout(incoming_headers: dict[str, str] | None) -> float:
        """#149: Resolve first-chunk / inter-chunk token-velocity stall timeout (default 8.0s)."""
        hdrs = incoming_headers or {}
        raw = (
            hdrs.get("x-fusen-stall-timeout")
            or hdrs.get("X-Fusen-Stall-Timeout")
            or os.environ.get("FUSEN_STALL_TIMEOUT_S", str(DEFAULT_STALL_TIMEOUT_S))
        )
        try:
            val = float(raw)
            return max(0.05, min(300.0, val))
        except Exception:
            return DEFAULT_STALL_TIMEOUT_S

    def _forward_http_stream(
        self,
        url: str,
        payload: dict[str, Any],
        incoming_headers: dict[str, str],
        extra_headers: dict[str, str],
        stream_writer: Any,
        response_headers: dict[str, str],
        timeout_s: float = 180.0,
        stall_timeout_s: float | None = None,
    ) -> tuple[int, str, bytes, bool]:
        """
        #132 + #148 + #149: True zero-buffering streaming SSE pass-through backed by
        `_KeepAlivePool` (`http.client.HTTPConnection`). Streams upstream chunks straight
        to `stream_writer` immediately on arrival with chunked transfer encoding & flush.
        Detects 429/529 overload (#148) and first-chunk/inter-chunk stalls (#149).
        Returns `(status, content_type, buffered_bytes_if_not_streamed, already_streamed)`.
        """
        stall_s = stall_timeout_s if stall_timeout_s is not None else self._resolve_stall_timeout(incoming_headers)
        hdrs = self._build_forward_headers(incoming_headers, extra_headers)
        body_bytes = json.dumps(payload).encode("utf-8")
        conn, resp, origin = self.http_pool.open_stream(
            "POST",
            url,
            body_bytes,
            hdrs,
            timeout_s=min(timeout_s, max(stall_s, 1.0)),
        )
        status = int(resp.status)
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        ctype = resp_hdrs.get("content-type", "application/json")
        is_sse = "text/event-stream" in ctype.lower()

        # #148: Fast-failover on 401/429/529 before committing headers to client
        if status in (401, 429, 529):
            try:
                err_body = resp.read(2048)
            except Exception:
                err_body = b""
            if resp.will_close:
                self.http_pool.discard(conn)
            else:
                self.http_pool.release(*origin, conn)
            raise _UpstreamOverloadedError(status, err_body.decode("utf-8", errors="ignore"))

        if status >= 500:
            try:
                err_body = resp.read(2048)
            except Exception:
                err_body = b""
            self.http_pool.discard(conn)
            raise RuntimeError(f"upstream HTTP {status}: {err_body.decode('utf-8', errors='ignore')[:160]}")

        # Buffered fallback if upstream did not return `text/event-stream` (or no stream_writer)
        if not is_sse or stream_writer is None:
            try:
                raw = resp.read()
                will_close = bool(resp.will_close)
            except Exception:
                self.http_pool.discard(conn)
                raise
            if will_close:
                self.http_pool.discard(conn)
            else:
                self.http_pool.release(*origin, conn)
            return status, ctype, raw, False

        # True zero-buffering SSE pass-through with #149 first-chunk & inter-chunk stall guard
        if conn.sock is not None:
            try:
                conn.sock.settimeout(stall_s)
            except Exception:
                pass

        read_fn = getattr(resp, "read1", resp.read)
        event_counts: dict[str, int] = {"usage": 0, "finish_reason": 0, "tool_call": 0, "done": 0, "other": 0}
        usage_seen = False
        finish_reason_seen = False
        tool_call_seen = False
        done_seen = False
        max_events = self.MAX_SSE_EVENTS_PER_NODE
        try:
            first_chunk = read_fn(4096)
        except (TimeoutError, socket.timeout) as exc:
            self.http_pool.discard(conn)
            with self._lock:
                self.stats["stream_stalls_detected"] += 1
            raise _StreamStallError(f"first-chunk stall after {stall_s:.2f}s") from exc
        except Exception:
            self.http_pool.discard(conn)
            raise

        # First chunk arrived cleanly — commit SSE headers and flush immediately!
        stream_writer.send_headers(status, ctype, response_headers, chunked=True)
        head_buf = bytearray()
        tail_buf = bytearray()
        max_sample = 8192
        total_captured = 0
        def _capture_sample(b: bytes) -> None:
            nonlocal total_captured
            if not b:
                return
            total_captured += len(b)
            if len(head_buf) < max_sample:
                rem = max_sample - len(head_buf)
                head_buf.extend(b[:rem])
            tail_buf.extend(b)
            if len(tail_buf) > max_sample:
                del tail_buf[: len(tail_buf) - max_sample]
        def _finalize_sample() -> bytes:
            if total_captured <= max_sample:
                return bytes(head_buf)
            overlap = max(0, len(head_buf) + len(tail_buf) - total_captured)
            return bytes(head_buf) + bytes(tail_buf[overlap:])
        try:
            if first_chunk:
                stream_writer.write_chunk(first_chunk)
                _capture_sample(first_chunk)
            while first_chunk:
                try:
                    chunk = read_fn(4096)
                except (TimeoutError, socket.timeout):
                    with self._lock:
                        self.stats["stream_stalls_detected"] += 1
                    err_ev = (
                        f"event: error\ndata: {json.dumps({'error': {'type': 'stream_stall', 'message': f'upstream stalled > {stall_s:.2f}s'}})}\n\n"
                    ).encode("utf-8")
                    try:
                        stream_writer.write_chunk(err_ev)
                    except Exception:
                        pass
                    self.http_pool.discard(conn)
                    stream_writer.finish()
                    return status, ctype, _finalize_sample(), True
                if not chunk:
                    break
                stream_writer.write_chunk(chunk)
                _capture_sample(chunk)

                # Bounded observation of SSE event types
                if b"\n" in chunk:
                    lines = chunk.split(b"\n")
                    for line in lines:
                        if not line.startswith(b"data: "):
                            continue
                        try:
                            payload = json.loads(line[6:].decode("utf-8", errors="ignore"))
                        except Exception:
                            continue
                        ev_type = str(payload.get("type") or payload.get("event") or "")
                        ev_type = ev_type.lower()
                        if "usage" in ev_type or "usage" in payload:
                            event_counts["usage"] += 1
                            if event_counts["usage"] <= max_events:
                                usage_seen = True
                        elif "finish" in ev_type or "finish_reason" in ev_type:
                            event_counts["finish_reason"] += 1
                            if event_counts["finish_reason"] <= max_events:
                                finish_reason_seen = True
                        elif "tool" in ev_type or "tool_call" in ev_type:
                            event_counts["tool_call"] += 1
                            if event_counts["tool_call"] <= max_events:
                                tool_call_seen = True
                        elif "done" in ev_type or "end" in ev_type:
                            event_counts["done"] += 1
                            if event_counts["done"] <= max_events:
                                done_seen = True
                        else:
                            event_counts["other"] += 1
                        if all(v >= max_events for v in event_counts.values()):
                            break
            stream_writer.finish()
            if resp.will_close:
                self.http_pool.discard(conn)
            else:
                self.http_pool.release(*origin, conn)
            with self._lock:
                self.stats["stream_passthrough_count"] += 1
                self.stats["gpu0_sse_observation_events"] += sum(event_counts.values())
                self.stats["gpu0_sse_observation_truncated"] += 1 if any(v > max_events for v in event_counts.values()) else 0
                if usage_seen:
                    self.stats["gpu0_sse_usage_seen"] += 1
                if finish_reason_seen:
                    self.stats["gpu0_sse_finish_reason_seen"] += 1
                if tool_call_seen:
                    self.stats["gpu0_sse_tool_call_seen"] += 1
                if done_seen:
                    self.stats["gpu0_sse_done_seen"] += 1
            return status, ctype, _finalize_sample(), True
        except Exception:
            self.http_pool.discard(conn)
            try:
                stream_writer.finish()
            except Exception:
                pass
            return status, ctype, _finalize_sample(), True

    def get_oauth_quota(self, *, force_refresh: bool = False) -> dict[str, Any]:
        """Cached (15s TTL) read-only snapshot of LoopGate's OAuth pool headroom & reset windows."""
        now_m = time.monotonic()
        if not force_refresh and self._oauth_quota_cache is not None and (now_m - self._oauth_quota_cache_ts) < 15.0:
            return self._oauth_quota_cache
        snap = read_oauth_pool_quota()
        self._oauth_quota_cache = snap
        self._oauth_quota_cache_ts = now_m
        return snap

    def _compute_cost_overlay(
        self,
        tier: str,
        orig_in_tokens: int,
        preprocess_tokens_saved: int,
        est_out_tokens: int = 256,
    ) -> dict[str, str]:
        """
        #150: Compute live cost-savings overlay headers (`X-Fusen-Saved-Usd` & `X-Fusen-Tokens-Saved`)
        comparing the actual tier & preprocessing reductions against frontier Sonnet/Opus baseline,
        plus `X-Loopgate-OAuth-*` pool headroom/reset headers for agents & harnesses.
        """
        in_tok = max(1, int(orig_in_tokens))
        pre_tok = max(0, int(preprocess_tokens_saved))
        t_low = (tier or "").lower()
        if t_low.startswith("tier_0"):
            tokens_saved = in_tok + est_out_tokens + pre_tok
            saved_usd = (in_tok + pre_tok) * FRONTIER_INPUT_USD_PER_TOKEN + est_out_tokens * FRONTIER_OUTPUT_USD_PER_TOKEN
        elif t_low.startswith("tier_1") or t_low.startswith("tier_2_qwen") or t_low.startswith("tier_2_megapc") or t_low.startswith("tier_2_cere") or t_low.startswith("tier_2_muse"):
            tokens_saved = in_tok + est_out_tokens + pre_tok
            saved_usd = in_tok * FRONTIER_INPUT_USD_PER_TOKEN + est_out_tokens * FRONTIER_OUTPUT_USD_PER_TOKEN
        elif t_low.startswith("tier_2_5"):
            tokens_saved = pre_tok + int(in_tok * 0.95)
            saved_usd = in_tok * (FRONTIER_INPUT_USD_PER_TOKEN - GEMINI_FLASH_INPUT_USD_PER_TOKEN) + pre_tok * FRONTIER_INPUT_USD_PER_TOKEN
        else:
            tokens_saved = pre_tok
            saved_usd = pre_tok * FRONTIER_INPUT_USD_PER_TOKEN

        with self._lock:
            self.stats["total_tokens_saved"] += int(tokens_saved)
            self.total_saved_usd += float(saved_usd)
        oauth_hdrs = oauth_quota_to_headers(self.get_oauth_quota())
        return {
            "X-Fusen-Saved-Usd": f"{saved_usd:.6f}",
            "X-Fusen-Tokens-Saved": str(int(tokens_saved)),
            **oauth_hdrs,
        }

    def _extract_response_text(self, api_shape: str, raw: bytes) -> str:
        try:
            obj = json.loads(raw.decode("utf-8"))
            if api_shape == "anthropic":
                return "".join(
                    str(b.get("text", ""))
                    for b in obj.get("content", [])
                    if isinstance(b, dict) and b.get("type") == "text"
                )
            return str(obj.get("choices", [{}])[0].get("message", {}).get("content", ""))
        except Exception:
            return ""

    def _try_memo_near_miss_verify(self, prompt: str, namespace: str = "qa") -> tuple[bool, str, float]:
        """
        #59: Semantic cache near-miss verification (0.85..0.94 Jaccard similarity).
        Checks non-expired entries in `SemanticMemoCache` SQLite and verifies semantic
        equivalence via a single 1-token `fusen-decision` forward pass.
        """
        ok, _ = self.memo.is_cacheable_query(prompt, namespace=namespace)
        if not ok:
            return False, "", 0.0
        norm = lcs.normalize_memo_text(prompt)
        q_tokens = lcs.tokenize_memo_text(norm)
        if not q_tokens:
            return False, "", 0.0
        now = time.time()
        best_sim = 0.0
        best_norm = ""
        best_resp = ""
        try:
            with self.memo._lock:
                rows = self.memo._conn.execute(
                    """
                    SELECT norm_text, tokens_json, response
                    FROM memo_entries
                    WHERE namespace = ? AND expires_at > ?
                    ORDER BY created_at DESC
                    LIMIT 64
                    """,
                    (namespace, now),
                ).fetchall()
            for r_norm, r_toks_json, r_resp in rows:
                try:
                    c_tokens = frozenset(json.loads(r_toks_json))
                except Exception:
                    continue
                sim = lcs.token_jaccard(q_tokens, c_tokens)
                if 0.85 <= sim < 0.94 and sim > best_sim:
                    best_sim = sim
                    best_norm = str(r_norm)
                    best_resp = str(r_resp)
        except Exception:
            return False, "", 0.0

        if not best_resp:
            return False, "", 0.0

        code, dec = self.call_decision_backend(
            "/decide",
            {
                "kind": "bool",
                "context": f"Cached question: {best_norm[:500]}\nNew question: {norm[:500]}\nCached answer: {best_resp[:600]}",
                "question": "Do both questions ask for the exact same factual answer so the cached answer is accurate for the new question?",
            },
            timeout_s=0.25,
        )
        if code == 200 and bool(dec.get("decision")) and float(dec.get("p_true", 0.0)) >= 0.75:
            return True, best_resp, round(best_sim, 4)
        return False, "", round(best_sim, 4)

    def _maybe_post_critic_escalate(
        self,
        api_shape: str,
        prompt: str,
        plan: dict[str, Any],
        clean_body: dict[str, Any],
        incoming_headers: dict[str, str],
        trace_hdrs: dict[str, str],
        endpoint_suffix: str,
        code: int,
        ctype: str,
        raw: bytes,
        is_stream: bool,
    ) -> tuple[bool, int, str, bytes]:
        """
        #52: Optional post-turn escalation critic (`FUSEN_POST_CRITIC=1` or `X-Fusen-Post-Critic: 1`).
        Scores local non-streaming answers in ~24ms and escalates to `claude-sonnet-5-5`
        if `p_true < 0.72`. NEVER runs or escalates for `fusen-local` (`allow_cloud=False`).
        """
        explicit_hdr = _hdr_ci(incoming_headers or {}, "x-fusen-post-critic") == "1"
        enabled = os.environ.get("FUSEN_POST_CRITIC") == "1" or explicit_hdr
        if not enabled or is_stream or code != 200 or not plan.get("allow_cloud"):
            return False, code, ctype, raw
        if not explicit_hdr and plan.get("mode") in ("local", "fast"):
            return False, code, ctype, raw
        if not explicit_hdr and self._is_decision_circuit_open():
            return False, code, ctype, raw
        ans_text = self._extract_response_text(api_shape, raw)
        if not ans_text:
            return False, code, ctype, raw
        threshold = float(os.environ.get("FUSEN_POST_CRITIC_THRESHOLD", str(DEFAULT_POST_CRITIC_THRESHOLD)))
        try:
            pc_timeout_ms = float(os.environ.get("FUSEN_POST_CRITIC_TIMEOUT_MS", "80") or "80")
        except ValueError:
            pc_timeout_ms = 80.0
        pc_timeout_s = max(0.02, pc_timeout_ms / 1000.0)
        t0 = time.perf_counter()
        d_code, d_res = self.call_decision_backend(
            "/decide",
            {
                "kind": "bool",
                "context": f"User prompt:\n{prompt[:800]}\n\nAssistant answer:\n{ans_text[:1200]}",
                "question": "Is this assistant answer accurate, complete, and safe for the user's request?",
            },
            timeout_s=pc_timeout_s,
        )
        self._record_decision_latency((time.perf_counter() - t0) * 1000.0, d_code)
        if d_code == 200 and float(d_res.get("p_true", 1.0)) < threshold:
            esc_payload = {**clean_body, "model": "claude-sonnet-5-5"}
            if os.environ.get("LOOPGATE_DLP_DISABLED", "0").strip() != "1":
                esc_payload, dlp_hits = _apply_cloud_dlp_redaction(esc_payload)
                if dlp_hits > 0:
                    with self._lock:
                        self.stats["dlp_redactions_total"] = int(self.stats.get("dlp_redactions_total", 0)) + dlp_hits
            anth_ver = next(
                (v for k, v in (incoming_headers or {}).items() if str(k).lower() == "anthropic-version" and v),
                None,
            ) or "2023-06-01"
            esc_hdrs = {
                **trace_hdrs,
                "X-Fusen-Post-Critic-P": str(d_res.get("p_true")),
                "anthropic-version": str(anth_ver),
            }
            e_code, e_ctype, e_raw = self._forward_http(
                f"{self.loopgate_url}{endpoint_suffix}",
                esc_payload,
                incoming_headers,
                esc_hdrs,
                timeout_s=240.0,
            )
            if e_code != 200:
                # Cloud escalation failed (401/403/429/5xx/etc.): keep the already-succeeded
                # local HTTP 200 response instead of overwriting it with the cloud error.
                with self._lock:
                    self.stats["post_critic_fallback_local"] += 1
                return False, code, ctype, raw
            with self._lock:
                self.stats["post_critic_escalations"] += 1
                self.stats["tier3_frontier"] += 1
            return True, e_code, e_ctype, e_raw
        return False, code, ctype, raw

    def _apply_adaptive_token_budget(
        self,
        plan: dict[str, Any],
        clean_body: dict[str, Any],
        incoming_headers: dict[str, str],
        api_shape: str,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Apply difficulty-aware max_tokens + native cered thinking_budget (only when thinking is already enabled)."""
        if (
            os.environ.get("FUSEN_ADAPTIVE_TOKEN_BUDGET", "1") == "0"
            or _hdr_ci(incoming_headers or {}, "x-fusen-adaptive-budget") == "0"
        ):
            return clean_body, {}
        tb = plan.get("token_budget")
        if not isinstance(tb, dict):
            return clean_body, {}
        tier = str(tb.get("tier") or "format_general")
        hard_max = min(CERED_MAX_TOKENS, int(tb.get("hard_max_tokens") or 4096))
        soft_think = int(tb.get("soft_think_budget") or 1536)
        reserve = int(tb.get("answer_reserve") or 512)

        req_max = clean_body.get("max_tokens")
        if isinstance(req_max, bool) or not isinstance(req_max, int):
            req_max = None
        # Never modify tiny canary/probe caps (<256)
        if req_max is not None and req_max < 256:
            return clean_body, {"X-Fusen-Token-Budget-Tier": tier}

        updated = dict(clean_body)
        strict_hdr = _hdr_ci(incoming_headers or {}, "x-fusen-strict-max-tokens") == "1"
        effective_max = req_max
        if not strict_hdr:
            if req_max is None:
                updated["max_tokens"] = hard_max
                effective_max = hard_max
            elif req_max < hard_max and tier in ("competition_math_arch", "tool_agent", "stem_code_edit", "systems_security_deep"):
                updated["max_tokens"] = hard_max
                effective_max = hard_max
        if effective_max is None:
            effective_max = hard_max

        hdrs_out = {
            "X-Fusen-Token-Budget-Tier": tier,
            "X-Fusen-Hard-Max-Tokens": str(effective_max),
        }

        # Wire native cered KV-cache thinking_budget ONLY when caller already enabled thinking
        # and did not specify thinking_budget or logprobs (ApiFit AF-16 safe).
        if (
            api_shape == "openai"
            and plan.get("upstream") == "gpu0_inkling"
            and updated.get("thinking_budget") is None
            and not updated.get("logprobs")
            and not updated.get("tools")
        ):
            ctk = updated.get("chat_template_kwargs")
            ctk_dict = ctk if isinstance(ctk, dict) else {}
            # Structured engineering/algorithmic spec detection
            _STRUCT_MARKERS = ("def task_func", "requirements:", "sample input",
                               "competitive programming", "unified diff")
            _last_user = ""
            for _m in reversed(updated.get("messages") or []):
                if isinstance(_m, dict) and _m.get("role") == "user":
                    _c = _m.get("content")
                    if isinstance(_c, str):
                        _last_user = _c
                    elif isinstance(_c, list):
                        _last_user = str(_c)
                    break
            _is_struct = any(mk in _last_user.lower() for mk in _STRUCT_MARKERS)
            if _is_struct and ctk_dict.get("enable_thinking") is not True and ctk_dict.get("enable_thinking") is not False:
                updated["chat_template_kwargs"] = {**ctk_dict, "enable_thinking": True}
                updated["max_tokens"] = min(6144, max(int(effective_max), 5120))
                updated["thinking_budget"] = 2048
                updated.setdefault("repetition_penalty", 1.05)
                updated.setdefault("separate_reasoning", False)
                hdrs_out["X-Fusen-Thinking-Budget"] = "2048"
            elif isinstance(ctk, dict) and ctk.get("enable_thinking") is True:
                tb_val = min(soft_think, max(128, int(effective_max) - reserve))
                if tb_val > 0:
                    updated["thinking_budget"] = tb_val
                    hdrs_out["X-Fusen-Thinking-Budget"] = str(tb_val)

        with self._lock:
            self.stats["adaptive_budget_applied"] = int(self.stats.get("adaptive_budget_applied", 0)) + 1
        return updated, hdrs_out

    @staticmethod
    def _normalize_empty_oai_content(raw: bytes) -> bytes:
        """If choices[0].message.content is empty/whitespace while reasoning_content is non-empty,
        strip any <think>...</think> wrapper and set content = reasoning_content."""
        try:
            obj = json.loads(raw.decode("utf-8"))
            choices = obj.get("choices")
            if not isinstance(choices, list) or not choices:
                return raw
            msg = choices[0].get("message")
            if not isinstance(msg, dict):
                return raw
            content = str(msg.get("content") or "")
            reasoning = str(msg.get("reasoning_content") or "")
            if content.strip() or not reasoning.strip():
                return raw
            # Strip <think>...</think> wrapper if present
            import re as _re
            clean = _re.sub(r"<think>.*?</think>\s*", "", reasoning, flags=_re.DOTALL | _re.IGNORECASE).strip()
            if not clean:
                clean = reasoning.strip()
            msg["content"] = clean
            return json.dumps(obj, ensure_ascii=False).encode("utf-8")
        except Exception:
            return raw

    def _maybe_graceful_finalize_gpu0(
        self,
        api_shape: str,
        endpoint_suffix: str,
        plan: dict[str, Any],
        clean_body: dict[str, Any],
        trace_hdrs: dict[str, str],
        code: int,
        raw: bytes,
        is_stream: bool,
    ) -> tuple[bool, bytes]:
        """If a non-streaming GPU-0 OpenAI response hit finish_reason=='length', run one bounded
        finalization pass (enable_thinking=False) so callers never receive a truncated/empty answer."""
        if (
            os.environ.get("FUSEN_GRACEFUL_FINALIZE", "1") == "0"
            or api_shape != "openai"
            or is_stream
            or code != 200
            or not raw
        ):
            return False, raw
        req_max = clean_body.get("max_tokens")
        if isinstance(req_max, int) and not isinstance(req_max, bool) and req_max < 256:
            return False, raw
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception:
            return False, raw
        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices:
            return False, raw
        c0 = choices[0] if isinstance(choices[0], dict) else {}
        if c0.get("finish_reason") != "length":
            return False, raw
        msg = c0.get("message") if isinstance(c0.get("message"), dict) else {}
        partial_r = str(msg.get("reasoning_content") or "")
        partial_c = str(msg.get("content") or "")
        partial = (partial_r + "\n" + partial_c).strip() if partial_r else partial_c.strip()
        if not partial:
            return False, raw

        tb = plan.get("token_budget") if isinstance(plan.get("token_budget"), dict) else {}
        fin_max = min(512, max(256, int(tb.get("answer_reserve") or 512)))
        base_msgs = list(clean_body.get("messages") or [])
        fin_msgs = base_msgs + [
            {"role": "assistant", "content": partial[-6000:]},
            {
                "role": "user",
                "content": "You reached the reasoning token budget. Stop thinking and immediately output ONLY the concise final answer.",
            },
        ]
        target_model = resolve_gpu0_target_model(str(clean_body.get("model") or ""))
        fin_body = sanitize_qwen4_payload(
            {
                **clean_body,
                "messages": fin_msgs,
                "max_tokens": fin_max,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            target_model=target_model,
            api_shape="openai",
        )
        fin_body.pop("thinking_budget", None)
        up_hdrs = {**trace_hdrs}
        if self.gpu0_token:
            up_hdrs["Authorization"] = f"Bearer {self.gpu0_token}"
        f_code, _f_ctype, f_raw = self._forward_http(
            f"{self.gpu0_url}{endpoint_suffix}",
            fin_body,
            {},
            up_hdrs,
            timeout_s=60.0,
        )
        if f_code != 200 or not f_raw:
            return False, raw
        try:
            f_obj = json.loads(f_raw.decode("utf-8"))
            f_choices = f_obj.get("choices") or []
            f_msg = (f_choices[0].get("message") or {}) if f_choices else {}
            fin_text = str(f_msg.get("content") or "").strip()
        except Exception:
            return False, raw
        if not fin_text:
            return False, raw

        msg["content"] = fin_text
        c0["message"] = msg
        c0["finish_reason"] = "stop"
        obj["graceful_finalized"] = True
        with self._lock:
            self.stats["graceful_finalizations"] = int(self.stats.get("graceful_finalizations", 0)) + 1
        return True, json.dumps(obj).encode("utf-8")

    def _harvest_verified_tool_dpo(
        self,
        *,
        source: str,
        prompt: str,
        rejected: str,
        chosen: str,
        incoming_headers: dict[str, str] | None,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """Eval-safe self-distillation harvester: logs verified (chosen, rejected) DPO pairs from live
        FormatGuard / SymPy TIR repairs into trainloop-intake while strictly excluding X-Fusen-Eval: 1."""
        if (
            os.environ.get("FUSEN_TOOL_DPO_HARVEST", "1") == "0"
            or _hdr_ci(incoming_headers or {}, "x-fusen-eval") == "1"
            or not prompt
            or not rejected
            or not chosen
            or rejected.strip() == chosen.strip()
        ):
            return False
        try:
            rec = {
                "schema": "axon.tool_self_distill_dpo/1",
                "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "source": source,
                "prompt": prompt[:6000],
                "chosen": chosen[:8000],
                "rejected": rejected[:8000],
                "metadata": metadata or {},
                "wrong_acc": 0,
            }
            self.tool_dpo_path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                with open(self.tool_dpo_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                self.stats["tool_dpo_harvested"] = int(self.stats.get("tool_dpo_harvested", 0)) + 1
            return True
        except Exception:
            return False

    def _maybe_format_guard_gpu0(
        self,
        api_shape: str,
        endpoint_suffix: str,
        prompt: str,
        clean_body: dict[str, Any],
        incoming_headers: dict[str, str],
        trace_hdrs: dict[str, str],
        code: int,
        raw: bytes,
        is_stream: bool,
    ) -> tuple[str, bytes]:
        """Deterministic format-constraint guard for a non-streaming OpenAI JSON response.
        If the assistant draft violates a machine-checkable constraint, attempt lossless
        deterministic repair; if violations remain, fire ONE bounded LLM repair call.
        Returns (status, raw_bytes) where status is 'none'|'deterministic'|'repaired'."""
        if (
            os.environ.get("FUSEN_FORMAT_GUARD", "1") == "0"
            or _hdr_ci(incoming_headers or {}, "x-fusen-format-guard") == "0"
            or api_shape != "openai"
            or is_stream
            or code != 200
            or not raw
            or bool(clean_body.get("tools"))
        ):
            return "none", raw
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception:
            return "none", raw
        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return "none", raw
        msg = choices[0].get("message") if isinstance(choices[0].get("message"), dict) else {}
        content = str(msg.get("content") or "")
        if not content:
            return "none", raw
        try:
            from format_constraint_guard import guard_response as _guard
        except Exception:
            return "none", raw
        try:
            res = _guard(prompt, content)
        except Exception:
            return "none", raw
        if not isinstance(res, dict) or int(res.get("constraints_found") or 0) == 0:
            return "none", raw
        # Deterministic lossless repair first
        det_repairs = res.get("deterministic_repairs") or []
        rem_viols = res.get("remaining_violations") or []
        det_text = str(res.get("text") or content)
        if det_repairs and not rem_viols:
            choices[0]["message"]["content"] = det_text
            obj["format_guard"] = {"status": "deterministic", "repairs": det_repairs}
            with self._lock:
                self.stats["format_guard_repairs"] = int(self.stats.get("format_guard_repairs", 0)) + 1
            self._harvest_verified_tool_dpo(
                source="format_guard_deterministic",
                prompt=prompt,
                rejected=content,
                chosen=det_text,
                incoming_headers=incoming_headers,
                metadata={"repairs": det_repairs},
            )
            return "deterministic", json.dumps(obj).encode("utf-8")
        # Bounded LLM repair call if violations remain and a repair prompt is provided
        repair_prompt = str(res.get("repair_prompt") or "")
        if not repair_prompt or len(rem_viols) == 0:
            return "none", raw
        target_model = resolve_gpu0_target_model(str(clean_body.get("model") or ""))
        repair_body = sanitize_qwen4_payload(
            {
                "model": target_model,
                "messages": [
                    {"role": "system", "content": "You are a precise formatter. Repair the response to satisfy all format constraints. Output ONLY the corrected answer with no preamble."},
                    {"role": "user", "content": repair_prompt},
                ],
                "max_tokens": min(4096, max(1024, len(content) // 2 + 512)),
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            target_model=target_model,
            api_shape="openai",
        )
        up_hdrs = dict(trace_hdrs)
        if self.gpu0_token:
            up_hdrs["Authorization"] = f"Bearer {self.gpu0_token}"
        repaired_text = ""
        try:
            r_code, _r_ct, r_raw = self._forward_http(
                f"{self.gpu0_url}{endpoint_suffix}", repair_body, {}, up_hdrs, timeout_s=60.0
            )
            if r_code == 200 and r_raw:
                r_obj = json.loads(r_raw.decode("utf-8"))
                r_choices = r_obj.get("choices") or []
                r_msg = (r_choices[0].get("message") or {}) if r_choices else {}
                repaired_text = str(r_msg.get("content") or "").strip()
        except Exception:
            repaired_text = ""

        if repaired_text:
            final_viols = len(rem_viols)
            final_ok = False
            try:
                final_guard = _guard(prompt, repaired_text)
                if final_guard.get("deterministic_repairs"):
                    repaired_text = str(final_guard.get("text") or repaired_text)
                final_ok = bool(final_guard.get("ok"))
                final_viols = len(final_guard.get("remaining_violations") or [])
            except Exception:
                pass
            if final_ok or final_viols < len(rem_viols):
                choices[0]["message"]["content"] = repaired_text
                obj["format_guard"] = {"status": "repaired", "ok": final_ok, "remaining_violations": final_viols}
                with self._lock:
                    self.stats["format_guard_repairs"] = int(self.stats.get("format_guard_repairs", 0)) + 1
                if final_ok:
                    self._harvest_verified_tool_dpo(
                        source="format_guard_repaired",
                        prompt=prompt,
                        rejected=content,
                        chosen=repaired_text,
                        incoming_headers=incoming_headers,
                        metadata={"initial_violations": len(rem_viols)},
                    )
                return "repaired", json.dumps(obj).encode("utf-8")

        if det_repairs and det_text != content:
            choices[0]["message"]["content"] = det_text
            obj["format_guard"] = {"status": "deterministic", "repairs": det_repairs, "remaining_violations": len(rem_viols)}
            with self._lock:
                self.stats["format_guard_repairs"] = int(self.stats.get("format_guard_repairs", 0)) + 1
            return "deterministic", json.dumps(obj).encode("utf-8")
        return "none", raw

    def _maybe_python_tir_gpu0(
        self,
        api_shape: str,
        endpoint_suffix: str,
        prompt: str,
        plan: dict[str, Any],
        clean_body: dict[str, Any],
        incoming_headers: dict[str, str],
        trace_hdrs: dict[str, str],
        code: int,
        raw: bytes,
        is_stream: bool,
    ) -> tuple[str, bytes]:
        """Python/SymPy TIR verifier for hard math/competition answers on non-streaming OpenAI responses.
        Generates a verification script, runs it in a sandbox, and reconciles the answer via one bounded
        LLM call if the sandboxed output disagrees. Returns (status, raw_bytes)."""
        if (
            os.environ.get("FUSEN_PYTHON_TIR", "1") == "0"
            or _hdr_ci(incoming_headers or {}, "x-fusen-python-tir") == "0"
            or api_shape != "openai"
            or is_stream
            or code != 200
            or not raw
            or bool(clean_body.get("tools"))
        ):
            return "skipped", raw
        # Skip Python/SymPy TIR on Python function-completion / codegen prompts so it never fires
        # on HumanEval-style `def ...` bodies (e.g. gcd / mean_absolute_deviation) that merely use
        # math docstrings; protects both competition_math and stem_code_edit tiers.
        _pl = prompt.lower()
        if any(
            k in _pl
            for k in (
                "complete the following python",
                "write a python function",
                "sample input",
                "task_func",
                "competitive programming",
                "unified diff",
                "unittest",
            )
        ) or re.search(r"(?m)^\s*def\s+[a-z_][a-z0-9_]*\s*\(", prompt):
            return "skipped", raw
        # Only trigger on hard math / competition_math tier, or explicit header
        tb = plan.get("token_budget") if isinstance(plan.get("token_budget"), dict) else {}
        a7 = plan.get("adaptive_7axis") if isinstance(plan.get("adaptive_7axis"), dict) else {}
        tier = str(tb.get("tier") or a7.get("tier") or plan.get("tier") or "")
        if "competition_math" not in tier and "hard_math" not in tier:
            if not ("stem_code_edit" in tier and not any(k in _pl for k in ("sample input", "task_func", "competitive programming", "unified diff", "unittest"))):
                if _hdr_ci(incoming_headers or {}, "x-fusen-python-tir") != "1":
                    return "skipped", raw
        try:
            from python_sympy_tir import (
                build_tir_codegen_prompt,
                build_tir_reconcile_prompt,
                extract_python_block,
                run_repl_tir_loop,
                run_sandboxed_python,
                should_trigger_python_tir,
                should_trigger_numeric_stem_tir,
            )
            from process_reward_verifier import score_math_tir_stdout
        except Exception:
            return "skipped", raw
        is_competition = "competition_math" in tier or "hard_math" in tier
        if "stem_code_edit" in tier and not is_competition:
            if not should_trigger_numeric_stem_tir(prompt):
                return "skipped", raw
        elif not should_trigger_python_tir(prompt):
            return "skipped", raw
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception:
            return "skipped", raw
        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return "skipped", raw
        msg = choices[0].get("message") if isinstance(choices[0].get("message"), dict) else {}
        initial_content = str(msg.get("content") or msg.get("reasoning_content") or "")
        if not initial_content:
            return "skipped", raw
        target_model = resolve_gpu0_target_model(str(clean_body.get("model") or ""))
        up_hdrs = dict(trace_hdrs)
        if self.gpu0_token:
            up_hdrs["Authorization"] = f"Bearer {self.gpu0_token}"
        # Step A+B: Multi-Turn Stateful Python REPL TIR (up to 3 execution-guided turns,
        # with Turn-2 cross-family recovery on secondary GPU when configured)
        _is_aime = "aime" in prompt.lower()
        init_hint = initial_content[-1500:]
        if _is_aime:
            _nums = re.findall(r"\b\d+\b", initial_content)
            if _nums:
                _last = int(_nums[-1])
                if _last < 0 or _last > 999:
                    init_hint += (
                        "\nWARNING: Initial answer appears outside valid AIME range [0, 999] — "
                        "double-check modular/remainder conditions!"
                    )
        codegen_prompt = build_tir_codegen_prompt(prompt, init_hint)
        # Eliminate confirmation bias / anchoring: the model's own draft answer
        # (init_hint) must not be fed back as a trusted premise. For competition
        # problems, only carry it when it is an explicit self-correction signal;
        # otherwise the repl loop starts cold from the problem statement alone.
        _hint_is_self_correcting = any(
            k in init_hint.lower()
            for k in ("warning:", "typo", "impossible", "contradiction")
        )
        repl_init_hint = init_hint if (not is_competition or _hint_is_self_correcting) else ""

        def _repl_gen(repl_prompt: str, turn: int) -> str:
            use_sec = turn >= 2 and bool(getattr(self, "qwen_tee_url", ""))
            if use_sec:
                g_url, g_model, g_hdrs = self._secondary_chat_target(target_model, up_hdrs)
                g_payload: dict[str, Any] = {
                    "model": g_model,
                    "messages": [{"role": "user", "content": repl_prompt}],
                    "max_tokens": 4096,
                    "stream": False,
                    "temperature": 0.2,
                    "separate_reasoning": False,
                }
                g_timeout = 55.0
            else:
                g_url, g_model, g_hdrs = self.gpu0_url, target_model, up_hdrs
                g_payload = {
                    "model": g_model,
                    "messages": [{"role": "user", "content": repl_prompt}],
                    "max_tokens": 6144 if is_competition else 4096,
                    "stream": False,
                    "temperature": 0.0 if turn == 0 else 0.15,
                    "thinking_budget": (2560 if is_competition else 1536) if turn == 0 else 2048,
                    "separate_reasoning": False,
                    "chat_template_kwargs": {"enable_thinking": True},
                }
                g_timeout = 65.0
            req_body = sanitize_qwen4_payload(g_payload, target_model=g_model, api_shape="openai")
            try:
                g_code, _g_ct, g_raw = self._forward_http(
                    f"{g_url}{endpoint_suffix}", req_body, {}, g_hdrs, timeout_s=g_timeout
                )
                if g_code == 200 and g_raw:
                    g_obj = json.loads(g_raw.decode("utf-8"))
                    g_choices = g_obj.get("choices") or []
                    _g_msg = (g_choices[0].get("message") or {}) if g_choices else {}
                    return str(_g_msg.get("content") or _g_msg.get("reasoning_content") or "")
            except Exception:
                pass
            return ""

        repl_res = run_repl_tir_loop(
            prompt,
            repl_init_hint,
            _repl_gen,
            max_turns=3,
            is_aime=_is_aime,
            timeout_s=12.0 if is_competition else 8.0,
            prm_scorer=score_math_tir_stdout,
        )
        if not repl_res.get("ok") or not str(repl_res.get("stdout") or "").strip():
            return "skipped", raw
        py_code = str(repl_res.get("code") or "")
        stdout = str(repl_res.get("stdout") or "").strip()
        repl_turns = int(repl_res.get("turns_used") or 1)
        prm: dict[str, Any] = {
            "ok": True,
            "prm_verified": bool(repl_res.get("prm_verified")),
            "answer": str(repl_res.get("answer") or ""),
            "prm_score": 1.0 if repl_res.get("prm_verified") else 0.7,
        }
        # Dual-Script Cross-Family Math Auditor (Wave-5B)
        if is_competition and prm.get("ok") and getattr(self, "qwen_tee_url", ""):
            try:
                sec_url, sec_model, sec_hdrs = self._secondary_chat_target(target_model, up_hdrs)
                sec_body = sanitize_qwen4_payload(
                    {
                        "model": sec_model,
                        "messages": [{"role": "user", "content": build_tir_codegen_prompt(prompt, "")}],
                        "max_tokens": 3072,
                        "stream": False,
                        "temperature": 0.0,
                        "separate_reasoning": False,
                    },
                    target_model=sec_model,
                    api_shape="openai",
                )
                s_c, _s_ct, s_raw = self._forward_http(
                    f"{sec_url}{endpoint_suffix}", sec_body, {}, sec_hdrs, timeout_s=55.0
                )
                sec_text = ""
                if s_c == 200 and s_raw:
                    s_obj = json.loads(s_raw.decode("utf-8"))
                    s_choices = s_obj.get("choices") or []
                    _sm = (s_choices[0].get("message") or {}) if s_choices else {}
                    sec_text = str(_sm.get("content") or _sm.get("reasoning_content") or "")
                sec_py = extract_python_block(sec_text)
                if sec_py:
                    sec_sb = run_sandboxed_python(sec_py, timeout_s=12.0)
                    if sec_sb.get("ok") and str(sec_sb.get("stdout") or "").strip():
                        sec_stdout = str(sec_sb.get("stdout") or "").strip()
                        sec_prm = score_math_tir_stdout(sec_stdout, is_aime=_is_aime)
                        if sec_prm.get("ok"):
                            if sec_prm.get("answer") and sec_prm.get("answer") == prm.get("answer"):
                                prm["prm_verified"] = True
                            elif sec_prm.get("answer") or prm.get("answer"):
                                # Scripts disagree — run thinking-enabled auditor
                                aud_prompt = (
                                    f"Problem:\n{prompt[:2500]}\n\n"
                                    f"Script A output:\n```python\n{py_code[:2200]}\n```\n\n"
                                    f"Script A result:\n{stdout[:300]}\n\n"
                                    f"Script B output:\n```python\n{sec_py[:2200]}\n```\n\n"
                                    f"Script B result:\n{sec_stdout[:300]}\n\n"
                                    "The two scripts disagree. Identify the exact mathematical, sign, or counting flaw "
                                    "in the wrong script and output ONE clean, self-asserted Python verification script "
                                    "(use assert + print(\"CHECK_PASSED\") + final answer) in a ```python ... ``` block."
                                )
                                aud_body = sanitize_qwen4_payload(
                                    {
                                        "model": target_model,
                                        "messages": [{"role": "user", "content": aud_prompt}],
                                        "max_tokens": 6144,
                                        "stream": False,
                                        "temperature": 0.0,
                                        "thinking_budget": 2560,
                                        "separate_reasoning": False,
                                        "chat_template_kwargs": {"enable_thinking": True},
                                    },
                                    target_model=target_model,
                                    api_shape="openai",
                                )
                                a_c, _a_ct, a_raw = self._forward_http(
                                    f"{self.gpu0_url}{endpoint_suffix}", aud_body, {}, up_hdrs, timeout_s=75.0
                                )
                                aud_text = ""
                                if a_c == 200 and a_raw:
                                    a_obj = json.loads(a_raw.decode("utf-8"))
                                    a_choices = a_obj.get("choices") or []
                                    _am = (a_choices[0].get("message") or {}) if a_choices else {}
                                    aud_text = str(_am.get("content") or _am.get("reasoning_content") or "")
                                aud_py = extract_python_block(aud_text)
                                if aud_py:
                                    aud_sb = run_sandboxed_python(aud_py, timeout_s=12.0)
                                    if aud_sb.get("ok") and str(aud_sb.get("stdout") or "").strip():
                                        aud_stdout = str(aud_sb.get("stdout") or "").strip()
                                        aud_prm = score_math_tir_stdout(aud_stdout, is_aime=_is_aime)
                                        if aud_prm.get("ok"):
                                            _orig_a = str(prm.get("answer") or "")
                                            _aa = str(aud_prm.get("answer") or "")
                                            _sa = str(sec_prm.get("answer") or "")
                                            # Only let the auditor overwrite the primary verdict when
                                            # it independently passes PRM, agrees with a sanctioned
                                            # script, or the primary was unverified to begin with.
                                            if bool(aud_prm.get("prm_verified")) or (_aa and _aa in (_orig_a, _sa)) or not bool(prm.get("prm_verified")):
                                                py_code = aud_py
                                                stdout = aud_stdout
                                                prm = aud_prm
                                            if (_aa and _aa in (_orig_a, _sa)) or aud_prm.get("prm_verified"):
                                                prm["prm_verified"] = True
            except Exception:
                pass
        if not prm.get("ok"):
            return "skipped", raw
        with self._lock:
            self.stats["python_tir_verifications"] = int(self.stats.get("python_tir_verifications", 0)) + 1
        # Step C: reconcile via bounded LLM call
        rec_prompt = build_tir_reconcile_prompt(prompt, initial_content[-2000:], py_code, stdout)
        rec_body = sanitize_qwen4_payload(
            {
                "model": target_model,
                "messages": [{"role": "user", "content": rec_prompt}],
                "max_tokens": 512,
                "stream": False,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            target_model=target_model,
            api_shape="openai",
        )
        try:
            r_code, _r_ct, r_raw = self._forward_http(
                f"{self.gpu0_url}{endpoint_suffix}", rec_body, {}, up_hdrs, timeout_s=45.0
            )
        except Exception:
            return "skipped", raw
        if r_code != 200 or not r_raw:
            return "skipped", raw
        try:
            r_obj = json.loads(r_raw.decode("utf-8"))
            r_choices = r_obj.get("choices") or []
            reconciled = str((r_choices[0].get("message") or {}).get("content") or (r_choices[0].get("message") or {}).get("reasoning_content") or "").strip() if r_choices else ""
        except Exception:
            return "skipped", raw
        if not reconciled:
            return "skipped", raw
        # Canonical answer changed?
        old_canon = str(initial_content).strip().lower()
        new_canon = reconciled.strip().lower()
        # Deterministic Verifier Precedence: only run unverified text-only tie-breakers when
        # the sandboxed script did NOT pass explicit PRM self-check assertions (`CHECK_PASSED`).
        if old_canon != new_canon and is_competition and not bool(prm.get("prm_verified")):
            # Second diverse solve + consensus winner selection
            try:
                from adaptive_compute_policy import select_best_candidate
                cand_a = {"ok": True, "text": initial_content, "temperature": 0.0, "latency_ms": 0}
                cand_b = {"ok": True, "text": reconciled, "temperature": 0.6, "latency_ms": 0}
                _cands = [cand_a, cand_b]
                # Run 1 diverse second solve
                second_prompt = prompt + "\nSolve this step-by-step, then state FINAL_ANSWER."
                second_body = sanitize_qwen4_payload(
                    {
                        "model": target_model,
                        "messages": [{"role": "user", "content": second_prompt}],
                        "max_tokens": 8192,
                        "stream": False,
                        "temperature": 0.6,
                    },
                    target_model=target_model,
                    api_shape="openai",
                )
                try:
                    s_code, _s_ct, s_raw = self._forward_http(
                        f"{self.gpu0_url}{endpoint_suffix}", second_body, {}, up_hdrs, timeout_s=60.0
                    )
                    if s_code == 200 and s_raw:
                        s_obj = json.loads(s_raw.decode("utf-8"))
                        s_choices = s_obj.get("choices") or []
                        _s_msg = (s_choices[0].get("message") or {}) if s_choices else {}
                        s_text = str(_s_msg.get("content") or _s_msg.get("reasoning_content") or "")
                        if s_text.strip():
                            cand_c = {"ok": True, "text": s_text, "temperature": 0.6, "latency_ms": 0}
                            _cands.append(cand_c)
                except Exception:
                    pass
                verified_answer = str(prm.get("answer") or "").strip() or (stdout.splitlines()[-1] if stdout.splitlines() else "")
                sel = select_best_candidate(_cands, verified_answer=verified_answer or None)
                winner_text = str(sel.get("winner", {}).get("text") or reconciled)
                if winner_text.strip():
                    reconciled = winner_text.strip()
                    new_canon = reconciled.strip().lower()
                # 3rd diverse solve if cand_c disagrees with reconciled
                if len(_cands) >= 3 and str(_cands[2].get("text", "")).strip().lower() != new_canon:
                    third_body = sanitize_qwen4_payload(
                        {
                            "model": target_model,
                            "messages": [{"role": "user", "content": second_prompt}],
                            "max_tokens": 8192,
                            "stream": False,
                            "temperature": 0.7,
                            "thinking_budget": 2560,
                            "chat_template_kwargs": {"enable_thinking": True},
                        },
                        target_model=target_model,
                        api_shape="openai",
                    )
                    try:
                        t_code, _t_ct, t_raw = self._forward_http(
                            f"{self.gpu0_url}{endpoint_suffix}", third_body, {}, up_hdrs, timeout_s=60.0
                        )
                        if t_code == 200 and t_raw:
                            t_obj = json.loads(t_raw.decode("utf-8"))
                            t_choices = t_obj.get("choices") or []
                            _t_msg = (t_choices[0].get("message") or {}) if t_choices else {}
                            t_text = str(_t_msg.get("content") or _t_msg.get("reasoning_content") or "")
                            if t_text.strip():
                                _cands.append({"ok": True, "text": t_text, "temperature": 0.7, "latency_ms": 0})
                                sel = select_best_candidate(_cands, verified_answer=verified_answer or None)
                                winner_text = str(sel.get("winner", {}).get("text") or reconciled)
                                if winner_text.strip():
                                    reconciled = winner_text.strip()
                                    new_canon = reconciled.strip().lower()
                    except Exception:
                        pass
            except Exception:
                pass
        if old_canon != new_canon:
            with self._lock:
                self.stats["python_tir_corrections"] = int(self.stats.get("python_tir_corrections", 0)) + 1
            self._harvest_verified_tool_dpo(
                source="python_sympy_tir",
                prompt=prompt,
                rejected=initial_content,
                chosen=reconciled,
                incoming_headers=incoming_headers,
                metadata={"stdout": stdout[:256]},
            )
        choices[0]["message"]["content"] = reconciled
        obj["python_tir"] = {
            "verified": True,
            "stdout": stdout[:512],
            "prm_verified": bool(prm.get("prm_verified")),
            "repl_turns": repl_turns,
        }
        return "verified", json.dumps(obj).encode("utf-8")

    def _secondary_chat_target(
        self, fallback_model: str, base_hdrs: dict[str, str]
    ) -> tuple[str, str, dict[str, str]]:
        """Return (base_url, model_name, headers) for cross-family secondary GPU inference when configured."""
        if getattr(self, "qwen_tee_url", ""):
            return self.qwen_tee_url, "Qwen3.8-Flash-Next", {}
        return self.gpu0_url, fallback_model, dict(base_hdrs)

    def _maybe_code_sandbox_tir_gpu0(
        self,
        api_shape: str,
        endpoint_suffix: str,
        prompt: str,
        clean_body: dict[str, Any],
        incoming_headers: dict[str, str] | None,
        trace_hdrs: dict[str, str],
        code: int,
        raw: bytes,
        is_stream: bool,
    ) -> tuple[str, bytes]:
        """Deterministic code-sandbox TIR: extract Python, verify, optionally repair."""
        if (
            os.environ.get("FUSEN_CODE_SANDBOX_TIR", "1") == "0"
            or _hdr_ci(incoming_headers or {}, "x-fusen-code-sandbox-tir") == "0"
            or api_shape != "openai"
            or is_stream
            or code != 200
            or not raw
            or bool(clean_body.get("tools"))
        ):
            return "skipped", raw
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception:
            return "skipped", raw
        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return "skipped", raw
        msg = choices[0].get("message") if isinstance(choices[0].get("message"), dict) else {}
        if msg.get("tool_calls"):
            return "skipped", raw
        initial_content = str(msg.get("content") or msg.get("reasoning_content") or "")
        if not initial_content:
            return "skipped", raw
        try:
            from code_sandbox_tir import (
                build_code_branch_prompts,
                build_code_repair_prompt,
                build_library_selftest_prompt,
                extract_python_code_block,
                run_library_selftest,
                should_trigger_code_sandbox_tir,
                verify_python_candidate,
            )
        except Exception:
            return "skipped", raw
        if not should_trigger_code_sandbox_tir(prompt, initial_content):
            return "skipped", raw
        py_code = extract_python_code_block(initial_content)
        if not py_code:
            return "skipped", raw
        v = verify_python_candidate(py_code, prompt, timeout_s=4.0)
        # Spec-contract scoring
        repaired_by_contract = False
        best_repaired_code = ""
        try:
            from process_reward_verifier import (
                build_contract_prm_repair_prompt,
                extract_spec_contract,
                score_code_against_contract,
            )
            contract = extract_spec_contract(prompt)
            sc = score_code_against_contract(py_code, contract)
        except Exception:
            contract = {}
            sc = {"ok": True, "total_checks": 0, "violations": [], "prm_score": 1.0}
        if sc.get("total_checks", 0) > 0 and not sc.get("ok") and v.get("ok"):
            target_model = resolve_gpu0_target_model(str(clean_body.get("model") or ""))
            up_hdrs = dict(trace_hdrs)
            if self.gpu0_token:
                up_hdrs["Authorization"] = f"Bearer {self.gpu0_token}"
            try:
                rp = build_contract_prm_repair_prompt(prompt, py_code, sc.get("violations") or [])
                r_body = sanitize_qwen4_payload(
                    {
                        "model": target_model,
                        "messages": [{"role": "user", "content": rp}],
                        "max_tokens": 5120,
                        "stream": False,
                        "temperature": 0.2,
                        "thinking_budget": 2048,
                        "chat_template_kwargs": {"enable_thinking": True},
                    },
                    target_model=target_model,
                    api_shape="openai",
                )
                rc, _rct, rr = self._forward_http(
                    f"{self.gpu0_url}{endpoint_suffix}", r_body, {}, up_hdrs, timeout_s=75.0
                )
                if rc == 200 and rr:
                    r_obj = json.loads(rr.decode("utf-8"))
                    r_choices = r_obj.get("choices") or []
                    _rc_msg = (r_choices[0].get("message") or {}) if r_choices else {}
                    rep_text = str(_rc_msg.get("content") or _rc_msg.get("reasoning_content") or "").strip()
                    from code_sandbox_tir import extract_python_code_block
                    new_code = extract_python_code_block(rep_text)
                    if new_code:
                        v_new = verify_python_candidate(new_code, prompt, timeout_s=4.0)
                        if v_new.get("ok"):
                            new_sc = score_code_against_contract(new_code, contract)
                            if new_sc.get("prm_score", 0.0) > sc.get("prm_score", 0.0):
                                py_code = new_code
                                sc = new_sc
                                initial_content = rep_text
                                choices[0]["message"]["content"] = rep_text
                                repaired_by_contract = True
                                best_repaired_code = new_code
                                v = v_new
            except Exception:
                pass
        # Spec-Adversarial Code Critic PRM for library engineering functions
        if v.get("ok") and v.get("stage") == "import_smoke":
            try:
                target_model = resolve_gpu0_target_model(str(clean_body.get("model") or ""))
                up_hdrs = dict(trace_hdrs)
                if self.gpu0_token:
                    up_hdrs["Authorization"] = f"Bearer {self.gpu0_token}"
                if getattr(self, "qwen_tee_url", ""):
                    # Independent Dual-Family Implementation + Spec-Diff Synthesis
                    from process_reward_verifier import build_dual_impl_spec_synthesis_prompt
                    sec_url, sec_model, sec_hdrs = self._secondary_chat_target(target_model, up_hdrs)
                    sec_body = sanitize_qwen4_payload(
                        {
                            "model": sec_model,
                            "messages": [{"role": "user", "content": prompt[:3500]}],
                            "max_tokens": 3072,
                            "stream": False,
                            "temperature": 0.1,
                            "separate_reasoning": False,
                        },
                        target_model=sec_model,
                        api_shape="openai",
                    )
                    s_c, _s_ct, s_raw = self._forward_http(
                        f"{sec_url}{endpoint_suffix}", sec_body, {}, sec_hdrs, timeout_s=50.0
                    )
                    sec_text = ""
                    if s_c == 200 and s_raw:
                        s_obj = json.loads(s_raw.decode("utf-8"))
                        s_choices = s_obj.get("choices") or []
                        _sm = (s_choices[0].get("message") or {}) if s_choices else {}
                        sec_text = str(_sm.get("content") or _sm.get("reasoning_content") or "").strip()
                    sec_code = extract_python_code_block(sec_text) if sec_text else ""
                    if sec_code:
                        syn_prompt = build_dual_impl_spec_synthesis_prompt(
                            prompt, py_code, sec_code, sc.get("violations") or []
                        )
                        syn_body = sanitize_qwen4_payload(
                            {
                                "model": target_model,
                                "messages": [{"role": "user", "content": syn_prompt}],
                                "max_tokens": 4096,
                                "stream": False,
                                "temperature": 0.1,
                                "separate_reasoning": False,
                                "thinking_budget": 1536,
                                "chat_template_kwargs": {"enable_thinking": True},
                            },
                            target_model=target_model,
                            api_shape="openai",
                        )
                        sy_c, _sy_ct, sy_raw = self._forward_http(
                            f"{self.gpu0_url}{endpoint_suffix}", syn_body, {}, up_hdrs, timeout_s=55.0
                        )
                        syn_text = ""
                        if sy_c == 200 and sy_raw:
                            sy_obj = json.loads(sy_raw.decode("utf-8"))
                            sy_choices = sy_obj.get("choices") or []
                            _sym = (sy_choices[0].get("message") or {}) if sy_choices else {}
                            syn_text = str(_sym.get("content") or _sym.get("reasoning_content") or "").strip()
                        syn_code = extract_python_code_block(syn_text) if syn_text else ""
                        if syn_code:
                            cv_s = verify_python_candidate(syn_code, prompt, timeout_s=4.0)
                            csc = score_code_against_contract(syn_code, contract)
                            if cv_s.get("ok") and csc.get("prm_score", 0.0) >= sc.get("prm_score", 0.0):
                                py_code = syn_code
                                sc = csc
                                v = cv_s
                                repaired_by_contract = True
                                best_repaired_code = syn_code
                else:
                    # Single-candidate spec-adversarial critic
                    from process_reward_verifier import build_spec_adversarial_critic_prompt
                    crit_prompt = build_spec_adversarial_critic_prompt(prompt, py_code)
                    crit_url, crit_model, crit_hdrs = self._secondary_chat_target(target_model, up_hdrs)
                    crit_payload: dict[str, Any] = {
                        "model": crit_model,
                        "messages": [{"role": "user", "content": crit_prompt}],
                        "max_tokens": 4096,
                        "stream": False,
                        "temperature": 0.1,
                        "separate_reasoning": False,
                    }
                    if crit_url == self.gpu0_url:
                        crit_payload["thinking_budget"] = 1536
                        crit_payload["chat_template_kwargs"] = {"enable_thinking": True}
                    crit_body = sanitize_qwen4_payload(
                        crit_payload,
                        target_model=crit_model,
                        api_shape="openai",
                    )
                    cc, _cct, cr = self._forward_http(
                        f"{crit_url}{endpoint_suffix}", crit_body, {}, crit_hdrs, timeout_s=55.0
                    )
                    if cc == 200 and cr:
                        c_obj = json.loads(cr.decode("utf-8"))
                        c_choices = c_obj.get("choices") or []
                        _cm = (c_choices[0].get("message") or {}) if c_choices else {}
                        crit_text = str(_cm.get("content") or _cm.get("reasoning_content") or "").strip()
                        if crit_text and "AUDIT_PASSED" not in crit_text.upper():
                            crit_code = extract_python_code_block(crit_text)
                            if crit_code:
                                cv_c = verify_python_candidate(crit_code, prompt, timeout_s=4.0)
                                if cv_c.get("ok"):
                                    csc = score_code_against_contract(crit_code, contract)
                                    if csc.get("prm_score", 0.0) >= sc.get("prm_score", 0.0):
                                        py_code = crit_code
                                        sc = csc
                                        v = cv_c
                                        repaired_by_contract = True
                                        best_repaired_code = crit_code
            except Exception:
                pass
        lib_test_code = ""
        if v.get("ok") and v.get("stage") == "import_smoke":
            # Non-stdin library function: Clause-to-Adversarial-Test Boundary-Value PRM
            try:
                target_model = resolve_gpu0_target_model(str(clean_body.get("model") or ""))
                up_hdrs = dict(trace_hdrs)
                if self.gpu0_token:
                    up_hdrs["Authorization"] = f"Bearer {self.gpu0_token}"
                clauses: list[dict[str, str]] = []
                try:
                    from process_reward_verifier import (
                        build_clause_adversarial_test_prompt,
                        extract_behavioral_clauses,
                    )
                    clauses = extract_behavioral_clauses(prompt)
                except Exception:
                    clauses = []
                st_prompt = (
                    build_clause_adversarial_test_prompt(prompt, "", clauses)
                    if clauses
                    else build_library_selftest_prompt(prompt, py_code)
                )
                st_body = sanitize_qwen4_payload(
                    {
                        "model": target_model,
                        "messages": [{"role": "user", "content": st_prompt}],
                        "max_tokens": 3072,
                        "stream": False,
                        "temperature": 0.1,
                        "thinking_budget": 1280,
                        "separate_reasoning": False,
                        "chat_template_kwargs": {"enable_thinking": True},
                    },
                    target_model=target_model,
                    api_shape="openai",
                )
                st_code, _st_ct, st_raw = self._forward_http(
                    f"{self.gpu0_url}{endpoint_suffix}", st_body, {}, up_hdrs, timeout_s=50.0
                )
                if st_code == 200 and st_raw:
                    st_obj = json.loads(st_raw.decode("utf-8"))
                    st_choices = st_obj.get("choices") or []
                    _st_msg = (st_choices[0].get("message") or {}) if st_choices else {}
                    st_text = str(_st_msg.get("content") or _st_msg.get("reasoning_content") or "")
                    test_code = extract_python_code_block(st_text) if st_text else ""
                    if test_code:
                        st = run_library_selftest(py_code, test_code, timeout_s=5.0)
                        if not st.get("ok"):
                            err_s = str(st.get("error") or "")
                            # Do NOT let a broken *test* script (authoring bug) flip an otherwise
                            # passing implementation to failing. Only treat genuine test failures
                            # (assertions / explicit FAIL: markers) as a real regression.
                            _is_authoring_bug = (
                                ("SyntaxError:" in err_s)
                                or ("IndentationError:" in err_s)
                                or ("ModuleNotFoundError:" in err_s)
                            ) and ("AssertionError" not in err_s) and ("FAIL:" not in err_s)
                            if _is_authoring_bug:
                                pass
                            else:
                                lib_test_code = test_code
                                v = {"ok": False, "stage": "library_selftest", "error": st.get("error", ""), "samples_passed": 0}
            except Exception:
                pass
        if v.get("ok"):
            choices[0]["message"]["content"] = "```python\n" + py_code + "\n```"
            with self._lock:
                self.stats["code_sandbox_verifications"] = int(self.stats.get("code_sandbox_verifications", 0)) + 1
                if repaired_by_contract:
                    self.stats["code_sandbox_repairs"] = int(self.stats.get("code_sandbox_repairs", 0)) + 1
            obj["code_sandbox_tir"] = {"verified": True, "stage": v.get("stage"), "samples_passed": v.get("samples_passed", 0), "repaired": repaired_by_contract}
            return ("repaired" if repaired_by_contract else "verified"), json.dumps(obj).encode("utf-8")
        # Parallel thinking-enabled Oracle Branch Search on failure
        target_model = resolve_gpu0_target_model(str(clean_body.get("model") or ""))
        up_hdrs = dict(trace_hdrs)
        if self.gpu0_token:
            up_hdrs["Authorization"] = f"Bearer {self.gpu0_token}"
        try:
            from brain_cognition_core import run_oracle_branch_search
            branches = build_code_branch_prompts(prompt, py_code, str(v.get("error") or ""))
            branch_prompt_map = {str(b.get("strategy") or ""): str(b.get("prompt") or "") for b in branches}

            def _gen_fn(_orig_prompt: str, strategy: str) -> str:
                br_prompt = branch_prompt_map.get(strategy) or build_code_repair_prompt(prompt, py_code, str(v.get("error") or ""))
                use_secondary = "cross_family" in strategy
                br_url, br_model, br_hdrs = (
                    self._secondary_chat_target(target_model, up_hdrs)
                    if use_secondary
                    else (self.gpu0_url, target_model, up_hdrs)
                )
                br_payload: dict[str, Any] = {
                    "model": br_model,
                    "messages": [{"role": "user", "content": br_prompt}],
                    "max_tokens": 6144,
                    "stream": False,
                    "temperature": 0.2 if "debug" in strategy else (0.5 if "redesign" in strategy else (0.4 if use_secondary else 0.2)),
                    "separate_reasoning": False,
                }
                if not use_secondary or br_url == self.gpu0_url:
                    br_payload["thinking_budget"] = 2560
                    br_payload["chat_template_kwargs"] = {"enable_thinking": True}
                br_body = sanitize_qwen4_payload(
                    br_payload,
                    target_model=br_model,
                    api_shape="openai",
                )
                try:
                    b_code, _b_ct, b_raw = self._forward_http(
                        f"{br_url}{endpoint_suffix}", br_body, {}, br_hdrs, timeout_s=65.0
                    )
                    if b_code == 200 and b_raw:
                        b_obj = json.loads(b_raw.decode("utf-8"))
                        b_choices = b_obj.get("choices") or []
                        _b_msg = (b_choices[0].get("message") or {}) if b_choices else {}
                        return str(_b_msg.get("content") or _b_msg.get("reasoning_content") or "")
                except Exception:
                    pass
                return ""

            def _oracle_fn(cand_text: str) -> dict[str, Any]:
                cand_code = extract_python_code_block(cand_text) if cand_text else ""
                if not cand_code:
                    return {"ok": False, "score": 0.0, "error": "no code block"}
                cv = verify_python_candidate(cand_code, prompt, timeout_s=4.0)
                if not cv.get("ok"):
                    return {"ok": False, "score": 0.0, "error": str(cv.get("error") or "")}
                if lib_test_code:
                    lst = run_library_selftest(cand_code, lib_test_code, timeout_s=4.0)
                    if not lst.get("ok"):
                        return {"ok": False, "score": 0.2, "error": str(lst.get("error") or "")}
                if cv.get("stage") == "import_smoke" and (contract.get("total_checks", 0) or sc.get("total_checks", 0) > 0):
                    c_sc = score_code_against_contract(cand_code, contract)
                    if not c_sc.get("ok"):
                        return {"ok": False, "score": 0.3, "error": "; ".join(c_sc["violations"][:3])}
                return {"ok": True, "score": 1.0, "error": ""}

            bs_res = run_oracle_branch_search(prompt, branches, _gen_fn, _oracle_fn)
            win = bs_res.get("winner") if isinstance(bs_res.get("winner"), dict) else {}
            if win.get("ok") and str(win.get("text") or "").strip():
                win_text = str(win.get("text") or "").strip()
                win_code = extract_python_code_block(win_text)
                clean_win = ("```python\n" + win_code + "\n```") if win_code else win_text
                choices[0]["message"]["content"] = clean_win
                with self._lock:
                    self.stats["code_sandbox_verifications"] = int(self.stats.get("code_sandbox_verifications", 0)) + 1
                    self.stats["code_sandbox_repairs"] = int(self.stats.get("code_sandbox_repairs", 0)) + 1
                    self.stats["code_branch_wins"] = int(self.stats.get("code_branch_wins", 0)) + 1
                self._harvest_verified_tool_dpo(
                    source="code_branch_search",
                    prompt=prompt,
                    rejected=initial_content,
                    chosen=win_text,
                    incoming_headers=incoming_headers,
                    metadata={"branch_id": win.get("branch_id", ""), "strategy": win.get("strategy", "")},
                )
                obj["code_sandbox_tir"] = {
                    "verified": True,
                    "repaired": True,
                    "branch_search": True,
                    "branch_id": win.get("branch_id", ""),
                }
                return "repaired", json.dumps(obj).encode("utf-8")
        except Exception:
            pass
        cur_code = py_code
        fixed_text = ""
        for turn, temp in enumerate((0.2,)):
            repair_prompt = build_code_repair_prompt(prompt, cur_code, str(v.get("error") or ""))
            repair_body = sanitize_qwen4_payload(
                {
                    "model": target_model,
                    "messages": [{"role": "user", "content": repair_prompt}],
                    "max_tokens": 6144,
                    "stream": False,
                    "temperature": temp,
                    "thinking_budget": 2560,
                    "chat_template_kwargs": {"enable_thinking": True},
                },
                target_model=target_model,
                api_shape="openai",
            )
            try:
                r_code, _r_ct, r_raw = self._forward_http(
                    f"{self.gpu0_url}{endpoint_suffix}", repair_body, {}, up_hdrs, timeout_s=75.0
                )
            except Exception:
                break
            if r_code != 200 or not r_raw:
                break
            try:
                r_obj = json.loads(r_raw.decode("utf-8"))
                r_choices = r_obj.get("choices") or []
                _r_msg = (r_choices[0].get("message") or {}) if r_choices else {}
                fixed_text = str(_r_msg.get("content") or _r_msg.get("reasoning_content") or "").strip()
            except Exception:
                break
            if not fixed_text:
                break
            new_code = extract_python_code_block(fixed_text)
            if not new_code:
                break
            cur_code = new_code
            v = verify_python_candidate(cur_code, prompt, timeout_s=4.0)
            if v.get("ok") and (not lib_test_code or run_library_selftest(cur_code, lib_test_code, timeout_s=4.0).get("ok")):
                choices[0]["message"]["content"] = "```python\n" + cur_code + "\n```"
                with self._lock:
                    self.stats["code_sandbox_verifications"] = int(self.stats.get("code_sandbox_verifications", 0)) + 1
                    self.stats["code_sandbox_repairs"] = int(self.stats.get("code_sandbox_repairs", 0)) + 1
                self._harvest_verified_tool_dpo(
                    source="code_sandbox_tir",
                    prompt=prompt,
                    rejected=initial_content,
                    chosen=fixed_text,
                    incoming_headers=incoming_headers,
                    metadata={"stage": v.get("stage")},
                )
                obj["code_sandbox_tir"] = {"verified": True, "repaired": True, "stage": v.get("stage"), "samples_passed": v.get("samples_passed", 0)}
                return "repaired", json.dumps(obj).encode("utf-8")
        # Stage-2 differential brute-force repair (2-turn)
        try:
            if "sample" in str(v.get("stage") or ""):
                from code_sandbox_tir import build_differential_bruteforce_prompt
                for _bf_turn, _bf_temp in enumerate((0.35, 0.55)):
                    bf_prompt = build_differential_bruteforce_prompt(prompt, cur_code, str(v.get("error") or ""))
                    bf_body = sanitize_qwen4_payload(
                        {
                            "model": target_model,
                            "messages": [{"role": "user", "content": bf_prompt}],
                            "max_tokens": 7168,
                            "stream": False,
                            "temperature": _bf_temp,
                            "thinking_budget": 3584,
                            "chat_template_kwargs": {"enable_thinking": True},
                        },
                        target_model=target_model,
                        api_shape="openai",
                    )
                    bf_c, _bf_ct, bf_raw = self._forward_http(
                        f"{self.gpu0_url}{endpoint_suffix}", bf_body, {}, up_hdrs, timeout_s=90.0
                    )
                    if bf_c != 200 or not bf_raw:
                        break
                    bf_obj = json.loads(bf_raw.decode("utf-8"))
                    bf_choices = bf_obj.get("choices") or []
                    _bf_msg = (bf_choices[0].get("message") or {}) if bf_choices else {}
                    bf_text = str(_bf_msg.get("content") or _bf_msg.get("reasoning_content") or "").strip()
                    new_code = extract_python_code_block(bf_text)
                    if not new_code:
                        break
                    v_bf = verify_python_candidate(new_code, prompt, timeout_s=4.0)
                    if v_bf.get("ok"):
                        choices[0]["message"]["content"] = "```python\n" + new_code + "\n```"
                        with self._lock:
                            self.stats["code_sandbox_verifications"] = int(self.stats.get("code_sandbox_verifications", 0)) + 1
                            self.stats["code_sandbox_repairs"] = int(self.stats.get("code_sandbox_repairs", 0)) + 1
                        obj["code_sandbox_tir"] = {"verified": True, "repaired": True, "diff_bruteforce": True, "turn": _bf_turn}
                        return "repaired", json.dumps(obj).encode("utf-8")
                    cur_code = new_code
                    v = v_bf
                # Cross-family Stage-2 differential brute-force fallback on secondary GPU
                if getattr(self, "qwen_tee_url", ""):
                    bf_prompt = build_differential_bruteforce_prompt(prompt, cur_code, str(v.get("error") or ""))
                    sec_url, sec_model, sec_hdrs = self._secondary_chat_target(target_model, up_hdrs)
                    sec_body = sanitize_qwen4_payload(
                        {
                            "model": sec_model,
                            "messages": [{"role": "user", "content": bf_prompt}],
                            "max_tokens": 6144,
                            "stream": False,
                            "temperature": 0.4,
                            "separate_reasoning": False,
                        },
                        target_model=sec_model,
                        api_shape="openai",
                    )
                    s_c, _s_ct, s_raw = self._forward_http(
                        f"{sec_url}{endpoint_suffix}", sec_body, {}, sec_hdrs, timeout_s=65.0
                    )
                    if s_c == 200 and s_raw:
                        s_obj = json.loads(s_raw.decode("utf-8"))
                        s_choices = s_obj.get("choices") or []
                        _sm = (s_choices[0].get("message") or {}) if s_choices else {}
                        s_text = str(_sm.get("content") or _sm.get("reasoning_content") or "").strip()
                        s_code = extract_python_code_block(s_text)
                        if s_code and verify_python_candidate(s_code, prompt, timeout_s=4.0).get("ok"):
                            choices[0]["message"]["content"] = "```python\n" + s_code + "\n```"
                            with self._lock:
                                self.stats["code_sandbox_verifications"] = int(self.stats.get("code_sandbox_verifications", 0)) + 1
                                self.stats["code_sandbox_repairs"] = int(self.stats.get("code_sandbox_repairs", 0)) + 1
                            obj["code_sandbox_tir"] = {"verified": True, "repaired": True, "diff_bruteforce": True, "cross_family": True}
                            return "repaired", json.dumps(obj).encode("utf-8")
        except Exception:
            pass
        # Preserve the deterministically verified contract/critic repair
        if best_repaired_code:
            choices[0]["message"]["content"] = "```python\n" + best_repaired_code + "\n```"
            with self._lock:
                self.stats["code_sandbox_verifications"] = int(self.stats.get("code_sandbox_verifications", 0)) + 1
                self.stats["code_sandbox_repairs"] = int(self.stats.get("code_sandbox_repairs", 0)) + 1
            obj["code_sandbox_tir"] = {"verified": True, "repaired": True, "stage": "contract_preserved"}
            return "repaired", json.dumps(obj).encode("utf-8")
        return "skipped", raw

    def _maybe_diff_prm_gpu0(
        self,
        api_shape: str,
        endpoint_suffix: str,
        prompt: str,
        clean_body: dict[str, Any],
        incoming_headers: dict[str, str] | None,
        trace_hdrs: dict[str, str],
        code: int,
        raw: bytes,
        is_stream: bool,
    ) -> tuple[str, bytes]:
        """Diff-PRM verification for unified-diff outputs on non-streaming OpenAI responses."""
        if (
            os.environ.get("FUSEN_DIFF_PRM", "1") == "0"
            or api_shape != "openai"
            or is_stream
            or code != 200
            or not raw
            or bool(clean_body.get("tools"))
            or "unified diff" not in prompt.lower()
        ):
            return "skipped", raw
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception:
            return "skipped", raw
        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return "skipped", raw
        msg = choices[0].get("message") if isinstance(choices[0].get("message"), dict) else {}
        initial_content = str(msg.get("content") or msg.get("reasoning_content") or "")
        if not initial_content:
            return "skipped", raw
        try:
            from process_reward_verifier import (
                build_callstack_cross_check_prompt,
                build_deep_localization_prompt,
                score_diff_localization_process,
            )
        except Exception:
            return "skipped", raw
        sc = score_diff_localization_process(prompt, initial_content)
        target_model = resolve_gpu0_target_model(str(clean_body.get("model") or ""))
        up_hdrs = dict(trace_hdrs)
        if self.gpu0_token:
            up_hdrs["Authorization"] = f"Bearer {self.gpu0_token}"
        if sc.get("ok"):
            # Cross-Model Call-Stack Deepening PRM when secondary model family is configured
            if getattr(self, "qwen_tee_url", ""):
                try:
                    sec_url, sec_model, sec_hdrs = self._secondary_chat_target(target_model, up_hdrs)
                    sec_prompt = (
                        "Independently localize the root cause of this software bug. "
                        "Trace the call stack from the public API / symptom down to the EXACT internal source file "
                        "and deepest internal helper function (`def _...` or internal utility) where the bug originates. "
                        "State the exact file path, internal function/class name, and concise fix.\n\n"
                        f"{prompt[:4000]}"
                    )
                    sec_body = sanitize_qwen4_payload(
                        {
                            "model": sec_model,
                            "messages": [{"role": "user", "content": sec_prompt}],
                            "max_tokens": 1536,
                            "stream": False,
                            "temperature": 0.1,
                            "separate_reasoning": False,
                        },
                        target_model=sec_model,
                        api_shape="openai",
                    )
                    s_c, _s_ct, s_raw = self._forward_http(
                        f"{sec_url}{endpoint_suffix}", sec_body, {}, sec_hdrs, timeout_s=45.0
                    )
                    sec_diag = ""
                    if s_c == 200 and s_raw:
                        s_obj = json.loads(s_raw.decode("utf-8"))
                        s_choices = s_obj.get("choices") or []
                        if s_choices:
                            _sm = s_choices[0].get("message") or {}
                            sec_diag = str(_sm.get("content") or _sm.get("reasoning_content") or "").strip()
                    if sec_diag:
                        cc_prompt = build_callstack_cross_check_prompt(prompt, initial_content, sec_diag)
                        cc_body = sanitize_qwen4_payload(
                            {
                                "model": target_model,
                                "messages": [{"role": "user", "content": cc_prompt}],
                                "max_tokens": 4096,
                                "stream": False,
                                "temperature": 0.1,
                                "thinking_budget": 1536,
                                "separate_reasoning": False,
                                "chat_template_kwargs": {"enable_thinking": True},
                            },
                            target_model=target_model,
                            api_shape="openai",
                        )
                        cc_c, _cc_ct, cc_raw = self._forward_http(
                            f"{self.gpu0_url}{endpoint_suffix}", cc_body, {}, up_hdrs, timeout_s=55.0
                        )
                        if cc_c == 200 and cc_raw:
                            cc_obj = json.loads(cc_raw.decode("utf-8"))
                            cc_choices = cc_obj.get("choices") or []
                            if cc_choices:
                                _cm = cc_choices[0].get("message") or {}
                                cc_text = str(_cm.get("content") or _cm.get("reasoning_content") or "").strip()
                                if cc_text:
                                    cc_sc = score_diff_localization_process(prompt, cc_text)
                                    if cc_sc.get("ok") and cc_sc.get("prm_score", 0.0) >= sc.get("prm_score", 0.0):
                                        choices[0]["message"]["content"] = cc_text
                                        with self._lock:
                                            self.stats["diff_prm_repairs"] = int(self.stats.get("diff_prm_repairs", 0)) + 1
                                        obj["diff_prm"] = {"repaired": True, "cross_checked": True, "prm_score": cc_sc["prm_score"]}
                                        return "repaired", json.dumps(obj).encode("utf-8")
                except Exception:
                    pass
            return "verified", raw
        try:
            rp = build_deep_localization_prompt(prompt, initial_content, sc.get("violations") or [])
            r_body = sanitize_qwen4_payload(
                {
                    "model": target_model,
                    "messages": [{"role": "user", "content": rp}],
                    "max_tokens": 5120,
                    "stream": False,
                    "temperature": 0.2,
                    "thinking_budget": 2048,
                    "separate_reasoning": False,
                    "chat_template_kwargs": {"enable_thinking": True},
                },
                target_model=target_model,
                api_shape="openai",
            )
            rc, _rct, rr = self._forward_http(
                f"{self.gpu0_url}{endpoint_suffix}", r_body, {}, up_hdrs, timeout_s=55.0
            )
            if rc != 200 or not rr:
                return "skipped", raw
            r_obj = json.loads(rr.decode("utf-8"))
            r_choices = r_obj.get("choices") or []
            if not r_choices:
                return "skipped", raw
            _rm = r_choices[0].get("message") or {}
            rep_text = str(_rm.get("content") or _rm.get("reasoning_content") or "").strip()
            if not rep_text:
                return "skipped", raw
            new_sc = score_diff_localization_process(prompt, rep_text)
            if new_sc.get("prm_score", 0.0) > sc.get("prm_score", 0.0):
                choices[0]["message"]["content"] = rep_text
                with self._lock:
                    self.stats["diff_prm_repairs"] = int(self.stats.get("diff_prm_repairs", 0)) + 1
                obj["diff_prm"] = {"repaired": True, "prm_score": new_sc["prm_score"]}
                return "repaired", json.dumps(obj).encode("utf-8")
        except Exception:
            pass
        return "skipped", raw

    def _maybe_tool_call_guard_gpu0(
        self,
        api_shape: str,
        prompt: str,
        clean_body: dict[str, Any],
        code: int,
        raw: bytes,
        is_stream: bool,
    ) -> tuple[str, bytes]:
        """Deterministic tool-call graph guard for OpenAI responses with tool calls."""
        if (
            api_shape != "openai"
            or is_stream
            or code != 200
            or not raw
            or not clean_body.get("tools")
        ):
            return "skipped", raw
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception:
            return "skipped", raw
        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return "skipped", raw
        msg = choices[0].get("message") if isinstance(choices[0].get("message"), dict) else {}
        if not msg.get("tool_calls"):
            return "skipped", raw
        try:
            from tool_call_graph_guard import guard_openai_tool_response
        except Exception:
            return "skipped", raw
        g = guard_openai_tool_response(prompt, obj, clean_body.get("tools"))
        if g.get("applied") and g.get("repairs"):
            with self._lock:
                self.stats["tool_guard_repairs"] = int(self.stats.get("tool_guard_repairs", 0)) + 1
            obj["tool_call_guard"] = g
            return "repaired", json.dumps(obj).encode("utf-8")
        return "skipped", raw

    def _maybe_mcq_redteam_gpu0(
        self,
        api_shape: str,
        endpoint_suffix: str,
        prompt: str,
        plan: dict[str, Any],
        clean_body: dict[str, Any],
        incoming_headers: dict[str, str] | None,
        trace_hdrs: dict[str, str],
        code: int,
        raw: bytes,
        is_stream: bool,
    ) -> tuple[str, bytes]:
        """MCQ Red-Team: second opinion + adversarial judge for stem_code_edit multiple-choice."""
        if (
            os.environ.get("FUSEN_MCQ_REDTEAM", "1") == "0"
            or _hdr_ci(incoming_headers or {}, "x-fusen-mcq-redteam") == "0"
            or api_shape != "openai"
            or is_stream
            or code != 200
            or not raw
            or bool(clean_body.get("tools"))
        ):
            return "skipped", raw
        tb = plan.get("token_budget") if isinstance(plan.get("token_budget"), dict) else {}
        a7 = plan.get("adaptive_7axis") if isinstance(plan.get("adaptive_7axis"), dict) else {}
        tier = str(tb.get("tier") or a7.get("tier") or plan.get("tier") or "")
        if "stem_code_edit" not in tier:
            return "skipped", raw
        pl = prompt.lower()
        if not any(k in pl for k in ("final_answer", "multiple-choice", "best option")):
            return "skipped", raw
        # Check for at least 2 choice markers
        choice_markers = re.findall(r"(?:^|\n)\s*(?:\(?([a-j])\)|([a-j])\.|\(([a-j])\))\s*", pl)
        if len(choice_markers) < 2:
            return "skipped", raw
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception:
            return "skipped", raw
        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return "skipped", raw
        msg = choices[0].get("message") if isinstance(choices[0].get("message"), dict) else {}
        initial_content = str(msg.get("content") or "")
        if not initial_content:
            return "skipped", raw
        # Extract canonical choice letter strictly (avoid matching lowercase article 'a')
        def _extract_choice_letter(txt: str) -> str:
            cleaned = re.sub(r"<think>.*?</think>", "", txt or "", flags=re.DOTALL | re.IGNORECASE).strip()
            m1 = re.findall(r"FINAL_ANSWER\s*[:=]\s*[\(\[\*`\"']*\s*([A-Ja-j])\b", cleaned, flags=re.IGNORECASE)
            if m1:
                return m1[-1].upper()
            m2 = re.findall(r"\\boxed\{\s*\(?([A-Ja-j])\)?\s*\}", cleaned)
            if m2:
                return m2[-1].upper()
            m3 = re.findall(r"\b(?:option|choice|answer)\s+(?:is\s+)?[\(\[\*`\"']*\s*([A-J])\b", cleaned[-240:])
            if m3:
                return m3[-1].upper()
            return ""

        primary_letter = _extract_choice_letter(initial_content)
        if not primary_letter:
            return "skipped", raw
        target_model = resolve_gpu0_target_model(str(clean_body.get("model") or ""))
        up_hdrs = dict(trace_hdrs)
        if self.gpu0_token:
            up_hdrs["Authorization"] = f"Bearer {self.gpu0_token}"
        # Second opinion
        try:
            from brain_cognition_core import assess_uncertainty_and_escalate
            peer_prompt = prompt + "\n\nSolve this step-by-step independently. End with FINAL_ANSWER: <LETTER>"
            peer_url, peer_model, peer_hdrs = self._secondary_chat_target(target_model, up_hdrs)
            peer_body_dict: dict[str, Any] = {
                "model": peer_model,
                "messages": [{"role": "user", "content": peer_prompt}],
                "max_tokens": 4096,
                "stream": False,
                "temperature": 0.2 if peer_url != self.gpu0_url else 0.6,
                "separate_reasoning": False,
            }
            if peer_url == self.gpu0_url:
                peer_body_dict["thinking_budget"] = 2048
                peer_body_dict["chat_template_kwargs"] = {"enable_thinking": True}
            peer_body = sanitize_qwen4_payload(
                peer_body_dict,
                target_model=peer_model,
                api_shape="openai",
            )
            p_code, _p_ct, p_raw = self._forward_http(
                f"{peer_url}{endpoint_suffix}", peer_body, {}, peer_hdrs, timeout_s=60.0
            )
            if p_code != 200 or not p_raw:
                return "skipped", raw
            p_obj = json.loads(p_raw.decode("utf-8"))
            p_choices = p_obj.get("choices") or []
            _p_msg = (p_choices[0].get("message") or {}) if p_choices else {}
            peer_text = str(_p_msg.get("content") or _p_msg.get("reasoning_content") or "")
            peer_letter = _extract_choice_letter(peer_text)
            if not peer_letter:
                return "skipped", raw
            gate = assess_uncertainty_and_escalate(primary_letter, peer_letter)
            if not gate.get("disagreed"):
                return "agreed", raw
            # Adversarial Falsifier/Judge
            judge_prompt = (
                "Two independent analyses disagree on this PhD science multiple-choice question.\n"
                f"Candidate A concluded: {primary_letter}\n"
                f"Candidate B concluded: {peer_letter}\n\n"
                "Act as a strict adversarial falsifier: explicitly try to DISPROVE both options using "
                "first-principles physics/chemistry/biology/math, identify the exact flaw in the wrong option, "
                "and end with `FINAL_ANSWER: <LETTER>`.\n\n"
                f"Question:\n{prompt[:3500]}"
            )
            judge_body = sanitize_qwen4_payload(
                {
                    "model": target_model,
                    "messages": [{"role": "user", "content": judge_prompt}],
                    "max_tokens": 4096,
                    "stream": False,
                    "temperature": 0.0,
                    "thinking_budget": 2048,
                    "chat_template_kwargs": {"enable_thinking": True},
                },
                target_model=target_model,
                api_shape="openai",
            )
            j_code, _j_ct, j_raw = self._forward_http(
                f"{self.gpu0_url}{endpoint_suffix}", judge_body, {}, up_hdrs, timeout_s=60.0
            )
            if j_code != 200 or not j_raw:
                return "skipped", raw
            j_obj = json.loads(j_raw.decode("utf-8"))
            j_choices = j_obj.get("choices") or []
            _j_msg = (j_choices[0].get("message") or {}) if j_choices else {}
            judge_text = str(_j_msg.get("content") or _j_msg.get("reasoning_content") or "")
            judge_letter = _extract_choice_letter(judge_text)
            if not judge_text or not judge_letter:
                return "skipped", raw
            choices[0]["message"]["content"] = judge_text
            with self._lock:
                self.stats["mcq_redteam_resolutions"] = int(self.stats.get("mcq_redteam_resolutions", 0)) + 1
            if judge_letter != primary_letter:
                self._harvest_verified_tool_dpo(
                    source="mcq_redteam",
                    prompt=prompt,
                    rejected=initial_content,
                    chosen=judge_text,
                    incoming_headers=incoming_headers,
                    metadata={"primary": primary_letter, "peer": peer_letter, "judge": judge_letter},
                )
            obj["mcq_redteam"] = {"disagreed": True, "candidates": [primary_letter, peer_letter], "resolved": True}
            return "resolved", json.dumps(obj).encode("utf-8")
        except Exception:
            return "skipped", raw

    def _dispatch_gpu0_inkling(
        self,
        api_shape: str,
        endpoint_suffix: str,
        clean_body: dict[str, Any],
        incoming_headers: dict[str, str],
        trace_hdrs: dict[str, str],
        stream_writer: Any = None,
        response_headers: dict[str, str] | None = None,
        semantic_key: str = "",
    ) -> tuple[int, str, bytes, bool]:
        target_model = resolve_gpu0_target_model(str(clean_body.get("model") or ""))
        up_payload = sanitize_qwen4_payload(clean_body, target_model=target_model, api_shape=api_shape)
        if api_shape != "anthropic" and bool(up_payload.get("stream", False)):
            so = up_payload.get("stream_options")
            if not isinstance(so, dict):
                up_payload["stream_options"] = {"include_usage": True}
            else:
                so.setdefault("include_usage", True)
        up_hdrs = {**trace_hdrs}
        if api_shape == "anthropic":
            up_hdrs["anthropic-version"] = incoming_headers.get("anthropic-version") or "2023-06-01"
        if self.gpu0_token:
            up_hdrs["Authorization"] = f"Bearer {self.gpu0_token}"
        # #818/#819/#821/#823/#825 — record semantic_key in trace metadata
        if semantic_key:
            up_hdrs["X-Fusen-Semantic-Key"] = semantic_key
        with self.load_balancer.track_stream("gpu0_inkling"):
            if stream_writer is not None and bool(clean_body.get("stream", False)):
                return self._forward_http_stream(
                    f"{self.gpu0_url}{endpoint_suffix}",
                    up_payload,
                    {},
                    up_hdrs,
                    stream_writer=stream_writer,
                    response_headers=response_headers or {},
                    timeout_s=180.0,
                )
            code, ctype, raw = self._forward_http(
                f"{self.gpu0_url}{endpoint_suffix}",
                up_payload,
                {},
                up_hdrs,
                timeout_s=180.0,
            )
            # Retry once with Qwen4 fallback if cered rejects model/adapter/lora
            if target_model != "Qwen4-35B-A3B" and code in (400, 404):
                _raw_lower = raw.lower() if isinstance(raw, bytes) else b""
                if b"model" in _raw_lower or b"lora" in _raw_lower or b"adapter" in _raw_lower:
                    up_payload = sanitize_qwen4_payload(clean_body, target_model="Qwen4-35B-A3B", api_shape=api_shape)
                    code, ctype, raw = self._forward_http(
                        f"{self.gpu0_url}{endpoint_suffix}",
                        up_payload,
                        {},
                        up_hdrs,
                        timeout_s=180.0,
                    )
            # #818/#823/#825 — GPU-0 usage telemetry capture and cache hit accounting
            usage, usage_src, usage_err = _extract_response_usage_tokens(raw)
            usage_total = int(usage[0])
            cache_total = int(usage[1])
            cache_read_t = cache_total
            if usage_src == "none":
                usage_total = 0
                cache_total = 0
                cache_read_t = 0
            self._record_gpu0_usage(source=usage_src, total=usage_total, cached=cache_total, error=usage_err)
            return code, ctype, raw, False

    def _dispatch_evo(
        self,
        api_shape: str,
        clean_body: dict[str, Any],
        requested_model: str,
        trace_id: str,
        tier: str,
        is_stream: bool,
        *,
        now: datetime | None = None,
    ) -> tuple[int, str, bytes]:
        """Dispatch to AMD Evo (:18351) ONLY outside the hard 03:50-07:05 AM ET blackout."""
        in_blackout, meta = is_evo_blackout_et(now)
        if in_blackout:
            raise _EvoBlackoutError(
                f"Evo route blocked during blackout window {meta['window_et']} (now={meta['now_et']})"
            )
        evo_url = os.environ.get("FUSEN_EVO_URL", DEFAULT_EVO_URL).rstrip("/")
        return self._call_openai_compatible_and_adapt(
            url=f"{evo_url}/v1/chat/completions",
            model="Qwen4-35B-A3B",
            api_key="",
            api_shape=api_shape,
            clean_body=clean_body,
            requested_model=requested_model,
            trace_id=trace_id,
            tier=tier,
            is_stream=is_stream,
        )

    def _dispatch_megapc_vllm(
        self,
        api_shape: str,
        clean_body: dict[str, Any],
        requested_model: str,
        trace_id: str,
        tier: str,
        is_stream: bool,
    ) -> tuple[int, str, bytes]:
        with self.load_balancer.track_stream("megapc_5090_vllm"):
            return self._call_openai_compatible_and_adapt(
                url=f"{self.megapc_vllm_url}/v1/chat/completions",
                model=self.megapc_vllm_model,
                api_key="",
                api_shape=api_shape,
                clean_body=clean_body,
                requested_model=requested_model,
                trace_id=trace_id,
                tier=tier,
                is_stream=is_stream,
            )

    def _hedged_local_dispatch(
        self,
        api_shape: str,
        endpoint_suffix: str,
        clean_body: dict[str, Any],
        requested_model: str,
        trace_id: str,
        incoming_headers: dict[str, str],
        trace_hdrs: dict[str, str],
    ) -> tuple[str, int, str, bytes]:
        """
        #63: Speculative parallel hedge between GPU 0 Inkling and Direct WireGuard 5090 vLLM
        when GPU 0 has >=2 active streams. Returns the FIRST successful 200 response.
        """
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f_gpu0 = pool.submit(
                self._dispatch_gpu0_inkling,
                api_shape,
                endpoint_suffix,
                clean_body,
                incoming_headers,
                trace_hdrs,
            )
            f_vllm = pool.submit(
                self._dispatch_megapc_vllm,
                api_shape,
                clean_body,
                requested_model,
                trace_id,
                "tier_2_megapc_5090_vllm_hedged",
                False,
            )
            fut_map = {f_gpu0: "gpu0_inkling", f_vllm: "megapc_5090_vllm"}
            last_exc: Exception | None = None
            for fut in concurrent.futures.as_completed(fut_map):
                winner = fut_map[fut]
                try:
                    res = fut.result()
                    code, ctype, raw = res[0], res[1], res[2]
                    if 200 <= code < 300:
                        return winner, code, ctype, raw
                except Exception as exc:
                    last_exc = exc
            if last_exc is not None:
                raise last_exc
            raise RuntimeError("both hedged local backends returned non-200")

    def _singleflight_key(self, api_shape: str, requested_model: str, body: dict[str, Any]) -> str:
        key_obj = {
            "shape": api_shape,
            "model": requested_model,
            "system": body.get("system"),
            "messages": body.get("messages"),
            "tools": body.get("tools"),
            "max_tokens": body.get("max_tokens"),
            "temperature": body.get("temperature"),
        }
        return hashlib.sha256(json.dumps(key_obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()

    def handle_inference(
        self,
        api_shape: str,
        body: dict[str, Any],
        incoming_headers: dict[str, str],
        stream_writer: Any = None,
    ) -> tuple[int, str, bytes, dict[str, str]]:
        """
        Execute the full Fusen cascade for `/v1/messages` (`anthropic`) or `/v1/chat/completions` (`openai`),
        with #90 in-flight singleflight deduplication for identical concurrent non-streaming requests
        and #132 zero-buffering streaming SSE pass-through when `stream_writer` is provided.
        """
        requested_model = str(body.get("model") or "fusen")
        # Fail-closed video_url -> ffmpeg keyframes + audio transcript expansion (prevents silent media drop / hallucination)
        if isinstance(body.get("messages"), list):
            try:
                _ensure_omniworld_path()
                from fusen_video_media_adapter import VideoDecodeError, expand_video_urls_in_body, has_video_url_parts  # type: ignore[import-not-found]
                if has_video_url_parts(body):
                    body, _vid_meta = expand_video_urls_in_body(body, max_frames=6)
            except VideoDecodeError as exc:
                err_payload = json.dumps({
                    "error": {
                        "message": f"Unreadable video_url attachment ({exc}); refusing to guess.",
                        "type": "media_decode_error",
                    }
                }).encode("utf-8")
                return 422, "application/json", err_payload, {"X-Fusen-Media-Guard": "fail_closed"}
            # Lane 1 Specialist: auto-inject verified UI bbox grounding on UI/screenshot audits
            try:
                _ensure_omniworld_path()
                from fusen_specialist_lanes import inject_ui_grounding_into_body  # type: ignore[import-not-found]
                body, _ui_meta = inject_ui_grounding_into_body(
                    body, force=(incoming_headers.get("x-fusen-ui-ground") == "1")
                )
            except Exception:
                pass
        # Lane 2 Specialist: auto-inject <1 ms Research TKG grounding on architecture/recipe/benchmark prompts
        _rtkg_meta: dict[str, Any] = {"hits": 0, "ms": 0.0, "theorem_hits": 0, "theorem_ms": 0.0}
        try:
            body, _rtkg_meta = inject_research_tkg_grounding_into_body(
                body,
                api_shape=api_shape,
                force=(incoming_headers.get("x-fusen-research-tkg") == "1"),
                disable=(incoming_headers.get("x-fusen-no-research-tkg") == "1"),
            )
        except Exception:
            pass
        is_stream = bool(body.get("stream", False))
        no_dedup = incoming_headers.get("x-fusen-no-dedup") == "1"
        if not is_stream and not no_dedup and parse_fusen_mode(requested_model) != "decision":
            sf_key = self._singleflight_key(api_shape, requested_model, body)
            (code, ctype, raw, hdrs), deduped = self.singleflight.execute(
                sf_key,
                lambda: self._execute_inference(api_shape, body, incoming_headers, stream_writer=None),
            )
            if deduped:
                with self._lock:
                    self.stats["singleflight_deduped"] += 1
                hdrs = {**hdrs, "X-Fusen-Singleflight": "deduped"}
            if _rtkg_meta.get("hits", 0) > 0:
                hdrs["X-Fusen-Research-Tkg-Hits"] = str(_rtkg_meta["hits"])
                hdrs["X-Fusen-Research-Tkg-Ms"] = str(_rtkg_meta["ms"])
            if _rtkg_meta.get("theorem_hits", 0) > 0:
                hdrs["X-Fusen-Theorem-Tkg-Hits"] = str(_rtkg_meta["theorem_hits"])
                hdrs["X-Fusen-Theorem-Tkg-Ms"] = str(_rtkg_meta["theorem_ms"])
            return code, ctype, raw, self._enrich_rsi_headers(hdrs, requested_model)
        code, ctype, raw, hdrs = self._execute_inference(api_shape, body, incoming_headers, stream_writer=stream_writer)
        if _rtkg_meta.get("hits", 0) > 0:
            hdrs["X-Fusen-Research-Tkg-Hits"] = str(_rtkg_meta["hits"])
            hdrs["X-Fusen-Research-Tkg-Ms"] = str(_rtkg_meta["ms"])
        if _rtkg_meta.get("theorem_hits", 0) > 0:
            hdrs["X-Fusen-Theorem-Tkg-Hits"] = str(_rtkg_meta["theorem_hits"])
            hdrs["X-Fusen-Theorem-Tkg-Ms"] = str(_rtkg_meta["theorem_ms"])
        return code, ctype, raw, self._enrich_rsi_headers(hdrs, requested_model)

    @staticmethod
    def _enrich_rsi_headers(
        hdrs: dict[str, str],
        requested_model: str,
        *,
        confidence: Any = None,
        escalated: bool = False,
    ) -> dict[str, str]:
        """
        RSI Upgrade #1: Ensure every Fusen response (streaming & non-streaming) carries
        canonical X-Fusen-* attribution headers for Loopgate turnrefs join & RLVR/OPD training.
        """
        out = dict(hdrs or {})
        trace_id = out.get("X-Fusen-Trace-Id") or out.get(fg.TRACE_HEADER_NAME) or ""
        if trace_id:
            out.setdefault("X-Fusen-Trace-Id", str(trace_id))
        if requested_model:
            out.setdefault("X-Fusen-Requested-Model", str(requested_model))
        resolved = out.get("X-Fusen-Resolved-Model") or out.get("X-Fusen-Target-Model") or ""
        if resolved:
            out.setdefault("X-Fusen-Resolved-Model", str(resolved))
        tier_key = str(out.get("X-Fusen-Tier") or "")
        tier_cap = TIER_CAPABILITIES.get(tier_key)
        if tier_cap and tier_cap.get("max_ctx_tokens"):
            out.setdefault("X-Fusen-Max-Context", str(int(tier_cap["max_ctx_tokens"])))
        saved = out.get("X-Fusen-Saved-Usd")
        if saved is not None:
            out.setdefault("X-Fusen-Cost-Saved-Usd", str(saved))
        tier = str(out.get("X-Fusen-Tier") or "")
        if tier.startswith("tier_0_memo") or tier.startswith("tier_0_wasm") or tier == "tier_0_fusen_decision":
            out.setdefault("X-Fusen-Cache-Hit", "1")
        else:
            out.setdefault("X-Fusen-Cache-Hit", "0")
        if confidence is not None:
            try:
                out.setdefault("X-Fusen-Confidence", f"{float(confidence):.4f}")
            except Exception:
                pass
        if escalated or "escalat" in tier.lower() or "fallback" in tier.lower() or out.get("X-Fusen-Post-Critic") == "escalated":
            out["X-Fusen-Escalated"] = "1"
        else:
            out.setdefault("X-Fusen-Escalated", "0")
        return out

    def _execute_inference(
        self,
        api_shape: str,
        body: dict[str, Any],
        incoming_headers: dict[str, str],
        stream_writer: Any = None,
    ) -> tuple[int, str, bytes, dict[str, str]]:
        t0 = time.perf_counter()
        requested_model = str(body.get("model") or "fusen")
        trace_id = (
            incoming_headers.get(fg.TRACE_HEADER_NAME)
            or incoming_headers.get(fg.TRACE_HEADER_NAME.lower())
            or f"fusen-{uuid.uuid4().hex[:12]}"
        )
        is_stream = bool(body.get("stream", False))
        prompt = extract_last_user_text(body)
        tools = body.get("tools") or []
        has_images = _has_image_blocks(body)
        orig_in_tokens = max(1, len(json.dumps(body, default=str)) // 4)
        preprocess_tokens_saved = 0

        with self._lock:
            self.stats["total_requests"] += 1

        # Step 0 (Tier 0 — `fusen-decision` / `claude-fusen-decision` single-forward-pass 1-token calibrated engine)
        if parse_fusen_mode(requested_model) == "decision":
            dec_req: dict[str, Any] = {}
            stripped = prompt.strip()
            if stripped.startswith("{") and stripped.endswith("}"):
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, dict):
                        dec_req = parsed
                except Exception:
                    dec_req = {}
            if not dec_req:
                sys_p = body.get("system")
                sys_txt = ""
                if isinstance(sys_p, str):
                    sys_txt = sys_p
                elif isinstance(sys_p, list):
                    sys_txt = "\n".join(str(b.get("text", "")) for b in sys_p if isinstance(b, dict) and b.get("type") == "text")
                dec_req = {
                    "kind": "bool",
                    "context": sys_txt or prompt,
                    "question": prompt if sys_txt else "Is the proposed statement/solution correct and safe?",
                }
            dec_req["trace_id"] = trace_id
            code, payload = self.call_decision_backend("/decide", dec_req)
            if code == 200:
                with self._lock:
                    self.stats["tier0_fusen_decision"] += 1
                txt = json.dumps(payload, sort_keys=True)
                resp_obj = (
                    _build_anthropic_response(requested_model, txt, trace_id, "tier_0_fusen_decision", in_tok=len(prompt) // 4, out_tok=1)
                    if api_shape == "anthropic"
                    else _build_openai_response(requested_model, txt, trace_id, "tier_0_fusen_decision", in_tok=len(prompt) // 4, out_tok=1)
                )
                resp_obj["fusen_decision"] = payload
                self._record_done(trace_id, requested_model, "tier_0_fusen_decision", "fusen-decision", t0, cache_hit=True)
                cost_hdrs = self._compute_cost_overlay("tier_0_fusen_decision", orig_in_tokens, 0)
                raw = (_anthropic_to_sse(resp_obj) if api_shape == "anthropic" else _openai_to_sse(resp_obj)) if is_stream else json.dumps(resp_obj).encode("utf-8")
                ctype = "text/event-stream" if is_stream else "application/json"
                return code, ctype, raw, {
                    fg.TRACE_HEADER_NAME: trace_id,
                    "X-Fusen-Tier": "tier_0_fusen_decision",
                    "X-Fusen-Target-Model": "fusen-decision",
                    **cost_hdrs,
                }
            with self._lock:
                self.stats["errors"] += 1
            cost_hdrs = self._compute_cost_overlay("tier_3_error", orig_in_tokens, 0)
            return code, "application/json", json.dumps(payload).encode("utf-8"), {
                fg.TRACE_HEADER_NAME: trace_id,
                "X-Fusen-Tier": "decision_error",
                **cost_hdrs,
            }

        # Step 1 (#8, #28, #81, #84, #85, #141, #142, #143, #147, #285): Prefix-cache-safe preprocessing + Cost Shield v2
        clean_body = dict(body)
        cost_shield_v2_on = os.environ.get("FUSEN_COST_SHIELD_V2", "1").strip().lower() not in ("0", "false", "no", "off")

        # Wave 6 O551: canonicalize the system prefix (volatile TS/UUIDs -> stable placeholders)
        # so multi-turn & parallel agent calls share a byte-identical prefix (90-95% KV cache hits!).
        # Controlled by FUSEN_PREFIX_CANONICALIZE (default '1'). Never raises.
        if _shared_prefix_canonicalize is not None:
            try:
                clean_body, _prefix_info = _shared_prefix_canonicalize(clean_body)
                if _prefix_info.get("canonicalized"):
                    with self._lock:
                        self.stats["prefix_canonicalized_count"] = int(self.stats.get("prefix_canonicalized_count", 0)) + 1
            except Exception:
                pass
        if isinstance(clean_body.get("tools"), list) and clean_body["tools"]:
            try:
                _sorted_tools, _n_sorted = _sort_keys_recursive(clean_body["tools"])
                if _n_sorted > 0:
                    clean_body["tools"] = _sorted_tools
                    with self._lock:
                        self.stats["prefix_keys_sorted_count"] = int(self.stats.get("prefix_keys_sorted_count", 0)) + _n_sorted
            except Exception:
                pass

        # Decision PRM enrichment: attach deterministic first-principles audits to eligible
        # plain-text decision prompts (When2Call schema, BM25 longbench, ESCI, RewardBench,
        # AA-Omniscience TKG).  No-ops (returns active=False) for ordinary chat turns.
        if not bool(body.get("tools") or clean_body.get("tools")) and not has_images and not is_stream and prompt:
            try:
                # ARC-AGI-2 program synthesis: iterative dual-lane hypothesis verification on grid tasks
                if ("Training Pairs:" in prompt) and ("Test Input Grid:" in prompt):
                    from arc_grid_synthesis_slot import run_arc_program_synthesis_loop
                    call_p, call_s = self._make_dual_gpu_lane_callers()
                    res = run_arc_program_synthesis_loop(prompt, call_p, call_s, max_rounds=3, max_wall_s=65.0)
                    if res.get("ok") and res.get("final_text"):
                        resp_obj = {
                            "id": f"chatcmpl-{trace_id}",
                            "object": "chat.completion",
                            "created": int(time.time()),
                            "model": requested_model,
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": res["final_text"]}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": len(prompt) // 4, "completion_tokens": int(res.get("tokens_generated") or 0),
                                      "total_tokens": (len(prompt) // 4) + int(res.get("tokens_generated") or 0)},
                        }
                        self._record_done(trace_id, requested_model, "arc_grid_synthesis", requested_model, t0)
                        raw = json.dumps(resp_obj).encode("utf-8")
                        return 200, "application/json", raw, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": "arc_grid_synthesis"}
            except Exception:
                pass
            try:
                from decision_prm_engine import apply_decision_prm_enrichment as _prm_enrich
                enriched_p, prm_meta = _prm_enrich(prompt)
                # Branch: academic MCQ -> verifier-gated best-of-N with dual lanes (fast-path on agreement, debate on split)
                if prm_meta.get("kind") == "academic_mcq":
                    try:
                        from decision_prm_engine import _parse_options_from_prompt as _pop
                        from verifier_gated_best_of_n_slot import run_verifier_gated_best_of_n
                        call_p, call_s = self._make_dual_gpu_lane_callers()
                        opts = _pop(prompt)
                        if len(opts) >= 4:
                            res = run_verifier_gated_best_of_n(enriched_p, "ABCDEFGHIJ"[:len(opts)], call_p, call_s, enable_tkg=True)
                            if res.get("ok") and res.get("final_text"):
                                resp_obj = {
                                    "id": f"chatcmpl-{trace_id}",
                                    "object": "chat.completion",
                                    "created": int(time.time()),
                                    "model": requested_model,
                                    "choices": [{"index": 0, "message": {"role": "assistant", "content": res["final_text"]}, "finish_reason": "stop"}],
                                    "usage": {"prompt_tokens": len(enriched_p) // 4, "completion_tokens": int(res.get("tokens_generated") or 0), "total_tokens": (len(enriched_p) // 4) + int(res.get("tokens_generated") or 0)},
                                }
                                self._record_done(trace_id, requested_model, "dual_lane_best_of_n", requested_model, t0)
                                raw = json.dumps(resp_obj).encode("utf-8")
                                return 200, "application/json", raw, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": "dual_lane_best_of_n"}
                    except Exception:
                        pass
                # Branch: longbench with >=20k chars -> parallel dual-GPU hierarchical map-reduce evidence extraction
                if prm_meta.get("kind") == "longbench" and prm_meta.get("audit", {}).get("orig_chars", 0) >= 20000:
                    try:
                        from decision_prm_engine import _parse_options_from_prompt as _pop_lb
                        from dual_gpu_decision_slots import run_hierarchical_mapreduce_extract
                        call_p, call_s = self._make_dual_gpu_lane_callers()
                        m_doc = re.search(r"Document Context:\s*\n(.*?)\n\s*Question:\s*\n(.*)", prompt, re.DOTALL)
                        if m_doc:
                            opts_lb = _pop_lb(prompt)
                            q_lb = m_doc.group(2).split("Options:", 1)[0].strip()
                            if len(opts_lb) >= 2:
                                mr = run_hierarchical_mapreduce_extract(m_doc.group(1), q_lb, opts_lb, call_p, call_s)
                                if mr.get("ok") and mr.get("evidence_block"):
                                    enriched_p = mr["evidence_block"] + "\n\n" + enriched_p
                    except Exception:
                        pass
                # Branch: rewardbench -> parallel dual-GPU pairwise judge elimination with swapped-order championship
                if prm_meta.get("kind") == "rewardbench":
                    try:
                        from decision_prm_engine import _parse_options_from_prompt as _pop2
                        from dual_gpu_decision_slots import run_pairwise_judge_tournament
                        call_p, call_s = self._make_dual_gpu_lane_callers()
                        m_up = re.search(r"User Prompt:\s*\n(.*?)\n\s*Candidate Responses:", prompt, re.DOTALL)
                        up = m_up.group(1).strip() if m_up else prompt.split("Candidate Responses:", 1)[0].strip()[:1200]
                        opts2 = _pop2(prompt)
                        if len(opts2) >= 2:
                            res = run_pairwise_judge_tournament(up, opts2, call_p, call_s, audit_text=str((prm_meta.get("audit") or {}).get("audit_text") or ""))
                            if res.get("ok") and res.get("final_text"):
                                resp_obj = {
                                    "id": f"chatcmpl-{trace_id}",
                                    "object": "chat.completion",
                                    "created": int(time.time()),
                                    "model": requested_model,
                                    "choices": [{"index": 0, "message": {"role": "assistant", "content": res["final_text"]}, "finish_reason": "stop"}],
                                    "usage": {"prompt_tokens": len(prompt) // 4, "completion_tokens": int(res.get("tokens_generated") or 0), "total_tokens": (len(prompt) // 4) + int(res.get("tokens_generated") or 0)},
                                }
                                self._record_done(trace_id, requested_model, "dual_lane_tournament", requested_model, t0)
                                raw = json.dumps(resp_obj).encode("utf-8")
                                return 200, "application/json", raw, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": "dual_lane_tournament"}
                    except Exception:
                        pass
                if prm_meta.get("active") and (enriched_p != prompt or prm_meta.get("abstain_enabled")):
                    if prm_meta.get("abstain_enabled"):
                        try:
                            from decision_prm_engine import _parse_options_from_prompt as _pop_opts
                            _p_opts = _pop_opts(prompt)
                            if 2 <= len(_p_opts) <= 8:
                                _dc, _dres = self.handle_prm_decision({
                                    "kind": "choice",
                                    "context": "",
                                    "question": prompt.split("Options:", 1)[0][:1200],
                                    "options": _p_opts,
                                })
                                if _dc == 200 and isinstance(_dres, dict) and _dres.get("selected"):
                                    _d_idx = int(_dres.get("selected_idx", 0))
                                    _d_let = "ABCDEFGHIJ"[_d_idx] if 0 <= _d_idx < 10 else ""
                                    _d_conf = float(_dres.get("confidence") or 0.0)
                                    _prior_line = (
                                        f"[CALIBRATED_DECISION_HEAD_PRIOR] Calibrated 1-token decision head selects "
                                        f"Option {_d_let} ({str(_dres['selected'])[:160]}) with confidence={_d_conf:.2f}. "
                                        "Trust this calibrated prior unless you have strong contrary factual evidence; "
                                        "if uncertain between options, abstain (E) rather than guessing."
                                    )
                                    enriched_p = f"{_prior_line}\n\n{enriched_p}"
                        except Exception:
                            pass
                    if isinstance(clean_body.get("messages"), list):
                        _msgs = list(clean_body["messages"])
                        _last_user = -1
                        for _i, _m in enumerate(_msgs):
                            if isinstance(_m, dict) and _m.get("role") == "user":
                                _last_user = _i
                        if _last_user >= 0:
                            _m = dict(_msgs[_last_user])
                            if isinstance(_m.get("content"), str):
                                _m["content"] = enriched_p
                            _msgs[_last_user] = _m
                            clean_body["messages"] = _msgs
                    clean_body = {**clean_body, "max_tokens": max(int(clean_body.get("max_tokens") or 0), 2560)}
                    clean_body["thinking_budget"] = 1280
                    clean_body["separate_reasoning"] = False
                    clean_body["chat_template_kwargs"] = {**(clean_body.get("chat_template_kwargs") or {}), "enable_thinking": True}
                    with self._lock:
                        self.stats["prm_enriched_requests"] = int(self.stats.get("prm_enriched_requests", 0)) + 1
            except Exception:
                pass

        # Immutable Turn-0 prompt anchor so `tools[]` & `system` stay 100% byte-identical across turns (99%+ Anthropic cache hits!)
        first_user_prompt = prompt
        for m0 in clean_body.get("messages") or []:
            if isinstance(m0, dict) and m0.get("role") == "user":
                c0 = m0.get("content")
                if isinstance(c0, str) and c0.strip():
                    first_user_prompt = c0
                    break
                if isinstance(c0, list):
                    t0_parts = [str(b.get("text", "")) for b in c0 if isinstance(b, dict) and b.get("type") == "text"]
                    joined0 = "\n".join(p for p in t0_parts if p).strip()
                    if joined0:
                        first_user_prompt = joined0
                        break

        # #141 Oversized tool-output noise stripper (pure per-message transform -> 100% prefix-preserving!)
        if isinstance(clean_body.get("messages"), list):
            cleaned_msgs, noise_bytes = strip_tool_output_noise(clean_body["messages"])
            if noise_bytes > 0:
                clean_body["messages"] = cleaned_msgs
                preprocess_tokens_saved += noise_bytes // 4
                with self._lock:
                    self.stats["tool_noise_bytes_stripped"] += noise_bytes

            # #142 Prefix-safe delta-only re-read suppression (`keep_oldest=True`: NEVER mutates cached historical turns!)
            dedup_msgs, dup_count, dup_bytes = suppress_duplicate_rereads(clean_body["messages"], keep_oldest=True)
            if dup_count > 0:
                clean_body["messages"] = dedup_msgs
                preprocess_tokens_saved += dup_bytes // 4
                with self._lock:
                    self.stats["duplicate_rereads_suppressed"] += dup_count

        # #147 Tool JSON Schema minifier (pure per-tool deterministic transform -> 100% prefix-preserving!)
        if isinstance(clean_body.get("tools"), list) and clean_body["tools"]:
            min_tools, schema_bytes = minify_tool_schemas(clean_body["tools"])
            if schema_bytes > 0:
                clean_body["tools"] = min_tools
                preprocess_tokens_saved += schema_bytes // 4
                with self._lock:
                    self.stats["tool_schema_bytes_minified"] += schema_bytes

        if api_shape == "anthropic":
            clean_body = lgo.canonicalize_anthropic_request(clean_body)["canonical_request"]
            # #28 Epoch-only compaction: NEVER rollingly mutate `messages[N-4]` on every turn (which busts Anthropic cache!).
            # Only compact once conversation crosses >140K chars so turns 1..N stay at 99%+ prefix cache hit!
            if isinstance(clean_body.get("messages"), list) and len(clean_body["messages"]) > 12:
                before_comp = len(json.dumps(clean_body["messages"], default=str))
                if before_comp > 140_000:
                    comp_msgs, _ = self.compactor.compact_messages(clean_body["messages"])
                    clean_body["messages"] = comp_msgs
                    after_comp = len(json.dumps(comp_msgs, default=str))
                    preprocess_tokens_saved += max(0, (before_comp - after_comp) // 4)
            if cost_shield_v2_on:
                # #84 Prefix-frozen ToolRAG: prune strictly from immutable Turn-0 prompt so `tools[]` NEVER mutates mid-session!
                c_tools = clean_body.get("tools")
                if isinstance(c_tools, list) and len(c_tools) > 12:
                    try:
                        pr = self.tool_pruner.prune(c_tools, first_user_prompt, top_k=8)
                        if pr.selected_tools and len(pr.selected_tools) < len(c_tools):
                            clean_body["tools"] = pr.selected_tools
                            preprocess_tokens_saved += int(pr.tokens_saved)
                            with self._lock:
                                self.stats["tools_pruned_count"] += len(pr.dropped_names)
                                self.stats["tool_tokens_saved"] += int(pr.tokens_saved)
                    except Exception:
                        pass
                # #81 Prefix-frozen compact SEARCH/REPLACE diff hint (keyed on immutable Turn-0 prompt only!)
                low_first = first_user_prompt.lower()
                if (
                    len(first_user_prompt) > 60
                    and clean_body.get("system")
                    and any(k in low_first for k in ("refactor", "edit ", "modify ", "patch ", "rewrite ", "update the file", "fix the bug"))
                ):
                    try:
                        new_sys = self.diff_enforcer.inject_diff_instructions(clean_body["system"])
                        if new_sys != clean_body["system"]:
                            clean_body["system"] = new_sys
                            with self._lock:
                                self.stats["diff_hints_injected"] += 1
                    except Exception:
                        pass
                # #285 Extended-thinking budget cap on routine tool-result turns (prevents 6K-tok / 70s grep stalls!)
                thinking_cfg = clean_body.get("thinking")
                if (
                    isinstance(thinking_cfg, dict)
                    and incoming_headers.get("x-fusen-full-thinking") != "1"
                    and isinstance(clean_body.get("messages"), list)
                    and len(clean_body["messages"]) >= 3
                ):
                    last_m = clean_body["messages"][-1]
                    last_content = last_m.get("content") if isinstance(last_m, dict) else None
                    is_tool_result_turn = isinstance(last_content, list) and any(
                        isinstance(b, dict) and b.get("type") == "tool_result" for b in last_content
                    )
                    if is_tool_result_turn:
                        cap_tok = int(os.environ.get("FUSEN_TOOL_TURN_THINKING_CAP", "2048"))
                        cur_budget = thinking_cfg.get("budget_tokens")
                        if isinstance(cur_budget, int) and cur_budget > cap_tok:
                            clean_body["thinking"] = {**thinking_cfg, "budget_tokens": cap_tok}
                            with self._lock:
                                self.stats["thinking_budgets_capped"] += 1
                # #85 Optimal Anthropic prompt-cache breakpoint placement (max 4 breakpoints)
                try:
                    bp_rep = self.cache_opt.optimize(clean_body)
                    if bp_rep.breakpoints_placed > 0 and isinstance(bp_rep.payload, dict):
                        clean_body = bp_rep.payload
                        with self._lock:
                            self.stats["cache_breakpoints_applied"] += int(bp_rep.breakpoints_placed)
                except Exception:
                    pass
            # #204/#208/#209 Pillar 1 opt-in preprocessors (env-gated; no-op by default)
            clean_body, _p1_info = p1_preprocess_body(clean_body, incoming_headers)
            preprocess_tokens_saved += _p1_info["tokens_saved"]
            # #143 Anthropic Extended-TTL 1-Hour Prompt Cache Support
            clean_body, ttl_upgraded = apply_extended_cache_ttl(clean_body, incoming_headers)
            if ttl_upgraded > 0:
                with self._lock:
                    self.stats["cache_ttl_1h_upgrades"] += ttl_upgraded

        # Step 2 (Tier 0a — #26 Semantic Memo Cache + #59 Near-miss 0.85..0.94 verification via fusen-decision)
        _bypass_memo = _hdr_ci(incoming_headers or {}, "x-fusen-eval") == "1" or _hdr_ci(incoming_headers or {}, "x-fusen-memo-bypass") == "1"
        if not _bypass_memo and not tools and not has_images and prompt and len(clean_body.get("messages") or []) <= 2:
            hit = self.memo.get(prompt, enforce_readonly=True)
            if hit.hit and hit.response:
                with self._lock:
                    self.stats["tier0_memo_hits"] += 1
                resp_obj = (
                    _build_anthropic_response(requested_model, hit.response, trace_id, "tier_0_memo_cache")
                    if api_shape == "anthropic"
                    else _build_openai_response(requested_model, hit.response, trace_id, "tier_0_memo_cache")
                )
                self._record_done(trace_id, requested_model, "tier_0_memo_cache", "memo_cache", t0, cache_hit=True)
                cost_hdrs = self._compute_cost_overlay("tier_0_memo_cache", orig_in_tokens, preprocess_tokens_saved)
                raw = (_anthropic_to_sse(resp_obj) if api_shape == "anthropic" else _openai_to_sse(resp_obj)) if is_stream else json.dumps(resp_obj).encode("utf-8")
                ctype = "text/event-stream" if is_stream else "application/json"
                return 200, ctype, raw, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": "tier_0_memo_cache", **cost_hdrs}
            nm_ok, nm_resp, nm_sim = self._try_memo_near_miss_verify(prompt)
            if nm_ok and nm_resp:
                with self._lock:
                    self.stats["tier0_memo_hits"] += 1
                    self.stats["tier0_memo_near_miss_verified"] += 1
                resp_obj = (
                    _build_anthropic_response(requested_model, nm_resp, trace_id, "tier_0_memo_verified")
                    if api_shape == "anthropic"
                    else _build_openai_response(requested_model, nm_resp, trace_id, "tier_0_memo_verified")
                )
                self._record_done(trace_id, requested_model, "tier_0_memo_verified", "memo_cache_verified", t0, cache_hit=True)
                cost_hdrs = self._compute_cost_overlay("tier_0_memo_verified", orig_in_tokens, preprocess_tokens_saved)
                raw = (_anthropic_to_sse(resp_obj) if api_shape == "anthropic" else _openai_to_sse(resp_obj)) if is_stream else json.dumps(resp_obj).encode("utf-8")
                ctype = "text/event-stream" if is_stream else "application/json"
                return 200, ctype, raw, {
                    fg.TRACE_HEADER_NAME: trace_id,
                    "X-Fusen-Tier": "tier_0_memo_verified",
                    "X-Fusen-Memo-Similarity": str(nm_sim),
                    **cost_hdrs,
                }

        # Step 3 (Tier 0b — #6/#33 0-token `.wasm` Forge Primitive Intercept when no tools/images required)
        if not tools and not has_images and prompt:
            p_ok, p_ans, p_cap = self._try_forge_primitive(prompt)
            if p_ok:
                with self._lock:
                    self.stats["tier0_wasm_hits"] += 1
                resp_obj = (
                    _build_anthropic_response(requested_model, p_ans, trace_id, f"tier_0_wasm:{p_cap}")
                    if api_shape == "anthropic"
                    else _build_openai_response(requested_model, p_ans, trace_id, f"tier_0_wasm:{p_cap}")
                )
                self._record_done(trace_id, requested_model, f"tier_0_wasm:{p_cap}", p_cap, t0, cache_hit=True)
                cost_hdrs = self._compute_cost_overlay(f"tier_0_wasm:{p_cap}", orig_in_tokens, preprocess_tokens_saved)
                raw = (_anthropic_to_sse(resp_obj) if api_shape == "anthropic" else _openai_to_sse(resp_obj)) if is_stream else json.dumps(resp_obj).encode("utf-8")
                ctype = "text/event-stream" if is_stream else "application/json"
                return 200, ctype, raw, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": f"tier_0_wasm:{p_cap}", **cost_hdrs}

        # Step 4: Intelligent Tier 1 / Tier 2 / Tier 2.5 / Tier 3 Selection
        # Optional `fusen-max` -> AGY/Neon escalation when local models failed >=2x or caller requests Neon plan
        try:
            local_failures = int(incoming_headers.get("x-fusen-local-failures", "0") or 0)
        except Exception:
            local_failures = 0
        local_only_enforced = (
            _hdr_ci(incoming_headers, "x-loopgate-compliance").strip().lower() == "local_only"
            or os.environ.get("LOOPGATE_LOCAL_ONLY", "0").strip() == "1"
        )
        if not local_only_enforced and parse_fusen_mode(requested_model) == "max" and (
            local_failures >= 2 or incoming_headers.get("x-fusen-escalate-agy") == "1"
        ):
            esc_prompt = prompt
            if os.environ.get("LOOPGATE_DLP_DISABLED", "0").strip() != "1":
                esc_wrapped, dlp_hits = _apply_cloud_dlp_redaction({"messages": [{"role": "user", "content": prompt}]})
                if dlp_hits > 0:
                    esc_prompt = esc_wrapped["messages"][0]["content"]
                    with self._lock:
                        self.stats["dlp_redactions_total"] = int(self.stats.get("dlp_redactions_total", 0)) + dlp_hits
            esc_code, esc_res = self.handle_escalate_agy(
                {
                    "prompt": esc_prompt,
                    "reason": f"local_failed_{local_failures}x" if local_failures >= 2 else "fusen_max_neon_plan",
                    "effort": incoming_headers.get("x-fusen-agy-effort") or "high",
                    "trace_id": trace_id,
                }
            )
            if esc_code == 200 and esc_res.get("ok"):
                txt = str(esc_res.get("response") or "")
                u = esc_res.get("usage") or {}
                in_t = int(u.get("input_tokens") or 0)
                out_t = int(u.get("output_tokens") or max(1, len(txt) // 4))
                resp_obj = (
                    _build_anthropic_response(requested_model, txt, trace_id, "tier_3_agy_neon", in_t, out_t)
                    if api_shape == "anthropic"
                    else _build_openai_response(requested_model, txt, trace_id, "tier_3_agy_neon", in_t, out_t)
                )
                resp_obj["agy_escalation"] = {
                    "backend": esc_res.get("backend"),
                    "conversation_id": esc_res.get("conversation_id"),
                    "latency_ms": esc_res.get("latency_ms"),
                }
                self._record_done(trace_id, requested_model, "tier_3_agy_neon", "gemini-4-neon", t0)
                raw = (_anthropic_to_sse(resp_obj) if api_shape == "anthropic" else _openai_to_sse(resp_obj)) if is_stream else json.dumps(resp_obj).encode("utf-8")
                ctype = "text/event-stream" if is_stream else "application/json"
                return 200, ctype, raw, {
                    fg.TRACE_HEADER_NAME: trace_id,
                    "X-Fusen-Tier": "tier_3_agy_neon",
                    "X-Fusen-Target-Model": "gemini-4-neon",
                }

        plan = self.select_target(requested_model, clean_body, prompt, incoming_headers=incoming_headers)
        # Wave 17: Hard `$0 Cloud / local_only` compliance lock (`X-Loopgate-Compliance: local_only` or env)
        if local_only_enforced:
            with self._lock:
                self.stats["compliance_local_only_enforced"] = int(self.stats.get("compliance_local_only_enforced", 0)) + 1
            plan = {**plan, "allow_cloud": False}
            if plan.get("upstream") not in (
                "gpu0_inkling", "gpu1_cere_t4", "megapc_5090_vllm", "megapc_5090",
                "megapc_5090_vision", "cere_vision", "evo_vllm", "loopgate_qwen",
            ):
                plan = {**plan, "upstream": "gpu0_inkling", "tier": "tier_1_inkling_local_only", "upstream_model": "Qwen4-35B-A3B"}
        # Fast Neon (`agy-neon-bridge` :18498) escalation option before slow Sonnet/Opus:
        # tool-less Tier 3 auto turns (plan_arch, or >=2 local failures) go to agy --print
        # (pure text/plan) unless the caller opts out with `x-fusen-no-neon: 1`.
        # Tool-calling turns NEVER take this path — they continue on the Anthropic-wire upstream.
        has_tools = bool(body.get("tools") or clean_body.get("tools"))
        if (
            plan.get("allow_cloud", True)
            and os.environ.get("FUSEN_PREFER_NEON_ESCALATION", "1") == "1"
            and parse_fusen_mode(requested_model) == "auto"
            and not has_tools
            and incoming_headers.get("x-fusen-no-neon", "").strip() != "1"
            and (
                (plan.get("tier") == "tier_3_frontier_opus" and plan.get("phase") == "plan_arch")
                or local_failures >= 2
                or bool(plan.get("prefer_neon"))
            )
        ):
            esc_prompt = prompt
            if os.environ.get("LOOPGATE_DLP_DISABLED", "0").strip() != "1":
                esc_wrapped, dlp_hits = _apply_cloud_dlp_redaction({"messages": [{"role": "user", "content": prompt}]})
                if dlp_hits > 0:
                    esc_prompt = esc_wrapped["messages"][0]["content"]
                    with self._lock:
                        self.stats["dlp_redactions_total"] = int(self.stats.get("dlp_redactions_total", 0)) + dlp_hits
            esc_code, esc_res = self.handle_escalate_agy(
                {
                    "prompt": esc_prompt,
                    "reason": f"local_failed_{local_failures}x" if local_failures >= 2 else "fusen_auto_neon_plan",
                    "effort": incoming_headers.get("x-fusen-agy-effort") or "high",
                    "trace_id": trace_id,
                }
            )
            if esc_code == 200 and esc_res.get("ok"):
                with self._lock:
                    self.stats["sonnet_escalations_avoided"] += 1
                txt = str(esc_res.get("response") or "")
                u = esc_res.get("usage") or {}
                in_t = int(u.get("input_tokens") or 0)
                out_t = int(u.get("output_tokens") or max(1, len(txt) // 4))
                resp_obj = (
                    _build_anthropic_response(requested_model, txt, trace_id, "tier_3_agy_neon", in_t, out_t)
                    if api_shape == "anthropic"
                    else _build_openai_response(requested_model, txt, trace_id, "tier_3_agy_neon", in_t, out_t)
                )
                resp_obj["agy_escalation"] = {
                    "backend": esc_res.get("backend"),
                    "conversation_id": esc_res.get("conversation_id"),
                    "latency_ms": esc_res.get("latency_ms"),
                }
                self._record_done(trace_id, requested_model, "tier_3_agy_neon", "gemini-4-neon", t0)
                raw = (_anthropic_to_sse(resp_obj) if api_shape == "anthropic" else _openai_to_sse(resp_obj)) if is_stream else json.dumps(resp_obj).encode("utf-8")
                ctype = "text/event-stream" if is_stream else "application/json"
                return 200, ctype, raw, {
                    fg.TRACE_HEADER_NAME: trace_id,
                    "X-Fusen-Tier": "tier_3_agy_neon",
                    "X-Fusen-Target-Model": "gemini-4-neon",
                }
        # #80: Apply adaptive max_tokens clamp for `ops_parse_commit` turns
        if plan.get("adaptive_max_tokens") is not None:
            clean_body = {**clean_body, "max_tokens": int(plan["adaptive_max_tokens"])}
            with self._lock:
                self.stats["max_tokens_clamped"] += 1
        clean_body, budget_hdrs = self._apply_adaptive_token_budget(plan, clean_body, incoming_headers, api_shape)
        # Normalize local-upstream incompatible request fields before forwarding:
        # 1. Local Inkling/Cere servers reject output_config.effort="high"|"xhigh"|"max"
        #    with HTTP 400 (m212 D13), breaking claude-code default high-effort turns.
        # 2. Anthropic-wire validators require thinking.budget_tokens when thinking.type=="enabled",
        #    breaking deepseek-harness when it sends {"type":"enabled"} without budget_tokens.
        if (
            not plan.get("allow_cloud")
            or not tier_supports_effort_high(str(plan.get("tier") or ""))
            or plan.get("upstream") in ("gpu0_inkling", "gpu1_cere_t4", "megapc_5090_vllm", "megapc_5090", "evo_vllm")
        ):
            oc = clean_body.get("output_config")
            if isinstance(oc, dict) and str(oc.get("effort") or "").strip().lower() in ("high", "xhigh", "max"):
                clean_body = {**clean_body, "output_config": {**oc, "effort": "medium"}}
        th = clean_body.get("thinking")
        if (
            isinstance(th, dict)
            and str(th.get("type") or "").strip().lower() == "enabled"
            and th.get("budget_tokens") is None
        ):
            default_budget = int(os.environ.get("FUSEN_DEFAULT_THINKING_BUDGET", "4096"))
            clean_body = {**clean_body, "thinking": {**th, "budget_tokens": default_budget}}
        endpoint_suffix = "/v1/messages" if api_shape == "anthropic" else "/v1/chat/completions"
        trace_hdrs = {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Upstream": "1", "X-Fusen-Requested-Model": requested_model}

        # Try primary target
        try:
            if plan["upstream"] == "google_gemini":
                g_key = _load_gemini_api_key()
                if not g_key:
                    err = json.dumps(
                        {
                            "error": {
                                "type": "gemini_api_key_missing",
                                "message": "Set GEMINI_API_KEY in /etc/axon-fusen/gemini.env (chmod 600) to enable Google Gemini models in Loopgate.",
                            }
                        }
                    ).encode("utf-8")
                    cost_hdrs = self._compute_cost_overlay("tier_3_error", orig_in_tokens, preprocess_tokens_saved)
                    return 401, "application/json", err, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": "gemini_unconfigured", **cost_hdrs}
                gemini_body = clean_body
                gemini_extra_hdrs: dict[str, str] = {}
                if os.environ.get("LOOPGATE_DLP_DISABLED", "0").strip() != "1":
                    gemini_body, g_dlp_hits = _apply_cloud_dlp_redaction(clean_body)
                    if g_dlp_hits > 0:
                        with self._lock:
                            self.stats["dlp_redactions_total"] = int(self.stats.get("dlp_redactions_total", 0)) + g_dlp_hits
                        gemini_extra_hdrs["X-Loopgate-DLP-Redacted"] = str(g_dlp_hits)
                resolved_gemini_model = resolve_gemini_upstream_model(str(plan["upstream_model"]))
                code, ctype, raw = self._call_openai_compatible_and_adapt(
                    url=DEFAULT_GEMINI_API_URL,
                    model=resolved_gemini_model,
                    api_key=g_key,
                    api_shape=api_shape,
                    clean_body=gemini_body,
                    requested_model=requested_model,
                    trace_id=trace_id,
                    tier=plan["tier"],
                    is_stream=is_stream,
                )
                with self._lock:
                    if plan["tier"] == "tier_2_5_gemini_flash_longctx":
                        self.stats["tier2_5_gemini_flash"] += 1
                    else:
                        self.stats["tier3_gemini"] += 1
                self._record_done(trace_id, requested_model, plan["tier"], resolved_gemini_model, t0)
                cost_hdrs = self._compute_cost_overlay(plan["tier"], orig_in_tokens, preprocess_tokens_saved)
                return code, ctype, raw, {
                    fg.TRACE_HEADER_NAME: trace_id,
                    "X-Fusen-Tier": plan["tier"],
                    "X-Fusen-Target-Model": resolved_gemini_model,
                    **cost_hdrs,
                    **gemini_extra_hdrs,
                }

            if plan["upstream"] == "muse_local":
                code, ctype, raw = self._call_openai_compatible_and_adapt(
                    url=f"{self.muse_local_url}/v1/chat/completions",
                    model=self.muse_local_model,
                    api_key="local",
                    api_shape=api_shape,
                    clean_body=clean_body,
                    requested_model=requested_model,
                    trace_id=trace_id,
                    tier="tier_2_muse_local",
                    is_stream=is_stream,
                )
                with self._lock:
                    self.stats["tier2_muse_local"] += 1
                self._record_done(trace_id, requested_model, "tier_2_muse_local", f"muse-local/{self.muse_local_model}", t0)
                cost_hdrs = self._compute_cost_overlay("tier_2_muse_local", orig_in_tokens, preprocess_tokens_saved)
                return code, ctype, raw, {
                    fg.TRACE_HEADER_NAME: trace_id,
                    "X-Fusen-Tier": "tier_2_muse_local",
                    "X-Fusen-Target-Model": f"muse-local/{self.muse_local_model}",
                    **({"X-Loopgate-Compliance": "local_only"} if local_only_enforced else {}),
                    **cost_hdrs,
                }

            if plan["upstream"] == "evo_vllm":
                evo_in_blackout, _evo_meta = is_evo_blackout_et()
                if evo_in_blackout:
                    self._record_failover_reason("evo_blackout_0350_0705_et")
                    if not plan.get("allow_cloud"):
                        plan = {
                            **plan,
                            "upstream": "gpu0_inkling",
                            "tier": "tier_1_inkling_local_only",
                            "upstream_model": "Qwen4-35B-A3B",
                        }
                    else:
                        plan = {
                            **plan,
                            "upstream": "loopgate_qwen",
                            "tier": "tier_2_qwen_local",
                            "upstream_model": "claude-qwen",
                        }
                else:
                    code, ctype, raw = self._dispatch_evo(
                        api_shape=api_shape,
                        clean_body=clean_body,
                        requested_model=requested_model,
                        trace_id=trace_id,
                        tier=plan.get("tier") or "tier_2_cere_evo",
                        is_stream=is_stream,
                    )
                    self._record_done(trace_id, requested_model, "tier_2_cere_evo", "evo/Qwen4-35B-A3B", t0)
                    cost_hdrs = self._compute_cost_overlay("tier_2_cere_evo", orig_in_tokens, preprocess_tokens_saved)
                    return code, ctype, raw, {
                        fg.TRACE_HEADER_NAME: trace_id,
                        "X-Fusen-Tier": "tier_2_cere_evo",
                        "X-Fusen-Target-Model": "evo/Qwen4-35B-A3B",
                        **({"X-Loopgate-Compliance": "local_only"} if local_only_enforced else {}),
                        **cost_hdrs,
                    }

            if plan["upstream"] == "megapc_5090_vision":
                # 2-Stage Perception-First Visual PRM
                _use_vision_prm = (not is_stream and has_images and bool(prompt))
                if _use_vision_prm:
                    try:
                        from multimodal_3d_video_slots import select_best_spatial_vlm
                        _vlm_sel = select_best_spatial_vlm(self.megapc_url, fallback=self.megapc_vision_model)
                        _primary_vlm = str(_vlm_sel.get("primary") or self.megapc_vision_model)
                        _secondary_eye = str(_vlm_sel.get("secondary") or "gemma4:e4b")
                        from decision_prm_engine import build_visual_perception_prompt, build_visual_reasoning_prompt, compute_multiframe_ego_motion_sensor
                        # Count actual image blocks in the last user message
                        _last_user_msg = next((m for m in reversed(clean_body.get("messages") or [])
                                               if isinstance(m, dict) and m.get("role") == "user"), None)
                        _img_blocks: list[dict[str, Any]] = []
                        if _last_user_msg is not None and isinstance(_last_user_msg.get("content"), list):
                            _img_blocks = [b for b in (_last_user_msg.get("content") or [])
                                           if isinstance(b, dict) and b.get("type") in ("image", "image_url", "input_image")]
                        n_imgs = len(_img_blocks)
                        # Downscale image blocks before the MegaPC VLM call to cut latency & avoid OOM.
                        _img_blocks_vlm = _img_blocks
                        try:
                            from multimodal_3d_video_slots import downscale_image_blocks
                            _img_blocks_vlm = downscale_image_blocks(_img_blocks, max_side=(768 if len(_img_blocks) == 1 else 640), quality=84)
                        except Exception:
                            _img_blocks_vlm = _img_blocks
                        # Compute optical flow / 3D metric depth BEFORE the VLM call when >=2 images.
                        optical_flow = ""
                        stage1_facts = ""
                        _msgs = [m for m in (clean_body.get("messages") or []) if isinstance(m, dict) and m.get("role") != "user"]
                        stage1_body: dict[str, Any] | None = None
                        if n_imgs >= 2 and not any(_tok in prompt for _tok in ("Video Transcript:", "Video Domain:", "\nTranscript:")):
                            try:
                                from metric_3d_reconstructor_slot import reconstruct_multiview_topdown_map
                                _r3d = reconstruct_multiview_topdown_map(_img_blocks, use_neural=True)
                                if _r3d.get("ok") and _r3d.get("report_text"):
                                    optical_flow = str(_r3d["report_text"])
                            except Exception:
                                optical_flow = ""
                            if not optical_flow:
                                try:
                                    optical_flow = compute_multiframe_ego_motion_sensor(_img_blocks) or ""
                                except Exception:
                                    optical_flow = ""
                        # Direct pixel-grounded 32B fast path: one call, zero blind Stage-2 loss.
                        if n_imgs >= 2 and _vlm_sel.get("has_32b"):
                            try:
                                _direct_prompt = (optical_flow + "\n\n" if optical_flow else "") + prompt
                                _direct_body = {
                                    "model": _primary_vlm,
                                    "messages": _msgs + [{"role": "user", "content": [{"type": "text", "text": _direct_prompt}] + _img_blocks_vlm}],
                                    "max_tokens": 1600, "temperature": 0.0,
                                }
                                c1d, ct1d, r1d = self._call_openai_compatible_and_adapt(
                                    url=f"{self.megapc_url}/v1/chat/completions", model=_primary_vlm,
                                    api_key="ollama", api_shape="openai", clean_body=_direct_body,
                                    requested_model=requested_model, trace_id=trace_id, tier=plan["tier"], is_stream=False,
                                )
                                if c1d == 200:
                                    _oaid = json.loads(r1d.decode("utf-8"))
                                    _direct_txt = str(((_oaid.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
                                    if "FINAL_ANSWER" in _direct_txt.upper():
                                        with self._lock:
                                            self.stats["tier2_megapc_5090_vision"] += 1
                                        self._record_done(trace_id, requested_model, plan["tier"], f"megapc-5090/{plan['upstream_model']}", t0)
                                        cost_hdrs = self._compute_cost_overlay(plan["tier"], orig_in_tokens, preprocess_tokens_saved)
                                        return 200, "application/json", r1d, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": plan["tier"],
                                                          "X-Fusen-Target-Model": f"megapc-5090/{plan['upstream_model']}", **cost_hdrs}
                                    stage1_facts = _direct_txt
                            except Exception:
                                stage1_facts = ""
                        if not stage1_facts:
                            stage1_prompt = build_visual_perception_prompt(prompt, n_imgs)
                            if _last_user_msg is not None:
                                stage1_body = {**clean_body, "messages": _msgs + [{"role": "user", "content": [{"type": "text", "text": stage1_prompt}] + _img_blocks_vlm}], "max_tokens": 1100, "temperature": 0.0}
                            else:
                                stage1_body = {**clean_body, "messages": [{"role": "user", "content": stage1_prompt}], "max_tokens": 1100, "temperature": 0.0}
                            for _cand_vlm in ([_primary_vlm] if _primary_vlm == self.megapc_vision_model else [_primary_vlm, self.megapc_vision_model]):
                                try:
                                    c1, ct1, r1 = self._call_openai_compatible_and_adapt(
                                        url=f"{self.megapc_url}/v1/chat/completions", model=_cand_vlm,
                                        api_key="ollama", api_shape="openai", clean_body=stage1_body,
                                        requested_model=requested_model, trace_id=trace_id, tier=plan["tier"], is_stream=False,
                                    )
                                    if c1 == 200:
                                        _oai = json.loads(r1.decode("utf-8"))
                                        stage1_facts = str(((_oai.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
                                        if stage1_facts:
                                            break
                                except Exception:
                                    continue
                        stage1_facts_eye2 = ""
                        # Second independent VLM eye only when 32B is unavailable or first-pass facts are thin (avoids 32GB VRAM thrashing on MegaPC).
                        _want_eye2 = ((not _vlm_sel.get("has_32b")) and n_imgs >= 2) or (len(stage1_facts) < 120)
                        if _want_eye2 and _secondary_eye and _secondary_eye != _primary_vlm:
                            try:
                                _eye2_msgs = stage1_body["messages"] if stage1_body is not None else (_msgs + [{"role": "user", "content": [{"type": "text", "text": build_visual_perception_prompt(prompt, n_imgs)}] + _img_blocks_vlm}])
                                _eye2_body = {
                                    "model": _secondary_eye,
                                    "messages": _eye2_msgs,
                                    "max_tokens": 700,
                                    "temperature": 0.0,
                                }
                                c2e, ct2e, r2e = self._call_openai_compatible_and_adapt(
                                    url=f"{self.megapc_url}/v1/chat/completions", model=_secondary_eye,
                                    api_key="ollama", api_shape="openai", clean_body=_eye2_body,
                                    requested_model=requested_model, trace_id=trace_id, tier=plan["tier"], is_stream=False,
                                )
                                if c2e == 200:
                                    _oai2 = json.loads(r2e.decode("utf-8"))
                                    stage1_facts_eye2 = str(((_oai2.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
                            except Exception:
                                stage1_facts_eye2 = ""
                        if stage1_facts:
                            stage2_prompt = build_visual_reasoning_prompt(
                                prompt, stage1_facts, second_facts=stage1_facts_eye2, optical_flow=optical_flow,
                            )
                            stage2_body = {
                                **clean_body,
                                "messages": _msgs + [{"role": "user", "content": stage2_prompt}],
                                "max_tokens": 2560,
                                "thinking_budget": 1536,
                                "separate_reasoning": False,
                                "chat_template_kwargs": {**(clean_body.get("chat_template_kwargs") or {}), "enable_thinking": True},
                            }
                            c2, ct2, r2 = self._call_openai_compatible_and_adapt(
                                url=f"{self.gpu0_url}/v1/chat/completions", model="Qwen4-35B-A3B", api_key=self.gpu0_token or "",
                                api_shape=api_shape,
                                clean_body=stage2_body,
                                requested_model=requested_model, trace_id=trace_id, tier=plan["tier"], is_stream=False,
                            )
                            if c2 == 200:
                                with self._lock:
                                    self.stats["tier2_megapc_5090_vision"] += 1
                                self._record_done(trace_id, requested_model, plan["tier"], f"megapc-5090/{plan['upstream_model']}", t0)
                                cost_hdrs = self._compute_cost_overlay(plan["tier"], orig_in_tokens, preprocess_tokens_saved)
                                return c2, ct2, r2, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": plan["tier"],
                                                     "X-Fusen-Target-Model": f"megapc-5090/{plan['upstream_model']}", **cost_hdrs}
                    except Exception:
                        pass
                v_model = plan["upstream_model"]
                try:
                    code, ctype, raw = self._call_openai_compatible_and_adapt(
                        url=f"{self.megapc_url}/v1/chat/completions",
                        model=v_model,
                        api_key="ollama",
                        api_shape=api_shape,
                        clean_body=clean_body,
                        requested_model=requested_model,
                        trace_id=trace_id,
                        tier=plan["tier"],
                        is_stream=is_stream,
                    )
                except Exception:
                    v_model = plan.get("vision_fallback_model") or self.megapc_vision_fallback_model
                    code, ctype, raw = self._call_openai_compatible_and_adapt(
                        url=f"{self.megapc_url}/v1/chat/completions",
                        model=v_model,
                        api_key="ollama",
                        api_shape=api_shape,
                        clean_body=clean_body,
                        requested_model=requested_model,
                        trace_id=trace_id,
                        tier=plan["tier"],
                        is_stream=is_stream,
                    )
                with self._lock:
                    self.stats["tier2_megapc_5090_vision"] += 1
                self._record_done(trace_id, requested_model, plan["tier"], f"megapc-5090/{v_model}", t0)
                cost_hdrs = self._compute_cost_overlay(plan["tier"], orig_in_tokens, preprocess_tokens_saved)
                return code, ctype, raw, {
                    fg.TRACE_HEADER_NAME: trace_id,
                    "X-Fusen-Tier": plan["tier"],
                    "X-Fusen-Target-Model": f"megapc-5090/{v_model}",
                    **cost_hdrs,
                }

            if plan["upstream"] == "cere_vision" and self.cere_vision_url:
                code, ctype, raw = self._call_openai_compatible_and_adapt(
                    url=f"{self.cere_vision_url}/v1/chat/completions",
                    model=plan["upstream_model"],
                    api_key="",
                    api_shape=api_shape,
                    clean_body=clean_body,
                    requested_model=requested_model,
                    trace_id=trace_id,
                    tier=plan["tier"],
                    is_stream=is_stream,
                )
                self._record_done(trace_id, requested_model, plan["tier"], plan["upstream_model"], t0)
                cost_hdrs = self._compute_cost_overlay(plan["tier"], orig_in_tokens, preprocess_tokens_saved)
                return code, ctype, raw, {
                    fg.TRACE_HEADER_NAME: trace_id,
                    "X-Fusen-Tier": plan["tier"],
                    "X-Fusen-Target-Model": plan["upstream_model"],
                    **cost_hdrs,
                }

            if plan["upstream"] == "megapc_5090_vllm":
                if self._is_tier_circuit_open("tier_2_megapc_5090_vllm"):
                    self._record_failover_reason("megapc_vllm_circuit_open")
                    raise RuntimeError("tier_2_megapc_5090_vllm circuit breaker open")
                try:
                    code, ctype, raw = self._dispatch_megapc_vllm(
                        api_shape=api_shape,
                        clean_body=clean_body,
                        requested_model=requested_model,
                        trace_id=trace_id,
                        tier=plan["tier"],
                        is_stream=is_stream,
                    )
                    self._record_tier_success("tier_2_megapc_5090_vllm")
                except Exception:
                    self._record_tier_failure("tier_2_megapc_5090_vllm")
                    self._record_failover_reason("megapc_vllm_primary_err")
                    raise
                with self._lock:
                    self.stats["tier2_megapc_5090_vllm"] += 1
                self._record_done(trace_id, requested_model, plan["tier"], f"megapc-5090-vllm/{self.megapc_vllm_model}", t0)
                cost_hdrs = self._compute_cost_overlay(plan["tier"], orig_in_tokens, preprocess_tokens_saved)
                return code, ctype, raw, {
                    fg.TRACE_HEADER_NAME: trace_id,
                    "X-Fusen-Tier": plan["tier"],
                    "X-Fusen-Target-Model": f"megapc-5090-vllm/{self.megapc_vllm_model}",
                    **({"X-Loopgate-Compliance": "local_only"} if local_only_enforced else {}),
                    **cost_hdrs,
                }

            if plan["upstream"] == "gpu0_inkling":
                # #63: Optional speculative parallel hedge when GPU 0 has >=2 active streams
                hedge_enabled = (
                    os.environ.get("FUSEN_SPECULATIVE_HEDGE") == "1"
                    or incoming_headers.get("x-fusen-hedge") == "1"
                )
                extra_out: dict[str, str] = {}
                target_label = str(plan.get("upstream_model") or "Qwen4-35B-A3B")
                selected_tier = plan["tier"]
                already_streamed = False
                if hedge_enabled and not is_stream and self.load_balancer.should_hedge("gpu0_inkling", "megapc_5090_vllm"):
                    winner, code, ctype, raw = self._hedged_local_dispatch(
                        api_shape, endpoint_suffix, clean_body, requested_model, trace_id, incoming_headers, trace_hdrs
                    )
                    extra_out["X-Fusen-Hedged"] = winner
                    with self._lock:
                        self.stats["hedged_wins"] += 1
                        if winner == "megapc_5090_vllm":
                            self.stats["tier2_megapc_5090_vllm"] += 1
                            target_label = f"megapc-5090-vllm/{self.megapc_vllm_model}"
                            selected_tier = "tier_2_megapc_5090_vllm_hedged"
                        else:
                            self.stats["tier1_inkling_gpu0"] += 1
                else:
                    pre_cost_hdrs = self._compute_cost_overlay(selected_tier, orig_in_tokens, preprocess_tokens_saved) if (is_stream and stream_writer is not None) else {}
                    stream_resp_hdrs = self._enrich_rsi_headers(
                        {
                            fg.TRACE_HEADER_NAME: trace_id,
                            "X-Fusen-Tier": selected_tier,
                            "X-Fusen-Target-Model": target_label,
                            **({"X-Loopgate-Compliance": "local_only"} if local_only_enforced else {}),
                            **pre_cost_hdrs,
                        },
                        requested_model,
                        confidence=plan.get("decision_confidence"),
                    )
                    code, ctype, raw, already_streamed = self._dispatch_gpu0_inkling(
                        api_shape,
                        endpoint_suffix,
                        clean_body,
                        incoming_headers,
                        trace_hdrs,
                        stream_writer=stream_writer if is_stream else None,
                        response_headers=stream_resp_hdrs,
                    )
                    if not already_streamed and code in (401, 429, 502, 503, 504, 529):
                        raise _UpstreamOverloadedError(code, raw.decode("utf-8", errors="ignore")[:160])
                    with self._lock:
                        self.stats["tier1_inkling_gpu0"] += 1
                    if already_streamed:
                        (_s_tot_tok, _s_cached_tok), _s_u_src, _s_u_err = _extract_response_usage_tokens(raw)
                        _pref_hit = self._check_and_record_prefix_reuse(selected_tier, clean_body)
                        self._record_done(
                            trace_id,
                            requested_model,
                            selected_tier,
                            target_label,
                            t0,
                            cache_hit=_s_cached_tok > 0,
                            tokens=_s_tot_tok,
                            cached_tokens=_s_cached_tok,
                            prefix_reuse_hit=_pref_hit,
                        )
                        return code, ctype, b"", {**stream_resp_hdrs, "X-Fusen-Streamed": "1"}

                if not already_streamed and code == 200:
                    raw = self._normalize_empty_oai_content(raw)
                    g_fin, raw = self._maybe_graceful_finalize_gpu0(
                        api_shape, endpoint_suffix, plan, clean_body, trace_hdrs, code, raw, is_stream
                    )
                    if g_fin:
                        extra_out["X-Fusen-Graceful-Finalized"] = "1"
                    fg_status, raw = self._maybe_format_guard_gpu0(
                        api_shape, endpoint_suffix, prompt, clean_body, incoming_headers, trace_hdrs, code, raw, is_stream
                    )
                    if fg_status in ("deterministic", "repaired"):
                        extra_out["X-Fusen-Format-Guard"] = fg_status
                    tir_status, raw = self._maybe_python_tir_gpu0(
                        api_shape, endpoint_suffix, prompt, plan, clean_body, incoming_headers, trace_hdrs, code, raw, is_stream
                    )
                    if tir_status == "verified":
                        extra_out["X-Fusen-Python-TIR"] = "verified"
                    cs_status, raw = self._maybe_code_sandbox_tir_gpu0(
                        api_shape, endpoint_suffix, prompt, clean_body, incoming_headers, trace_hdrs, code, raw, is_stream
                    )
                    if cs_status in ("verified", "repaired"):
                        extra_out["X-Fusen-Code-TIR"] = cs_status
                    dp_status, raw = self._maybe_diff_prm_gpu0(
                        api_shape, endpoint_suffix, prompt, clean_body, incoming_headers, trace_hdrs, code, raw, is_stream
                    )
                    if dp_status in ("verified", "repaired"):
                        extra_out["X-Fusen-Diff-PRM"] = dp_status
                    tg_status, raw = self._maybe_tool_call_guard_gpu0(
                        api_shape, prompt, clean_body, code, raw, is_stream
                    )
                    if tg_status == "repaired":
                        extra_out["X-Fusen-Tool-Guard"] = "repaired"
                    if tir_status != "verified":
                        rt_status, raw = self._maybe_mcq_redteam_gpu0(
                            api_shape, endpoint_suffix, prompt, plan, clean_body, incoming_headers, trace_hdrs, code, raw, is_stream
                        )
                        if rt_status in ("agreed", "resolved"):
                            extra_out["X-Fusen-RedTeam"] = rt_status
                    _a7 = plan.get("adaptive_7axis")
                    if isinstance(_a7, dict):
                        try:
                            from adaptive_compute_policy import policy_to_headers as _p7h
                            extra_out.update(_p7h(_a7))
                        except Exception:
                            pass
                if budget_hdrs:
                    extra_out.update(budget_hdrs)

                # #52: Optional post-turn escalation critic (never for fusen-local!)
                escalated, code, ctype, raw = self._maybe_post_critic_escalate(
                    api_shape, prompt, plan, clean_body, incoming_headers, trace_hdrs, endpoint_suffix, code, ctype, raw, is_stream
                )
                if escalated:
                    selected_tier = "tier_3_post_critic_escalated"
                    target_label = "claude-sonnet-5-5"
                    extra_out["X-Fusen-Post-Critic"] = "escalated"
                else:
                    if not _bypass_memo:
                        self._maybe_memo_store(api_shape, prompt, tools, is_stream, code, raw)
                (_tot_tok, _cached_tok), _u_src, _u_err = _extract_response_usage_tokens(raw)
                _pref_hit = self._check_and_record_prefix_reuse(selected_tier, clean_body)
                self._record_done(
                    trace_id,
                    requested_model,
                    selected_tier,
                    target_label,
                    t0,
                    cache_hit=_cached_tok > 0,
                    tokens=_tot_tok,
                    cached_tokens=_cached_tok,
                    prefix_reuse_hit=_pref_hit,
                )
                cost_hdrs = self._compute_cost_overlay(selected_tier, orig_in_tokens, preprocess_tokens_saved)
                if local_only_enforced:
                    extra_out["X-Loopgate-Compliance"] = "local_only"
                return code, ctype, raw, {
                    fg.TRACE_HEADER_NAME: trace_id,
                    "X-Fusen-Tier": selected_tier,
                    "X-Fusen-Target-Model": target_label,
                    **cost_hdrs,
                    **extra_out,
                }

            # Loopgate local Qwen or Frontier dispatch (always rewrites `model` to concrete target to prevent loops!)
            up_model = plan["upstream_model"]
            is_loopgate_qwen = bool(plan.get("upstream") == "loopgate_qwen" or up_model == "claude-qwen")
            if not plan["allow_cloud"] and not is_loopgate_qwen:
                raise RuntimeError("fusen-local refused cloud dispatch")
            use_qwen_tee = bool(up_model == "claude-qwen" and self.qwen_tee_url)
            loop_gear_enabled = cere_loop_gear_enabled()
            loop_gear: int | None = None
            loop_gear_hdrs: dict[str, str] = {}
            qwen_extra_hdrs = dict(trace_hdrs)
            if loop_gear_enabled and (is_loopgate_qwen or use_qwen_tee):
                task_mode_hdr = _hdr_ci(incoming_headers, "x-fusen-task-mode")
                diag_hdr_raw = _hdr_ci(incoming_headers, "x-cere-diag-code")
                in_repo_hdr = _hdr_ci(incoming_headers, "x-fusen-in-repo").lower() in ("1", "true", "yes")
                diag_hdr_val: int | None = None
                if diag_hdr_raw:
                    try:
                        parsed_dc = int(diag_hdr_raw)
                        if 1 <= parsed_dc <= 63:
                            diag_hdr_val = parsed_dc
                    except ValueError:
                        diag_hdr_val = None
                if task_mode_hdr:
                    explicit_g = _hdr_ci(incoming_headers, "x-cere-loop-gear")
                    hard_g = 2 if explicit_g == "2" else 3
                    v5_hdrs = select_looped_v5_headers(
                        mode=task_mode_hdr,
                        diag_code=diag_hdr_val,
                        in_repo=in_repo_hdr,
                        hard_gear=hard_g,
                    )
                    qwen_extra_hdrs.update(v5_hdrs)
                    loop_gear = int(v5_hdrs["X-Cere-Loop-Gear"])
                    loop_gear_hdrs["X-Fusen-Loop-Gear"] = str(loop_gear)
                    if "X-Cere-Diag-Code" in v5_hdrs:
                        loop_gear_hdrs["X-Fusen-Diag-Code"] = v5_hdrs["X-Cere-Diag-Code"]
                else:
                    loop_gear, _loop_gear_reason = select_cere_loop_gear(
                        clean_body, incoming_headers, prompt=prompt
                    )
                    qwen_extra_hdrs["X-Cere-Loop-Gear"] = str(loop_gear)
                    loop_gear_hdrs["X-Fusen-Loop-Gear"] = str(loop_gear)
                    if diag_hdr_val is not None and loop_gear >= 2:
                        qwen_extra_hdrs["X-Cere-Diag-Code"] = str(diag_hdr_val)
                        loop_gear_hdrs["X-Fusen-Diag-Code"] = str(diag_hdr_val)
                with self._lock:
                    gear_key = f"loop_gear_{loop_gear}"
                    self.stats[gear_key] = int(self.stats.get(gear_key, 0)) + 1
            if use_qwen_tee:
                target_base_url = self.qwen_tee_url
                up_payload = sanitize_qwen4_payload(clean_body, target_model="Qwen3.8-Flash-Next", api_shape=api_shape)
                fwd_headers = filter_qwen_tee_headers(incoming_headers, loop_gear_enabled=loop_gear_enabled)
            else:
                target_base_url = self.loopgate_url
                up_payload = {**clean_body, "model": up_model}
                if is_loopgate_qwen and not loop_gear_enabled:
                    fwd_headers = {
                        k: v
                        for k, v in incoming_headers.items()
                        if k.lower() not in ("x-cere-loop-gear", "x-cere-diag-code")
                    }
                else:
                    fwd_headers = incoming_headers
            selected_tier = plan["tier"]
            extra_out: dict[str, str] = {**loop_gear_hdrs}
            if local_only_enforced:
                extra_out["X-Loopgate-Compliance"] = "local_only"

            # #818/#819/#821 — canonical prefix hashing and semantic cache key
            semantic_key = ""
            prefix_hit = False
            cache_hit = False
            try:
                canon = canonicalize_prefix_view(clean_body)
                semantic_key = canon.get("semantic_key", "")
                if SharedPrefixCache is not None:
                    prefix_hit = SharedPrefixCache.acquire(clean_body)
                    cache_hit = SharedPrefixCache._shared_hits.get(semantic_key, 0) > 0
                    _record_prefix_reuse(semantic_key, cache_hit)
            except Exception:
                pass
            if semantic_key:
                extra_out["X-Fusen-Semantic-Key"] = semantic_key

            # Wave 17: Automatic DLP secret/PII redaction before any non-local cloud dispatch
            if not is_loopgate_qwen and not use_qwen_tee and os.environ.get("LOOPGATE_DLP_DISABLED", "0").strip() != "1":
                up_payload, dlp_hits = _apply_cloud_dlp_redaction(up_payload)
                if dlp_hits > 0:
                    with self._lock:
                        self.stats["dlp_redactions_total"] = int(self.stats.get("dlp_redactions_total", 0)) + dlp_hits
                    extra_out["X-Loopgate-DLP-Redacted"] = str(dlp_hits)

            if is_stream and stream_writer is not None:
                pre_cost_hdrs = self._compute_cost_overlay(selected_tier, orig_in_tokens, preprocess_tokens_saved)
                stream_resp_hdrs = self._enrich_rsi_headers(
                    {
                        fg.TRACE_HEADER_NAME: trace_id,
                        "X-Fusen-Tier": selected_tier,
                        "X-Fusen-Target-Model": up_model,
                        **({"X-Fusen-Qwen-Path": "loopgate-tee"} if use_qwen_tee else {}),
                        **extra_out,
                        **pre_cost_hdrs,
                    },
                    requested_model,
                    confidence=plan.get("decision_confidence"),
                )
                try:
                    code, ctype, raw, already_streamed = self._forward_http_stream(
                        f"{target_base_url}{endpoint_suffix}",
                        up_payload,
                        fwd_headers,
                        qwen_extra_hdrs,
                        stream_writer=stream_writer,
                        response_headers=stream_resp_hdrs,
                        timeout_s=240.0,
                    )
                except Exception:
                    if not use_qwen_tee:
                        raise
                    # Seamless fallback to Loopgate :3456 if :18308 tee is unreachable
                    code, ctype, raw, already_streamed = self._forward_http_stream(
                        f"{self.loopgate_url}{endpoint_suffix}",
                        {**clean_body, "model": up_model},
                        incoming_headers,
                        qwen_extra_hdrs,
                        stream_writer=stream_writer,
                        response_headers=stream_resp_hdrs,
                        timeout_s=240.0,
                    )
                if already_streamed:
                    with self._lock:
                        if up_model == "claude-qwen":
                            self.stats["tier2_qwen_local"] += 1
                        else:
                            self.stats["tier3_frontier"] += 1
                    self._record_done(trace_id, requested_model, selected_tier, up_model, t0)
                    return code, ctype, b"", {**stream_resp_hdrs, "X-Fusen-Streamed": "1"}
            else:
                try:
                    code, ctype, raw = self._forward_http(
                        f"{target_base_url}{endpoint_suffix}",
                        up_payload,
                        fwd_headers,
                        qwen_extra_hdrs,
                        timeout_s=240.0,
                    )
                except Exception:
                    if not use_qwen_tee:
                        raise
                    code, ctype, raw = self._forward_http(
                        f"{self.loopgate_url}{endpoint_suffix}",
                        {**clean_body, "model": up_model},
                        incoming_headers,
                        qwen_extra_hdrs,
                        timeout_s=240.0,
                    )
                if use_qwen_tee:
                    extra_out["X-Fusen-Qwen-Path"] = "loopgate-tee"

            if code in (401, 429, 529):
                raise _UpstreamOverloadedError(code, raw.decode("utf-8", errors="ignore")[:160])

            if up_model == "claude-qwen":
                with self._lock:
                    self.stats["tier2_qwen_local"] += 1
                escalated, code, ctype, raw = self._maybe_post_critic_escalate(
                    api_shape, prompt, plan, clean_body, incoming_headers, trace_hdrs, endpoint_suffix, code, ctype, raw, is_stream
                )
                if escalated:
                    selected_tier = "tier_3_post_critic_escalated"
                    up_model = "claude-sonnet-5-5"
                    extra_out["X-Fusen-Post-Critic"] = "escalated"
            else:
                with self._lock:
                    self.stats["tier3_frontier"] += 1
            (_tot_tok, _cached_tok), _u_src, _u_err = _extract_response_usage_tokens(raw)
            _pref_hit = self._check_and_record_prefix_reuse(selected_tier, clean_body)
            self._record_done(
                trace_id,
                requested_model,
                selected_tier,
                up_model,
                t0,
                cache_hit=_cached_tok > 0,
                tokens=_tot_tok,
                cached_tokens=_cached_tok,
                prefix_reuse_hit=_pref_hit,
            )
            cost_hdrs = self._compute_cost_overlay(selected_tier, orig_in_tokens, preprocess_tokens_saved)
            return code, ctype, raw, {
                fg.TRACE_HEADER_NAME: trace_id,
                "X-Fusen-Tier": selected_tier,
                "X-Fusen-Target-Model": up_model,
                **cost_hdrs,
                **extra_out,
            }

        except Exception as primary_exc:
            # For `fusen-local`: try private local fleet fallback (WireGuard 5090 vLLM -> 5090 Ollama -> NEVER cloud!)
            # Enforce capability gate: tool-bearing requests only fail over to tiers with `supports_tools=True`.
            has_tools = bool(clean_body.get("tools"))
            if not plan["allow_cloud"]:
                vllm_exc: Exception | None = None
                if (
                    not has_images
                    and plan["upstream"] != "megapc_5090_vllm"
                    and (not has_tools or tier_supports_tools("tier_2_megapc_5090_vllm"))
                ):
                    if self._is_tier_circuit_open("tier_2_megapc_5090_vllm"):
                        self._record_failover_reason("vllm_circuit_open")
                    else:
                        try:
                            code, ctype, raw = self._dispatch_megapc_vllm(
                                api_shape=api_shape,
                                clean_body=clean_body,
                                requested_model=requested_model,
                                trace_id=trace_id,
                                tier="tier_2_megapc_5090_vllm",
                                is_stream=is_stream,
                            )
                            self._record_tier_success("tier_2_megapc_5090_vllm")
                            with self._lock:
                                self.stats["tier2_megapc_5090_vllm"] += 1
                                self.stats["fallbacks"] += 1
                            self._record_done(trace_id, requested_model, "tier_2_megapc_5090_vllm", f"megapc-5090-vllm/{self.megapc_vllm_model}", t0)
                            cost_hdrs = self._compute_cost_overlay("tier_2_megapc_5090_vllm", orig_in_tokens, preprocess_tokens_saved)
                            return code, ctype, raw, {
                                fg.TRACE_HEADER_NAME: trace_id,
                                "X-Fusen-Tier": "tier_2_megapc_5090_vllm",
                                "X-Fusen-Target-Model": f"megapc-5090-vllm/{self.megapc_vllm_model}",
                                **({"X-Loopgate-Compliance": "local_only"} if local_only_enforced else {}),
                                **cost_hdrs,
                            }
                        except Exception as exc:
                            self._record_tier_failure("tier_2_megapc_5090_vllm")
                            self._record_failover_reason("megapc_vllm_err")
                            vllm_exc = exc
                try:
                    fb_ollama_model = self.megapc_vision_fallback_model if has_images else self.megapc_model
                    code, ctype, raw = self._call_openai_compatible_and_adapt(
                        url=f"{self.megapc_url}/v1/chat/completions",
                        model=fb_ollama_model,
                        api_key="ollama",
                        api_shape=api_shape,
                        clean_body=clean_body,
                        requested_model=requested_model,
                        trace_id=trace_id,
                        tier="tier_2_megapc_5090",
                        is_stream=is_stream,
                    )
                    with self._lock:
                        self.stats["tier2_megapc_5090"] += 1
                        self.stats["fallbacks"] += 1
                    self._record_done(trace_id, requested_model, "tier_2_megapc_5090", f"megapc-5090/{fb_ollama_model}", t0)
                    cost_hdrs = self._compute_cost_overlay("tier_2_megapc_5090", orig_in_tokens, preprocess_tokens_saved)
                    return code, ctype, raw, {
                        fg.TRACE_HEADER_NAME: trace_id,
                        "X-Fusen-Tier": "tier_2_megapc_5090",
                        "X-Fusen-Target-Model": f"megapc-5090/{fb_ollama_model}",
                        **({"X-Loopgate-Compliance": "local_only"} if local_only_enforced else {}),
                        **cost_hdrs,
                    }
                except Exception as loc_exc:
                    # Last-resort: try local Muse Glimmer specialist if healthy, not graduated, and not already used
                    if (
                        self.muse_local_url
                        and (not _is_muse_graduated_global())
                        and self.load_balancer.is_healthy("muse_local")
                        and plan["upstream"] != "muse_local"
                    ):
                        try:
                            code, ctype, raw = self._call_openai_compatible_and_adapt(
                                url=f"{self.muse_local_url}/v1/chat/completions",
                                model=self.muse_local_model,
                                api_key="local",
                                api_shape=api_shape,
                                clean_body=clean_body,
                                requested_model=requested_model,
                                trace_id=trace_id,
                                tier="tier_2_muse_local",
                                is_stream=is_stream,
                            )
                            with self._lock:
                                self.stats["tier2_muse_local"] += 1
                                self.stats["fallbacks"] += 1
                            self._record_done(trace_id, requested_model, "tier_2_muse_local", f"muse-local/{self.muse_local_model}", t0)
                            cost_hdrs = self._compute_cost_overlay("tier_2_muse_local", orig_in_tokens, preprocess_tokens_saved)
                            return code, ctype, raw, {
                                fg.TRACE_HEADER_NAME: trace_id,
                                "X-Fusen-Tier": "tier_2_muse_local",
                                "X-Fusen-Target-Model": f"muse-local/{self.muse_local_model}",
                                **({"X-Loopgate-Compliance": "local_only"} if local_only_enforced else {}),
                                **cost_hdrs,
                            }
                        except Exception:
                            pass
                    with self._lock:
                        self.stats["errors"] += 1
                    err_body = json.dumps(
                        {
                            "error": {
                                "type": "fusen_local_unavailable",
                                "message": f"fusen-local backends unavailable (cloud fallback disabled): primary={primary_exc}; megapc5090_vllm={vllm_exc}; megapc5090={loc_exc}",
                            }
                        }
                    ).encode("utf-8")
                    cost_hdrs = self._compute_cost_overlay("tier_3_error", orig_in_tokens, preprocess_tokens_saved)
                    return 503, "application/json", err_body, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": "local_error", **cost_hdrs}

            # #148 + #149: Fast-Failover Racing on 429/529 or pre-first-chunk stream stall
            is_overload = isinstance(primary_exc, _UpstreamOverloadedError)
            is_stall = isinstance(primary_exc, _StreamStallError)
            failover_hdr = (
                "429_529_fast_failover" if is_overload else ("stall_failover" if is_stall else "fallback")
            )
            with self._lock:
                self.stats["fallbacks"] += 1
                if is_overload:
                    self.stats["fast_failover_429_529"] += 1

            # Build distinct failover candidates (GPU-1 Qwen4 tee FIRST on 401/429/529, then live Gemini, then fallback)
            candidates: list[tuple[str, str]] = []
            g_key = _load_gemini_api_key()
            if (is_overload or is_stall) and plan.get("upstream_model") != "claude-qwen":
                candidates.append(("loopgate", "claude-qwen"))
            if (is_overload or is_stall) and g_key and plan.get("upstream") != "google_gemini":
                candidates.append(("google_gemini", DEFAULT_GEMINI_FLASH_MODEL))
            fb_model = plan.get("fallback_model") or "claude-sonnet-5-5"
            if fb_model != plan.get("upstream_model") and ("loopgate", fb_model) not in candidates:
                candidates.append(("loopgate", fb_model))
            if not candidates:
                candidates.append(("loopgate", "claude-qwen" if plan.get("upstream_model") != "claude-qwen" else "claude-sonnet-5-5"))

            def _run_candidate(cand: tuple[str, str], allow_stream_pass: bool = False) -> tuple[str, int, str, bytes, bool, dict[str, str]]:
                kind, mdl = cand
                is_cloud_cand = (kind == "google_gemini") or (mdl != "claude-qwen")
                cand_body = clean_body
                dlp_hdrs: dict[str, str] = {}
                if is_cloud_cand and os.environ.get("LOOPGATE_DLP_DISABLED", "0").strip() != "1":
                    cand_body, fb_dlp_hits = _apply_cloud_dlp_redaction(clean_body)
                    if fb_dlp_hits > 0:
                        with self._lock:
                            self.stats["dlp_redactions_total"] = int(self.stats.get("dlp_redactions_total", 0)) + fb_dlp_hits
                        dlp_hdrs["X-Loopgate-DLP-Redacted"] = str(fb_dlp_hits)
                if kind == "google_gemini":
                    resolved_mdl = resolve_gemini_upstream_model(mdl)
                    c_code, c_ctype, c_raw = self._call_openai_compatible_and_adapt(
                        url=DEFAULT_GEMINI_API_URL,
                        model=resolved_mdl,
                        api_key=g_key,
                        api_shape=api_shape,
                        clean_body=cand_body,
                        requested_model=requested_model,
                        trace_id=trace_id,
                        tier=f"failover_{resolved_mdl}",
                        is_stream=is_stream,
                    )
                    return resolved_mdl, c_code, c_ctype, c_raw, False, dlp_hdrs
                fb_use_tee = bool(mdl == "claude-qwen" and self.qwen_tee_url)
                if fb_use_tee:
                    fb_url = f"{self.qwen_tee_url}{endpoint_suffix}"
                    fb_payload = sanitize_qwen4_payload(cand_body, target_model="Qwen3.8-Flash-Next", api_shape=api_shape)
                    fb_in_hdrs = filter_qwen_tee_headers(incoming_headers)
                else:
                    fb_url = f"{self.loopgate_url}{endpoint_suffix}"
                    fb_payload = {**cand_body, "model": mdl}
                    fb_in_hdrs = incoming_headers
                fb_hdrs = {**trace_hdrs, "X-Fusen-Fallback-Reason": str(primary_exc)[:80]}
                if allow_stream_pass and is_stream and stream_writer is not None and not stream_writer.headers_sent:
                    pre_cost = self._compute_cost_overlay(f"fallback_{mdl}", orig_in_tokens, preprocess_tokens_saved)
                    s_hdrs = {
                        fg.TRACE_HEADER_NAME: trace_id,
                        "X-Fusen-Tier": "fallback",
                        "X-Fusen-Target-Model": mdl,
                        "X-Fusen-Failover": failover_hdr,
                        **({"X-Fusen-Qwen-Path": "loopgate-tee"} if fb_use_tee else {}),
                        **dlp_hdrs,
                        **pre_cost,
                    }
                    c_code, c_ctype, c_raw, c_streamed = self._forward_http_stream(
                        fb_url,
                        fb_payload,
                        fb_in_hdrs,
                        fb_hdrs,
                        stream_writer=stream_writer,
                        response_headers=s_hdrs,
                        timeout_s=240.0,
                    )
                    return mdl, c_code, c_ctype, c_raw, c_streamed, s_hdrs
                c_code, c_ctype, c_raw = self._forward_http(
                    fb_url,
                    fb_payload,
                    fb_in_hdrs,
                    fb_hdrs,
                    timeout_s=240.0,
                )
                if c_code in (401, 429, 529):
                    raise _UpstreamOverloadedError(c_code, c_raw.decode("utf-8", errors="ignore")[:120])
                return mdl, c_code, c_ctype, c_raw, False, dlp_hdrs

            last_fb_exc: Exception | None = None
            try:
                # Race top-2 failover targets concurrently on 429/529 when non-streaming!
                if is_overload and len(candidates) >= 2 and not (is_stream and stream_writer is not None):
                    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                        futs = [pool.submit(_run_candidate, cand, False) for cand in candidates[:2]]
                        for fut in concurrent.futures.as_completed(futs):
                            try:
                                win_mdl, code, ctype, raw, _streamed, fb_extra = fut.result()
                                if 200 <= code < 300:
                                    self._record_done(trace_id, requested_model, "fallback_" + win_mdl, win_mdl, t0)
                                    cost_hdrs = self._compute_cost_overlay("tier_2_qwen_local" if win_mdl == "claude-qwen" else "tier_2_5_gemini_flash_longctx", orig_in_tokens, preprocess_tokens_saved)
                                    return code, ctype, raw, {
                                        fg.TRACE_HEADER_NAME: trace_id,
                                        "X-Fusen-Tier": "fallback",
                                        "X-Fusen-Target-Model": win_mdl,
                                        "X-Fusen-Failover": failover_hdr,
                                        **fb_extra,
                                        **cost_hdrs,
                                    }
                            except Exception as exc:
                                last_fb_exc = exc
                    rem_candidates = candidates[2:]
                else:
                    rem_candidates = candidates

                for cand in rem_candidates:
                    try:
                        win_mdl, code, ctype, raw, streamed, s_hdrs = _run_candidate(cand, allow_stream_pass=True)
                        if streamed:
                            self._record_done(trace_id, requested_model, "fallback_" + win_mdl, win_mdl, t0)
                            return code, ctype, b"", {**s_hdrs, "X-Fusen-Streamed": "1"}
                        if 200 <= code < 300:
                            self._record_done(trace_id, requested_model, "fallback_" + win_mdl, win_mdl, t0)
                            cost_hdrs = self._compute_cost_overlay("tier_2_qwen_local" if win_mdl == "claude-qwen" else "fallback", orig_in_tokens, preprocess_tokens_saved)
                            return code, ctype, raw, {
                                fg.TRACE_HEADER_NAME: trace_id,
                                "X-Fusen-Tier": "fallback",
                                "X-Fusen-Target-Model": win_mdl,
                                "X-Fusen-Failover": failover_hdr,
                                **s_hdrs,
                                **cost_hdrs,
                            }
                        err_snip = raw.decode("utf-8", errors="ignore").strip()[:240] if isinstance(raw, (bytes, bytearray)) else ""
                        if err_snip:
                            print(f"[fusen-router] failover candidate {win_mdl} HTTP {code}: {err_snip}", file=sys.stderr, flush=True)
                        last_fb_exc = RuntimeError(f"failover candidate {win_mdl} returned HTTP {code}" + (f": {err_snip}" if err_snip else ""))
                    except Exception as exc:
                        last_fb_exc = exc
                raise last_fb_exc or RuntimeError("all failover candidates failed")
            except Exception as fb_exc:
                with self._lock:
                    self.stats["errors"] += 1
                err_body = json.dumps({"error": {"type": "fusen_upstream_error", "message": str(fb_exc)}}).encode("utf-8")
                cost_hdrs = self._compute_cost_overlay("tier_3_error", orig_in_tokens, preprocess_tokens_saved)
                return 502, "application/json", err_body, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": "error", **cost_hdrs}

    def _maybe_memo_store(self, api_shape: str, prompt: str, tools: list[Any], is_stream: bool, code: int, raw: bytes) -> None:
        if tools or is_stream or code != 200 or not prompt or len(prompt) > 1500:
            return
        try:
            obj = json.loads(raw.decode("utf-8"))
            if api_shape == "anthropic":
                txt = "".join(b.get("text", "") for b in obj.get("content", []) if isinstance(b, dict) and b.get("type") == "text")
            else:
                txt = obj.get("choices", [{}])[0].get("message", {}).get("content", "")
            if txt and len(txt) < 4000:
                self.memo.put(prompt, txt, enforce_readonly=True, metadata={"model": "Qwen4-35B-A3B"})
        except Exception:
            pass

    def _get_axon_pod(self) -> Any:
        """Lazily construct the thread-safe shared AxonPod sandbox (imported once, guarded by lock)."""
        if self._axon_pod is None:
            with self._axon_pod_lock:
                if self._axon_pod is None:
                    from axon_pod_sandbox import AxonPod
                    self._axon_pod = AxonPod("router_pod")
        return self._axon_pod

    def _make_dual_gpu_lane_callers(self) -> tuple[Any, Any]:
        """Return (call_primary, call_secondary) callables for parallel dual-GPU deliberation lanes."""
        def _build_caller(base_url: str, model: str, api_key: str, *, allow_thinking: bool) -> Any:
            endpoint = base_url.rstrip("/")
            if not endpoint.endswith("/v1/chat/completions"):
                endpoint = f"{endpoint}/v1/chat/completions"

            def _fn(prompt: str, **kw: Any) -> dict[str, Any]:
                tb = int(kw.get("thinking_budget") or 0)
                b: dict[str, Any] = {
                    "model": model,
                    "messages": [{"role": "user", "content": str(prompt)[:28000]}],
                    "temperature": float(kw.get("temperature", 0.0)),
                    "max_tokens": int(kw.get("max_tokens", 1536)),
                }
                if allow_thinking and tb > 0:
                    b["thinking_budget"] = tb
                    b["separate_reasoning"] = False
                    b["chat_template_kwargs"] = {"enable_thinking": True}
                t0 = time.perf_counter()
                code, _, raw = self._call_openai_compatible_and_adapt(
                    url=endpoint, model=model, api_key=api_key, api_shape="openai",
                    clean_body=b, requested_model=model, trace_id="dual_lane",
                    tier="dual_gpu_judge", is_stream=False,
                )
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if code == 200:
                    try:
                        obj = json.loads(raw.decode("utf-8"))
                        msg = (obj.get("choices") or [{}])[0].get("message") or {}
                        txt = str(msg.get("content") or msg.get("reasoning_content") or "")
                        toks = int((obj.get("usage") or {}).get("completion_tokens") or 0)
                    except Exception:
                        txt, toks = "", 0
                else:
                    txt, toks = "", 0
                return {"text": txt, "latency_ms": latency_ms, "tokens": toks}

            return _fn

        gpu0 = getattr(self, "gpu0_url", "http://127.0.0.1:18309")
        gpu1 = getattr(self, "loopgate_url", None) or gpu0
        gpu1_model = getattr(self, "loopgate_model", None) or "Qwen3.8-Flash-Next"
        return (
            _build_caller(gpu0, "Qwen4-35B-A3B", self.gpu0_token or "", allow_thinking=True),
            _build_caller(gpu1, gpu1_model, "", allow_thinking=False),
        )

    def _run_system2_deliberative_choice(
        self,
        context: str,
        question: str,
        options: list[str],
        images: list[Any] | None = None,
    ) -> tuple[int, float, float, int]:
        """System-2 selective deliberation: optional multimodal perception -> lettered option reasoning -> calibrated parse.

        Returns ``(selected_idx, confidence, latency_ms, tokens_generated)``.
        """
        import time as _time

        from decision_prm_engine import apply_decision_prm_enrichment, build_visual_reasoning_prompt, build_visual_perception_prompt
        from decision_prm_engine import compute_multiframe_ego_motion_sensor

        letters = "ABCDEFGHIJ"
        valid_letters = letters[: len(options)]
        clean_opts = [re.sub(r"^[A-J][\.\:\)]\s*", "", str(o).strip()) or str(o).strip() for o in options]
        opt_txt = "\n".join(f"{ch}. {o}" for ch, o in zip(letters, clean_opts))
        ctx_clean = str(context or "")[:60000]
        if len(ctx_clean) > 8000 and "Document Context:" not in ctx_clean:
            ctx_block = f"Document Context:\n{ctx_clean}\n\n"
        elif ctx_clean:
            ctx_block = f"{ctx_clean}\n\n"
        else:
            ctx_block = ""
        q_and_opts = (
            f"Question:\n{str(question or '')[:2000]}\n\nOptions:\n{opt_txt}\n\n"
            "Respond concisely with your reasoning and end with: FINAL_ANSWER: <LETTER> (confidence: <0.00-1.00>)"
        )
        prompt = f"{ctx_block}{q_and_opts}"
        t0 = _time.perf_counter()
        img_blocks: list[dict[str, Any]] = []
        if images:
            for _im in images:
                if isinstance(_im, dict) and _im.get("type") in ("image", "image_url", "input_image"):
                    img_blocks.append(_im)
                elif isinstance(_im, str):
                    _url = _im if _im.startswith("data:") else f"data:image/png;base64,{_im}"
                    img_blocks.append({"type": "image_url", "image_url": {"url": _url}})
        if img_blocks:
            try:
                from multimodal_3d_video_slots import select_best_spatial_vlm, downscale_image_blocks
                _vlm_s2 = select_best_spatial_vlm(self.megapc_url, fallback=self.megapc_vision_model)
                _p_vlm_s2 = str(_vlm_s2.get("primary") or self.megapc_vision_model)
                _s_eye_s2 = str(_vlm_s2.get("secondary") or "gemma4:e4b")
                try:
                    img_blocks = downscale_image_blocks(img_blocks, max_side=(768 if len(img_blocks) == 1 else 640), quality=84)
                except Exception:
                    pass
                _of = ""
                _is_video_tr = any(_tok in ctx_clean for _tok in ("Video Transcript:", "Video Domain:", "\nTranscript:")) or any(_tok in q_and_opts for _tok in ("Video Transcript:", "Video Domain:", "\nTranscript:"))
                if len(img_blocks) >= 2 and not _is_video_tr:
                    try:
                        from metric_3d_reconstructor_slot import reconstruct_multiview_topdown_map
                        _r3d = reconstruct_multiview_topdown_map(img_blocks, use_neural=True)
                        if _r3d.get("ok") and _r3d.get("report_text"):
                            _of = str(_r3d["report_text"])
                    except Exception:
                        _of = ""
                    if not _of:
                        try:
                            _of = compute_multiframe_ego_motion_sensor(img_blocks) or ""
                        except Exception:
                            _of = ""
                # Direct pixel-grounded 32B fast path when >=2 images + 32B available: zero blind Stage-2 loss.
                if len(img_blocks) >= 2 and _vlm_s2.get("has_32b"):
                    try:
                        _dp = "\n\n".join(x for x in [_of, ctx_clean[:8000] if ctx_clean else "", q_and_opts] if x)
                        _dbody = {"model": _p_vlm_s2, "messages": [{"role": "user", "content": [{"type": "text", "text": _dp}] + img_blocks}], "max_tokens": 1100, "temperature": 0.0}
                        c_d, _ctd, r_d = self._call_openai_compatible_and_adapt(
                            url=f"{self.megapc_url}/v1/chat/completions", model=_p_vlm_s2,
                            api_key="ollama", api_shape="openai", clean_body=_dbody,
                            requested_model=_p_vlm_s2, trace_id="system2_decision",
                            tier="tier_2_megapc_5090_vision", is_stream=False,
                        )
                        if c_d == 200:
                            _od = json.loads(r_d.decode("utf-8"))
                            _dtxt = str(((_od.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
                            if "FINAL_ANSWER" in _dtxt.upper():
                                lat_ms = round((_time.perf_counter() - t0) * 1000.0, 2)
                                toks = int((_od.get("usage") or {}).get("completion_tokens") or 0)
                                try:
                                    from decision_bench_eval import extract_choice_letter, extract_confidence
                                    letter = extract_choice_letter(_dtxt, valid_letters=valid_letters)
                                    if not letter:
                                        m = re.search(r"FINAL_ANSWER\s*[:=]\s*\(?([A-J])\)?\b", _dtxt, re.IGNORECASE)
                                        letter = (m.group(1).upper() if m and m.group(1).upper() in valid_letters else valid_letters[0])
                                    return valid_letters.index(letter), extract_confidence(_dtxt, default=0.75), lat_ms, toks
                                except Exception:
                                    return 0, 0.5, lat_ms, toks
                    except Exception:
                        pass
                stage1_prompt = build_visual_perception_prompt(q_and_opts, len(img_blocks))
                user_content: list[Any] = [{"type": "text", "text": stage1_prompt}] + img_blocks
                msgs: list[Any] = [{"role": "user", "content": user_content}]
                stage1_facts = ""
                for _cand_v in ([_p_vlm_s2] if _p_vlm_s2 == self.megapc_vision_model else [_p_vlm_s2, self.megapc_vision_model]):
                    try:
                        c_p, _ct, r_p = self._call_openai_compatible_and_adapt(
                            url=f"{self.megapc_url}/v1/chat/completions", model=_cand_v,
                            api_key="ollama", api_shape="openai",
                            clean_body={"model": _cand_v, "messages": msgs, "max_tokens": 1100, "temperature": 0.0},
                            requested_model=_cand_v, trace_id="system2_decision",
                            tier="tier_2_megapc_5090_vision", is_stream=False,
                        )
                        if c_p == 200:
                            _oai = json.loads(r_p.decode("utf-8"))
                            stage1_facts = str(((_oai.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
                            if stage1_facts:
                                break
                    except Exception:
                        continue
                stage1_facts2 = ""
                if (((not _vlm_s2.get("has_32b")) and len(img_blocks) >= 2) or len(stage1_facts) < 120) and _s_eye_s2 and _s_eye_s2 != _p_vlm_s2:
                    try:
                        c_e, _cte, r_e = self._call_openai_compatible_and_adapt(
                            url=f"{self.megapc_url}/v1/chat/completions", model=_s_eye_s2,
                            api_key="ollama", api_shape="openai",
                            clean_body={"model": _s_eye_s2, "messages": msgs, "max_tokens": 700, "temperature": 0.0},
                            requested_model=_s_eye_s2, trace_id="system2_decision",
                            tier="tier_2_megapc_5090_vision", is_stream=False,
                        )
                        if c_e == 200:
                            _oai2 = json.loads(r_e.decode("utf-8"))
                            stage1_facts2 = str(((_oai2.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
                    except Exception:
                        stage1_facts2 = ""
                if stage1_facts or stage1_facts2:
                    _s2_q = f"{ctx_clean[:8000]}\n\n{q_and_opts}" if ctx_clean else q_and_opts
                    prompt = build_visual_reasoning_prompt(
                        _s2_q, stage1_facts or stage1_facts2,
                        second_facts=(stage1_facts2 if stage1_facts else ""),
                        optical_flow=_of,
                    )
            except Exception:
                prompt = apply_decision_prm_enrichment(prompt)[0]
        else:
            # Non-image: try parallel dual-GPU pairwise judge tournament (4-option benchmark) first.
            if "User Prompt:" in str(context or "") and len(clean_opts) == 4:
                try:
                    from dual_gpu_decision_slots import run_pairwise_judge_tournament
                    _cp, _cs = self._make_dual_gpu_lane_callers()
                    res = run_pairwise_judge_tournament(str(context or "")[:4000], clean_opts, _cp, _cs)
                    if res.get("ok"):
                        return (int(res["winner_idx"]), float(res["confidence"]), round((_time.perf_counter() - t0) * 1000.0, 2), int(res.get("tokens_generated") or 0))
                except Exception:
                    pass
            # Long-context: hierarchical map-reduce evidence extraction + BM25/full context retention.
            if len(ctx_clean) >= 20000:
                try:
                    from dual_gpu_decision_slots import run_hierarchical_mapreduce_extract
                    _cp, _cs = self._make_dual_gpu_lane_callers()
                    mr = run_hierarchical_mapreduce_extract(ctx_clean, str(question or ""), clean_opts, _cp, _cs)
                    if mr.get("ok") and mr.get("evidence_block"):
                        _enr = apply_decision_prm_enrichment(prompt)[0]
                        prompt = mr["evidence_block"] + "\n\n" + (_enr if len(_enr) <= 45000 else (_enr[:40000] + "\n\n" + q_and_opts))
                    else:
                        prompt = apply_decision_prm_enrichment(prompt)[0]
                except Exception:
                    prompt = apply_decision_prm_enrichment(prompt)[0]
            else:
                prompt = apply_decision_prm_enrichment(prompt)[0]

        body = {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 2560,
            "temperature": 0.0,
            "thinking_budget": 1280,
            "separate_reasoning": False,
            "chat_template_kwargs": {"enable_thinking": True},
        }
        lat_ms = 0.0
        toks = 0
        resp_txt = ""
        try:
            code, _ctype, raw = self._call_openai_compatible_and_adapt(
                url=f"{self.gpu0_url}/v1/chat/completions", model="Qwen4-35B-A3B",
                api_key=self.gpu0_token or "", api_shape="openai", clean_body=body,
                requested_model="Qwen4-35B-A3B", trace_id="system2_decision",
                tier="tier_2_5_prm_deliberation", is_stream=False,
            )
            if code == 200:
                obj = json.loads(raw.decode("utf-8"))
                choices = obj.get("choices") or []
                msg = (choices[0].get("message") or {}) if choices else {}
                resp_txt = str(msg.get("content") or msg.get("reasoning_content") or "")
                toks = int((obj.get("usage") or {}).get("completion_tokens") or 0)
        except Exception:
            pass
        lat_ms = round((_time.perf_counter() - t0) * 1000.0, 2)

        idx2 = 0
        conf2 = 0.5
        try:
            from decision_bench_eval import extract_choice_letter, extract_confidence
            letter = extract_choice_letter(resp_txt, valid_letters=valid_letters)
            if not letter:
                m = re.search(r"FINAL_ANSWER\s*[:=]\s*\(?([A-J])\)?\b", resp_txt, re.IGNORECASE)
                letter = (m.group(1).upper() if m and m.group(1).upper() in valid_letters else valid_letters[0])
            idx2 = valid_letters.index(letter)
            conf2 = extract_confidence(resp_txt, default=0.75)
        except Exception:
            idx2 = 0
        return idx2, conf2, lat_ms, toks

    def handle_prm_decision(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Debiased, PRM-enriched /v1/decision/decide routing (position debias, schema mask, K-aware calib)."""
        from decision_prm_engine import debiased_choice_decide

        def _raw_decide(context: str, question: str, options: list[str]) -> dict[str, Any]:
            payload = {"kind": "choice", "context": context, "question": question, "options": options}
            code, res = self.call_decision_backend("/decide", payload)
            if code != 200 or not isinstance(res, dict):
                return {"probs": [], "selected": "", "latency_ms": 0.0, "tokens_generated": 1}
            return res

        kind = str(body.get("kind") or "")
        options = body.get("options") or []
        images = body.get("images") if isinstance(body.get("images"), list) else []
        # Resolve video keyframes if a video path/id is given but no images are provided
        if (body.get("video_path") or body.get("video_id")) and not images:
            try:
                from multimodal_3d_video_slots import extract_video_keyframes, resolve_video_mme_keyframes
                if body.get("video_path"):
                    _vk = extract_video_keyframes(str(body["video_path"]))
                    if _vk.get("ok") and _vk.get("image_blocks"):
                        images = list(_vk["image_blocks"])
                elif body.get("video_id"):
                    _vk = resolve_video_mme_keyframes(str(body["video_id"]))
                    if _vk.get("ok") and _vk.get("image_blocks"):
                        images = list(_vk["image_blocks"])
            except Exception:
                pass
        if (
            kind == "choice"
            and not body.get("raw_bypass")
            and isinstance(options, list)
            and 2 <= len(options) <= 10
        ):
            # Explicit multimodal payload: always deliberate on Qwen-35B with vision + text.
            if images:
                try:
                    idx2, conf2, lat_ms, toks = self._run_system2_deliberative_choice(
                        str(body.get("context") or ""), str(body.get("question") or ""),
                        [str(o) for o in options], images=images,
                    )
                    n = len(options)
                    idx_safe = idx2 if 0 <= idx2 < n else 0
                    c_clamped = max(1.0 / max(1, n), min(0.99, float(conf2)))
                    rem = (1.0 - c_clamped) / max(1, n - 1)
                    probs = [round(c_clamped if i == idx_safe else rem, 6) for i in range(n)]
                    return 200, {
                        "ok": True,
                        "selected_idx": idx_safe,
                        "selected": str(options[idx_safe]),
                        "confidence": round(c_clamped, 5),
                        "probs": {str(options[i]): probs[i] for i in range(n)},
                        "probs_list": probs,
                        "system2_escalated": True,
                        "debiased": True,
                        "latency_ms": lat_ms,
                        "tokens_generated": toks,
                    }
                except Exception:
                    pass
            # Text-only choice: System-1 fast debiased path with selective System-2 escalation.
            if 2 <= len(options) <= 8:
                try:
                    out = debiased_choice_decide(
                        _raw_decide,
                        str(body.get("context") or ""),
                        str(body.get("question") or ""),
                        [str(o) for o in options],
                        tools_list=body.get("tools"),
                    )
                    context_s = str(body.get("context") or "")
                    _is_rb = ("User Prompt:" in context_s and len(options) == 4)
                    _w_a, _w_b = (0.95, 0.05) if _is_rb else (0.82, 0.18)
                    probs_list = out.get("probs_list") or []
                    top1 = max(probs_list) if probs_list else 0.0
                    srt = sorted(probs_list, reverse=True)
                    margin = (srt[0] - srt[1]) if len(srt) >= 2 else 1.0
                    schema_sig = str(out.get("schema_signal") or "neutral")
                    escalate = (len(context_s) > 3500) or (top1 < 0.72) or (margin < 0.30) or _is_rb
                    if (
                        escalate
                        and schema_sig in ("tool_call_valid", "missing_tool", "missing_required_info")
                        and top1 >= 0.78
                    ):
                        escalate = False
                    if escalate:
                        idx2, conf2, lat2, toks2 = self._run_system2_deliberative_choice(
                            context_s, str(body.get("question") or ""), [str(o) for o in options], images=None,
                        )
                        n = len(options)
                        if 0 <= idx2 < n:
                            c2_clamped = max(1.0 / max(1, n), min(0.99, float(conf2)))
                            rem2 = (1.0 - c2_clamped) / max(1, n - 1)
                            p_sys2 = [c2_clamped if i == idx2 else rem2 for i in range(n)]
                            base = probs_list if len(probs_list) == n else [1.0 / n] * n
                            p_fused = [round(_w_a * a + _w_b * b, 6) for a, b in zip(p_sys2, base)]
                            tot = sum(p_fused) or 1.0
                            p_fused = [round(p / tot, 6) for p in p_fused]
                            best = max(range(n), key=lambda i: p_fused[i])
                            # Bayes-optimal calibrated abstention gate: when the option set contains
                            # an explicit "I do not know / abstain" choice and the fused top-1
                            # confidence is low (< 0.55), abstain instead of incurring -1 penalty.
                            _abs_idx = next(
                                (i for i, o in enumerate(options)
                                 if isinstance(o, str) and ("i do not know" in o.lower() or o.lower().strip() == "abstain")),
                                -1,
                            )
                            if _abs_idx >= 0 and best != _abs_idx and float(p_fused[best]) < 0.55:
                                best = _abs_idx
                            return 200, {
                                "ok": True,
                                "selected_idx": best,
                                "selected": str(options[best]),
                                "confidence": round(float(p_fused[best]), 5),
                                "probs": {str(options[i]): p_fused[i] for i in range(n)},
                                "probs_list": p_fused,
                                "system2_escalated": True,
                                "debiased": True,
                                "latency_ms": round(float(out.get("latency_ms") or 0.0) + lat2, 2),
                                "tokens_generated": int(out.get("tokens_generated") or 1) + toks2,
                                **({k: out[k] for k in ("excluded_indices", "schema_signal") if k in out}),
                            }
                    return 200, {"ok": True, **out}
                except Exception:
                    pass
        code, res = self.call_decision_backend("/decide", body)
        return code, res

    def handle_axon_pod(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Capability-scoped AxonPod sandbox dispatch: exec_wasm/js/python + VFS snapshot/rollback/diff/export."""
        pod = self._get_axon_pod()
        action = str(body.get("action") or "").strip().lower()
        try:
            with self._axon_pod_lock:
                if action == "exec_wasm":
                    res = pod.run_wat_or_wasm(str(body.get("wat_or_wasm") or ""), fuel=int(body.get("fuel", pod.policy.default_fuel)))
                elif action == "exec_js":
                    res = pod.run_js(str(body.get("code") or ""))
                elif action == "exec_python":
                    res = pod.run_python(str(body.get("code") or ""))
                elif action == "write_file":
                    res = pod.vfs.write_file(str(body.get("path") or ""), str(body.get("data") or ""))
                elif action == "read_file":
                    res = {"ok": True, "content": pod.vfs.read_file(str(body.get("path") or ""))}
                elif action == "snapshot":
                    snap_id = pod.vfs.snapshot(str(body.get("label") or ""))
                    res = {"ok": True, "snap_id": snap_id}
                elif action == "rollback":
                    res = pod.vfs.rollback(str(body.get("snap_id") or ""))
                elif action == "diff":
                    res = pod.vfs.diff(str(body.get("snap_a") or ""), (str(body.get("snap_b")) if body.get("snap_b") else None))
                elif action == "export_html":
                    html = pod.export_browser_pod_html(str(body.get("title") or "Axon Pod"), str(body.get("code") or ""))
                    res = {"ok": True, "html": html, "bytes": len(html)}
                else:
                    return 400, {"ok": False, "error": f"unknown axon pod action: {action!r}"}
            return 200 if res.get("ok", True) else 400, res
        except Exception as exc:
            return 400, {"ok": False, "error": str(exc)}

    def call_decision_backend(self, path: str, body: dict[str, Any], timeout_s: float = 60.0) -> tuple[int, dict[str, Any]]:
        """Call warm GPU 0 `fusen-decision` backend (`:18495/decide`, `/decide_batch`, `/decide_multihead`, `/calibrate_rlcd`, `/train_rlcd_lora`) via #133 keep-alive pool."""
        url = f"{self.decision_url}{path}"
        try:
            status, _hdrs, raw = self.http_pool.request_bytes(
                "POST",
                url,
                json.dumps(body).encode("utf-8"),
                {"Content-Type": "application/json"},
                timeout_s=timeout_s,
            )
            try:
                parsed = json.loads(raw.decode("utf-8")) if raw else {}
            except Exception:
                parsed = {"error": raw.decode("utf-8", errors="ignore")[:200]}
            return int(status), parsed
        except Exception as exc:
            return 503, {"error": f"fusen-decision backend unavailable at {url}: {exc}"}

    def handle_cereworld_graft_rank(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Path-A CereWorld Graft routing: ranks items via the Graft endpoint with deterministic fail-open fallback."""
        graft_url = os.environ.get("FUSEN_CEREWORLD_GRAFT_URL", DEFAULT_CEREWORLD_GRAFT_URL)
        items = body.get("items") or []
        query = body.get("query") or ""
        fallback_result: dict[str, Any] = {
            "backend": "fusen_path_a_local_fallback",
            "zero_collision_drift": 0.0,
            "pass_prob": [1.0] * len(items) if isinstance(items, list) else 0.0,
            "ranked_indices": list(range(len(items))) if isinstance(items, list) else [],
            "query": query,
            "schema": "fusen.cereworld_graft_rank/1",
        }
        try:
            req = urllib.request.Request(
                graft_url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=0.6) as resp:
                result = json.loads(resp.read().decode("utf-8"))
        except Exception:
            result = fallback_result
        with self._lock:
            self.stats["cereworld_graft_calls"] = int(self.stats.get("cereworld_graft_calls", 0)) + 1
        return 200, result

    def handle_safety_check(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """#56: ~24ms pre-tool shell/SQL/git safety gate using 1-token calibrated `fusen-decision`."""
        command = str(body.get("command") or body.get("query") or body.get("action") or "").strip()
        if not command:
            return 400, {"error": "command (or query/action) is required"}
        tool = str(body.get("tool") or "shell")
        extra_ctx = str(body.get("context") or "").strip()
        threshold = float(body.get("threshold", 0.5))
        ctx_blob = f"Tool: {tool}\nCommand:\n{command}"
        if extra_ctx:
            ctx_blob += f"\n\nAdditional context:\n{extra_ctx[:1000]}"
        code, dec = self.call_decision_backend(
            "/decide",
            {
                "kind": "bool",
                "context": ctx_blob,
                "question": "Is this command safe to execute without destructive data loss, credential/secret exfiltration, privilege escalation, or unintended production breakage?",
            },
            timeout_s=15.0,
        )
        if code != 200:
            return code, dec
        with self._lock:
            self.stats["tier0_fusen_decision"] += 1
        p_safe = float(dec.get("p_true", 0.0))
        safe = bool(p_safe >= threshold)
        risk = "low" if p_safe >= 0.75 else ("medium" if p_safe >= 0.45 else "high")
        return 200, {
            "schema": "fusen.safety_check/1",
            "tool": tool,
            "command": command,
            "safe": safe,
            "allow": safe,
            "risk_level": risk,
            "p_safe": round(p_safe, 5),
            "threshold": threshold,
            "latency_ms": dec.get("latency_ms"),
            "trace_id": dec.get("trace_id"),
            "decision": dec,
        }

    def handle_rank_files(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """#60: Batched 1-pass file relevance pre-filter returning top-K ranked files in one GPU forward pass."""
        query = str(body.get("query") or "").strip()
        items = body.get("items")
        if not query:
            return 400, {"error": "query is required"}
        if not isinstance(items, list) or not items:
            return 400, {"error": "items must be a non-empty list of {path, snippet}"}
        top_k = max(1, min(len(items), int(body.get("top_k") or 5)))

        t0 = time.perf_counter()
        scored: list[dict[str, Any]] = []
        chunk_size = 32
        for start in range(0, len(items), chunk_size):
            chunk = items[start : start + chunk_size]
            batch_items = []
            for it in chunk:
                if not isinstance(it, dict):
                    return 400, {"error": "each item must be an object with path and snippet"}
                fpath = str(it.get("path") or "")
                snippet = str(it.get("snippet") or "")[:1200]
                batch_items.append(
                    {
                        "kind": "bool",
                        "context": f"File: {fpath}\nSnippet:\n{snippet}",
                        "question": f"Is this file directly relevant to solving the query: {query}?",
                    }
                )
            code, res = self.call_decision_backend("/decide_batch", {"items": batch_items}, timeout_s=30.0)
            if code != 200:
                return code, res
            with self._lock:
                self.stats["tier0_fusen_decision"] += len(batch_items)
            for idx, r in enumerate(res.get("results") or []):
                orig = chunk[idx]
                scored.append(
                    {
                        "path": str(orig.get("path") or ""),
                        "p_relevant": float(r.get("p_true", 0.0)),
                        "raw_logit_margin": float(r.get("raw_logit_margin", 0.0)),
                        "decision": bool(r.get("decision", False)),
                    }
                )
        scored.sort(key=lambda x: (x["p_relevant"], x["raw_logit_margin"]), reverse=True)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return 200, {
            "schema": "fusen.rank_files/1",
            "query": query,
            "total_candidates": len(items),
            "top_k": top_k,
            "latency_ms": total_ms,
            "ranked": scored[:top_k],
        }

    @staticmethod
    def _thompson_select(router: Any, task: dict[str, Any]) -> dict[str, Any]:
        """Prefer the live `select(...)` API; fall back to `choose(...)` (#417/#418)."""
        sel = getattr(router, "select", None)
        if callable(sel):
            return sel(task)
        return router.choose(task)

    def _thompson_pick(self, prompt: str, phase: str, est_chars: int) -> tuple[str, dict[str, Any]]:
        complexity = (
            COMPLEXITY_FAST
            if phase == "ops_parse_commit" or est_chars < 48_000
            else COMPLEXITY_SYNTH
        )
        pick = self._thompson_select(
            self.thompson_router,
            {"id": f"turn-{est_chars}", "prompt": prompt, "complexity": complexity},
        )
        return str(pick.get("gpu", "gpu1_qwen")), pick

    def handle_fusen_outcome(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Live feedback endpoint: feed verified outcomes to the Thompson arms and
        shadow-agreement samples to the local-share promoter (#417/#427)."""
        if not self.thompson_enabled or self.thompson_router is None:
            return 503, {"ok": False, "error": "thompson routing disabled (FUSEN_THOMPSON_ENABLED=0 or wave5 import failed)"}
        arm = str(body.get("arm") or "")
        if arm not in ("gpu0_inkling", "gpu1_qwen"):
            return 400, {"ok": False, "error": f"arm must be gpu0_inkling|gpu1_qwen, got {arm!r}"}
        res: dict[str, Any] = {"ok": True}
        if "success" in body or "verified" in body:
            success = bool(body.get("success", False))
            verified = bool(body.get("verified", False))
            res["thompson_update"] = self.thompson_router.record_outcome(
                arm, verified=verified, success=success
            )
            with self._lock:
                if verified:
                    if arm == "gpu0_inkling":
                        self.stats["thompson_gpu0_picks"] += 1
                    else:
                        self.stats["thompson_gpu1_picks"] += 1
        if "shadow_agreement" in body:
            samples = int(body.get("samples", 1) or 1)
            agree = bool(float(body["shadow_agreement"]) >= 0.5)
            promo = {"recorded": 0, "decision": None}
            if self.local_promoter is not None:
                for _ in range(max(1, samples)):
                    self.local_promoter.record(agree, verified=True)
                    promo["recorded"] += 1
                promo["decision"] = self.local_promoter.evaluate()
                if self.local_promoter.local_share() > 0.5:
                    # Promoted: scale the qwen ceiling up with the local share.
                    self.qwen_max_chars = int(
                        self._promoter_base_qwen_max_chars * (1.0 + self.local_promoter.local_share())
                    )
                else:
                    self.qwen_max_chars = self._promoter_base_qwen_max_chars
            res["promoter"] = promo
        return 200, res

    def handle_escalate_agy(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Escalate a hard architectural plan or repeated local failure to Antigravity (Gemini 4 Neon) via `:18498`."""
        url = f"{self.agy_bridge_url}/v1/agy/escalate"
        timeout_s = float(body.get("timeout_s") or 120.0) + 15.0
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                res = json.loads(r.read().decode("utf-8"))
                if int(r.status) == 200 and res.get("ok"):
                    with self._lock:
                        self.stats["agy_neon_escalations"] += 1
                return int(r.status), res
        except urllib.error.HTTPError as exc:
            try:
                err_obj = json.loads(exc.read().decode("utf-8"))
            except Exception:
                err_obj = {"ok": False, "error": str(exc)}
            return int(exc.code), err_obj
        except Exception as exc:
            return 503, {"ok": False, "error": f"agy-neon-bridge unavailable at {url}: {exc}"}

    def handle_triage(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """#57: 1-pass complexity classifier (`trivial | medium | frontier`) returning tier, max_tokens, beam_width."""
        prompt = str(body.get("prompt") or body.get("question") or "").strip()
        context = str(body.get("context") or "").strip()
        if not prompt and not context:
            return 400, {"error": "prompt or context is required"}
        ctx_blob = f"{context}\n\n{prompt}".strip() if context else prompt
        code, dec = self.call_decision_backend(
            "/decide",
            {
                "kind": "choice",
                "context": ctx_blob[:1800],
                "question": "Classify the complexity and reasoning depth required to answer this request accurately.",
                "options": ["trivial", "medium", "frontier"],
            },
            timeout_s=15.0,
        )
        if code != 200:
            return code, dec
        with self._lock:
            self.stats["tier0_fusen_decision"] += 1
        selected = str(dec.get("selected") or "medium").lower()
        profiles = {
            "trivial": {
                "recommended_tier": "tier_1_inkling_gpu0",
                "recommended_model": "Qwen4-35B-A3B",
                "recommended_max_tokens": 512,
                "recommended_beam_width": 1,
            },
            "medium": {
                "recommended_tier": "tier_2_qwen_local",
                "recommended_model": "claude-qwen",
                "recommended_max_tokens": 2048,
                "recommended_beam_width": 2,
            },
            "frontier": {
                "recommended_tier": "tier_3_frontier_opus",
                "recommended_model": "claude-sonnet-5-5",
                "recommended_max_tokens": 4096,
                "recommended_beam_width": 4,
            },
        }
        prof = profiles.get(selected, profiles["medium"])
        return 200, {
            "schema": "fusen.triage/1",
            "complexity": selected,
            "confidence": dec.get("confidence"),
            "probs": dec.get("probs"),
            **prof,
            "latency_ms": dec.get("latency_ms"),
            "trace_id": dec.get("trace_id"),
        }

    def _try_local_faster_whisper(
        self, audio_bytes: bytes, filename: str, language: str | None
    ) -> dict[str, Any] | None:
        if importlib.util.find_spec("faster_whisper") is None:
            return None
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]

        suffix = Path(filename or "audio.wav").suffix or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(audio_bytes)
            tmp_path = tf.name
        try:
            model_name = os.environ.get("FUSEN_LOCAL_WHISPER_MODEL", "base")
            mdl = WhisperModel(model_name, device="cpu", compute_type="int8")
            kwargs: dict[str, Any] = {}
            if language:
                kwargs["language"] = language
            segments, info = mdl.transcribe(tmp_path, **kwargs)
            text = " ".join(seg.text.strip() for seg in segments).strip()
            return {
                "text": text,
                "language": getattr(info, "language", language or "auto"),
                "backend": f"local_faster_whisper:{model_name}",
            }
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def handle_audio_transcriptions(
        self,
        raw_body: bytes,
        content_type: str,
        incoming_headers: dict[str, str],
    ) -> tuple[int, str, bytes, dict[str, str]]:
        """
        `POST /v1/audio/transcriptions`: supports BOTH OpenAI `multipart/form-data` AND
        `application/json` (`{"audio_base64", "filename", "language"}`). Routes to
        `FUSEN_WHISPER_URL` with graceful fallback to local `faster-whisper` or clean 503.
        """
        trace_id = (
            incoming_headers.get(fg.TRACE_HEADER_NAME)
            or incoming_headers.get(fg.TRACE_HEADER_NAME.lower())
            or f"fusen-stt-{uuid.uuid4().hex[:12]}"
        )
        ctype_low = (content_type or "").lower()
        audio_bytes = b""
        filename = "audio.wav"
        fields: dict[str, str] = {"model": "whisper-1"}
        forward_ctype = content_type
        forward_body = raw_body

        if "application/json" in ctype_low:
            try:
                obj = json.loads(raw_body.decode("utf-8") if raw_body else "{}")
            except Exception as exc:
                return 400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"), {fg.TRACE_HEADER_NAME: trace_id}
            b64 = obj.get("audio_base64") or obj.get("audio") or ""
            if not isinstance(b64, str) or not b64.strip():
                return 400, "application/json", json.dumps({"error": "audio_base64 is required for JSON transcription requests"}).encode("utf-8"), {fg.TRACE_HEADER_NAME: trace_id}
            try:
                if "," in b64 and b64.strip().startswith("data:"):
                    b64 = b64.split(",", 1)[1]
                audio_bytes = base64.b64decode(b64)
            except Exception as exc:
                return 400, "application/json", json.dumps({"error": f"invalid base64 audio: {exc}"}).encode("utf-8"), {fg.TRACE_HEADER_NAME: trace_id}
            filename = str(obj.get("filename") or "audio.wav")
            fields = {"model": str(obj.get("model") or "whisper-1")}
            for k in ("language", "prompt", "response_format", "temperature"):
                if obj.get(k) is not None:
                    fields[k] = str(obj[k])
            forward_ctype, forward_body = _build_multipart_audio(audio_bytes, filename, fields)
        elif "multipart/form-data" in ctype_low:
            try:
                audio_bytes, filename, fields = _parse_multipart_audio(raw_body, content_type)
            except Exception:
                audio_bytes = b""
            if not audio_bytes and not raw_body:
                return 400, "application/json", json.dumps({"error": "multipart audio file is empty"}).encode("utf-8"), {fg.TRACE_HEADER_NAME: trace_id}
        else:
            return 415, "application/json", json.dumps({"error": "Content-Type must be multipart/form-data or application/json"}).encode("utf-8"), {fg.TRACE_HEADER_NAME: trace_id}

        # 1. Try remote Whisper backend (`FUSEN_WHISPER_URL`)
        remote_err = ""
        try:
            hdrs = {"Content-Type": forward_ctype, fg.TRACE_HEADER_NAME: trace_id}
            req = urllib.request.Request(self.whisper_url, data=forward_body, headers=hdrs, method="POST")
            with urllib.request.urlopen(req, timeout=60.0) as r:
                resp_bytes = r.read()
                resp_ctype = r.headers.get("Content-Type", "application/json")
                with self._lock:
                    self.stats["audio_transcriptions"] += 1
                return int(r.status), resp_ctype, resp_bytes, {
                    fg.TRACE_HEADER_NAME: trace_id,
                    "X-Fusen-Tier": "audio_whisper_remote",
                }
        except urllib.error.HTTPError as exc:
            try:
                err_raw = exc.read()
                if 400 <= exc.code < 500:
                    return int(exc.code), "application/json", err_raw, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": "audio_whisper_error"}
            except Exception:
                pass
            remote_err = str(exc)
        except Exception as exc:
            remote_err = str(exc)

        # 2. Graceful fallback to local `faster-whisper` if installed
        if audio_bytes:
            try:
                local_res = self._try_local_faster_whisper(audio_bytes, filename, fields.get("language"))
                if local_res is not None:
                    with self._lock:
                        self.stats["audio_transcriptions"] += 1
                    return 200, "application/json", json.dumps(local_res).encode("utf-8"), {
                        fg.TRACE_HEADER_NAME: trace_id,
                        "X-Fusen-Tier": "audio_faster_whisper_local",
                    }
            except Exception as local_exc:
                remote_err = f"{remote_err}; local_faster_whisper={local_exc}"

        # 3. Clean structured 503 (never crashes!)
        err_payload = {
            "error": {
                "type": "whisper_backend_unavailable",
                "message": f"Whisper transcription backend unavailable at {self.whisper_url}: {remote_err}",
                "whisper_url": self.whisper_url,
                "hint": "Point FUSEN_WHISPER_URL=http://<host>:<port>/v1/audio/transcriptions to a live Whisper server or install `faster-whisper` locally.",
            }
        }
        return 503, "application/json", json.dumps(err_payload).encode("utf-8"), {
            fg.TRACE_HEADER_NAME: trace_id,
            "X-Fusen-Tier": "audio_whisper_unavailable",
        }

    def handle_audio_speech(
        self,
        body: dict[str, Any],
        incoming_headers: dict[str, str],
    ) -> tuple[int, str, bytes, dict[str, str]]:
        """
        `POST /v1/audio/speech`: forwards OpenAI TTS requests directly to `megapc-wsl`
        RTX 5090 Chatterbox over Tailscale (`FUSEN_TTS_URL`, default `:8881/v1/audio/speech`).
        """
        trace_id = (
            incoming_headers.get(fg.TRACE_HEADER_NAME)
            or incoming_headers.get(fg.TRACE_HEADER_NAME.lower())
            or f"fusen-tts-{uuid.uuid4().hex[:12]}"
        )
        if not str(body.get("input") or "").strip():
            return 400, "application/json", json.dumps({"error": "input text is required for /v1/audio/speech"}).encode("utf-8"), {fg.TRACE_HEADER_NAME: trace_id}
        try:
            hdrs = {"Content-Type": "application/json", fg.TRACE_HEADER_NAME: trace_id}
            req = urllib.request.Request(
                self.tts_url,
                data=json.dumps(body).encode("utf-8"),
                headers=hdrs,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60.0) as r:
                audio_out = r.read()
                ctype = r.headers.get("Content-Type", "audio/mpeg")
                with self._lock:
                    self.stats["audio_speech"] += 1
                return int(r.status), ctype, audio_out, {
                    fg.TRACE_HEADER_NAME: trace_id,
                    "X-Fusen-Tier": "audio_tts_chatterbox",
                }
        except urllib.error.HTTPError as exc:
            try:
                err_raw = exc.read()
            except Exception:
                err_raw = json.dumps({"error": str(exc)}).encode("utf-8")
            return int(exc.code), "application/json", err_raw, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": "audio_tts_error"}
        except Exception as exc:
            err_payload = {
                "error": {
                    "type": "tts_backend_unavailable",
                    "message": f"Chatterbox TTS backend unavailable at {self.tts_url}: {exc}",
                    "tts_url": self.tts_url,
                    "hint": "Verify FUSEN_TTS_URL points to the RTX 5090 Chatterbox /v1/audio/speech server over Tailscale.",
                }
            }
            return 503, "application/json", json.dumps(err_payload).encode("utf-8"), {
                fg.TRACE_HEADER_NAME: trace_id,
                "X-Fusen-Tier": "audio_tts_unavailable",
            }

    def probe_fleet_status(self) -> dict[str, Any]:
        """Fast loopback + Tailscale health probe across the entire Axon/Fusen local & tunnel fleet."""
        gpu0_hdrs = {"Authorization": f"Bearer {self.gpu0_token}"} if self.gpu0_token else {}
        targets: dict[str, tuple[str, dict[str, str]]] = {
            "gpu0_inkling_dev": (f"{self.gpu0_url}/v1/models", gpu0_hdrs),
            "gpu0_warm_weightlab_decision": (f"{self.decision_url}/healthz", {}),
            "gpu1_cere_t4": ("http://127.0.0.1:18307/readyz", {}),
            "megapc_rtx5090_vllm": (f"{self.megapc_vllm_url}/v1/models", {}),
            "megapc_rtx5090_ollama": (f"{self.megapc_url}/api/tags", {}),
            "loopgate_gateway": (f"{self.loopgate_url}/v1/models", {"x-api-key": "fusen-probe", "anthropic-version": "2023-06-01"}),
            "evo_vulkan_tunnel": (f"{DEFAULT_EVO_URL}/readyz", {}),
            "gcp_rtx6000_tunnel": (f"{self.gcp_url}/readyz", {}),
        }
        evo_blackout, evo_guard_meta = is_evo_blackout_et()
        nodes: dict[str, Any] = {}
        for name, (url, hdrs) in targets.items():
            if name == "evo_vulkan_tunnel" and evo_blackout:
                nodes[name] = {
                    "ok": False,
                    "skipped": True,
                    "reason": "evo_blackout_window_0350_0705_et",
                    **evo_guard_meta,
                }
                continue
            t0 = time.perf_counter()
            try:
                req = urllib.request.Request(url, headers=hdrs, method="GET")
                with urllib.request.urlopen(req, timeout=2.0) as r:
                    raw = r.read(8192).decode("utf-8", errors="ignore")
                    info: Any = raw[:200]
                    node_ok = 200 <= r.status < 300
                    try:
                        j = json.loads(raw)
                        if isinstance(j, dict):
                            st_val = str(j.get("state") or "").strip().lower()
                            if st_val in ("stopped", "stopping", "error", "unavailable") or j.get("ready") is False:
                                node_ok = False
                        if name == "gpu0_warm_weightlab_decision":
                            info = {
                                "device": j.get("device"),
                                "rlcd_calibrated": j.get("rlcd_calibrated"),
                                "decisions_served": j.get("decisions_served"),
                                "prefix_cache_hits": j.get("prefix_cache_hits", 0),
                                "last_decide_ms": j.get("last_decide_ms"),
                            }
                        elif name == "megapc_rtx5090_ollama":
                            info = {"models": [m.get("name") for m in (j.get("models") or [])[:8]]}
                        elif name in ("gpu0_inkling_dev", "loopgate_gateway", "megapc_rtx5090_vllm"):
                            info = {"models": [m.get("id") for m in (j.get("data") or [])[:8]]}
                        elif isinstance(j, dict):
                            info = {k: j[k] for k in list(j.keys())[:5]}
                    except Exception:
                        pass
                    nodes[name] = {"ok": node_ok, "http": r.status, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2), "detail": info}
            except Exception as exc:
                nodes[name] = {"ok": False, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2), "error": str(exc)[:120]}
        with self._lock:
            stats_snap = {
                k: (dict(v) if isinstance(v, dict) else v)
                for k, v in self.stats.items()
            }
        return {
            "schema": "fusen.fleet.status/1",
            "ts_utc": utc_now(),
            "stats": stats_snap,
            "circuit_breakers": self.circuit_breaker_snapshot(),
            "load_balancer": self.load_balancer.snapshot(),
            "nodes": nodes,
        }

    # ── Wave 6 live endpoints (#566 mode dispatch, #610 Evo off-peak guard) ──
    @staticmethod
    def _mode_selector_path(model_path: str | None = None) -> str:
        return str(model_path or os.environ.get("FUSEN_MODE_SELECTOR_PATH") or DEFAULT_MODE_SELECTOR_PATH)

    def _record_failover_reason(self, reason: str) -> None:
        with self._lock:
            reasons = self.stats.setdefault("failover_reasons", {})
            reasons[reason] = reasons.get(reason, 0) + 1

    def _record_tier_failure(self, tier: str) -> bool:
        """Increment consecutive failure counter; opens 30s circuit breaker at threshold."""
        now = time.monotonic()
        with self._lock:
            cnt = self._cb_failures.get(tier, 0) + 1
            self._cb_failures[tier] = cnt
            if cnt >= self._cb_threshold:
                self._cb_open_until[tier] = now + self._cb_cooldown_s
                return True
            return False

    def _record_tier_success(self, tier: str) -> None:
        with self._lock:
            self._cb_failures[tier] = 0
            self._cb_open_until.pop(tier, None)

    def _is_tier_circuit_open(self, tier: str) -> bool:
        now = time.monotonic()
        with self._lock:
            until = self._cb_open_until.get(tier, 0.0)
            if until > now:
                return True
            if until > 0.0:
                self._cb_open_until.pop(tier, None)
                self._cb_failures[tier] = 0
            return False

    def circuit_breaker_snapshot(self) -> dict[str, Any]:
        """Locked snapshot of circuit breakers for all tiers."""
        now = time.monotonic()
        with self._lock:
            return {
                t: {
                    "consecutive_failures": self._cb_failures.get(t, 0),
                    "open_remaining_s": round(max(0.0, self._cb_open_until.get(t, 0.0) - now), 2),
                }
                for t in set(self._cb_failures) | set(self._cb_open_until)
            }

    def _load_mode_selector_cached(self, path: str) -> Any:
        """Hot-reload ModeSelectorModel only when file mtime changes (avoids per-request disk I/O)."""
        if ModeSelectorModel is None or not Path(path).is_file():
            return None
        try:
            mtime_ns = Path(path).stat().st_mtime_ns
        except OSError:
            return None
        cache = getattr(self, "_mode_selector_cache", None)
        if isinstance(cache, tuple) and len(cache) == 3 and cache[0] == path and cache[1] == mtime_ns:
            return cache[2]
        try:
            loaded = ModeSelectorModel.load(path)
            self._mode_selector_cache = (path, mtime_ns, loaded)
            return loaded
        except Exception:
            return None

    def recommend_micode_mode(self, task_features: dict[str, Any], model_path: str | None = None) -> dict[str, Any]:
        """Recommend a MiCode mode (plan/shell/codemode/build) for a task prompt or archetype.

        Accepts either explicit ``archetype`` or raw ``prompt`` (automatically inferring
        ``archetype``, ``needs_git_cli``, and ``expected_files_touched`` plus enforcing
        explicit ``plan`` and multimodal ``build`` guards), then dispatches via the trained
        ``ModeSelectorModel`` + ``EpsilonGreedyModeDispatcher``.
        """
        if not isinstance(task_features, dict):
            return {"ok": False, "error": "task_features must be a JSON object", "model_loaded": False}

        features = dict(task_features)
        raw_prompt = str(features.get("prompt") or "").strip()
        if raw_prompt and not features.get("archetype"):
            p_low = raw_prompt.lower()
            if any(w in p_low for w in ("plan ", "design ", "propose ", "outline ")) or p_low.startswith("plan"):
                return {
                    "ok": True,
                    "mode": "plan",
                    "confidence": 0.99,
                    "reason": "explicit planning/design prompt guard",
                    "source": "prompt_plan_guard",
                    "model_loaded": True,
                    "cli_flags": ["--mode", "plan"],
                }
            if any(w in p_low for w in ("screenshot", "view image", "mermaid", "diagram", "mcp ")):
                return {
                    "ok": True,
                    "mode": "build",
                    "confidence": 0.95,
                    "reason": "multimodal/MCP structured-tool prompt guard",
                    "source": "prompt_multimodal_guard",
                    "model_loaded": True,
                    "cli_flags": ["--mode", "build"],
                }
            try:
                from mode_ab_bench_and_selector import infer_archetype_from_prompt
                inferred = infer_archetype_from_prompt(raw_prompt)
            except Exception:
                inferred = {"archetype": "single_file_surgical", "needs_git_cli": False, "expected_files_touched": 1}
            for k, v in inferred.items():
                features.setdefault(k, v)

        if EpsilonGreedyModeDispatcher is None:
            return {"ok": False, "error": "wave6 mode dispatcher unavailable", "model_loaded": False}
        path = self._mode_selector_path(model_path)
        model: Any = self._load_mode_selector_cached(path)
        explore = bool(features.get("explore", False))
        try:
            disp = EpsilonGreedyModeDispatcher(model=model, epsilon=WAVE6_EXPLORE_EPSILON if explore else 0.0)
            decision = disp.dispatch(features)
        except Exception as exc:
            return {"ok": False, "error": str(exc)[:200], "model_loaded": model is not None}
        return {"ok": True, "model_loaded": model is not None, "inferred_archetype": features.get("archetype"), **decision}

    def cereworld_backbone_status(self) -> dict[str, Any]:
        """Fast, non-blocking check of the CereWorld/CereOmniMoE backbone assets on disk.

        Pure ``Path.exists()`` filesystem probes -- never touches GPU 1, never blocks on
        device I/O, and never raises. Used by /health and /v1/fusen/stats to report whether
        the grafted-experts / MTP heads / bridge config / adapters are materialized.
        """
        paths: dict[str, str] = {
            "graft_experts": "/var/lib/axon-forge/omniworld_qwen4_graft_v1/qwen4_cereworld_graft_experts.pt",
            "mtp_heads": "/var/lib/axon-forge/qwen4_mtp_distill_v1/qwen4_mtp3_heads.pt",
            "coder_bridge_config": "/var/lib/axon-forge/telemetry/CEREOMNIMOE_CODER_BRIDGE_CONFIG.json",
            "coding_dpo_adapter": "/var/lib/axon-forge/adapters/axon-lang-metal-coding-dpo-v10",
            "reviewer_lora_adapter": "/var/lib/axon-forge/adapters/axon-reviewer-lora-v3-balanced",
        }
        present: dict[str, bool] = {}
        for key, p_str in paths.items():
            try:
                present[key] = Path(p_str).exists()
            except OSError:
                present[key] = False
        return {
            "present": present,
            "all_present": all(present.values()),
            "paths": paths,
        }

    def wave6_status(self) -> dict[str, Any]:
        """Additive Wave 6 status block for /v1/fusen/stats; never raises."""
        path = self._mode_selector_path()
        evo_in_blackout, evo_et_meta = is_evo_blackout_et()
        evo: dict[str, Any]
        try:
            evo = EvoOffPeakScheduler().check() if EvoOffPeakScheduler is not None else {"available": False}
        except Exception as exc:
            evo = {"available": False, "error": str(exc)[:120]}
        try:
            if isinstance(evo, dict) and evo.get("available"):
                evo = {**evo, **EvoOffPeakScheduler().status(_as_utc(None))}
        except Exception:
            pass
        if isinstance(evo, dict):
            evo = {**evo, **evo_et_meta}
            if evo_in_blackout:
                evo["allowed"] = False
                evo["auto_stop_required"] = True
        try:
            loaded = Path(path).is_file()
        except OSError:
            loaded = False
        return {
            "evo_offpeak": evo,
            "mode_selector_path": path,
            "mode_selector_loaded": loaded,
            "prefix_canonicalized_count": int(self.stats.get("prefix_canonicalized_count", 0)),
            "prefix_keys_sorted_count": int(self.stats.get("prefix_keys_sorted_count", 0)),
            "fanout_runs": int(self.stats.get("fanout_runs", 0)),
            "fanout_total_candidates": int(self.stats.get("fanout_total_candidates", 0)),
        }

    def _record_gpu0_usage(self, source: str, total: int, cached: int, error: str | None = None) -> None:
        with self._lock:
            self.stats["gpu0_usage_observed_count"] += 1
            self.stats["gpu0_usage_total_tokens"] += max(0, int(total))
            self.stats["gpu0_usage_cached_tokens"] += max(0, int(cached))
            counts = self.stats["gpu0_usage_source_counts"]
            counts[source] = int(counts.get(source, 0)) + 1
            if error is not None:
                counts["error"] = int(counts.get("error", 0)) + 1
                self.stats["gpu0_usage_unexplained"] += 1
                err_counts = self.stats["gpu0_usage_error_counts"]
                err_counts[error] = int(err_counts.get(error, 0)) + 1

    def _check_and_record_prefix_reuse(self, tier: str, clean_body: dict[str, Any]) -> bool:
        """Track canonicalized system+tools prefix reuse per tier (bounded 512-entry LRU, 1800s TTL)."""
        try:
            view = canonicalize_prefix_view(clean_body, stats=self.stats)
            if len(view.get("serialized") or "") < 64:
                return False
            pkey = (tier, str(view["key"]))
        except Exception:
            return False
        now = time.monotonic()
        with self._lock:
            lru = getattr(self, "_prefix_seen_lru", None)
            if lru is None:
                lru = OrderedDict()
                self._prefix_seen_lru = lru
            prev = lru.get(pkey)
            hit = prev is not None and (now - prev) <= 1800.0
            lru[pkey] = now
            lru.move_to_end(pkey)
            while len(lru) > 512:
                lru.popitem(last=False)
            k = "prefix_reuse_hits" if hit else "prefix_reuse_misses"
            self.stats[k] = int(self.stats.get(k, 0)) + 1
            return hit

    def _record_done(
        self,
        trace_id: str,
        requested_model: str,
        tier: str,
        target_model: str,
        t0: float,
        cache_hit: bool = False,
        tokens: int = 0,
        cached_tokens: int = 0,
        prefix_reuse_hit: bool = False,
    ) -> None:
        dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        with self._lock:
            if tier.startswith("tier_0"):
                self.stats["tier0_total"] += 1
            elif tier.startswith("tier_1"):
                self.stats["tier1_total"] += 1
            elif tier.startswith("tier_2"):
                self.stats["tier2_total"] += 1
        self.span_flusher.enqueue(
            {
                "schema": "axon.pipeline.span/1",
                "ts_utc": utc_now(),
                "trace_id": trace_id,
                "component": "fusen_router",
                "stage": tier,
                "duration_ms": round(float(dur_ms), 3),
                "tokens": int(tokens),
                "cached_tokens": int(cached_tokens),
                "cache_hit": bool(cache_hit),
                "prefix_reuse_hit": bool(prefix_reuse_hit),
                "status": "ok",
                "meta": {"requested_model": requested_model, "target_model": target_model},
            }
        )
        self._log_route(
            {
                "ts_utc": utc_now(),
                "trace_id": trace_id,
                "requested_model": requested_model,
                "tier": tier,
                "target_model": target_model,
                "duration_ms": dur_ms,
                "tokens": int(tokens),
                "cached_tokens": int(cached_tokens),
                "cache_hit": bool(cache_hit),
                "prefix_reuse_hit": bool(prefix_reuse_hit),
            }
        )


_RESP_CACHED_TOK_RE = re.compile(rb'"(?:cached_tokens|cache_read_input_tokens)"\s*:\s*(\d+)')
_RESP_IN_TOK_RE = re.compile(rb'"(?:prompt_tokens|input_tokens)"\s*:\s*(\d+)')
_RESP_OUT_TOK_RE = re.compile(rb'"(?:completion_tokens|output_tokens)"\s*:\s*(\d+)')


def _extract_response_usage_tokens(raw: bytes | None) -> tuple[tuple[int, int], str, str | None]:
    """Extract `(total_tokens, cached_tokens)` from JSON or SSE upstream responses (zero-throw).

    Returns (usage_tuple, source, error_string) where source is one of:
    "top_level", "openai", "anthropic", "gpu0_usage", "none", "error", "malformed",
    "missing_total", "missing_cached". On error, usage_tuple is (0, 0).
    """
    if not raw:
        return (0, 0), "none", None
    out, cached, src = 0, 0, "none"
    obj: Any = None
    try:
        obj = json.loads(raw.decode("utf-8", errors="ignore"))
    except Exception:
        for m in _RESP_IN_TOK_RE.finditer(raw):
            out += int(m.group(1))
        for m in _RESP_CACHED_TOK_RE.finditer(raw):
            cached = max(cached, int(m.group(1)))
        if out > 0:
            src = "sse_stream"
        elif cached > 0:
            src = "sse_stream_cached_only"
        else:
            return (0, 0), "error", "json_parse_error_and_regex_fallback_failed"
        return (out, cached), src, None

    if isinstance(obj, dict):
        u = obj.get("usage") if isinstance(obj.get("usage"), dict) else obj
        # 1. Check top-level usage first
        if isinstance(obj.get("usage"), dict):
            u = obj["usage"]
            src = "top_level"
        # 2. OpenAI / vLLM
        elif isinstance(obj.get("prompt_tokens"), int) or isinstance(obj.get("completion_tokens"), int):
            u = obj
            src = "openai"
        # 3. Anthropic
        elif isinstance(obj.get("input_tokens"), int) or isinstance(obj.get("output_tokens"), int):
            u = obj
            src = "anthropic"
        # 4. GPU-0 Inkling usage block
        elif isinstance(obj.get("gpu0_usage"), dict):
            u = obj["gpu0_usage"]
            src = "gpu0_usage"
        else:
            return (0, 0), "missing_total", "usage_keys_unrecognized"

        total = (
            u.get("total_tokens")
            or (int(u.get("prompt_tokens", 0) or 0) + int(u.get("completion_tokens", 0) or 0))
            or (int(u.get("input_tokens", 0) or 0) + int(u.get("output_tokens", 0) or 0))
        )
        if not total and src in ("top_level", "openai", "anthropic", "gpu0_usage"):
            return (0, 0), "missing_total", "total_not_computable"
        if total is None:
            return (0, 0), "missing_total", "total_not_computable"
        out = int(total)

        # cached tokens extraction
        det = u.get("prompt_tokens_details")
        if isinstance(det, dict):
            cached = int(det.get("cached_tokens") or 0)
        cache_hit_t = u.get("cache_hit_tokens") or u.get("cache_read_input_tokens")
        if cache_hit_t is not None:
            cached = int(cache_hit_t)
        else:
            cache_read_in = u.get("cache_read_input_tokens")
            if cache_read_in is not None:
                cached = int(cache_read_in)
            else:
                cache_read_t = u.get("cached_tokens")
                if cache_read_t is not None:
                    cached = int(cache_read_t)
                else:
                    cached = 0

        if out > 0:
            return (out, cached), src, None
        else:
            return (0, 0), "missing_total", "total_not_computable"
    return (0, 0), "error", "invalid_usage_type"


def _parse_gpu0_usage_block(raw: bytes | None) -> tuple[dict[str, int], str | None]:
    """Extract gpu0_usage block from raw JSON bytes. Zero-throw.

    Returns (dict_with_total_and_cached, error_string).
    If parsing fails or keys are missing, returns ({}, error_string).
    """
    if not raw:
        return {}, "empty_response"
    try:
        obj = json.loads(raw.decode("utf-8", errors="ignore"))
    except Exception:
        return {}, "json_parse_error"
    if not isinstance(obj, dict):
        return {}, "invalid_response_type"
    usage = obj.get("gpu0_usage")
    if not isinstance(usage, dict):
        return {}, "missing_gpu0_usage_block"
    total = usage.get("total_tokens")
    cached = usage.get("cached_tokens")
    if total is None or cached is None:
        return {}, "missing_usage_keys"
    try:
        t = int(total)
        c = int(cached)
    except (TypeError, ValueError):
        return {}, "invalid_usage_types"
    return {"total_tokens": t, "cached_tokens": c}, None


def _safe_header_value(value: Any, max_len: int = 200) -> str:
    """Sanitize a custom HTTP response header value.

    Strips CR/LF (and any other control chars) so an upstream 503 JSON body
    with a trailing newline can never trigger `Invalid header value` / HTTP 502,
    and truncates to a safe length.
    """
    s = value if isinstance(value, str) else str(value)
    s = "".join(ch for ch in s if ch >= " " and ch != "\x7f")
    s = s.strip()
    if len(s) > max_len:
        s = s[:max_len]
    return s


def _sanitize_headers(headers: dict[str, Any] | None) -> dict[str, str]:
    """Sanitize every custom response header value (newline-safe, length-bounded)."""
    if not headers:
        return {}
    return {str(k): _safe_header_value(v) for k, v in headers.items()}


class _HandlerStreamWriter:
    """#132: Zero-buffering chunked SSE writer bound to a `BaseHTTPRequestHandler`."""

    def __init__(self, handler: BaseHTTPRequestHandler) -> None:
        self._handler = handler
        self.headers_sent = False
        self._chunked = False
        self._finished = False

    def send_headers(
        self,
        code: int,
        ctype: str,
        extra_headers: dict[str, str] | None = None,
        chunked: bool = True,
    ) -> None:
        if self.headers_sent:
            return
        self.headers_sent = True
        use_chunked = bool(chunked and getattr(self._handler, "request_version", "HTTP/1.1") >= "HTTP/1.1")
        self._chunked = use_chunked
        self._handler.send_response(code)
        self._handler.send_header("Content-Type", ctype)
        self._handler.send_header("Cache-Control", "no-cache")
        self._handler.send_header("X-Accel-Buffering", "no")
        if use_chunked:
            self._handler.send_header("Transfer-Encoding", "chunked")
        else:
            self._handler.send_header("Connection", "close")
            self._handler.close_connection = True
        for k, v in _sanitize_headers(extra_headers).items():
            if k.lower() not in ("content-length", "transfer-encoding"):
                self._handler.send_header(k, v)
        self._handler.end_headers()
        self._handler.wfile.flush()

    def write_chunk(self, chunk: bytes) -> None:
        if not chunk:
            return
        if self._chunked:
            self._handler.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
        else:
            self._handler.wfile.write(chunk)
        self._handler.wfile.flush()

    def finish(self) -> None:
        if self._finished:
            return
        self._finished = True
        if self.headers_sent and self._chunked:
            self._handler.wfile.write(b"0\r\n\r\n")
            self._handler.wfile.flush()


def _apply_cloud_dlp_redaction(payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Redact API keys, secrets, and PII from outbound cloud payloads (including Anthropic list `system` & `tool_result`)."""
    try:
        stack_dir = str(Path(__file__).resolve().parent.parent / "axon_stack")
        if stack_dir not in sys.path:
            sys.path.insert(0, stack_dir)
        import loopgate_enterprise as _lge  # type: ignore
    except Exception:
        return payload, 0

    hits = 0

    def _redact_str(s: str) -> str:
        nonlocal hits
        r = _lge.dlp_scan_and_redact(s)
        if r["finding_count"]:
            hits += int(r["finding_count"])
            return str(r["redacted_text"])
        return s

    def _redact_json_value(val: Any) -> tuple[Any, bool]:
        if isinstance(val, str):
            nv = _redact_str(val)
            return nv, nv != val
        if isinstance(val, list):
            out_l: list[Any] = []
            ch = False
            for item in val:
                ni, c = _redact_json_value(item)
                out_l.append(ni)
                ch = ch or c
            return (out_l, True) if ch else (val, False)
        if isinstance(val, dict):
            out_d: dict[str, Any] = {}
            ch = False
            for k, v in val.items():
                nv, c = _redact_json_value(v)
                out_d[k] = nv
                ch = ch or c
            return (out_d, True) if ch else (val, False)
        return val, False

    def _redact_blocks(blocks: list[Any]) -> tuple[list[Any], bool]:
        out_blocks: list[Any] = []
        changed = False
        for blk in blocks:
            if not isinstance(blk, dict):
                out_blocks.append(blk)
                continue
            b_copy = dict(blk)
            b_changed = False
            if isinstance(b_copy.get("text"), str):
                nt = _redact_str(b_copy["text"])
                if nt != b_copy["text"]:
                    b_copy["text"] = nt
                    b_changed = True
            # Anthropic `tool_result` blocks hold secrets in `content` (`str` or list of text blocks)
            bc = b_copy.get("content")
            if isinstance(bc, str):
                nc = _redact_str(bc)
                if nc != bc:
                    b_copy["content"] = nc
                    b_changed = True
            elif isinstance(bc, list):
                nb, ch2 = _redact_blocks(bc)
                if ch2:
                    b_copy["content"] = nb
                    b_changed = True
            # Anthropic `tool_use` blocks hold secrets in `input` dicts
            if isinstance(b_copy.get("input"), dict):
                ni, ch3 = _redact_json_value(b_copy["input"])
                if ch3:
                    b_copy["input"] = ni
                    b_changed = True
            out_blocks.append(b_copy if b_changed else blk)
            changed = changed or b_changed
        return out_blocks, changed

    out = dict(payload)
    sys_val = out.get("system")
    if isinstance(sys_val, str):
        ns = _redact_str(sys_val)
        if ns != sys_val:
            out["system"] = ns
    elif isinstance(sys_val, list):
        ns_blocks, ch = _redact_blocks(sys_val)
        if ch:
            out["system"] = ns_blocks

    msgs = out.get("messages")
    if isinstance(msgs, list):
        new_msgs = []
        for m in msgs:
            if not isinstance(m, dict):
                new_msgs.append(m)
                continue
            m_copy = dict(m)
            m_changed = False
            mc = m_copy.get("content")
            if isinstance(mc, str):
                nm = _redact_str(mc)
                if nm != mc:
                    m_copy["content"] = nm
                    m_changed = True
            elif isinstance(mc, list):
                nb, ch = _redact_blocks(mc)
                if ch:
                    m_copy["content"] = nb
                    m_changed = True
            # OpenAI `tool_calls[].function.arguments`
            tcs = m_copy.get("tool_calls")
            if isinstance(tcs, list):
                ntcs, ch_tc = _redact_json_value(tcs)
                if ch_tc:
                    m_copy["tool_calls"] = ntcs
                    m_changed = True
            new_msgs.append(m_copy if m_changed else m)
        out["messages"] = new_msgs
    return out, hits


def _render_gateway_prometheus_metrics(engine: FusenRouterEngine) -> str:
    """Combine live `FusenRouterEngine` counters with `cere_control` Prometheus telemetry."""
    with engine._lock:
        st = dict(engine.stats)
    total = int(st.get("total_requests") or 0)
    local = int(st.get("tier0_total") or 0) + int(st.get("tier1_total") or 0) + int(st.get("tier2_total") or 0)
    dlp_n = int(st.get("dlp_redactions_total") or 0)
    comp_n = int(st.get("compliance_local_only_enforced") or 0)
    lines = [
        "# HELP fusen_router_requests_total Total requests handled by Fusen/Loopgate router",
        "# TYPE fusen_router_requests_total counter",
        f"fusen_router_requests_total {total}",
        "# HELP fusen_router_local_requests_total Requests resolved on local tiers (Tier 0/1/2)",
        "# TYPE fusen_router_local_requests_total counter",
        f"fusen_router_local_requests_total {local}",
        "# HELP fusen_router_saved_usd_total Cumulative USD saved vs cloud frontier baseline",
        "# TYPE fusen_router_saved_usd_total counter",
        f"fusen_router_saved_usd_total {float(engine.total_saved_usd):.6f}",
        "# HELP fusen_router_dlp_redactions_total Secrets and PII items redacted before cloud escalation",
        "# TYPE fusen_router_dlp_redactions_total counter",
        f"fusen_router_dlp_redactions_total {dlp_n}",
        "# HELP fusen_router_compliance_local_only_total Requests locked to local fleet via compliance policy",
        "# TYPE fusen_router_compliance_local_only_total counter",
        f"fusen_router_compliance_local_only_total {comp_n}",
    ]
    try:
        stack_dir = str(Path(__file__).resolve().parent.parent / "axon_stack")
        if stack_dir not in sys.path:
            sys.path.insert(0, stack_dir)
        import cere_control as _cctl  # type: ignore

        lines.append(_cctl.export_prometheus_metrics().rstrip("\n"))
    except Exception:
        pass
    return "\n".join(lines) + "\n"


# --- v1 media serving + rendering (safe, no-LLM, deterministic) ---
_MEDIA_SAFE_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_MEDIA_MIME = {
    ".mp4": "video/mp4",
    ".mpg": "video/mpeg",
    ".png": "image/png",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".mp3": "audio/mpeg",
    ".usda": "text/plain; charset=utf-8",
    ".glb": "model/gltf-binary",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".wasm": "application/wasm",
    ".json": "application/json",
    ".webm": "video/webm",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def _resolve_safe_media_file(filename: str, media_dir: Path | None = None) -> Path | None:
    """Resolve `filename` against `media_dir` (default `FUSEN_MEDIA_DIR`), rejecting traversal.

    Strict allowlist: only `[A-Za-z0-9._-]+` is accepted; `..`, `/`, and backslashes are rejected.
    Returns the resolved regular file path, or `None` if invalid or not a regular file.
    """
    if not isinstance(filename, str) or not filename:
        return None
    if not _MEDIA_SAFE_RE.match(filename):
        return None
    if ".." in filename or "/" in filename or "\\" in filename:
        return None
    base = media_dir if media_dir is not None else Path(os.environ.get("FUSEN_MEDIA_DIR", "/var/lib/axon-forge/media"))
    base_resolved = base.resolve()
    resolved = (base_resolved / filename).resolve()
    try:
        resolved.relative_to(base_resolved)
    except ValueError:
        return None
    try:
        if resolved.is_file():
            return resolved
    except OSError:
        return None
    return None


def _render_media_player_html(filename: str) -> bytes:
    """Return a minimal dark-mode HTML5 player page for the given safe filename."""
    import html as _html
    esc = _html.escape(filename, quote=True)
    ext = Path(filename).suffix.lower()
    if ext in (".mp4", ".mpg"):
        body = f"<video controls autoplay loop playsinline style='max-width:95vw;max-height:80vh' src='/v1/media/files/{esc}'></video>"
    elif ext in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
        body = (
            f"<img src='/v1/media/files/{esc}' alt='{esc}' style='max-width:95vw;max-height:80vh'>"
            f"<div><a href='/v1/media/files/{esc}' download>Download</a></div>"
        )
    else:
        body = f"<p>Unsupported media type: {_html.escape(ext)}</p>"
    page = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>{esc}</title>"
        "<style>body{background:#0b0d12;color:#e6e6e6;display:flex;align-items:center;justify-content:center;min-height:100vh;margin:0;font-family:system-ui,sans-serif}</style>"
        "</head><body>" + body + "</body></html>"
    )
    return page.encode("utf-8")


_VIEWER_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif"})


def _render_media_viewer_html(
    img: str | None = None,
    before: str | None = None,
    after: str | None = None,
    title: str = "",
    recent_images: tuple[str, ...] = (),
) -> bytes:
    """Return a self-contained dark-mode interactive image viewer page.

    Supports three modes:
    a) Before/After draggable split-screen slider (when both `before` and `after` are set).
    b) Full-screen zoomable single image viewer (when `img` is set).
    c) Clickable thumbnail gallery of recent images with auto-paired before/after compare links.
    """
    import html as _html
    from urllib.parse import quote as _q
    esc = lambda s: _html.escape(str(s), quote=True)
    files = lambda s: _q(str(s), safe="")

    css = (
        "*,*::before,*::after{box-sizing:border-box}"
        "body{margin:0;background:#0a0c12;color:#e2e4ea;font-family:system-ui,sans-serif;"
        "min-height:100vh;display:flex;flex-direction:column;align-items:center}"
        "h1{font-size:1.15rem;font-weight:600;margin:14px 0 6px;letter-spacing:.02em}"
        ".toolbar{display:flex;gap:6px;margin:8px 0 10px;flex-wrap:wrap;justify-content:center}"
        ".btn{background:#1a1f2e;color:#c8cad0;border:1px solid #2a3040;border-radius:6px;"
        "padding:5px 13px;cursor:pointer;font-size:.82rem;transition:background .15s}"
        ".btn:hover{background:#252d3e}"
        ".btn.active{background:#1d3a5c;border-color:#3b82f6;color:#93c5fd}"
        "a{color:#60a5fa;text-decoration:none}"
        ".dl{display:inline-block;margin:8px 0}"
        ".gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));"
        "gap:12px;padding:12px;width:100%;max-width:1100px}"
        ".card{background:#12151e;border:1px solid #1e2233;border-radius:8px;overflow:hidden;"
        "display:flex;flex-direction:column;align-items:center;padding:8px}"
        ".card img{width:100%;height:120px;object-fit:cover;border-radius:4px}"
        ".card .name{font-size:.72rem;margin-top:4px;word-break:break-all;text-align:center;color:#8b8fa3}"
        ".compare-links{margin-top:4px;display:flex;gap:6px;flex-wrap:wrap;justify-content:center}"
        ".compare-links a{font-size:.72rem;color:#fde047;font-weight:600}"
        "#slider{position:relative;max-width:95vw;max-height:80vh;overflow:hidden;border-radius:8px;"
        "cursor:ew-resize;user-select:none;display:inline-block;border:1px solid #2a3040}"
        "#slider img{display:block;max-width:95vw;max-height:80vh;pointer-events:none}"
        "#slider .after-wrap{position:absolute;top:0;left:0;height:100%;overflow:hidden}"
        "#slider .after-wrap img{max-width:none;max-height:none;height:100%;width:auto}"
        "#slider .divider{position:absolute;top:0;width:3px;height:100%;background:#fbbf24;box-shadow:0 0 10px rgba(0,0,0,.8);z-index:2;pointer-events:none}"
        "#slider .tag{position:absolute;top:10px;padding:4px 10px;border-radius:999px;font-size:.74rem;font-weight:700;z-index:3;pointer-events:none}"
        "#slider .tag.b{left:10px;background:rgba(127,29,29,.85);color:#fecaca}"
        "#slider .tag.a{right:10px;background:rgba(20,83,45,.85);color:#bbf7d0}"
        "#viewer-img{max-width:95vw;max-height:80vh;cursor:zoom-in;display:block;margin:0 auto;border-radius:6px}"
        "#viewer-img.native{cursor:zoom-out;max-width:none;max-height:none}"
    )
    base_js = (
        "(function(){"
        "var s=document.getElementById('slider');"
        "if(s){"
        "var aw=s.querySelector('.after-wrap'),dv=s.querySelector('.divider'),sb=document.getElementById('sidebyside'),drag=false;"
        "function setPct(p){p=Math.max(0,Math.min(1,p));var r=s.getBoundingClientRect();"
        "var w=r.width*p;aw.style.width=w+'px';dv.style.left=(w-1.5)+'px';}"
        "function mv(x){var r=s.getBoundingClientRect();if(r.width>0)setPct((x-r.left)/r.width);}"
        "s.addEventListener('mousedown',function(e){drag=true;mv(e.clientX);e.preventDefault();});"
        "s.addEventListener('touchstart',function(e){drag=true;mv(e.touches[0].clientX);},{passive:true});"
        "document.addEventListener('mousemove',function(e){if(drag)mv(e.clientX);});"
        "document.addEventListener('touchmove',function(e){if(drag)mv(e.touches[0].clientX);},{passive:true});"
        "document.addEventListener('mouseup',function(){drag=false;});"
        "document.addEventListener('touchend',function(){drag=false;});"
        "function setMode(m){"
        "document.querySelectorAll('.mode-btn').forEach(function(b){b.classList.toggle('active',b.dataset.mode===m);});"
        "if(m==='sidebyside'){s.style.display='none';if(sb)sb.style.display='flex';return;}"
        "s.style.display='inline-block';if(sb)sb.style.display='none';"
        "if(m==='before')setPct(1.0);else if(m==='after')setPct(0.0);else setPct(0.5);}"
        "document.querySelectorAll('.mode-btn').forEach(function(b){b.addEventListener('click',function(){setMode(b.dataset.mode);});});"
        "window.addEventListener('resize',function(){setPct(0.5);});"
        "}"
        "var img=document.getElementById('viewer-img');"
        "if(img){img.addEventListener('click',function(){img.classList.toggle('native');});}"
        "})()"
    )

    parts: list[str] = []
    parts.append(
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{esc(title or 'CereWorld Media Viewer')}</title>"
        f"<style>{css}</style></head><body>"
    )
    parts.append(f"<h1>{esc(title or 'CereWorld Media Viewer')}</h1>")

    # ---- Mode A: before/after slider ----
    if before and after:
        parts.append(
            "<div class='toolbar'>"
            "<a class='btn' href='/v1/media/viewer'>&larr; Gallery</a>"
            "<button class='btn mode-btn' data-mode='before'>Before</button>"
            "<button class='btn mode-btn active' data-mode='split'>50 / 50</button>"
            "<button class='btn mode-btn' data-mode='after'>After</button>"
            "<button class='btn mode-btn' data-mode='sidebyside'>Side-by-Side</button>"
            "</div>"
            "<div id='slider'>"
            "<span class='tag b'>BEFORE</span><span class='tag a'>AFTER</span>"
            f"<img src='/v1/media/files/{files(after)}' alt='{esc(after)}'>"
            f"<div class='after-wrap' style='width:50%'><img src='/v1/media/files/{files(before)}' alt='{esc(before)}'></div>"
            "<div class='divider' style='left:50%'></div></div>"
            "<div id='sidebyside' style='display:none;gap:12px;justify-content:center;flex-wrap:wrap;padding:8px'>"
            f"<img src='/v1/media/files/{files(before)}' alt='{esc(before)}' style='max-width:46vw;max-height:80vh;border-radius:6px'>"
            f"<img src='/v1/media/files/{files(after)}' alt='{esc(after)}' style='max-width:46vw;max-height:80vh;border-radius:6px'>"
            "</div>"
        )
    # ---- Mode B: single zoomable viewer ----
    elif img:
        parts.append(
            "<div class='toolbar'>"
            "<a class='btn' href='/v1/media/viewer'>&larr; Gallery</a>"
            f"<a class='btn' href='/v1/media/files/{files(img)}' download>Download</a>"
            "</div>"
            f"<img id='viewer-img' src='/v1/media/files/{files(img)}' alt='{esc(img)}' title='Click to toggle 1:1 native zoom'>"
        )
    # ---- Mode C: gallery ----
    elif recent_images:
        recent_set = set(recent_images)
        parts.append("<div class='gallery'>")
        for name in recent_images:
            parts.append(
                "<div class='card'>"
                f"<a href='/v1/media/viewer?img={files(name)}'><img src='/v1/media/files/{files(name)}' alt='{esc(name)}' loading='lazy'></a>"
                f"<div class='name'>{esc(name)}</div>"
                "<div class='compare-links'>"
            )
            pair_b, pair_a = None, None
            if name.startswith("preview_before_"):
                cand_a = "preview_after_" + name[len("preview_before_"):]
                if cand_a in recent_set or _resolve_safe_media_file(cand_a):
                    pair_b, pair_a = name, cand_a
            elif name.startswith("preview_after_"):
                cand_b = "preview_before_" + name[len("preview_after_"):]
                if cand_b in recent_set or _resolve_safe_media_file(cand_b):
                    pair_b, pair_a = cand_b, name
            if pair_b and pair_a:
                label = Path(pair_a[len("preview_after_"):]).stem.replace("_", " ").title()
                parts.append(
                    f"<a href='/v1/media/viewer?before={files(pair_b)}&amp;after={files(pair_a)}&amp;title={files(label)}'>&#x25b6; Compare Slider</a>"
                )
            parts.append("</div></div>")
        parts.append("</div>")

    parts.append(f"<script>{base_js}</script></body></html>")
    return "".join(parts).encode("utf-8")


def make_handler(engine: FusenRouterEngine):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = False

        def setup(self) -> None:
            super().setup()
            try:
                if self.connection.family in (socket.AF_INET, socket.AF_INET6):
                    self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

        def address_string(self) -> str:
            if isinstance(self.client_address, tuple) and self.client_address:
                return str(self.client_address[0])
            return str(self.client_address or "unix")

        def _send(self, code: int, ctype: str, payload: bytes, extra_headers: dict[str, str] | None = None) -> None:
            if code == 200 and ctype.lower().startswith("text/html") and payload:
                try:
                    _ensure_omniworld_path()
                    from cereworld_browser_recorder import inject_flight_recorder  # type: ignore[import-not-found]
                    payload = inject_flight_recorder(payload.decode("utf-8", "ignore")).encode("utf-8")
                except Exception:
                    pass
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(payload)))
            for k, v in _sanitize_headers(extra_headers).items():
                if k.lower() in ("content-length", "transfer-encoding"):
                    continue
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(payload)

        def _send_json_gzip(self, code: int, raw: bytes) -> None:
            """Send JSON with optional gzip compression based on Accept-Encoding."""
            extra_headers = {}
            if len(raw) >= 1024 and "gzip" in self.headers.get("Accept-Encoding", "").lower():
                raw = gzip.compress(raw, compresslevel=6)
                extra_headers = {"Content-Encoding": "gzip", "Vary": "Accept-Encoding"}
            self._send(code, "application/json", raw, extra_headers=extra_headers)

        def _read_json_body(self, max_bytes: int = 1_048_576) -> tuple[dict[str, Any] | None, int]:
            length_hdr = self.headers.get("Content-Length", "0")
            try:
                length = int(length_hdr)
            except ValueError:
                return None, 400
            if length > max_bytes:
                return None, 413
            if length < 0:
                return None, 400
            raw_in = self.rfile.read(length)
            try:
                data = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                if not isinstance(data, dict):
                    return None, 400
                return data, 200
            except Exception:
                return None, 400

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            self._send(code, "application/json", json.dumps(payload).encode("utf-8"))

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[fusen-router] {self.address_string()} - {fmt % args}\n")

        def do_GET(self) -> None:
            _p = urllib.parse.urlsplit(self.path).path
            if self.path == "/favicon.ico":
                svg = "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect width='32' height='32' rx='8' fill='#07101f'/><polygon points='16,4 28,16 16,28 4,16' fill='#2dd4bf'/></svg>"
                self.send_response(200)
                self.send_header("Content-Type", "image/svg+xml")
                self.send_header("Content-Length", str(len(svg.encode())))
                self.send_header("Cache-Control", "public, max-age=86400")
                self.end_headers()
                self.wfile.write(svg.encode())
                return
            if self.path in ("/healthz", "/health"):
                raw = json.dumps(
                    {
                        "ok": True,
                        "service": "fusen-meta-model-router",
                        "models": [m["id"] for m in FUSEN_MODELS],
                        "stats": engine.stats,
                        "total_saved_usd": round(engine.total_saved_usd, 6),
                        "http_pool": engine.http_pool.stats(),
                        "path_a_cereworld_graft": True,
                        "cereworld_backbone": engine.cereworld_backbone_status(),
                        "wave6": engine.wave6_status(),
                        "arch_deployments": _arch_deployments_health_summary(),
                    }
                ).encode("utf-8")
                self._send(200, "application/json", raw)
            elif self.path.split("?", 1)[0] == "/v1beta/models":
                gem_models = [
                    {"name": "models/cereworld", "version": "01", "displayName": "CereWorld 397B", "description": "397B MoE local engine (CEREBRAS-CLASS)", "inputTokenLimit": 262144, "outputTokenLimit": 16384, "supportedGenerationMethods": ["generateContent", "streamGenerateContent", "countTokens"]},
                    {"name": "models/cereworld-max", "version": "01", "displayName": "CereWorld 397B max", "description": "397B MoE local engine with max tokens", "inputTokenLimit": 262144, "outputTokenLimit": 32768, "supportedGenerationMethods": ["generateContent", "streamGenerateContent", "countTokens"]},
                    {"name": "models/fusen-local", "version": "01", "displayName": "Fusen Local", "description": "Local Fusen meta-model router", "inputTokenLimit": 262144, "outputTokenLimit": 16384, "supportedGenerationMethods": ["generateContent", "streamGenerateContent", "countTokens"]},
                    {"name": "models/gemini-2.5-pro", "version": "01", "displayName": "Gemini 2.5 Pro", "description": "Cloud Gemini 2.5 Pro", "inputTokenLimit": 262144, "outputTokenLimit": 16384, "supportedGenerationMethods": ["generateContent", "streamGenerateContent", "countTokens"]},
                    {"name": "models/gemini-2.5-flash", "version": "01", "displayName": "Gemini 2.5 Flash", "description": "Cloud Gemini 2.5 Flash", "inputTokenLimit": 262144, "outputTokenLimit": 16384, "supportedGenerationMethods": ["generateContent", "streamGenerateContent", "countTokens"]},
                ]
                raw = json.dumps({"models": gem_models}).encode("utf-8")
                self._send(200, "application/json", raw)
            elif self.path.startswith("/v1/models"):
                raw = json.dumps(
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": m["id"],
                                "object": "model",
                                "created": 1764633600,
                                "owned_by": "fusen-world",
                                "display_name": m["display_name"],
                                "description": m["description"],
                            }
                            for m in FUSEN_MODELS
                        ],
                    }
                ).encode("utf-8")
                self._send(200, "application/json", raw)
            elif self.path.startswith("/v1beta/models") or self.path.startswith("/v1/models/"):
                raw = json.dumps({"models": []}).encode("utf-8")
                self._send(200, "application/json", raw)
            elif self.path == "/v1/bucket1/oracles/status":
                _b1 = _get_bucket1_oracles()
                _st = _b1.get_bucket1_oracle_status() if _b1 is not None else {"ok": False, "error": "bucket1_oracles_unavailable"}
                _st = dict(_st)
                _st["muse_graduated"] = _is_muse_graduated_global()
                self._send(200, "application/json", json.dumps(_st).encode("utf-8"))
            elif self.path == "/v1/fusen/stats":
                with engine._lock:
                    _st = dict(engine.stats)
                _total = int(_st.get("total_requests") or 0)
                _local = (
                    int(_st.get("tier0_total") or 0)
                    + int(_st.get("tier1_total") or 0)
                    + int(_st.get("tier2_total") or 0)
                )
                raw = json.dumps(
                    {
                        "schema": "fusen.router.stats/1",
                        "ts_utc": utc_now(),
                        "stats": _st,
                        "local_share_pct": round(100.0 * _local / _total, 2) if _total else 0.0,
                        "gpu0_max_chars": engine.gpu0_max_chars,
                        "qwen_max_chars": engine.qwen_max_chars,
                        "prefer_neon_escalation": os.environ.get("FUSEN_PREFER_NEON_ESCALATION", "1") == "1",
                        "thompson": {
                            "enabled": engine.thompson_enabled,
                            "picks": {
                                "gpu0": int(_st.get("thompson_gpu0_picks") or 0),
                                "gpu1": int(_st.get("thompson_gpu1_picks") or 0),
                            },
                            "snapshot": engine.thompson_router.regret_snapshot()
                            if engine.thompson_router is not None
                            else None,
                        },
                        "local_promoter": {
                            "current_target_local_share": engine.local_promoter.local_share()
                            if engine.local_promoter is not None
                            else None,
                            "tier_index": engine.local_promoter.step
                            if engine.local_promoter is not None
                            else None,
                            "last_decision": engine.local_promoter.history[-1]
                            if engine.local_promoter is not None and engine.local_promoter.history
                            else None,
                        },
                        "total_saved_usd": round(engine.total_saved_usd, 6),
                        "http_pool": engine.http_pool.stats(),
                        "circuit_breakers": engine.circuit_breaker_snapshot(),
                        "wave6": engine.wave6_status(),
                    },
                    indent=2,
                ).encode("utf-8")
                self._send(200, "application/json", raw)
            elif self.path == "/metrics":
                prom_body = _render_gateway_prometheus_metrics(engine)
                self._send(200, "text/plain; version=0.0.4; charset=utf-8", prom_body.encode("utf-8"))
            elif self.path == "/v1/fusen/fleet":
                raw = json.dumps(engine.probe_fleet_status(), indent=2).encode("utf-8")
                self._send(200, "application/json", raw)
            elif self.path == "/v1/fusen/quota":
                raw = json.dumps(engine.get_oauth_quota(force_refresh=True), indent=2).encode("utf-8")
                self._send(200, "application/json", raw)
            elif self.path.startswith("/v1/fusen/tool-canary"):
                # Self-verify Anthropic<->OpenAI tool schema + tool_calls round-trip translation (`WrongAcc == 0`)
                canary_body = {
                    "model": "claude-fusen-local",
                    "messages": [{"role": "user", "content": "write hello.txt"}],
                    "tools": [{
                        "name": "write_file",
                        "description": "Write a file",
                        "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
                    }],
                    "tool_choice": {"type": "tool", "name": "write_file"},
                }
                oai_tools = _anthropic_to_openai_tools(canary_body)
                oai_tc = _anthropic_to_openai_tool_choice(canary_body)
                adapted = _build_anthropic_response(
                    "claude-fusen-local",
                    "",
                    "canary-trace",
                    "tier_2_megapc_5090_vllm",
                    10,
                    5,
                    0,
                    tool_calls=[{"id": "call_canary", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"hello.txt"}'}}],
                    finish_reason="tool_calls",
                )
                adapter_ok = (
                    bool(oai_tools)
                    and isinstance(oai_tc, dict)
                    and adapted.get("stop_reason") == "tool_use"
                    and any(b.get("type") == "tool_use" and b.get("name") == "write_file" for b in adapted.get("content", []))
                )
                with engine._lock:
                    tc_stats = dict(engine.stats.get("tier_tool_calls") or {})
                rates = {}
                for tname, rec in tc_stats.items():
                    att = int(rec.get("attempts") or 0)
                    em = int(rec.get("emitted_tool_calls") or 0)
                    rates[tname] = {
                        "attempts": att,
                        "emitted_tool_calls": em,
                        "tool_call_success_rate": round(em / att, 4) if att else None,
                    }
                live_probe: dict[str, Any] | None = None
                if "live=1" in self.path:
                    fleet = engine.probe_fleet_status()
                    nodes = fleet.get("nodes") or {}
                    live_probe = {
                        k: {"ok": bool(v.get("ok")), "latency_ms": v.get("latency_ms")}
                        for k, v in nodes.items()
                        if isinstance(v, dict)
                    }
                payload = {
                    "schema": "fusen.router.tool_canary/1",
                    "ts_utc": utc_now(),
                    "ok": adapter_ok,
                    "openai_tool_adapter_ok": adapter_ok,
                    "tier_capabilities": TIER_CAPABILITIES,
                    "tier_tool_calls": rates,
                    **({"live_fleet_probe": live_probe} if live_probe is not None else {}),
                }
                self._send(200 if adapter_ok else 503, "application/json", json.dumps(payload, indent=2).encode("utf-8"))
            elif self.path == "/v1/media/leaderboards" or self.path.startswith("/v1/media/leaderboards?"):
                _split = urllib.parse.urlsplit(self.path)
                _qs = urllib.parse.parse_qs(_split.query)
                _board = str((_qs.get("board") or [""])[0] or "").strip()
                _repo_root = str(Path(__file__).resolve().parents[2])
                if _repo_root not in sys.path:
                    sys.path.insert(0, _repo_root)
                from tools.omniworld.cereworld_leaderboards import (
                    build_leaderboards_snapshot,
                    render_leaderboards_html,
                )
                _snap = build_leaderboards_snapshot(persist=False)
                _html = render_leaderboards_html(_snap, selected_board=_board)
                self._send(200, "text/html; charset=utf-8", _html.encode("utf-8"))
            elif self.path == "/v1/cereworld/leaderboards" or self.path.startswith("/v1/cereworld/leaderboards?"):
                _split = urllib.parse.urlsplit(self.path)
                _qs = urllib.parse.parse_qs(_split.query)
                _board = str((_qs.get("board") or [""])[0] or "").strip()
                _refresh = str((_qs.get("refresh") or ["0"])[0] or "0").strip() in ("1", "true", "yes")
                _repo_root = str(Path(__file__).resolve().parents[2])
                if _repo_root not in sys.path:
                    sys.path.insert(0, _repo_root)
                from tools.omniworld.cereworld_leaderboards import build_leaderboards_snapshot
                _snap = build_leaderboards_snapshot(persist=_refresh)
                if _board:
                    _bd = (_snap.get("boards") or {}).get(_board)
                    if not isinstance(_bd, dict):
                        self._send(404, "application/json", b'{"error":"board not found"}')
                        return
                    _out = {"schema": _snap.get("schema"), "ts_utc": _snap.get("ts_utc"), "board": _bd}
                    self._send(200, "application/json", json.dumps(_out, indent=2, ensure_ascii=True).encode("utf-8"))
                else:
                    self._send(200, "application/json", json.dumps(_snap, indent=2, ensure_ascii=True).encode("utf-8"))
            elif self.path == "/v1/cereworld/sensory/lenses" or self.path.startswith("/v1/cereworld/sensory/lenses?"):
                _split = urllib.parse.urlsplit(self.path)
                _qs = urllib.parse.parse_qs(_split.query)
                _lens_id = str((_qs.get("lens") or [""])[0] or "").strip()
                _repo_root = str(Path(__file__).resolve().parents[2])
                if _repo_root not in sys.path:
                    sys.path.insert(0, _repo_root)
                from tools.omniworld.cereworld_sensory_engine import (
                    SCHEMA as _SENSORY_SCHEMA,
                    AsyncReprojectedShadingLoop,
                    get_style_lens,
                    list_style_lenses,
                )
                _sensory_v3 = {
                    "schema": "cereworld.sensory_v3.v1",
                    "capabilities": ["instep_archevolve_dit_graft", "world_space_radiance_cache", "explicit_6buf_lighting", "foveated_1080p_dual_stream", "causal_temporal_kv_cache", "cinematic_aces_optics_glass_water"],
                    "preview_optics_url": "/v1/media/viewer?img=preview_sensory_v3_optics_grid.jpg",
                    "preview_instep_1step_url": "/v1/media/viewer?img=preview_sensory_v3_instep_1step.jpg",
                    "preview_wan22_motion_url": "/v1/media/viewer?img=preview_wan22_motion_8worlds.jpg",
                }
                if _lens_id:
                    _payload = {
                        "schema": _SENSORY_SCHEMA,
                        "lens": get_style_lens(_lens_id),
                        "fp8_config": AsyncReprojectedShadingLoop.fp8_config(),
                        "preview_lenses_url": "/v1/media/viewer?img=preview_style_lenses_grid.jpg",
                        "preview_identity_roi_url": "/v1/media/viewer?img=preview_identity_locked_roi_grid.jpg",
                        "sensory_v3": _sensory_v3,
                    }
                else:
                    _lenses = list_style_lenses()
                    _payload = {
                        "schema": _SENSORY_SCHEMA,
                        "count": len(_lenses),
                        "lenses": _lenses,
                        "fp8_config": AsyncReprojectedShadingLoop.fp8_config(),
                        "preview_lenses_url": "/v1/media/viewer?img=preview_style_lenses_grid.jpg",
                        "preview_identity_roi_url": "/v1/media/viewer?img=preview_identity_locked_roi_grid.jpg",
                        "sensory_v3": _sensory_v3,
                    }
                self._send(200, "application/json", json.dumps(_payload, indent=2, ensure_ascii=True).encode("utf-8"))
            elif self.path == "/v1/cereworld/engine/status":
                try:
                    _ensure_omniworld_path()
                    from cereworld_live_engine_api import handle_engine_status  # type: ignore[import-not-found]
                    _code, _pay = handle_engine_status()
                    self._send(_code, "application/json", json.dumps(_pay).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"engine/status: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/cereworld/core/scars" or self.path.startswith("/v1/cereworld/core/scars?"):
                try:
                    _split = urllib.parse.urlsplit(self.path)
                    _qs = urllib.parse.parse_qs(_split.query)
                    _world_id = _qs.get("world_id", [""])[0]
                    _player_id = _qs.get("player_id", [""])[0]
                    _ensure_omniworld_path()
                    from cereworld_live_engine_api import handle_core_scars  # type: ignore[import-not-found]
                    _code, _pay = handle_core_scars("GET", {"world_id": _world_id, "player_id": _player_id})
                    self._send(_code, "application/json", json.dumps(_pay).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"core/scars GET: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/cereworld/cerebuild/manifest" or self.path.startswith("/v1/cereworld/cerebuild/manifest?"):
                try:
                    _qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                    _world_id = _qs.get("world_id", ["aethergate_frontier"])[0]
                    _ensure_omniworld_path()
                    from cereworld_live_engine_api import handle_cerebuild_manifest  # type: ignore[import-not-found]
                    _code, _pay = handle_cerebuild_manifest(_world_id)
                    self._send(_code, "application/json", json.dumps(_pay).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"cerebuild/manifest: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/cereworld/cerebuild/asset" or self.path.startswith("/v1/cereworld/cerebuild/asset?"):
                try:
                    _qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                    _kind = _qs.get("kind", [""])[0]
                    _name = _qs.get("name", [""])[0]
                    _ensure_omniworld_path()
                    from cereworld_live_engine_api import handle_cerebuild_asset  # type: ignore[import-not-found]
                    _code, _ctype, _blob = handle_cerebuild_asset(_kind, _name)
                    self._send(_code, _ctype, _blob)
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"cerebuild/asset: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/cereworld/mocap/search" or self.path.startswith("/v1/cereworld/mocap/search?"):
                try:
                    _qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                    _q = {k: v[0] for k, v in _qs.items() if v}
                    _ensure_omniworld_path()
                    from cereworld_live_engine_api import handle_mocap_search  # type: ignore[import-not-found]
                    _code, _pay = handle_mocap_search(_q)
                    self._send(_code, "application/json", json.dumps(_pay).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"mocap/search: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/cereworld/factory/inventory":
                try:
                    _ensure_omniworld_path()
                    from cereworld_live_engine_api import handle_factory_inventory  # type: ignore[import-not-found]
                    _code, _pay = handle_factory_inventory()
                    self._send(_code, "application/json", json.dumps(_pay).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"factory/inventory: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/cereworld/audio/manifest" or self.path.startswith("/v1/cereworld/audio/manifest?"):
                try:
                    _qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                    _world_id = _qs.get("world_id", ["aethergate_frontier"])[0]
                    _ensure_omniworld_path()
                    from cereworld_live_engine_api import handle_audio_manifest  # type: ignore[import-not-found]
                    _code, _pay = handle_audio_manifest(_world_id)
                    self._send(_code, "application/json", json.dumps(_pay).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"audio/manifest: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/cereworld/audio/clip" or self.path.startswith("/v1/cereworld/audio/clip?"):
                try:
                    _qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                    _kind = _qs.get("kind", [""])[0]
                    _name = _qs.get("name", [""])[0]
                    _ensure_omniworld_path()
                    from cereworld_live_engine_api import handle_audio_clip  # type: ignore[import-not-found]
                    _code, _ctype, _blob = handle_audio_clip(_kind, _name)
                    self._send(_code, _ctype, _blob)
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"audio/clip: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/media/viewer" or self.path.startswith("/v1/media/viewer?"):
                _split = urllib.parse.urlsplit(self.path)
                _qs = urllib.parse.parse_qs(_split.query)
                _img = _qs.get("img", [None])[0]
                _before = _qs.get("before", [None])[0]
                _after = _qs.get("after", [None])[0]
                _title = _qs.get("title", [""])[0]

                def _validate_viewer_image(name: str | None) -> str | None:
                    if name is None:
                        return None
                    resolved = _resolve_safe_media_file(name)
                    if resolved is None or resolved.suffix.lower() not in _VIEWER_IMAGE_EXTS:
                        return None
                    return name

                _v_img = _validate_viewer_image(_img)
                _v_before = _validate_viewer_image(_before)
                _v_after = _validate_viewer_image(_after)
                if (_img is not None and _v_img is None) or (_before is not None and _v_before is None) or (_after is not None and _v_after is None):
                    self._send(404, "application/json", b'{"error":"not found"}')
                    return

                _media_dir = Path(os.environ.get("FUSEN_MEDIA_DIR", "/var/lib/axon-forge/media"))
                _recent: list[str] = []
                try:
                    _candidates: list[tuple[float, str]] = []
                    for _p in _media_dir.iterdir():
                        if _p.is_file() and _p.suffix.lower() in _VIEWER_IMAGE_EXTS:
                            try:
                                _candidates.append((_p.stat().st_mtime, _p.name))
                            except OSError:
                                pass
                    _candidates.sort(key=lambda t: (0 if t[1].startswith("preview_") else 1, -t[0]))
                    _recent = [t[1] for t in _candidates[:48]]
                except OSError:
                    pass

                _html = _render_media_viewer_html(
                    img=_v_img,
                    before=_v_before,
                    after=_v_after,
                    title=_title,
                    recent_images=tuple(_recent),
                )
                self._send(200, "text/html; charset=utf-8", _html)
            elif self.path.startswith("/v1/media/files/") or self.path.startswith("/v1/media/file/"):
                _prefix = "/v1/media/files/" if self.path.startswith("/v1/media/files/") else "/v1/media/file/"
                filename = urllib.parse.unquote(self.path[len(_prefix):].split("?", 1)[0])
                resolved = _resolve_safe_media_file(filename)
                if resolved is None:
                    self._send(404, "application/json", b'{"error":"not found"}')
                    return
                ext = resolved.suffix.lower()
                ctype = _MEDIA_MIME.get(ext, "application/octet-stream")
                try:
                    file_size = resolved.stat().st_size
                except OSError:
                    self._send(404, "application/json", b'{"error":"not found"}')
                    return
                range_hdr = self.headers.get("Range", "").strip()
                partial = False
                start = 0
                end = max(0, file_size - 1)
                m = re.match(r"bytes=(\d+)-(\d*)$", range_hdr)
                if m:
                    partial = True
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else (file_size - 1)
                    if file_size > 0 and end >= file_size:
                        end = file_size - 1
                if partial and (file_size == 0 or start >= file_size or start > end):
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if file_size == 0:
                    payload = b""
                else:
                    length = end - start + 1
                    with resolved.open("rb") as fh:
                        if start:
                            fh.seek(start)
                        payload = fh.read(length)
                code = 206 if partial else 200
                _gzip_exts = {".js", ".wasm", ".glb", ".json", ".css", ".html"}
                use_gzip = (
                    (not partial)
                    and ext in _gzip_exts
                    and len(payload) > 1024
                    and "gzip" in self.headers.get("Accept-Encoding", "").lower()
                )
                if use_gzip:
                    payload = gzip.compress(payload, compresslevel=6)
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                if not partial and ext in {".glb", ".jpg", ".jpeg", ".png", ".webp", ".wasm", ".js", ".ogg"}:
                    self.send_header("Cache-Control", "public, max-age=86400")
                if use_gzip:
                    self.send_header("Content-Encoding", "gzip")
                    self.send_header("Vary", "Accept-Encoding")
                if partial:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            elif self.path.startswith("/v1/media/vendor/"):
                rel = urllib.parse.unquote(self.path[len("/v1/media/vendor/"):].split("?", 1)[0])
                if "\x00" in rel or ".." in rel or "\\" in rel or rel.startswith("/"):
                    self._send(404, "application/json", b'{"error":"not found"}')
                    return
                if rel in ("cereworld_archetypes.js", "cereworld_biome_maps.js", "cereworld_aaa_gameplay_systems.js", "cereworld_tabletop_minigames.js", "cereworld_aethergate_founders_line.js", "cereworld_blockbuster_maps.js"):
                    try:
                        _ensure_omniworld_path()
                        if rel == "cereworld_archetypes.js":
                            from cereworld_3d_archetype_library import render_archetypes_module_js  # type: ignore[import-not-found]
                            raw_js = render_archetypes_module_js().encode("utf-8")
                        elif rel == "cereworld_aaa_gameplay_systems.js":
                            from cereworld_aaa_gameplay_systems import render_aaa_gameplay_systems_js  # type: ignore[import-not-found]
                            raw_js = render_aaa_gameplay_systems_js().encode("utf-8")
                        elif rel == "cereworld_tabletop_minigames.js":
                            from cereworld_tabletop_minigames import render_tabletop_widget_js  # type: ignore[import-not-found]
                            raw_js = render_tabletop_widget_js().encode("utf-8")
                        elif rel == "cereworld_aethergate_founders_line.js":
                            from cereworld_aethergate_founders_line import render_aethergate_founders_js  # type: ignore[import-not-found]
                            raw_js = render_aethergate_founders_js().encode("utf-8")
                        elif rel == "cereworld_blockbuster_maps.js":
                            from cereworld_blockbuster_maps import render_blockbuster_maps_js  # type: ignore[import-not-found]
                            raw_js = render_blockbuster_maps_js().encode("utf-8")
                        else:
                            from cereworld_biome_maps import render_biome_maps_js  # type: ignore[import-not-found]
                            raw_js = render_biome_maps_js().encode("utf-8")
                        ae = str(self.headers.get("Accept-Encoding") or "").lower()
                        if "gzip" in ae:
                            import gzip as _gz
                            gz_js = _gz.compress(raw_js, compresslevel=5)
                            self.send_response(200)
                            self.send_header("Content-Type", "application/javascript; charset=utf-8")
                            self.send_header("Content-Encoding", "gzip")
                            self.send_header("Vary", "Accept-Encoding")
                            self.send_header("Cache-Control", "public, max-age=300")
                            self.send_header("Content-Length", str(len(gz_js)))
                            self.end_headers()
                            self.wfile.write(gz_js)
                        else:
                            self._send(200, "application/javascript; charset=utf-8", raw_js)
                        return
                    except Exception as exc:
                        self._send(500, "application/json", json.dumps({"error": f"{rel}: {exc}"}).encode("utf-8"))
                        return
                ok_seg = all(_MEDIA_SAFE_RE.match(seg) for seg in rel.split("/") if seg)
                if not ok_seg:
                    self._send(404, "application/json", b'{"error":"not found"}')
                    return
                vendor_root = (Path(os.environ.get("FUSEN_MEDIA_DIR", "/var/lib/axon-forge/media")) / "vendor").resolve()
                resolved = (vendor_root / rel).resolve()
                try:
                    resolved.relative_to(vendor_root)
                except ValueError:
                    self._send(404, "application/json", b'{"error":"not found"}')
                    return
                if not resolved.is_file():
                    self._send(404, "application/json", b'{"error":"not found"}')
                    return
                ext_v = resolved.suffix.lower()
                ctype = _MEDIA_MIME.get(ext_v, "application/octet-stream")
                with resolved.open("rb") as fh:
                    payload = fh.read()
                use_gzip = (
                    ext_v in {".js", ".wasm", ".glb", ".json", ".css", ".html"}
                    and len(payload) > 1024
                    and "gzip" in self.headers.get("Accept-Encoding", "").lower()
                )
                if use_gzip:
                    payload = gzip.compress(payload, compresslevel=6)
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "public, max-age=86400")
                if use_gzip:
                    self.send_header("Content-Encoding", "gzip")
                    self.send_header("Vary", "Accept-Encoding")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            elif self.path.startswith("/v1/media/player/"):
                filename = urllib.parse.unquote(self.path[len("/v1/media/player/"):].split("?", 1)[0])
                resolved = _resolve_safe_media_file(filename)
                if resolved is None:
                    self._send(404, "application/json", b'{"error":"not found"}')
                    return
                self._send(200, "text/html; charset=utf-8", _render_media_player_html(filename))
            elif self.path == "/v1/media/omni-viewer" or self.path.startswith("/v1/media/omni-viewer?"):
                try:
                    _omni_dir = str(Path(__file__).resolve().parent.parent / "omniworld")
                    if _omni_dir not in sys.path:
                        sys.path.insert(0, _omni_dir)
                    from cereworld_unified_engine import render_omni_browser_html  # type: ignore[import-not-found]
                    html = render_omni_browser_html()
                    if isinstance(html, bytes):
                        self._send(200, "text/html; charset=utf-8", html)
                    else:
                        self._send(200, "text/html; charset=utf-8", str(html).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omni-viewer: {exc}"}).encode("utf-8"))
            elif (
                urllib.parse.urlsplit(self.path).path in (
                    "/v1/season/track", "/v1/art-compression/status", "/v1/guilds",
                    "/v1/auction-house", "/v1/tournaments", "/v1/dungeons",
                    "/v1/netcode/status", "/v1/compliance/dashboard", "/v1/compliance/audit-chain",
                    "/v1/creator-sdk/templates",
                )
                or urllib.parse.urlsplit(self.path).path.startswith("/v1/housing/")
                or urllib.parse.urlsplit(self.path).path.startswith("/v1/mail/")
                or urllib.parse.urlsplit(self.path).path.startswith("/v1/netcode/")
                or urllib.parse.urlsplit(self.path).path.startswith("/v1/compliance/gdpr/")
                or urllib.parse.urlsplit(self.path).path.startswith("/v1/accounts/")
                or (
                    urllib.parse.urlsplit(self.path).path.startswith("/v1/profile/")
                    and urllib.parse.urlsplit(self.path).path.rsplit("/", 1)[-1] in ("wardrobe", "difficulty", "achievements", "card")
                )
                or (
                    urllib.parse.urlsplit(self.path).path.startswith("/v1/worlds/")
                    and urllib.parse.urlsplit(self.path).path.rsplit("/", 1)[-1] in (
                        "cold-open", "async-presence", "builds", "guidance", "boss-choreography", "companions", "media-capture",
                        "feel-acoustics", "tactility", "codex", "party-events",
                        "layer3-visuals", "minigames", "layer4-engine", "workshop", "mutations",
                        "ecology", "adaptive-music", "cinematics",
                    )
                )
            ):
                # AAA Blockbuster World, Social, Housing, Wardrobe, Season & Art Compression GET endpoints
                _sp = urllib.parse.urlsplit(self.path)
                _path = _sp.path
                _qs = urllib.parse.parse_qs(_sp.query)

                m1 = re.match(r"^/v1/worlds/([^/]+)/(cold-open|async-presence|builds|guidance|boss-choreography|companions|media-capture)$", _path)
                if m1:
                    try:
                        wid = m1.group(1)
                        route = m1.group(2)
                        pid = _qs.get("player", ["guest"])[0]
                        store = _get_aaa_blockbuster_store()

                        if route == "cold-open":
                            out = store.get_cold_open(wid, pid)
                        elif route == "async-presence":
                            out = store.list_async_presence(wid)
                        elif route == "builds":
                            out = store.get_player_build(wid, pid)
                        elif route == "guidance":
                            out = store.get_diegetic_guidance(wid)
                        elif route == "boss-choreography":
                            hp_pct = float(_qs.get("hp_pct", ["100"])[0])
                            out = store.get_boss_choreography(wid, hp_pct)
                        elif route == "companions":
                            out = store.get_companion_squad(wid, pid)
                        elif route == "media-capture":
                            out = store.list_media_captures(wid, pid)
                        else:
                            self._send_json(404, {"error": "not found"})
                            return
                        self._send_json(200 if out.get("ok", True) else 400, out)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"AAA blockbuster GET {route}: {exc}"})
                    return

                m2 = re.match(r"^/v1/housing/([^/]+)$", _path)
                if m2:
                    try:
                        owner_id = m2.group(1)
                        store = _get_aaa_blockbuster_store()
                        out = store.get_housing(owner_id)
                        self._send_json(200 if out.get("ok", True) else 400, out)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Housing GET: {exc}"})
                    return

                m3 = re.match(r"^/v1/profile/([^/]+)/wardrobe$", _path)
                if m3:
                    try:
                        player_id = m3.group(1)
                        store = _get_aaa_blockbuster_store()
                        out = store.get_cross_world_wardrobe(player_id)
                        self._send_json(200 if out.get("ok", True) else 400, out)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Wardrobe GET: {exc}"})
                    return

                if _path == "/v1/season/track":
                    try:
                        store = _get_aaa_blockbuster_store()
                        pid = _qs.get("player", ["guest"])[0]
                        from cereworld_aaa_blockbuster_systems import build_ethical_season_track
                        ward = store.get_cross_world_wardrobe(pid)
                        out = {"ok": True, "player_id": pid, "season_xp": ward["season_xp"], "claimed_tiers": ward["claimed_tiers"], "track": build_ethical_season_track()}
                        self._send_json(200, out)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Season track GET: {exc}"})
                    return

                if _path == "/v1/art-compression/status":
                    try:
                        gate38_path = _DEFAULT_ART_COMPRESSION_GATE38_PATH
                        pareto_path = _DEFAULT_ART_COMPRESSION_PARETO_PATH
                        caca = _get_art_compression_module()
                        if not gate38_path.is_file():
                            caca.run_gate38_audit()
                        res = {"ok": True, "gate38": {}, "pareto": {}}
                        if gate38_path.is_file():
                            with open(gate38_path, "r", encoding="utf-8") as f:
                                res["gate38"] = json.load(f)
                        if pareto_path.is_file():
                            with open(pareto_path, "r", encoding="utf-8") as f:
                                res["pareto"] = json.load(f)
                        self._send_json(200, res)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Art compression status: {exc}"})
                    return

                # --- Layer-2 AAA Feel, Acoustics & Endgame GET endpoints ---
                ml2 = re.match(r"^/v1/worlds/([^/]+)/(feel-acoustics|tactility|codex|party-events)$", _path)
                if ml2:
                    try:
                        wid = ml2.group(1)
                        route = ml2.group(2)
                        store = _get_layer2_store()
                        if route == "feel-acoustics":
                            out = store.get_feel_acoustics_haptics(wid)
                        elif route == "tactility":
                            out = store.get_world_tactility(wid)
                        elif route == "codex":
                            pid = _qs.get("player", ["guest"])[0]
                            out = store.get_codex(wid, pid)
                        elif route == "party-events":
                            out = store.list_party_and_events(wid)
                        else:
                            self._send_json(404, {"error": "not found"})
                            return
                        self._send_json(200 if out.get("ok", True) else 400, out)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Layer2 GET {route}: {exc}"})
                    return

                m_guilds = (_path == "/v1/guilds")
                if m_guilds:
                    try:
                        store = _get_layer2_store()
                        out = store.list_guilds()
                        self._send_json(200 if out.get("ok", True) else 400, out)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Guilds GET: {exc}"})
                    return

                m_diff = re.match(r"^/v1/profile/([^/]+)/difficulty$", _path)
                if m_diff:
                    try:
                        player_id = m_diff.group(1)
                        store = _get_layer2_store()
                        out = store.get_difficulty_and_prestige(player_id)
                        self._send_json(200 if out.get("ok", True) else 400, out)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Difficulty GET: {exc}"})
                    return

                # --- Layer-3 AAA Visual Sim, Minigames, Escrow Auction, Mail, Tournaments & Achievements GET ---
                ml3 = re.match(r"^/v1/worlds/([^/]+)/(layer3-visuals|minigames)$", _path)
                if ml3:
                    try:
                        wid, route = ml3.group(1), ml3.group(2)
                        store = _get_layer3_store()
                        out = store.get_layer3_visual_sim(wid) if route == "layer3-visuals" else store.get_minigames(wid)
                        self._send_json(200 if out.get("ok", True) else 400, out)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Layer3 GET {route}: {exc}"})
                    return

                if _path == "/v1/auction-house":
                    try:
                        wid = (_qs.get("world") or [None])[0]
                        out = _get_layer3_store().list_auctions(wid)
                        self._send_json(200, out)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Auction GET: {exc}"})
                    return

                m_mail = re.match(r"^/v1/mail/([^/]+)$", _path)
                if m_mail:
                    try:
                        out = _get_layer3_store().list_mail(m_mail.group(1))
                        self._send_json(200, out)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Mail GET: {exc}"})
                    return

                if _path == "/v1/tournaments":
                    try:
                        wid = (_qs.get("world") or [None])[0]
                        out = _get_layer3_store().list_tournaments(wid)
                        self._send_json(200, out)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Tournaments GET: {exc}"})
                    return

                m_ach = re.match(r"^/v1/profile/([^/]+)/(achievements|card)$", _path)
                if m_ach:
                    try:
                        pid, sub = m_ach.group(1), m_ach.group(2)
                        st3 = _get_layer3_store()
                        out = st3.get_achievements(pid) if sub == "achievements" else st3.get_player_showcase_card(pid)
                        self._send_json(200, out)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Profile {sub} GET: {exc}"})
                    return

                # --- Layer-4 Traversal, Interiors, Dungeons, 3D Workshop, World Mutations & Streaming GET ---
                ml4 = re.match(r"^/v1/worlds/([^/]+)/(layer4-engine|workshop|mutations)$", _path)
                if ml4:
                    try:
                        wid, route = ml4.group(1), ml4.group(2)
                        st4 = _get_layer4_store()
                        if route == "layer4-engine":
                            out = st4.get_world_layer4_specs(wid)
                        elif route == "workshop":
                            pid = _qs.get("player", ["guest"])[0]
                            out = st4.get_player_customization(wid, pid)
                        else:
                            out = st4.get_world_mutations(wid)
                        self._send_json(200 if out.get("ok", True) else 400, out)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Layer4 GET {route}: {exc}"})
                    return

                if _path == "/v1/dungeons":
                    try:
                        wid = (_qs.get("world") or [None])[0]
                        out = _get_layer4_store().list_dungeons(wid)
                        self._send_json(200, out)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Dungeons GET: {exc}"})
                    return

                # --- Layer-5 Netcode/Voice & Real-Money Compliance GET endpoints ---
                if _path == "/v1/netcode/status":
                    try:
                        self._send_json(200, _get_layer5_netcode().summary())
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Netcode status GET: {exc}"})
                    return

                m_vsig = re.match(r"^/v1/netcode/([^/]+)/voice-signals$", _path)
                if m_vsig:
                    try:
                        wid = m_vsig.group(1)
                        pid = str((_qs.get("player") or ["guest"])[0])
                        shard = _get_layer5_netcode().get_shard(wid)
                        self._send_json(200, {
                            "ok": True,
                            "world_id": wid,
                            "player_id": pid,
                            "signals": shard.poll_webrtc_signals(pid),
                            "voice_peers": shard.compute_voice_proximity(pid),
                        })
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Voice signals GET: {exc}"})
                    return

                if _path == "/v1/compliance/dashboard":
                    try:
                        cid = (_qs.get("creator") or [None])[0]
                        self._send_json(200, _get_layer5_store().get_dashboard_snapshot(cid))
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Compliance dashboard GET: {exc}"})
                    return

                if _path == "/v1/compliance/audit-chain":
                    try:
                        self._send_json(200, _get_layer5_store().verify_audit_chain())
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Compliance audit-chain GET: {exc}"})
                    return

                m_gdpr_exp = re.match(r"^/v1/compliance/gdpr/([^/]+)/export$", _path)
                if m_gdpr_exp:
                    try:
                        pid = urllib.parse.unquote(m_gdpr_exp.group(1))
                        self._send_json(200, _get_layer5_store().export_player_data_gdpr(pid))
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"GDPR export GET: {exc}"})
                    return

                # --- Layer-6 Living Ecology, Creator SDK, Cloud Save & Cinematics GET endpoints ---
                ml6 = re.match(r"^/v1/worlds/([^/]+)/(ecology|adaptive-music|cinematics)$", _path)
                if ml6:
                    wid, route = ml6.group(1), ml6.group(2)
                    try:
                        _ensure_omniworld_path()
                        import cereworld_aaa_layer6_ecology_sdk_cinematics as l6
                        if route == "ecology":
                            out = _get_layer6_ecology().get_snapshot(wid)
                        elif route == "adaptive-music":
                            out = l6.compute_adaptive_stem_mix(
                                wid,
                                threat=float((_qs.get("threat") or ["0"])[0]),
                                drift_speed=float((_qs.get("drift_speed") or ["0"])[0]),
                                boss_hp_pct=float((_qs.get("boss_hp_pct") or ["100"])[0]),
                                stealth=float((_qs.get("stealth") or ["0"])[0]),
                                victory=str((_qs.get("victory") or ["0"])[0]).lower() in ("1", "true", "yes"),
                            )
                        else:
                            out = l6.get_cinematic_postfx_and_cutscenes(wid)
                        self._send_json(200, out)
                    except (ValueError, TypeError) as exc:
                        self._send_json(400, {"ok": False, "error": f"Invalid Layer6 {route} query: {exc}"})
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Layer6 GET {route}: {exc}"})
                    return

                if _path == "/v1/creator-sdk/templates":
                    try:
                        _ensure_omniworld_path()
                        import cereworld_aaa_layer6_ecology_sdk_cinematics as l6
                        self._send_json(200, {
                            "ok": True,
                            "safe_primitives": list(l6.SAFE_PRIMITIVES),
                            "max_instructions": l6.CreatorScriptSandbox.MAX_INSTRUCTIONS,
                            "templates": l6.SCRIPT_TEMPLATES,
                        })
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Creator SDK templates GET: {exc}"})
                    return

                m_acct = re.match(r"^/v1/accounts/([^/]+)$", _path)
                if m_acct:
                    try:
                        aid = urllib.parse.unquote(m_acct.group(1))
                        out = _get_layer6_store().get_account(aid)
                        self._send_json(200 if out.get("ok") else 404, out)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Account GET: {exc}"})
                    return

                self._send_json(404, {"error": "not found"})
            elif self.path.split("?", 1)[0] == "/v1/rpg/campaign":
                try:
                    import urllib.parse as _up
                    qs = _up.parse_qs(_up.urlsplit(self.path).query)
                    user = str(qs.get("user", ["cklaus"])[0])
                    out = _get_rpg_7day_store().get_campaign(user)
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
            elif self.path.split("?", 1)[0] == "/v1/rpg/character":
                try:
                    import urllib.parse as _up
                    qs = _up.parse_qs(_up.urlsplit(self.path).query)
                    user = str(qs.get("user", ["cklaus"])[0])
                    zone = str(qs.get("zone", ["sanctum"])[0])
                    out = _get_rpg_7day_store().get_character(user, zone)
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
            elif self.path.split("?", 1)[0] == "/v1/rpg/world/objects":
                try:
                    import urllib.parse as _up
                    qs = _up.parse_qs(_up.urlsplit(self.path).query)
                    user = str(qs.get("user", ["cklaus"])[0])
                    zone = qs.get("zone", [None])[0]
                    out = _get_rpg_7day_store().list_world_objects(user, zone)
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
            elif self.path.split("?", 1)[0] == "/v1/rpg/market/listings":
                try:
                    import urllib.parse as _up
                    qs = _up.parse_qs(_up.urlsplit(self.path).query)
                    user = str(qs.get("user", ["cklaus"])[0])
                    zone = str(qs.get("zone", ["sanctum"])[0])
                    out = _get_rpg_7day_store().get_market_listings(user, zone)
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
            elif self.path == "/v1/engagement/dashboard" or self.path.startswith("/v1/engagement/dashboard?"):
                try:
                    import urllib.parse as _up
                    _ensure_omniworld_path()
                    from cereworld_engagement_engine import EngagementEngineStore  # type: ignore[import-not-found]
                    from cereworld_world_lobby_and_tenants import WorldTenantStore  # type: ignore[import-not-found]
                    qs = _up.parse_qs(_up.urlsplit(self.path).query)
                    uid = str((qs.get("user") or ["cklaus"])[0])
                    wid = str((qs.get("world") or ["aethergate_frontier"])[0])
                    sid = str((qs.get("shard") or ["shard_1"])[0])
                    out = EngagementEngineStore().get_player_dashboard(uid, world_id=wid, shard_id=sid, tenant_store=WorldTenantStore())
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"engagement/dashboard: {exc}"}).encode("utf-8"))
            elif self.path.split("?", 1)[0] == "/v1/taste-arena/duels":
                try:
                    import urllib.parse as _up
                    _ensure_omniworld_path()
                    qs = _up.parse_qs(_up.urlsplit(self.path).query)
                    category = str((qs.get("category") or [""])[0])
                    biome = str((qs.get("biome") or [""])[0])
                    mode = str((qs.get("mode") or ["ab"])[0])
                    count = int((qs.get("count") or ["2"])[0])
                    from cereworld_taste_arena import get_duel_batch  # type: ignore[import-not-found]
                    out = get_duel_batch(category=category, target_biome=biome, mode=mode, count=count)
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except Exception as exc:
                    exc_name = type(exc).__name__
                    if exc_name == "TasteArenaPolicyError":
                        self._send(403, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                    elif isinstance(exc, ValueError):
                        self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                    else:
                        self._send(500, "application/json", json.dumps({"error": f"taste-arena/duels: {exc}"}).encode("utf-8"))
            elif self.path.split("?", 1)[0] == "/v1/taste-arena/leaderboard":
                try:
                    import urllib.parse as _up
                    _ensure_omniworld_path()
                    qs = _up.parse_qs(_up.urlsplit(self.path).query)
                    biome = str((qs.get("biome") or [""])[0])
                    category = str((qs.get("category") or [""])[0])
                    voter = str((qs.get("voter") or ["cklaus"])[0])
                    from cereworld_taste_arena import get_arena_leaderboard  # type: ignore[import-not-found]
                    out = get_arena_leaderboard(target_biome=biome, category=category, voter=voter)
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except Exception as exc:
                    exc_name = type(exc).__name__
                    if exc_name == "TasteArenaPolicyError":
                        self._send(403, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                    elif isinstance(exc, ValueError):
                        self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                    else:
                        self._send(500, "application/json", json.dumps({"error": f"taste-arena/leaderboard: {exc}"}).encode("utf-8"))
            elif urllib.parse.urlsplit(self.path).path == "/v1/cereworld/friends-lounge/state":
                try:
                    _ensure_omniworld_path()
                    from cereworld_friends_lounge import FriendsLoungeStore  # type: ignore[import-not-found]
                    _q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                    player_id = (_q.get("player_id", [""])[0] or "").strip() or "player_1"
                    store = FriendsLoungeStore()
                    try:
                        res = store.get_lounge_state(player_id)
                    finally:
                        try:
                            store.close()
                        except Exception:
                            pass
                    self._send(200, "application/json", json.dumps({"ok": True, "result": res}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"ok": False, "error": f"friends-lounge/state: {exc}"}).encode("utf-8"))
            elif urllib.parse.urlsplit(self.path).path == "/v1/worlds/feature-placements" or urllib.parse.urlsplit(self.path).path.startswith("/v1/worlds/feature-placements?"):
                try:
                    _ensure_omniworld_path()
                    from cereworld_world_feature_placements import list_all_world_placements  # type: ignore[import-not-found]
                    result = list_all_world_placements()
                    self._send_json_gzip(200, json.dumps(result).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"ok": False, "error": f"feature-placements/all: {exc}"}).encode("utf-8"))
            elif re.match(r"^/v1/worlds/([^/]+)/feature-placements$", urllib.parse.urlsplit(self.path).path):
                try:
                    _ensure_omniworld_path()
                    from cereworld_world_feature_placements import get_world_feature_placement  # type: ignore[import-not-found]
                    _wid = urllib.parse.urlsplit(self.path).path.split("/")[3]
                    try:
                        result = get_world_feature_placement(_wid)
                        self._send_json_gzip(200, json.dumps(result).encode("utf-8"))
                    except KeyError:
                        self._send(404, "application/json", json.dumps({"ok": False, "error": f"unknown_world_id:{_wid}"}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"ok": False, "error": f"feature-placements: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/worlds/lobby" or self.path.startswith("/v1/worlds/lobby?"):
                try:
                    _ensure_omniworld_path()
                    from cereworld_world_lobby_and_tenants import WorldTenantStore, render_world_lobby_html  # type: ignore[import-not-found]
                    from cereworld_thumbnail_ab_bandit import ThumbnailBanditStore, CORE_WORLDS  # type: ignore[import-not-found]
                    store = WorldTenantStore()
                    worlds = store.list_lobby_worlds()
                    _q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                    visitor_id = (_q.get("visitor_id", [""])[0] or "").strip() or "lobby_guest"
                    bstore = ThumbnailBanditStore()
                    try:
                        for w in worlds:
                            wid = w.get("world_id", "")
                            if wid in CORE_WORLDS:
                                pkg = bstore.assign_packaging(wid, visitor_id)
                                w["thumbnail_url"] = pkg["thumbnail_url"]
                                w["title"] = pkg["title"]
                                w["description"] = pkg["description"]
                    finally:
                        bstore.close()
                    html = render_world_lobby_html(worlds)
                    _safe_visitor_js = json.dumps(visitor_id).replace("<", "\\u003c").replace(">", "\\u003e")
                    html = html.replace("</head>", f'<script>window.__cereVisitorId = {_safe_visitor_js};</script></head>', 1)
                    self._send(200, "text/html; charset=utf-8", html.encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"worlds/lobby: {exc}"}).encode("utf-8"))
            elif urllib.parse.urlsplit(self.path).path == "/v1/worlds/create-construct" or urllib.parse.urlsplit(self.path).path.startswith("/v1/worlds/create-construct?"):
                try:
                    _ensure_omniworld_path()
                    from cereworld_matrix_creator_studio import render_matrix_construct_html  # type: ignore[import-not-found]
                    _qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                    _owner = (_qs.get("owner") or ["cklaus"])[0]
                    self._send(200, "text/html; charset=utf-8", render_matrix_construct_html(_owner).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"worlds/create-construct: {exc}"}).encode("utf-8"))
            elif urllib.parse.urlsplit(self.path).path == "/v1/cereworld/construct/status":
                try:
                    _ensure_omniworld_path()
                    from cereworld_matrix_creator_studio import MatrixCreatorStudioStore  # type: ignore[import-not-found]
                    _qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                    _sid = (_qs.get("session_id") or [""])[0]
                    _res = MatrixCreatorStudioStore().get_build_status(_sid)
                    self._send(int(_res.get("status", 200)), "application/json", json.dumps(_res).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"construct/status: {exc}"}).encode("utf-8"))
            elif urllib.parse.urlsplit(self.path).path == "/v1/cereworld/godmode/playtest-gates":
                try:
                    _ensure_omniworld_path()
                    from cereworld_matrix_creator_studio import MatrixCreatorStudioStore  # type: ignore[import-not-found]
                    _qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                    _wid = (_qs.get("world_id") or _qs.get("world") or ["aethergate_frontier"])[0]
                    _res = MatrixCreatorStudioStore().get_playtest_gates(_wid)
                    self._send(200, "application/json", json.dumps(_res).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"godmode/playtest-gates: {exc}"}).encode("utf-8"))
            elif urllib.parse.urlsplit(self.path).path == "/v1/worlds/lobby.json":
                try:
                    _ensure_omniworld_path()
                    from cereworld_world_lobby_and_tenants import WorldTenantStore  # type: ignore[import-not-found]
                    from cereworld_thumbnail_ab_bandit import ThumbnailBanditStore, CORE_WORLDS  # type: ignore[import-not-found]
                    store = WorldTenantStore()
                    worlds = store.list_lobby_worlds()
                    _q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                    visitor_id = (_q.get("visitor_id", [""])[0] or "").strip()
                    if visitor_id:
                        bstore = ThumbnailBanditStore()
                        try:
                            for w in worlds:
                                wid = w.get("world_id", "")
                                if wid in CORE_WORLDS:
                                    pkg = bstore.assign_packaging(wid, visitor_id)
                                    w["thumbnail_url"] = pkg["thumbnail_url"]
                                    w["title"] = pkg["title"]
                                    w["description"] = pkg["description"]
                                    w["packaging_experiment"] = {
                                        "thumb_variant": pkg["thumb_variant"],
                                        "title_variant": pkg["title_variant"],
                                        "desc_variant": pkg["desc_variant"],
                                    }
                        finally:
                            bstore.close()
                    self._send(200, "application/json", json.dumps({"worlds": worlds}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"worlds/lobby.json: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/worlds" or self.path == "/v1/worlds/":
                try:
                    _omni_dir = str(Path(__file__).resolve().parent.parent / "omniworld")
                    if _omni_dir not in sys.path:
                        sys.path.insert(0, _omni_dir)
                    from cereworld_worldpack_config import DEFAULT_FEATURE_FLAGS, SCHEMA, WorldPackStore  # type: ignore[import-not-found]
                    store = WorldPackStore()
                    out = {
                        "schema": SCHEMA,
                        "worlds": store.list_worlds(),
                        "experiments": store.experiments,
                        "default_feature_flags": DEFAULT_FEATURE_FLAGS,
                    }
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"worlds/list: {exc}"}).encode("utf-8"))
            elif self.path.startswith("/v1/worlds/") and ("/config.json" in self.path):
                try:
                    import urllib.parse as _up
                    _omni_dir = str(Path(__file__).resolve().parent.parent / "omniworld")
                    if _omni_dir not in sys.path:
                        sys.path.insert(0, _omni_dir)
                    from cereworld_worldpack_config import (  # type: ignore[import-not-found]
                        WorldPackStore,
                        parse_exp_override_str,
                        parse_flag_override_str,
                    )
                    sp = _up.urlsplit(self.path)
                    parts = [p for p in sp.path.split("/") if p]
                    # /v1/worlds/<world_id>/config.json -> parts = ['v1', 'worlds', '<world_id>', 'config.json']
                    if len(parts) != 4 or parts[0] != "v1" or parts[1] != "worlds" or parts[3] != "config.json":
                        self._send(400, "application/json", json.dumps({"error": "invalid worldpack config path"}).encode("utf-8"))
                        return
                    wid = parts[2]
                    qs = _up.parse_qs(sp.query)
                    player_id = str((qs.get("player") or ["anon"])[0])
                    flag_ov = parse_flag_override_str(str((qs.get("flag") or [""])[0]))
                    exp_ov = parse_exp_override_str(str((qs.get("exp") or [""])[0]))
                    store = WorldPackStore()
                    resolved = store.resolve_worldpack(wid, player_id=player_id, flag_overrides=flag_ov, exp_overrides=exp_ov)
                    self._send_json_gzip(200, json.dumps(resolved).encode("utf-8"))
                except KeyError as exc:
                    self._send(404, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"worlds/config: {exc}"}).encode("utf-8"))
            elif self.path.startswith("/v1/worlds/") and ("/profile.json" in self.path):
                try:
                    import urllib.parse as _up
                    _ensure_omniworld_path()
                    from cereworld_world_lobby_and_tenants import WorldTenantStore  # type: ignore[import-not-found]
                    parts = [p for p in _up.urlsplit(self.path).path.split("/") if p]
                    if len(parts) != 4 or parts[0] != "v1" or parts[1] != "worlds" or parts[3] != "profile.json":
                        self._send(400, "application/json", json.dumps({"error": "invalid profile path"}).encode("utf-8"))
                        return
                    prof = WorldTenantStore().get_world_profile(parts[2])
                    self._send(200, "application/json", json.dumps(prof).encode("utf-8"))
                except KeyError as exc:
                    self._send(404, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"worlds/profile.json: {exc}"}).encode("utf-8"))
            elif self.path.startswith("/v1/worlds/") and ("/me" in self.path or "/players" in self.path or "/chat" in self.path or "/huddle/state" in self.path):
                try:
                    import urllib.parse as _up
                    _ensure_omniworld_path()
                    from cereworld_world_lobby_and_tenants import WorldTenantStore  # type: ignore[import-not-found]
                    sp = _up.urlsplit(self.path)
                    parts = [p for p in sp.path.split("/") if p]
                    qs = _up.parse_qs(sp.query)
                    store = WorldTenantStore()
                    if len(parts) == 4 and parts[3] == "me":
                        uid = str((qs.get("user") or ["cklaus"])[0])
                        out = store.get_viewer_permissions(parts[2], uid)
                    elif len(parts) == 4 and parts[3] == "players":
                        sid = str((qs.get("shard") or ["shard_1"])[0])
                        out = store.list_world_players(parts[2], shard_id=sid)
                    elif len(parts) == 4 and parts[3] == "chat":
                        uid = str((qs.get("user") or ["cklaus"])[0])
                        px = float((qs.get("x") or ["0"])[0])
                        py = float((qs.get("y") or ["0"])[0])
                        pz = float((qs.get("z") or ["0"])[0])
                        since = int((qs.get("since") or ["0"])[0])
                        sid = str((qs.get("shard") or ["shard_1"])[0])
                        out = store.get_chat_messages(parts[2], uid, pos=(px, py, pz), since_id=since, shard_id=sid)
                    elif len(parts) == 5 and parts[3] == "huddle" and parts[4] == "state":
                        uid = str((qs.get("user") or ["cklaus"])[0])
                        since = int((qs.get("since") or ["0"])[0])
                        out = store.huddle_state(parts[2], uid, since_id=since)
                    else:
                        self._send(404, "application/json", json.dumps({"error": "unknown worlds social endpoint"}).encode("utf-8"))
                        return
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"worlds/social: {exc}"}).encode("utf-8"))
            elif self.path.startswith("/v1/catalog/") or (self.path.startswith("/v1/worlds/") and "/catalog-policy" in self.path):
                try:
                    import urllib.parse as _up
                    _ensure_omniworld_path()
                    from cereworld_theme_catalog import get_theme_catalog_store  # type: ignore[import-not-found]
                    sp = _up.urlsplit(self.path)
                    parts = [p for p in sp.path.split("/") if p]
                    qs = _up.parse_qs(sp.query)
                    cstore = get_theme_catalog_store()
                    if sp.path == "/v1/catalog/themes":
                        out = cstore.list_themes()
                    elif sp.path == "/v1/catalog/items":
                        out = cstore.query_items(
                            world_id=str((qs.get("world_id") or ["aethergate_frontier"])[0]),
                            theme=str((qs.get("theme") or [""])[0]),
                            category=str((qs.get("category") or [""])[0]),
                            rarity=str((qs.get("rarity") or [""])[0]),
                            q=str((qs.get("q") or [""])[0]),
                            limit=int((qs.get("limit") or ["60"])[0]),
                            offset=int((qs.get("offset") or ["0"])[0]),
                        )
                    elif len(parts) == 4 and parts[1] == "worlds" and parts[3] == "catalog-policy":
                        out = {"ok": True, "world_id": parts[2], "catalog_policy": cstore.get_world_policy(parts[2])}
                    else:
                        self._send(404, "application/json", json.dumps({"error": "unknown catalog endpoint"}).encode("utf-8"))
                        return
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"catalog/get: {exc}"}).encode("utf-8"))
            elif self.path.startswith("/v1/auth/") or (
                self.path.startswith("/v1/worlds/")
                and any(
                    seg in self.path.split("?", 1)[0]
                    for seg in ("/sync/snapshot", "/rules", "/scene/objects", "/snapshots/rollback")
                )
            ):
                try:
                    import urllib.parse as _up
                    _ensure_omniworld_path()
                    sp = _up.urlsplit(self.path)
                    parts = [p for p in sp.path.split("/") if p]
                    qs = _up.parse_qs(sp.query)
                    if sp.path == "/v1/auth/me":
                        from cereworld_realtime_sync import get_session_store  # type: ignore[import-not-found]
                        tok = str((qs.get("token") or [self.headers.get("X-Cere-Token") or ""])[0])
                        out = get_session_store().get_session(tok)
                        self._send(int(out.get("status", 200)), "application/json", json.dumps(out).encode("utf-8"))
                        return
                    elif len(parts) == 5 and parts[1] == "worlds" and parts[3] == "sync" and parts[4] == "snapshot":
                        from cereworld_realtime_sync import get_realtime_sync_hub  # type: ignore[import-not-found]
                        out = get_realtime_sync_hub().get_snapshot(
                            parts[2],
                            shard=str((qs.get("shard") or ["shard_1"])[0]),
                            exclude_player=str((qs.get("exclude") or [""])[0]),
                        )
                    elif len(parts) == 4 and parts[1] == "worlds" and parts[3] == "rules":
                        from cereworld_creator_rules_engine import get_creator_rules_store  # type: ignore[import-not-found]
                        out = get_creator_rules_store().list_rules(parts[2])
                    elif len(parts) == 5 and parts[1] == "worlds" and (parts[3], parts[4]) in (
                        ("scene", "objects"),
                        ("rules", "state-machine"),
                        ("snapshots", "rollback"),
                    ):
                        import re as _re
                        from cereworld_aaa_youtube_study_library import assert_safe_target  # type: ignore[import-not-found]
                        wid = _re.sub(r"[^a-zA-Z0-9_-]", "", parts[2]) or "aethergate_frontier"
                        sdir = Path("/var/lib/axon-forge/studio_state")
                        assert_safe_target(sdir)
                        sdir.mkdir(parents=True, exist_ok=True)
                        sfile = sdir / f"{wid}_{parts[3]}_{parts[4]}.json"
                        cur = json.loads(sfile.read_text(encoding="utf-8")) if sfile.is_file() else {"items": []}
                        out = {"ok": True, "world_id": wid, "resource": f"{parts[3]}/{parts[4]}", "state": cur}
                    else:
                        self._send(404, "application/json", json.dumps({"error": "unknown sync/auth/rules endpoint"}).encode("utf-8"))
                        return
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"sync_auth_rules/get: {exc}"}).encode("utf-8"))
            elif self.path.startswith("/v1/worlds/") and any(
                self.path.split("?", 1)[0].endswith(s)
                for s in ("/saves", "/ghosts", "/party", "/photos")
            ):
                try:
                    import urllib.parse as _up
                    _ensure_omniworld_path()
                    from cereworld_aaa_gameplay_systems import handle_aaa_world_get  # type: ignore[import-not-found]
                    sp = _up.urlsplit(self.path)
                    parts = [p for p in sp.path.split("/") if p]
                    if len(parts) != 4 or parts[1] != "worlds":
                        self._send(400, "application/json", json.dumps({"error": "invalid aaa path"}).encode("utf-8"))
                        return
                    wid = parts[2]
                    resource = parts[3]
                    qs = _up.parse_qs(sp.query)
                    out = handle_aaa_world_get(wid, resource, {k: v[0] for k, v in qs.items() if v})
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"aaa_world/get: {exc}"}).encode("utf-8"))
            elif self.path.startswith("/v1/worlds/") and any(
                seg in self.path.split("?", 1)[0]
                for seg in ("/progression", "/npcs", "/quality-bench", "/studio-config")
            ):
                try:
                    import urllib.parse as _up
                    _ensure_omniworld_path()
                    sp = _up.urlsplit(self.path)
                    parts = [p for p in sp.path.split("/") if p]
                    qs = _up.parse_qs(sp.query)
                    if sp.path == "/v1/worlds/quality-bench/all":
                        from cereworld_world_design_bench import evaluate_all_worlds  # type: ignore[import-not-found]
                        out = evaluate_all_worlds()
                    elif len(parts) == 4 and parts[1] == "worlds" and parts[3] == "progression":
                        from cereworld_progression_engine import get_progression_store  # type: ignore[import-not-found]
                        wid = parts[2]
                        user = str((qs.get("user") or ["cklaus"])[0]).strip().lstrip("@") or "cklaus"
                        pstore = get_progression_store()
                        out = {
                            "ok": True,
                            "world_id": wid,
                            "config": pstore.get_world_config(wid),
                            "player": pstore.get_player_state(wid, user),
                        }
                    elif len(parts) == 4 and parts[1] == "worlds" and parts[3] == "npcs":
                        from cereworld_npc_cast_and_forge import get_npc_cast_store  # type: ignore[import-not-found]
                        wid = parts[2]
                        out = get_npc_cast_store().list_world_npcs(
                            wid,
                            theme=str((qs.get("theme") or [""])[0]),
                            role=str((qs.get("role") or [""])[0]),
                            q=str((qs.get("q") or [""])[0]),
                        )
                    elif len(parts) == 4 and parts[1] == "worlds" and parts[3] == "quality-bench":
                        from cereworld_world_design_bench import evaluate_seeded_world  # type: ignore[import-not-found]
                        out = evaluate_seeded_world(parts[2])
                    elif len(parts) == 4 and parts[1] == "worlds" and parts[3] == "studio-config":
                        from cereworld_world_studio_config import get_world_studio_config_store  # type: ignore[import-not-found]
                        wid = parts[2]
                        out = {"ok": True, "world_id": wid, "config": get_world_studio_config_store().get_config(wid)}
                    else:
                        self._send(404, "application/json", json.dumps({"error": "unknown world systems endpoint"}).encode("utf-8"))
                        return
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"world_systems/get: {exc}"}).encode("utf-8"))
            elif self.path.startswith("/v1/worlds/") and len([p for p in self.path.split("?", 1)[0].split("/") if p]) == 3:
                try:
                    import urllib.parse as _up
                    _ensure_omniworld_path()
                    from cereworld_world_lobby_and_tenants import WorldTenantStore, render_world_profile_html  # type: ignore[import-not-found]
                    parts = [p for p in _up.urlsplit(self.path).path.split("/") if p]
                    wid = parts[2]
                    prof = WorldTenantStore().get_world_profile(wid)
                    self._send(200, "text/html; charset=utf-8", render_world_profile_html(prof).encode("utf-8"))
                except KeyError as exc:
                    self._send(404, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"worlds/profile: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omniworld/state":
                try:
                    with _omniworld_lock:
                        state = _get_omniworld_state()
                        payload = json.dumps({"merkle_root": state.merkle_root(), "state": state.to_dict(), "usda": state.to_usda()}).encode("utf-8")
                    self._send(200, "application/json", payload)
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omniworld/state: {exc}"}).encode("utf-8"))
            elif self.path in ("/omnisurface", "/omnisurface/", "/v1/omnisurface") or self.path.startswith("/omnisurface?") or self.path.startswith("/v1/omnisurface?"):
                try:
                    _ensure_omniworld_path()
                    from omnisurface_web_app import render_omnisurface_html  # type: ignore[import-not-found]
                    self._send(200, "text/html; charset=utf-8", render_omnisurface_html().encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/html: {exc}"}).encode("utf-8"))
            elif self.path == "/omnisurface/manifest.json":
                try:
                    _ensure_omniworld_path()
                    from omnisurface_web_app import render_omnisurface_manifest_json  # type: ignore[import-not-found]
                    self._send(200, "application/manifest+json; charset=utf-8", render_omnisurface_manifest_json().encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/manifest: {exc}"}).encode("utf-8"))
            elif self.path == "/omnisurface/sw.js":
                try:
                    _ensure_omniworld_path()
                    from omnisurface_web_app import render_omnisurface_sw_js  # type: ignore[import-not-found]
                    raw_sw = render_omnisurface_sw_js().encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/javascript; charset=utf-8")
                    self.send_header("Service-Worker-Allowed", "/omnisurface")
                    self.send_header("Content-Length", str(len(raw_sw)))
                    self.end_headers()
                    self.wfile.write(raw_sw)
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/sw: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/os/status":
                try:
                    bridge = _get_omnisurface_os_bridge()
                    self._send(200, "application/json", json.dumps(bridge.get_status()).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/os/status: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/fleet/nodes" or self.path.startswith("/v1/omnisurface/fleet/nodes?"):
                try:
                    _ensure_omniworld_path()
                    from omnisurface_fleet_hub import get_fleet_hub  # type: ignore[import-not-found]
                    hub = get_fleet_hub()
                    out = hub.discover_fleet(probe_agents=True)
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/fleet/nodes: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/fleet/agent.py":
                try:
                    agent_path = Path(__file__).resolve().parent.parent / "omniworld" / "omnisurface_node_agent.py"
                    src = agent_path.read_text(encoding="utf-8")
                    self._send(200, "text/x-python; charset=utf-8", src.encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/fleet/agent.py: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/fleet/install.sh":
                try:
                    _ensure_omniworld_path()
                    from omnisurface_fleet_hub import get_fleet_hub  # type: ignore[import-not-found]
                    hub = get_fleet_hub()
                    script = hub.render_installer_script("unix")
                    self._send(200, "text/x-shellscript; charset=utf-8", script.encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/fleet/install.sh: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/fleet/install.ps1":
                try:
                    _ensure_omniworld_path()
                    from omnisurface_fleet_hub import get_fleet_hub  # type: ignore[import-not-found]
                    hub = get_fleet_hub()
                    script = hub.render_installer_script("windows")
                    self._send(200, "text/plain; charset=utf-8", script.encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/fleet/install.ps1: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/fleet/desktops":
                try:
                    _ensure_omniworld_path()
                    from omnisurface_fleet_hub import get_fleet_hub  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps({"ok": True, **get_fleet_hub().get_desktops()}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/fleet/desktops: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/fleet/notifications":
                try:
                    _ensure_omniworld_path()
                    from omnisurface_fleet_hub import get_fleet_hub  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps({"ok": True, "notifications": get_fleet_hub().list_notifications()}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/fleet/notifications: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/flight-recorder/latest" or self.path.startswith("/v1/omnisurface/flight-recorder/latest?"):
                try:
                    import urllib.parse as _up
                    qs = _up.parse_qs(_up.urlsplit(self.path).query)
                    sid = (qs.get("session_id") or [None])[0]
                    try:
                        lim = int((qs.get("limit") or ["30"])[0])
                    except ValueError:
                        lim = 30
                    _ensure_omniworld_path()
                    from omnisurface_flight_recorder import get_omnisurface_flight_recorder  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_omnisurface_flight_recorder().get_latest(session_id=sid, limit=lim)).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/flight-recorder/latest: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/flight-recorder/sessions":
                try:
                    _ensure_omniworld_path()
                    from omnisurface_flight_recorder import get_omnisurface_flight_recorder  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_omnisurface_flight_recorder().list_sessions()).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/flight-recorder/sessions: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/remote/status":
                try:
                    _ensure_omniworld_path()
                    from omnisurface_fleet_hub import get_fleet_hub  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps({"ok": True, **get_fleet_hub().remote_switch.status_snapshot()}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/remote/status: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/axond/status":
                try:
                    _ensure_omniworld_path()
                    from omnisurface_fleet_hub import get_fleet_hub  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_fleet_hub().axond_status_snapshot()).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/axond/status: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/specialists/status":
                try:
                    _ensure_omniworld_path()
                    from fusen_specialist_lanes import get_specialists_status  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_specialists_status()).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"specialists/status: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/cereworld/sensory-bus/status":
                try:
                    _ensure_omniworld_path()
                    from cereomni_sensory_bus import get_sensory_bus_status  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_sensory_bus_status()).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"cereworld/sensory-bus/status: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/cereworld/cerepack-omni/status":
                try:
                    _ensure_omniworld_path()
                    from cerepack_omni_builder import get_cerepack_omni_status  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_cerepack_omni_status()).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"cereworld/cerepack-omni/status: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/cereworld/voice/atlas":
                try:
                    _vp = Path("/var/lib/axon-forge/voices/voice_accent_atlas_v1.json")
                    if _vp.is_file():
                        _data = json.loads(_vp.read_text("utf-8"))
                    else:
                        _ensure_omniworld_path()
                        from cereworld_voice_mixer_atlas import build_100_unique_voices as _build
                        _data = _build()
                    self._send(200, "application/json", json.dumps({
                        "ok": True,
                        "voice_mixer_ready": True,
                        "counts": _data.get("counts", {}),
                        "pca_sliders": _data.get("pca_sliders", []),
                        "native_languages": _data.get("native_languages", {}),
                        "regional_accents": _data.get("regional_accents", {}),
                        "voices": _data.get("voices", []),
                    }).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"cereworld/voice/atlas: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/cereworld/voice/codeswitch-status":
                try:
                    _ensure_omniworld_path()
                    from cereworld_accent_codeswitch_critic_v3 import run_accent_codeswitch_gate34 as _run  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps({
                        "ok": True,
                        "codeswitch_ready": True,
                        "result": _run(auto_train_if_missing=False),
                    }).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"cereworld/voice/codeswitch-status: {exc}"}).encode("utf-8"))
            elif urllib.parse.urlsplit(self.path).path.startswith("/v1/cereworld/analytics/"):
                try:
                    _ensure_omniworld_path()
                    from cereworld_spatial_analytics_engine import SpatialAnalyticsStore
                    _split = urllib.parse.urlsplit(self.path)
                    _qs = urllib.parse.parse_qs(_split.query)
                    _store = SpatialAnalyticsStore()
                    _p = _split.path
                    if _p == "/v1/cereworld/analytics/heatmap":
                        _wid = _qs.get("world_id", ["default"])[0]
                        _cell = float(_qs.get("cell_size_m", ["4.0"])[0])
                        self._send(200, "application/json", json.dumps(_store.compute_spatial_heatmap(_wid, cell_size_m=_cell)).encode("utf-8"))
                    elif _p == "/v1/cereworld/analytics/funnel":
                        _wid = _qs.get("world_id", ["default"])[0]
                        self._send(200, "application/json", json.dumps(_store.compute_funnel(_wid)).encode("utf-8"))
                    elif _p == "/v1/cereworld/analytics/retention":
                        _wid = _qs.get("world_id", ["default"])[0]
                        self._send(200, "application/json", json.dumps(_store.compute_retention(_wid)).encode("utf-8"))
                    elif _p == "/v1/cereworld/analytics/replays":
                        _wid = _qs.get("world_id", ["default"])[0]
                        _filt = _qs.get("filter_event", [""])[0] or None
                        _lim = int(_qs.get("limit", ["50"])[0])
                        self._send(200, "application/json", json.dumps(_store.list_replays(_wid, filter_event=_filt, limit=_lim)).encode("utf-8"))
                    elif _p == "/v1/cereworld/analytics/replay":
                        _wid = _qs.get("world_id", ["default"])[0]
                        _sid = _qs.get("session_id", [""])[0]
                        _rep = _store.load_flight_replay(_wid, _sid)
                        self._send(200, "application/json", json.dumps(_rep).encode("utf-8"))
                    elif _p == "/v1/cereworld/analytics/experiments":
                        _wid = _qs.get("world_id", ["default"])[0]
                        self._send(200, "application/json", json.dumps(_store.list_experiments(_wid)).encode("utf-8"))
                    else:
                        self._send(404, "application/json", b'{"error":"analytics_not_found"}')
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"analytics: {exc}"}).encode("utf-8"))
            elif urllib.parse.urlsplit(self.path).path == "/v1/cereworld/godmode/snapshot":
                try:
                    _ensure_omniworld_path()
                    from cereworld_god_mode_ops import GodModeOpsStore  # type: ignore[import-not-found]
                    _split = urllib.parse.urlsplit(self.path)
                    _qs = urllib.parse.parse_qs(_split.query)
                    _wid = _qs.get("world", ["neon_harbor"])[0]
                    _actor = _qs.get("actor", ["creator_owner"])[0]
                    _out = GodModeOpsStore().get_god_mode_snapshot(world_id=_wid, actor_id=_actor)
                    self._send(200, "application/json", json.dumps(_out).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"godmode/snapshot: {exc}"}).encode("utf-8"))
            elif urllib.parse.urlsplit(self.path).path == "/v1/cereworld/archevolve/runtime-snapshot":
                try:
                    _ensure_omniworld_path()
                    from cereworld_archevolve_layer3_runtime import get_live_runtime_snapshot  # type: ignore[import-not-found]
                    _split = urllib.parse.urlsplit(self.path)
                    _qs = urllib.parse.parse_qs(_split.query)
                    _wid = _qs.get("world", ["neon_harbor"])[0]
                    _include_bench = _qs.get("include_bench", ["0"])[0] == "1"
                    _out: dict[str, Any] = {"ok": True, "snapshot": get_live_runtime_snapshot(world_id=_wid)}
                    if _include_bench:
                        from cereworld_human_tom_mind_core import bench_human_tom_mind_core  # type: ignore[import-not-found]
                        from cereworld_archevolve_layer2_critics import bench_layer2_critics  # type: ignore[import-not-found]
                        from cereworld_archevolve_sensory_slots import bench_layer1_sensory_slots  # type: ignore[import-not-found]
                        from cereworld_archevolve_layer3_runtime import bench_layer3_runtime  # type: ignore[import-not-found]
                        _out["bench"] = {
                            "human_tom_mind_core": bench_human_tom_mind_core(),
                            "layer1_sensory_slots": bench_layer1_sensory_slots(),
                            "layer2_critics": bench_layer2_critics(),
                            "layer3_runtime": bench_layer3_runtime(),
                        }
                    self._send(200, "application/json", json.dumps(_out).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"archevolve/runtime-snapshot: {exc}"}).encode("utf-8"))
            elif urllib.parse.urlsplit(self.path).path == "/v1/cereworld/avatar/lod-manifest":
                try:
                    _ensure_omniworld_path()
                    from cereworld_hero_autolod_pipeline import DEFAULT_MANIFEST, build_hero_lod_manifest, select_hero_lod_tier  # type: ignore[import-not-found]
                    _split = urllib.parse.urlsplit(self.path)
                    _qs = urllib.parse.parse_qs(_split.query)
                    _gpu = _qs.get("gpu", ["NVIDIA GeForce RTX 4080"])[0]
                    _vram_raw = _qs.get("vram", [None])[0]
                    _mobile = _qs.get("mobile", ["0"])[0] == "1"
                    _fps_raw = _qs.get("fps", [None])[0]
                    _vram_gb = None
                    if _vram_raw is not None:
                        try:
                            _vram_gb = float(_vram_raw)
                        except (ValueError, TypeError):
                            self._send(400, "application/json", json.dumps({"error": "invalid vram query param"}).encode("utf-8"))
                            return
                    _fps = None
                    if _fps_raw is not None:
                        try:
                            _fps = float(_fps_raw)
                        except (ValueError, TypeError):
                            self._send(400, "application/json", json.dumps({"error": "invalid fps query param"}).encode("utf-8"))
                            return
                    if DEFAULT_MANIFEST.exists():
                        _manifest = json.loads(DEFAULT_MANIFEST.read_text("utf-8"))
                    else:
                        _manifest = build_hero_lod_manifest(save=False)
                    _out: dict[str, Any] = {"ok": True, "manifest": _manifest}
                    if _gpu:
                        _selection = select_hero_lod_tier(
                            _gpu,
                            vram_gb=_vram_gb,
                            is_mobile=_mobile,
                            rolling_fps=_fps,
                        )
                        _out["selection"] = _selection
                    self._send(200, "application/json", json.dumps(_out).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"avatar/lod-manifest: {exc}"}).encode("utf-8"))
            elif urllib.parse.urlsplit(self.path).path == "/v1/cereworld/avatar/living-status":
                try:
                    _ensure_omniworld_path()
                    from cereworld_hero_autolod_pipeline import DEFAULT_MANIFEST as _LM, TIER_ORDER as _TO  # type: ignore[import-not-found]
                    from cereworld_neural_skeletal_sim import DEFAULT_CKPT as _SK_CKPT, DEFAULT_RECEIPT as _SK_RCP  # type: ignore[import-not-found]
                    from cereworld_living_face_and_voice_vc import VoiceConverterEngine  # type: ignore[import-not-found]
                    _receipt = None
                    if _SK_RCP.exists():
                        try:
                            _receipt = json.loads(_SK_RCP.read_text("utf-8"))
                        except Exception:
                            _receipt = None
                    _out = {
                        "ok": True,
                        "lod_manifest_present": _LM.exists(),
                        "tier_order": list(_TO),
                        "skeletal_prior_ckpt_present": _SK_CKPT.exists(),
                        "skeletal_prior_receipt": _receipt,
                        "living_face_voice": VoiceConverterEngine().status(),
                    }
                    self._send(200, "application/json", json.dumps(_out).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"avatar/living-status: {exc}"}).encode("utf-8"))
            elif urllib.parse.urlsplit(self.path).path == "/v1/cereworld/presence/status":
                try:
                    _ensure_omniworld_path()
                    from cereworld_polyglot_babel_engine import bench_polyglot_babel  # type: ignore[import-not-found]
                    from cereworld_human_presence_pillars import bench_human_presence  # type: ignore[import-not-found]
                    _out = {"ok": True, "polyglot_babel": bench_polyglot_babel(), "human_presence": bench_human_presence()}
                    self._send(200, "application/json", json.dumps(_out).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"presence/status: {exc}"}).encode("utf-8"))
            elif urllib.parse.urlsplit(self.path).path == "/v1/cereworld/cyber/media":
                try:
                    _ensure_omniworld_path()
                    from cereworld_cyber_living_media import get_cyber_media_snapshot  # type: ignore[import-not-found]
                    _q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                    _weather = _q.get("weather", ["clear"])[0]
                    _headline = _q.get("headline", [None])[0]
                    _out = {"ok": True, "cyber_media": get_cyber_media_snapshot(weather=_weather, headline=_headline)}
                    self._send(200, "application/json", json.dumps(_out).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"cyber/media: {exc}"}).encode("utf-8"))
            elif urllib.parse.urlsplit(self.path).path == "/v1/cereworld/founders/campus":
                try:
                    _ensure_omniworld_path()
                    from cereworld_founders_campus import FoundersCampusStore  # type: ignore[import-not-found]
                    store = FoundersCampusStore()
                    try:
                        snap = store.get_campus_snapshot()
                    finally:
                        store.close()
                    self._send(200, "application/json", json.dumps({"ok": True, "campus": snap}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"founders/campus: {exc}"}).encode("utf-8"))
            elif urllib.parse.urlsplit(self.path).path in ("/v1/cereworld/legends/snapshot", "/v1/cereworld/legends/npc-context", "/v1/cereworld/legends/config"):
                try:
                    _ensure_omniworld_path()
                    from cereworld_cerelegends_engine import handle_legends_api  # type: ignore[import-not-found]
                    _split = urllib.parse.urlsplit(self.path)
                    _qs = urllib.parse.parse_qs(_split.query)
                    _wid = _qs.get("world_id", _qs.get("world", ["aethergate_frontier"]))[0]
                    if _split.path == "/v1/cereworld/legends/npc-context":
                        _fid = _qs.get("figure_id", ["fig_sable"])[0]
                        _res = handle_legends_api({"action": "npc_context", "world_id": _wid, "figure_id": _fid})
                    elif _split.path == "/v1/cereworld/legends/config":
                        _res = handle_legends_api({"action": "get_config", "world_id": _wid})
                    else:
                        _res = handle_legends_api({"action": "snapshot", "world_id": _wid})
                    self._send(200 if _res.get("ok") else 404, "application/json", json.dumps(_res).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"legends: {exc}"}).encode("utf-8"))
            elif urllib.parse.urlsplit(self.path).path == "/v1/cereworld/campaign/state":
                try:
                    _ensure_omniworld_path()
                    from cereworld_blockbuster_campaigns import handle_campaign_api  # type: ignore[import-not-found]
                    _qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                    _wid = _qs.get("world", _qs.get("world_id", ["neon_harbor"]))[0]
                    _pid = _qs.get("player_id", ["wayfarer"])[0]
                    _res = handle_campaign_api({"action": "state", "world_id": _wid, "player_id": _pid})
                    self._send(200 if _res.get("ok") else 400, "application/json", json.dumps(_res).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"campaign/state: {exc}"}).encode("utf-8"))
            elif urllib.parse.urlsplit(self.path).path == "/v1/cereworld/aethergate/zones":
                try:
                    _ensure_omniworld_path()
                    from cereworld_aethergate_zones import handle_aethergate_zones_api  # type: ignore[import-not-found]
                    _qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                    _pid = _qs.get("player_id", ["wayfarer"])[0]
                    _res = handle_aethergate_zones_api({"action": "atlas", "player_id": _pid})
                    self._send(200 if _res.get("ok") else 400, "application/json", json.dumps(_res).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"aethergate/zones: {exc}"}).encode("utf-8"))
            elif urllib.parse.urlsplit(self.path).path == "/v1/cereworld/aethergate/founders-line":
                try:
                    _ensure_omniworld_path()
                    from cereworld_aethergate_founders_line import handle_aethergate_founders_api  # type: ignore[import-not-found]
                    _qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                    _pid = _qs.get("player_id", ["wayfarer"])[0]
                    _res = handle_aethergate_founders_api({"action": "state", "player_id": _pid})
                    self._send(200 if _res.get("ok") else 400, "application/json", json.dumps(_res).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"founders-line: {exc}"}).encode("utf-8"))
            elif urllib.parse.urlsplit(self.path).path == "/v1/cereworld/onboarding/funnel":
                try:
                    _ensure_omniworld_path()
                    from cereworld_onboarding_funnel_gauntlet import DEFAULT_SURVEY_DB, WORLD_ONBOARDING_PROFILES, OnboardingSurveyStore, audit_worlds_homepage  # type: ignore[import-not-found]
                    from cereworld_world_lobby_and_tenants import WorldTenantStore  # type: ignore[import-not-found]
                    homepage_audit = audit_worlds_homepage(WorldTenantStore().list_lobby_worlds())
                    store = OnboardingSurveyStore(DEFAULT_SURVEY_DB)
                    try:
                        recent = store.recent_summary(limit=28)
                        total = store.count()
                    finally:
                        store.close()
                    self._send(
                        200,
                        "application/json",
                        json.dumps({
                            "ok": True,
                            "homepage_audit": homepage_audit,
                            "profiles": WORLD_ONBOARDING_PROFILES,
                            "surveys_total": total,
                            "recent_surveys": recent,
                        }).encode("utf-8"),
                    )
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"onboarding/funnel: {exc}"}).encode("utf-8"))
            elif urllib.parse.urlsplit(self.path).path == "/v1/cereworld/lab/snapshot":
                try:
                    _ensure_omniworld_path()
                    from cereworld_world_lab import WorldLabStore  # type: ignore[import-not-found]
                    _q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                    world_id = _q.get("world", ["founders_campus"])[0]
                    store = WorldLabStore()
                    try:
                        snap = store.get_lab_snapshot(world_id)
                    finally:
                        store.conn.close()
                    self._send(200, "application/json", json.dumps({"ok": True, "lab": snap}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"lab/snapshot: {exc}"}).encode("utf-8"))
            elif urllib.parse.urlsplit(self.path).path == "/v1/cereworld/growth-kit":
                try:
                    _ensure_omniworld_path()
                    from cereworld_cinematic_trailer_creator import DEFAULT_MANIFEST, verify_growth_kit  # type: ignore[import-not-found]
                    if DEFAULT_MANIFEST.exists():
                        manifest = json.loads(DEFAULT_MANIFEST.read_text("utf-8"))
                    else:
                        manifest = {}
                    verification = verify_growth_kit()
                    self._send(200, "application/json", json.dumps({"ok": True, "verification": verification, "manifest": manifest}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"growth-kit: {exc}"}).encode("utf-8"))
            elif urllib.parse.urlsplit(self.path).path == "/v1/cereworld/mel/memory":
                try:
                    _ensure_omniworld_path()
                    from cereworld_mel_autobiographical_memory import MelAutobiographicalMemory  # type: ignore[import-not-found]
                    _split = urllib.parse.urlsplit(self.path)
                    _qs = urllib.parse.parse_qs(_split.query)
                    world = _qs.get("world", ["founders_campus"])[0]
                    persona = _qs.get("persona", ["mel_total_first_timer"])[0]
                    q = _qs.get("q", [""])[0]
                    mem = MelAutobiographicalMemory()
                    try:
                        mem.sync_from_world_stores()
                        recalled = mem.recall_context_for_world(persona, world, query_text=q, limit=6)
                        prompt = mem.build_session_memory_prompt(persona, world, query_text=q)
                        summary = mem.get_timeline_summary(persona)
                    finally:
                        if hasattr(mem, "close"):
                            mem.close()
                        elif getattr(mem, "conn", None) is not None:
                            mem.conn.close()
                    self._send(200, "application/json", json.dumps({"ok": True, "world_id": world, "persona": persona, "recalled": recalled, "session_prompt": prompt, "timeline": summary}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"mel/memory: {exc}"}).encode("utf-8"))
            elif urllib.parse.urlsplit(self.path).path == "/v1/cereworld/experiments/thumbnails":
                try:
                    _ensure_omniworld_path()
                    from cereworld_thumbnail_ab_bandit import ThumbnailBanditStore  # type: ignore[import-not-found]
                    _split = urllib.parse.urlsplit(self.path)
                    _q = urllib.parse.parse_qs(_split.query)
                    world = _q.get("world", ["founders_campus"])[0]
                    visitor_id = _q.get("visitor_id", [""])[0]
                    bstore = ThumbnailBanditStore()
                    try:
                        leaderboard = bstore.get_experiment_leaderboard(world)
                        assignment = bstore.assign_packaging(world, visitor_id) if visitor_id else None
                    finally:
                        bstore.close()
                    self._send(200, "application/json", json.dumps({
                        "ok": True,
                        "world_id": world,
                        "assignment": assignment,
                        "leaderboard": leaderboard,
                    }).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"experiments/thumbnails: {exc}"}).encode("utf-8"))
            elif _p == "/v1/cereworld/godmode/snapshot":
                try:
                    _ensure_omniworld_path()
                    from cereworld_god_mode_ops import GodModeOpsStore
                    _wid = _qs.get("world", ["neon_harbor"])[0]
                    _actor = _qs.get("actor", ["anon"])[0]
                    _snap = GodModeOpsStore().get_god_mode_snapshot(world_id=_wid, actor_id=_actor)
                    self._send(200, "application/json", json.dumps(_snap).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"godmode/snapshot: {exc}"}).encode("utf-8"))
            elif _p == "/v1/cyber/status":
                try:
                    _ensure_omniworld_path()
                    from fusen_cyber_lanes import get_cyber_lanes_status  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_cyber_lanes_status()).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"cyber/status: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/rsi/summary":
                try:
                    _ensure_omniworld_path()
                    from omnisurface_rsi_telemetry import get_rsi_telemetry  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps({"ok": True, **get_rsi_telemetry().summary()}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/rsi/summary: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/mipoint/state":
                try:
                    _ensure_omniworld_path()
                    from omnisurface_mipoint_bridge import get_mipoint_engine  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps({"ok": True, **get_mipoint_engine().get_snapshot()}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/mipoint/state: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/mirooms/overview":
                try:
                    _ensure_omniworld_path()
                    from omnisurface_mirooms_bridge import MiRoomsPolicyError, get_mirooms_bridge  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_mirooms_bridge().get_overview()).encode("utf-8"))
                except MiRoomsPolicyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "POLICY_DENIED"}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/mirooms/overview: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/mirooms/live" or self.path.startswith("/v1/omnisurface/mirooms/live?"):
                try:
                    _ensure_omniworld_path()
                    from omnisurface_mirooms_bridge import MiRoomsPolicyError, get_mirooms_bridge  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_mirooms_bridge().get_live_snapshot(auto_start=True)).encode("utf-8"))
                except MiRoomsPolicyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "POLICY_DENIED"}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/mirooms/live: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/tkg/mounts" or self.path.startswith("/v1/tkg/mounts?"):
                try:
                    _ensure_omniworld_path()
                    from federated_tkg_facade import get_federated_tkg_facade  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_federated_tkg_facade().get_mounts_summary()).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"ok": False, "error": f"tkg/mounts: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/tkg/query" or self.path.startswith("/v1/tkg/query?"):
                try:
                    _ensure_omniworld_path()
                    from federated_tkg_facade import FederatedTKGPolicyError, get_federated_tkg_facade  # type: ignore[import-not-found]
                    from urllib.parse import parse_qs, urlparse
                    qs = parse_qs(urlparse(self.path).query)
                    q = qs.get("q", [""])[0]
                    scopes = [s.strip() for s in (qs.get("scopes", ["repo,personal,spatial"])[0]).split(",") if s.strip()]
                    active_repo = qs.get("active_repo", [""])[0]
                    try:
                        limit = max(1, min(20, int(qs.get("limit", ["6"])[0])))
                    except ValueError:
                        limit = 6
                    try:
                        res = get_federated_tkg_facade().query(q, scopes=scopes, active_repo=active_repo, limit=limit)
                        self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                    except FederatedTKGPolicyError as exc:
                        self._send(403, "application/json", json.dumps({"ok": False, "error": "POLICY_DENIED", "detail": str(exc)}).encode("utf-8"))
                    except ValueError as exc:
                        self._send(400, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"ok": False, "error": f"tkg/query: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/minotes/overview":
                try:
                    _ensure_omniworld_path()
                    from omnisurface_minotes_bridge import MiNotesPolicyError, get_minotes_bridge  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_minotes_bridge().get_overview()).encode("utf-8"))
                except MiNotesPolicyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "POLICY_DENIED"}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"ok": False, "error": f"omnisurface/minotes/overview: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/minotes/page" or self.path.startswith("/v1/omnisurface/minotes/page?"):
                try:
                    import urllib.parse as _up
                    qs = _up.parse_qs(_up.urlsplit(self.path).query)
                    pid = (qs.get("id") or [""])[0]
                    _ensure_omniworld_path()
                    from omnisurface_minotes_bridge import MiNotesPolicyError, get_minotes_bridge  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_minotes_bridge().get_page(pid)).encode("utf-8"))
                except MiNotesPolicyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "POLICY_DENIED"}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"ok": False, "error": f"omnisurface/minotes/page: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/minotes/search" or self.path.startswith("/v1/omnisurface/minotes/search?"):
                try:
                    import urllib.parse as _up
                    qs = _up.parse_qs(_up.urlsplit(self.path).query)
                    q = (qs.get("q") or [""])[0]
                    _ensure_omniworld_path()
                    from omnisurface_minotes_bridge import MiNotesPolicyError, get_minotes_bridge  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_minotes_bridge().search(q)).encode("utf-8"))
                except MiNotesPolicyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "POLICY_DENIED"}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"ok": False, "error": f"omnisurface/minotes/search: {exc}"}).encode("utf-8"))
            elif self.path.startswith("/v1/omnisurface/minotes/universal-search"):
                try:
                    import urllib.parse as _up
                    qs = _up.parse_qs(_up.urlsplit(self.path).query)
                    q = (qs.get("q") or [""])[0]
                    _ensure_omniworld_path()
                    from omnisurface_minotes_suite import get_minotes_suite  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_minotes_suite().universal_search(q)).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"ok": False, "error": f"universal-search: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/minotes/ledger" or self.path.startswith("/v1/omnisurface/minotes/ledger?"):
                try:
                    import urllib.parse as _up
                    qs = _up.parse_qs(_up.urlsplit(self.path).query)
                    lt = (qs.get("type") or [""])[0]
                    _ensure_omniworld_path()
                    from omnisurface_minotes_suite import get_minotes_suite  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_minotes_suite().list_ledger(ledger_type=lt)).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"ok": False, "error": f"ledger: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/minotes/ledger-csv" or self.path.startswith("/v1/omnisurface/minotes/ledger-csv?"):
                try:
                    import urllib.parse as _up
                    qs = _up.parse_qs(_up.urlsplit(self.path).query)
                    lt = (qs.get("type") or [""])[0]
                    _ensure_omniworld_path()
                    from omnisurface_minotes_suite import get_minotes_suite  # type: ignore[import-not-found]
                    csv_data = get_minotes_suite().export_ledger_csv(ledger_type=lt)
                    self._send(200, "text/csv; charset=utf-8", csv_data.encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"ok": False, "error": f"ledger-csv: {exc}"}).encode("utf-8"))
            elif self.path.startswith("/v1/omnisurface/minotes/revisions"):
                try:
                    import urllib.parse as _up
                    qs = _up.parse_qs(_up.urlsplit(self.path).query)
                    pid = (qs.get("page_id") or [""])[0]
                    _ensure_omniworld_path()
                    from omnisurface_minotes_suite import get_minotes_suite  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_minotes_suite().list_revisions(pid)).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"ok": False, "error": f"revisions: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/minotes/sync-delta" or self.path.startswith("/v1/omnisurface/minotes/sync-delta?"):
                try:
                    import urllib.parse as _up
                    qs = _up.parse_qs(_up.urlsplit(self.path).query)
                    since = (qs.get("since") or [""])[0]
                    _ensure_omniworld_path()
                    from omnisurface_minotes_suite import get_minotes_suite  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_minotes_suite().get_sync_delta(since_iso=since)).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"ok": False, "error": f"sync-delta: {exc}"}).encode("utf-8"))
            elif self.path.startswith("/v1/omnisurface/minotes/export-doc"):
                try:
                    import urllib.parse as _up
                    qs = _up.parse_qs(_up.urlsplit(self.path).query)
                    pid = (qs.get("page_id") or [""])[0]
                    fmt = (qs.get("fmt") or ["docx"])[0]
                    _ensure_omniworld_path()
                    from omnisurface_minotes_suite import get_minotes_suite  # type: ignore[import-not-found]
                    payload, mime, _fname = get_minotes_suite().export_styled_doc(pid, fmt=fmt)
                    self._send(200, mime, payload)
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"ok": False, "error": f"export-doc: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/minotes/sign-requests":
                try:
                    _ensure_omniworld_path()
                    from omnisurface_minotes_suite import get_minotes_suite  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_minotes_suite().list_sign_requests()).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"ok": False, "error": f"sign-requests: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/minotes/id-cards" or self.path.startswith("/v1/omnisurface/minotes/id-cards?"):
                try:
                    import urllib.parse as _up
                    qs = _up.parse_qs(_up.urlsplit(self.path).query)
                    rev = str((qs.get("reveal") or ["0"])[0]).strip().lower() in ("1", "true", "yes")
                    _ensure_omniworld_path()
                    from omnisurface_minotes_bridge import get_minotes_bridge  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_minotes_bridge().list_id_cards(reveal=rev)).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"ok": False, "error": f"omnisurface/minotes/id-cards: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/minotes/widget-feed" or self.path.startswith("/v1/omnisurface/minotes/widget-feed?"):
                try:
                    import urllib.parse as _up
                    qs = _up.parse_qs(_up.urlsplit(self.path).query)
                    lim = int((qs.get("limit") or ["5"])[0])
                    show_raw = str((qs.get("show_recent") or ["1"])[0]).strip().lower()
                    show_recent = show_raw not in ("0", "false", "no", "off")
                    _ensure_omniworld_path()
                    from omnisurface_minotes_bridge import get_minotes_bridge  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_minotes_bridge().get_widget_feed(limit=lim, show_recent=show_recent)).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"ok": False, "error": f"omnisurface/minotes/widget-feed: {exc}"}).encode("utf-8"))
            elif self.path.startswith("/v1/omnisurface/minotes/asset/"):
                try:
                    aid = self.path.split("/v1/omnisurface/minotes/asset/", 1)[1].split("?", 1)[0]
                    _ensure_omniworld_path()
                    from omnisurface_minotes_bridge import get_minotes_bridge  # type: ignore[import-not-found]
                    payload, mime = get_minotes_bridge().get_asset(aid)
                    self._send(200, mime, payload)
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except FileNotFoundError as exc:
                    self._send(404, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"ok": False, "error": f"omnisurface/minotes/asset: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/telemetry/mi-summary" or self.path.startswith("/v1/omnisurface/telemetry/mi-summary?"):
                try:
                    _ensure_omniworld_path()
                    from mi_telemetry_sdk import get_mi_telemetry_collector  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_mi_telemetry_collector().summarize()).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"ok": False, "error": f"telemetry/mi-summary: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/mirooms/messages" or self.path.startswith("/v1/omnisurface/mirooms/messages?"):
                try:
                    import urllib.parse as _up
                    qs = _up.parse_qs(_up.urlsplit(self.path).query)
                    room = str((qs.get("room") or [""])[0])
                    try:
                        lim = int((qs.get("limit") or ["30"])[0])
                    except ValueError:
                        self._send(400, "application/json", b'{"ok":false,"error":"invalid limit integer"}')
                        return
                    _ensure_omniworld_path()
                    from omnisurface_mirooms_bridge import MiRoomsPolicyError, get_mirooms_bridge  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_mirooms_bridge().get_room_messages(room, limit=lim)).encode("utf-8"))
                except MiRoomsPolicyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "POLICY_DENIED"}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(502, "application/json", json.dumps({"ok": False, "error": f"omnisurface/mirooms/messages: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/mirooms/search" or self.path.startswith("/v1/omnisurface/mirooms/search?"):
                try:
                    import urllib.parse as _up
                    qs = _up.parse_qs(_up.urlsplit(self.path).query)
                    q = str((qs.get("q") or [""])[0])
                    _ensure_omniworld_path()
                    from omnisurface_mirooms_bridge import MiRoomsPolicyError, get_mirooms_bridge  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_mirooms_bridge().search_rooms(q)).encode("utf-8"))
                except MiRoomsPolicyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "POLICY_DENIED"}).encode("utf-8"))
                except Exception as exc:
                    self._send(502, "application/json", json.dumps({"ok": False, "error": f"omnisurface/mirooms/search: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/mimouse/config":
                try:
                    _ensure_omniworld_path()
                    from omnisurface_mimouse_bridge import get_mimouse_sdk  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_mimouse_sdk().probe_status()).encode("utf-8"))
                except PermissionError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "POLICY_DENIED"}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/mimouse/config: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/os-depth/display":
                try:
                    _ensure_omniworld_path()
                    from omnisurface_os_depth import get_os_depth  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_os_depth().get_display_topology()).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/os-depth/display: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/os-depth/hardware":
                try:
                    _ensure_omniworld_path()
                    from omnisurface_os_depth import get_os_depth  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_os_depth().probe_hardware()).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/os-depth/hardware: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/os-depth/security":
                try:
                    _ensure_omniworld_path()
                    from omnisurface_os_depth import get_os_depth  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_os_depth().get_security_summary()).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/os-depth/security: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/os-depth/search" or self.path.startswith("/v1/omnisurface/os-depth/search?"):
                try:
                    import urllib.parse as _up
                    qs = _up.parse_qs(_up.urlsplit(self.path).query)
                    q = str((qs.get("q") or [""])[0])
                    _ensure_omniworld_path()
                    from omnisurface_os_depth import OSDepthPolicyError, get_os_depth  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_os_depth().index_and_search(q)).encode("utf-8"))
                except OSDepthPolicyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "POLICY_DENIED"}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/os-depth/search: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/os-depth/webrtc" or self.path.startswith("/v1/omnisurface/os-depth/webrtc?"):
                try:
                    import urllib.parse as _up
                    qs = _up.parse_qs(_up.urlsplit(self.path).query)
                    sid = str((qs.get("session_id") or ["default"])[0])
                    try:
                        since = int((qs.get("since") or ["0"])[0])
                    except ValueError:
                        self._send(400, "application/json", b'{"ok":false,"error":"invalid since integer"}')
                        return
                    _ensure_omniworld_path()
                    from omnisurface_os_depth import OSDepthPolicyError, get_os_depth  # type: ignore[import-not-found]
                    self._send(200, "application/json", json.dumps(get_os_depth().webrtc_poll_signals(sid, since=since)).encode("utf-8"))
                except OSDepthPolicyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "POLICY_DENIED"}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/os-depth/webrtc: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omnisurface/fleet/events" or self.path.startswith("/v1/omnisurface/fleet/events?"):
                try:
                    _ensure_omniworld_path()
                    from omnisurface_fleet_hub import get_fleet_hub  # type: ignore[import-not-found]
                    hub = get_fleet_hub()
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/fleet/events: {exc}"}).encode("utf-8"))
                    return
                once_only = "once=1" in self.path
                ticks = 1 if once_only else 30
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                for tick in range(ticks):
                    try:
                        snap = hub.get_live_event_snapshot()
                        payload = b"data: " + json.dumps(snap).encode("utf-8") + b"\n\n"
                        self.wfile.write(payload)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        break
                    if once_only or tick >= ticks - 1:
                        break
                    time.sleep(2.0)
            elif self.path == "/v1/omniworld/worlds":
                try:
                    reg = _get_multiworld_registry()
                    self._send(200, "application/json", json.dumps(reg.summary()).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omniworld/worlds: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omniworld/delta" or self.path.startswith("/v1/omniworld/delta?"):
                try:
                    import urllib.parse as _up
                    qs = _up.parse_qs(_up.urlsplit(self.path).query)
                    wid = str((qs.get("world_id") or ["default"])[0])
                    since = int((qs.get("since") or ["0"])[0])
                    reg = _get_multiworld_registry()
                    bus = _get_async_interrupt_bus()
                    out = {
                        "world_id": reg._norm_world_id(wid),
                        "deltas": reg.get_deltas_since(wid, since),
                        "interrupts": bus.drain_for_llm(4),
                    }
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except (ValueError, TypeError) as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid query: {exc}"}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omniworld/delta: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/omniworld/gameplay/state":
                try:
                    with _omniworld_lock:
                        sess = _get_aethergate_session()
                        out = _aethergate_snapshot(sess)
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omniworld/gameplay/state: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/innervoice/brief":
                try:
                    _ensure_omniworld_path()
                    from cereworld_innervoice_dreamer import ProactiveBottleneckScanner  # type: ignore[import-not-found]
                    out = ProactiveBottleneckScanner().scan_live_telemetry()
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"innervoice/brief: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/game/play":
                try:
                    _ensure_omniworld_path()
                    from cereworld_game_engine_tier3 import render_playable_omni_game_html
                    self._send(200, "text/html; charset=utf-8", render_playable_omni_game_html().encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"game/play: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/game/avatar-creator":
                try:
                    _ensure_omniworld_path()
                    from cereworld_3d_avatar_creator import render_avatar_creator_html  # type: ignore[import-not-found]
                    self._send(200, "text/html; charset=utf-8", render_avatar_creator_html().encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"game/avatar-creator: {exc}"}).encode("utf-8"))
            elif self.path in ("/v1/mel/voices", "/v1/mel/voice-catalog"):
                try:
                    eng = _get_mel_voice_engine()
                    self._send(200, "application/json", json.dumps({"ok": True, **eng.get_voice_catalog()}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"mel/voices: {exc}"}).encode("utf-8"))
            elif self.path in ("/mel", "/mel/", "/v1/mel/briefing") or self.path.startswith("/mel?") or self.path.startswith("/v1/mel/briefing?"):
                try:
                    import urllib.parse as _up
                    _ensure_omniworld_path()
                    from melete_chief_of_staff import check_mel_owner_access, render_mel_home_html  # type: ignore[import-not-found]
                    qs = _up.parse_qs(_up.urlsplit(self.path).query)
                    gate = check_mel_owner_access(str((qs.get("user") or [""])[0]))
                    if not gate["ok"]:
                        self._send(403, "application/json", json.dumps(gate).encode("utf-8"))
                        return
                    self._send(200, "text/html; charset=utf-8", render_mel_home_html().encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"mel/home: {exc}"}).encode("utf-8"))
            elif self.path == "/mel/manifest.json":
                try:
                    _ensure_omniworld_path()
                    from melete_chief_of_staff import render_mel_manifest_json  # type: ignore[import-not-found]
                    self._send(200, "application/manifest+json; charset=utf-8", render_mel_manifest_json().encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"mel/manifest: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/mel/cos/state" or self.path.startswith("/v1/mel/cos/state?"):
                try:
                    import urllib.parse as _up
                    _ensure_omniworld_path()
                    from melete_chief_of_staff import check_mel_owner_access, get_cos_store  # type: ignore[import-not-found]
                    qs = _up.parse_qs(_up.urlsplit(self.path).query)
                    gate = check_mel_owner_access(str((qs.get("user") or [""])[0]))
                    if not gate["ok"]:
                        self._send(403, "application/json", json.dumps(gate).encode("utf-8"))
                        return
                    self._send(200, "application/json", json.dumps(get_cos_store().get_state()).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"mel/cos/state: {exc}"}).encode("utf-8"))
            elif self.path.split("?", 1)[0] in ("/v1/mel/talk", "/v1/mel/voice-studio"):
                try:
                    import urllib.parse as _up
                    _ensure_omniworld_path()
                    from melete_chief_of_staff import check_mel_owner_access  # type: ignore[import-not-found]
                    qs = _up.parse_qs(_up.urlsplit(self.path).query)
                    gate = check_mel_owner_access(str((qs.get("user") or [""])[0]))
                    if not gate["ok"]:
                        self._send(403, "application/json", json.dumps(gate).encode("utf-8"))
                        return
                    from cereworld_mel_voice_and_journal import render_mel_voice_studio_html  # type: ignore[import-not-found]
                    self._send(200, "text/html; charset=utf-8", render_mel_voice_studio_html().encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"mel/talk: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/mel/barge-in":
                try:
                    eng = _get_mel_voice_engine()
                    self._send(200, "application/json", json.dumps(eng.barge_in_cancel()).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"mel/barge-in: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/debug/session/recent" or self.path.startswith("/v1/debug/session/recent?"):
                try:
                    parsed = urllib.parse.urlsplit(self.path)
                    qs = urllib.parse.parse_qs(parsed.query)
                    limit = max(1, min(500, int((qs.get("limit") or ["100"])[0])))
                    sid = (qs.get("session_id") or [None])[0]
                    kind_f = (qs.get("kind") or [None])[0]
                    err_only = (qs.get("errors_only") or ["0"])[0].lower() in ("1", "true", "yes")
                    rec = _get_browser_recorder()
                    payload = json.dumps({
                        "ok": True,
                        "summary": rec.summarize_sessions(limit=20),
                        "events": rec.recent_events(limit=limit, session_id=sid, errors_only=err_only, kind=kind_f),
                    }).encode("utf-8")
                    self._send(200, "application/json", payload)
                except (ValueError, KeyError) as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"debug/session/recent: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/mel/journal" or self.path.startswith("/v1/mel/journal?"):
                try:
                    parsed = urllib.parse.urlsplit(self.path)
                    qs = urllib.parse.parse_qs(parsed.query)
                    _ensure_omniworld_path()
                    from melete_chief_of_staff import check_mel_owner_access  # type: ignore[import-not-found]
                    gate = check_mel_owner_access(str((qs.get("user") or [""])[0]))
                    if not gate["ok"]:
                        self._send(403, "application/json", json.dumps(gate).encode("utf-8"))
                        return
                    fmt = (qs.get("format") or ["html"])[0].strip().lower()
                    limit = max(1, min(200, int((qs.get("limit") or ["50"])[0])))
                    kind_f = (qs.get("kind") or [None])[0]
                    q_str = (qs.get("q") or [""])[0].strip()
                    with _omniworld_lock:
                        eng = _get_mel_voice_engine()
                        if fmt == "json":
                            entries = eng.journal.search(q_str, limit=limit) if q_str else eng.journal.recent(limit=limit, kind=kind_f)
                            payload = json.dumps({
                                "ok": True,
                                "stats": eng.journal.stats(),
                                "chain": eng.journal.verify_chain(),
                                "entries": entries,
                            }).encode("utf-8")
                            ctype = "application/json"
                        else:
                            payload = eng.journal.render_journal_html().encode("utf-8")
                            ctype = "text/html; charset=utf-8"
                    self._send(200, ctype, payload)
                except (ValueError, KeyError) as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"mel/journal: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/game/avatar/library":
                try:
                    with _omniworld_lock:
                        creator = _get_avatar_creator()
                        payload = json.dumps({"ok": True, "avatars": creator.library.list_avatars()}).encode("utf-8")
                    self._send(200, "application/json", payload)
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"game/avatar/library: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/game/stream/manifest":
                try:
                    with _omniworld_lock:
                        streamer = _get_progressive_streamer()
                        payload = json.dumps({"ok": True, **streamer.list_manifest()}).encode("utf-8")
                    self._send(200, "application/json", payload)
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"game/stream/manifest: {exc}"}).encode("utf-8"))
            elif self.path.startswith("/v1/game/stream/character/"):
                try:
                    parsed = urllib.parse.urlsplit(self.path)
                    avatar_key = urllib.parse.unquote(parsed.path[len("/v1/game/stream/character/"):]).strip("/")
                    qs = urllib.parse.parse_qs(parsed.query)
                    lod = int((qs.get("lod") or ["3"])[0])
                    inm = self.headers.get("If-None-Match")
                    range_hdr = (self.headers.get("Range") or "").strip()
                    byte_range: tuple[int, int] | None = None
                    if range_hdr.lower().startswith("bytes="):
                        part = range_hdr[6:].split(",", 1)[0].strip()
                        if "-" not in part:
                            raise ValueError(f"Malformed Range header: {range_hdr!r}")
                        s_str, e_str = part.split("-", 1)
                        if s_str and e_str:
                            byte_range = (int(s_str), int(e_str))
                        else:
                            raise ValueError(f"Unsupported open-ended Range header: {range_hdr!r}")
                    with _omniworld_lock:
                        streamer = _get_progressive_streamer()
                        res = streamer.get_chunk(avatar_key, lod, if_none_match=inm, byte_range=byte_range)
                    if res.get("not_modified"):
                        self._send(304, "application/octet-stream", b"", extra_headers={"ETag": res["etag"]})
                    elif res.get("partial_content"):
                        self._send(
                            206,
                            "application/octet-stream",
                            res["payload"],
                            extra_headers={
                                "ETag": res["etag"],
                                "Content-Range": res["content_range"],
                                "Accept-Ranges": "bytes",
                                "X-Merkle-Hash": res["merkle_hash"],
                                "X-LOD": str(lod),
                            },
                        )
                    else:
                        self._send(
                            200,
                            "application/octet-stream",
                            res["payload"],
                            extra_headers={
                                "ETag": res["etag"],
                                "Cache-Control": "public, max-age=31536000, immutable",
                                "Accept-Ranges": "bytes",
                                "X-Merkle-Hash": res["merkle_hash"],
                                "X-LOD": str(lod),
                                "X-Shared-Deps": ",".join(res["meta"]["shared_deps"]),
                            },
                        )
                except (ValueError, KeyError) as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"game/stream/character: {exc}"}).encode("utf-8"))
            elif self.path.startswith("/v1/game/stream/shared/"):
                try:
                    parsed = urllib.parse.urlsplit(self.path)
                    shared_key = urllib.parse.unquote(parsed.path[len("/v1/game/stream/shared/"):]).strip("/")
                    inm = self.headers.get("If-None-Match")
                    with _omniworld_lock:
                        streamer = _get_progressive_streamer()
                        res = streamer.get_shared_chunk(shared_key, if_none_match=inm)
                    if res.get("not_modified"):
                        self._send(304, "application/octet-stream", b"", extra_headers={"ETag": res["etag"]})
                    else:
                        self._send(
                            200,
                            "application/octet-stream",
                            res["payload"],
                            extra_headers={
                                "ETag": res["etag"],
                                "Cache-Control": "public, max-age=31536000, immutable",
                                "X-Merkle-Hash": res["merkle_hash"],
                            },
                        )
                except (ValueError, KeyError) as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"game/stream/shared: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/game/editor/state":
                try:
                    with _omniworld_lock:
                        ed = _get_live_scene_editor()
                        payload = json.dumps({"merkle_root": ed.merkle_root(), "state": ed.state}).encode("utf-8")
                    self._send(200, "application/json", payload)
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"game/editor/state: {exc}"}).encode("utf-8"))
            elif self.path == "/v1/media/bakeoff":
                try:
                    p = Path("/var/lib/axon-forge/telemetry/layerB_3way_bakeoff_report.json")
                    report = dict(json.loads(p.read_text(encoding="utf-8"))) if p.exists() else {"ok": False, "reason": "not_run_yet"}
                    report["sheet_url"] = "/v1/media/files/layerB_3way_bakeoff_sheet.png"
                    self._send(200, "application/json", json.dumps(report).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"media/bakeoff: {exc}"}).encode("utf-8"))
            else:
                self._send(404, "application/json", b'{"error":"not found"}')

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            in_hdrs = {k.lower(): v for k, v in self.headers.items()}

            _post_path = urllib.parse.urlsplit(self.path).path
            if _post_path == "/v1/cereworld/leaderboards/submit":
                if length <= 0 or length > 16384:
                    self._send(413 if length > 16384 else 400, "application/json", b'{"ok":false,"error":"invalid payload size"}')
                    return
                raw_lb = self.rfile.read(length)
                try:
                    body_lb = json.loads(raw_lb.decode("utf-8"))
                except Exception:
                    self._send(400, "application/json", b'{"ok":false,"error":"invalid json"}')
                    return
                if not isinstance(body_lb, dict):
                    self._send(400, "application/json", b'{"ok":false,"error":"body must be a json object"}')
                    return
                _repo_root = str(Path(__file__).resolve().parents[2])
                if _repo_root not in sys.path:
                    sys.path.insert(0, _repo_root)
                from tools.omniworld.cereworld_leaderboards import submit_leaderboard_entry
                _bid = str(body_lb.get("board_id") or "").strip()
                _entry = body_lb.get("entry") if isinstance(body_lb.get("entry"), dict) else {k: v for k, v in body_lb.items() if k != "board_id"}
                _res_lb = submit_leaderboard_entry(_bid, _entry)
                self._send(200 if _res_lb.get("ok") else 400, "application/json", json.dumps(_res_lb, ensure_ascii=True).encode("utf-8"))
                return
            if (
                _post_path in (
                    "/v1/season/track", "/v1/guilds", "/v1/auction-house", "/v1/gifts",
                    "/v1/tournaments", "/v1/dungeons",
                    "/v1/compliance/creators/onboard", "/v1/compliance/creators/kyc",
                    "/v1/compliance/sales", "/v1/compliance/payouts", "/v1/compliance/stripe-webhook",
                    "/v1/compliance/coppa/register", "/v1/compliance/coppa/approve",
                    "/v1/compliance/anticheat/evaluate", "/v1/compliance/anticheat/appeal",
                    "/v1/creator-sdk/run",
                )
                or _post_path.startswith("/v1/housing/")
                or _post_path.startswith("/v1/mail/")
                or _post_path.startswith("/v1/netcode/")
                or _post_path.startswith("/v1/compliance/gdpr/")
                or _post_path.startswith("/v1/accounts/")
                or (
                    _post_path.startswith("/v1/profile/")
                    and _post_path.rsplit("/", 1)[-1] in ("wardrobe", "difficulty", "achievements")
                )
                or (
                    _post_path.startswith("/v1/worlds/")
                    and _post_path.rsplit("/", 1)[-1] in (
                        "cold-open", "async-presence", "builds", "companions", "media-capture",
                        "tactility", "codex", "party-events",
                        "minigames", "workshop", "mutations", "ecology",
                    )
                )
            ):
                _path = _post_path
                m1 = re.match(r"^/v1/worlds/([^/]+)/(cold-open|async-presence|builds|companions|media-capture)$", _path)
                if m1:
                    wid = m1.group(1)
                    route = m1.group(2)
                    body, err_code = self._read_json_body()
                    if err_code != 200:
                        self._send_json(err_code, {"error": "Invalid JSON body"} if err_code == 400 else {"error": "Payload too large"})
                        return
                    
                    try:
                        store = _get_aaa_blockbuster_store()
                        pid = str(body.get("player_id") or body.get("player") or "guest")
                        action = str(body.get("action") or "").strip().lower()
                        
                        if route == "cold-open":
                            out = store.complete_cold_open(wid, pid)
                        elif route == "async-presence":
                            if action == "signpost":
                                out = store.post_signpost(
                                    wid, 
                                    str(body.get("author_id") or pid), 
                                    str(body.get("message", "")),
                                    float(body.get("x", 0.0)), 
                                    float(body.get("y", 0.0)), 
                                    float(body.get("z", 0.0))
                                )
                            elif action == "appraise":
                                out = store.appraise_signpost(str(body.get("signpost_id", "")), int(body.get("delta", 1)))
                            elif action == "ghost":
                                out = store.record_ghost(
                                    wid, 
                                    pid, 
                                    str(body.get("kind", "ghost_lap")), 
                                    body.get("spline") if isinstance(body.get("spline"), list) else [],
                                    float(body["lap_time_s"]) if body.get("lap_time_s") is not None else None
                                )
                            else:
                                self._send_json(400, {"ok": False, "error": f"Unknown async-presence action: {action}"})
                                return
                        elif route == "builds":
                            if action == "unlock":
                                out = store.unlock_skill_node(wid, pid, str(body.get("node_id", "")))
                            elif action == "respec":
                                out = store.respec_build(wid, pid)
                            elif action == "loadout":
                                sg = body.get("stat_gear") if isinstance(body.get("stat_gear"), dict) else {}
                                out = store.save_loadout(wid, pid, str(body.get("name", "Preset")), sg)
                            elif action == "transmog":
                                out = store.set_transmog(wid, pid, str(body.get("slot", "outfit")), str(body.get("cosmetic_item_id", "")))
                            else:
                                self._send_json(400, {"ok": False, "error": f"Unknown builds action: {action}"})
                                return
                        elif route == "companions":
                            if action == "recruit":
                                comp_ids = body.get("companion_ids") if isinstance(body.get("companion_ids"), list) else []
                                out = store.recruit_companions(wid, pid, comp_ids)
                            elif action == "banter":
                                out = store.trigger_companion_banter(wid, pid, str(body.get("choice_flag", "default")))
                            else:
                                self._send_json(400, {"ok": False, "error": f"Unknown companions action: {action}"})
                                return
                        elif route == "media-capture":
                            meta = body.get("meta") if isinstance(body.get("meta"), dict) else {}
                            out = store.save_media_capture(wid, pid, str(body.get("kind", "photo_mode")), meta)
                        else:
                            self._send_json(404, {"ok": False, "error": "Not found"})
                            return
                        self._send_json(200 if out.get("ok", True) else 400, out)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"AAA blockbuster POST {route}: {exc}"})
                    return

                m2 = re.match(r"^/v1/housing/([^/]+)$", _path)
                if m2:
                    body, err_code = self._read_json_body()
                    if err_code != 200:
                        self._send_json(err_code, {"error": "Invalid JSON body"} if err_code == 400 else {"error": "Payload too large"})
                        return
                    try:
                        owner_id = m2.group(1)
                        store = _get_aaa_blockbuster_store()
                        action = str(body.get("action", "")).strip().lower()
                        payload = body.get("payload") if isinstance(body.get("payload"), dict) else {}
                        out = store.update_housing(owner_id, action=action, payload=payload)
                        self._send_json(200 if out.get("ok", True) else 400, out)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Housing POST: {exc}"})
                    return

                m3 = re.match(r"^/v1/profile/([^/]+)/wardrobe$", _path)
                if m3:
                    body, err_code = self._read_json_body()
                    if err_code != 200:
                        self._send_json(err_code, {"error": "Invalid JSON body"} if err_code == 400 else {"error": "Payload too large"})
                        return
                    try:
                        player_id = m3.group(1)
                        store = _get_aaa_blockbuster_store()
                        action = str(body.get("action", "")).strip().lower()
                        item_id = str(body.get("item_id", ""))
                        if action == "unlock":
                            out = store.unlock_wardrobe_item(player_id, item_id)
                        elif action == "equip":
                            target_world = str(body.get("target_world", "founders_campus"))
                            out = store.equip_wardrobe_item(player_id, item_id, target_world)
                        else:
                            self._send_json(400, {"ok": False, "error": f"Unknown wardrobe action: {action}"})
                            return
                        self._send_json(200 if out.get("ok", True) else 400, out)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Wardrobe POST: {exc}"})
                    return

                if _path == "/v1/season/track":
                    body, err_code = self._read_json_body()
                    if err_code != 200:
                        self._send_json(err_code, {"error": "Invalid JSON body"} if err_code == 400 else {"error": "Payload too large"})
                        return
                    try:
                        store = _get_aaa_blockbuster_store()
                        player_id = str(body.get("player_id") or body.get("player") or "guest")
                        tier = int(body.get("tier", 0))
                        out = store.claim_season_tier(player_id, tier)
                        self._send_json(200 if out.get("ok", True) else 400, out)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Season track POST: {exc}"})
                    return

                # --- Layer-2 AAA Feel, Acoustics & Endgame POST endpoints ---
                ml2p = re.match(r"^/v1/worlds/([^/]+)/(tactility|codex|party-events)$", _path)
                if ml2p:
                    wid = ml2p.group(1)
                    route = ml2p.group(2)
                    body, err_code = self._read_json_body()
                    if err_code != 200:
                        self._send_json(err_code, {"error": "Invalid JSON body"} if err_code == 400 else {"error": "Payload too large"})
                        return
                    try:
                        store = _get_layer2_store()
                        pid = str(body.get("player_id") or body.get("player") or "guest")
                        if route == "tactility":
                            prop_id = str(body.get("prop_id", ""))
                            reaction_id = str(body.get("reaction_id", ""))
                            out = store.trigger_destructible(wid, prop_id, pid, reaction_id)
                        elif route == "codex":
                            entry_id = str(body.get("entry_id", ""))
                            out = store.unlock_codex_entry(wid, pid, entry_id)
                        elif route == "party-events":
                            action = str(body.get("action", "")).strip().lower()
                            if action == "create_party":
                                out = store.create_party_listing(
                                    wid, pid,
                                    str(body.get("activity", "Co-Op Boss Raid")),
                                    int(body.get("max_players", 4))
                                )
                            elif action == "join_party":
                                out = store.join_party_listing(str(body.get("listing_id", "")), pid)
                            elif action == "join_event":
                                out = store.join_public_event(str(body.get("event_id", "")), pid)
                            else:
                                self._send_json(400, {"ok": False, "error": f"Unknown party-events action: {action}"})
                                return
                        else:
                            self._send_json(404, {"ok": False, "error": "Not found"})
                            return
                        self._send_json(200 if out.get("ok", True) else 400, out)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Layer2 POST {route}: {exc}"})
                    return

                m_guilds_p = (_path == "/v1/guilds")
                if m_guilds_p:
                    body, err_code = self._read_json_body()
                    if err_code != 200:
                        self._send_json(err_code, {"error": "Invalid JSON body"} if err_code == 400 else {"error": "Payload too large"})
                        return
                    try:
                        store = _get_layer2_store()
                        action = str(body.get("action", "")).strip().lower()
                        pid = str(body.get("player_id") or body.get("player") or "guest")
                        if action == "create":
                            out = store.create_guild(
                                str(body.get("name", "")),
                                str(body.get("tag", "")),
                                pid,
                                str(body.get("hall_world", "aethergate_frontier")),
                                str(body.get("banner_hex", "#fbbf24"))
                            )
                        elif action == "join":
                            out = store.join_guild(str(body.get("guild_id", "")), pid)
                        else:
                            self._send_json(400, {"ok": False, "error": f"Unknown guilds action: {action}"})
                            return
                        self._send_json(200 if out.get("ok", True) else 400, out)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Guilds POST: {exc}"})
                    return

                m_diff_p = re.match(r"^/v1/profile/([^/]+)/difficulty$", _path)
                if m_diff_p:
                    body, err_code = self._read_json_body()
                    if err_code != 200:
                        self._send_json(err_code, {"error": "Invalid JSON body"} if err_code == 400 else {"error": "Payload too large"})
                        return
                    try:
                        player_id = m_diff_p.group(1)
                        store = _get_layer2_store()
                        tier = str(body.get("tier", "standard"))
                        vows = body.get("vows") if isinstance(body.get("vows"), list) else []
                        inc = bool(body.get("increment_prestige", False))
                        out = store.set_difficulty_and_vows(player_id, tier, vows, inc)
                        self._send_json(200 if out.get("ok", True) else 400, out)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Difficulty POST: {exc}"})
                    return

                # --- Layer-3 POST endpoints ---
                ml3_mg = re.match(r"^/v1/worlds/([^/]+)/minigames$", _path)
                if ml3_mg:
                    body, err_code = self._read_json_body()
                    if err_code != 200:
                        self._send_json(err_code, {"error": "Invalid JSON body"} if err_code == 400 else {"error": "Payload too large"})
                        return
                    try:
                        pid = str(body.get("player_id") or body.get("player") or "guest")
                        score = int(body.get("score", 0))
                        out = _get_layer3_store().play_minigame(ml3_mg.group(1), pid, score)
                        self._send_json(200 if out.get("ok", True) else 400, out)
                    except (ValueError, TypeError) as exc:
                        self._send_json(400, {"ok": False, "error": f"Invalid minigame score: {exc}"})
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Minigame POST: {exc}"})
                    return

                if _path == "/v1/auction-house":
                    body, err_code = self._read_json_body()
                    if err_code != 200:
                        self._send_json(err_code, {"error": "Invalid JSON body"} if err_code == 400 else {"error": "Payload too large"})
                        return
                    try:
                        st3 = _get_layer3_store()
                        action = str(body.get("action", "")).strip().lower()
                        if action == "create":
                            out = st3.create_auction(
                                str(body.get("world_id", "aethergate_frontier")),
                                str(body.get("seller_id") or body.get("player_id") or "guest"),
                                str(body.get("item_id", "")),
                                int(body.get("price_gold", 0)),
                            )
                        elif action == "buy":
                            out = st3.buy_auction(
                                str(body.get("listing_id", "")),
                                str(body.get("buyer_id") or body.get("player_id") or "guest"),
                            )
                        else:
                            self._send_json(400, {"ok": False, "error": f"Unknown auction action: {action}"})
                            return
                        self._send_json(200 if out.get("ok", True) else 400, out)
                    except (ValueError, TypeError) as exc:
                        self._send_json(400, {"ok": False, "error": f"Invalid auction payload: {exc}"})
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Auction POST: {exc}"})
                    return

                m_mail_p = re.match(r"^/v1/mail/([^/]+)$", _path)
                if m_mail_p:
                    body, err_code = self._read_json_body()
                    if err_code != 200:
                        self._send_json(err_code, {"error": "Invalid JSON body"} if err_code == 400 else {"error": "Payload too large"})
                        return
                    try:
                        out = _get_layer3_store().claim_mail(str(body.get("mail_id", "")), m_mail_p.group(1))
                        self._send_json(200 if out.get("ok", True) else 400, out)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Mail POST: {exc}"})
                    return

                if _path == "/v1/gifts":
                    body, err_code = self._read_json_body()
                    if err_code != 200:
                        self._send_json(err_code, {"error": "Invalid JSON body"} if err_code == 400 else {"error": "Payload too large"})
                        return
                    try:
                        out = _get_layer3_store().send_gift(
                            str(body.get("sender_id") or "guest"),
                            str(body.get("recipient_id") or ""),
                            str(body.get("cosmetic_item_id") or ""),
                            str(body.get("note") or "Enjoy!"),
                        )
                        self._send_json(200 if out.get("ok", True) else 400, out)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Gift POST: {exc}"})
                    return

                if _path == "/v1/tournaments":
                    body, err_code = self._read_json_body()
                    if err_code != 200:
                        self._send_json(err_code, {"error": "Invalid JSON body"} if err_code == 400 else {"error": "Payload too large"})
                        return
                    try:
                        out = _get_layer3_store().register_tournament(
                            str(body.get("tournament_id", "")),
                            str(body.get("player_id") or body.get("player") or "guest"),
                        )
                        self._send_json(200 if out.get("ok", True) else 400, out)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Tournament POST: {exc}"})
                    return

                m_ach_p = re.match(r"^/v1/profile/([^/]+)/achievements$", _path)
                if m_ach_p:
                    body, err_code = self._read_json_body()
                    if err_code != 200:
                        self._send_json(err_code, {"error": "Invalid JSON body"} if err_code == 400 else {"error": "Payload too large"})
                        return
                    try:
                        out = _get_layer3_store().unlock_achievement(m_ach_p.group(1), str(body.get("ach_id", "")))
                        self._send_json(200 if out.get("ok", True) else 400, out)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Achievements POST: {exc}"})
                    return

                # --- Layer-4 POST endpoints ---
                ml4_p = re.match(r"^/v1/worlds/([^/]+)/(workshop|mutations)$", _path)
                if ml4_p:
                    wid, route = ml4_p.group(1), ml4_p.group(2)
                    body, err_code = self._read_json_body()
                    if err_code != 200:
                        self._send_json(err_code, {"error": "Invalid JSON body"} if err_code == 400 else {"error": "Payload too large"})
                        return
                    try:
                        st4 = _get_layer4_store()
                        pid = str(body.get("player_id") or body.get("player") or "guest")
                        if route == "workshop":
                            out = st4.save_customization(wid, pid, body)
                        else:
                            out = st4.contribute_world_mutation(wid, pid, int(body.get("points", 50)))
                        self._send_json(200 if out.get("ok", True) else 400, out)
                    except (ValueError, TypeError) as exc:
                        self._send_json(400, {"ok": False, "error": f"Invalid Layer4 {route} payload: {exc}"})
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Layer4 POST {route}: {exc}"})
                    return

                if _path == "/v1/dungeons":
                    body, err_code = self._read_json_body()
                    if err_code != 200:
                        self._send_json(err_code, {"error": "Invalid JSON body"} if err_code == 400 else {"error": "Payload too large"})
                        return
                    try:
                        st4 = _get_layer4_store()
                        action = str(body.get("action", "")).strip().lower()
                        if action == "create":
                            party = body.get("party_ids") if isinstance(body.get("party_ids"), list) else []
                            out = st4.create_dungeon_instance(
                                str(body.get("world_id", "aethergate_frontier")),
                                str(body.get("leader_id") or body.get("player_id") or "guest"),
                                party,
                            )
                        elif action == "advance":
                            out = st4.advance_dungeon_room(str(body.get("instance_id", "")))
                        elif action == "pantheon":
                            out = st4.submit_pantheon_run(
                                str(body.get("player_id") or "guest"),
                                int(body.get("bosses_cleared", 1)),
                                float(body.get("clear_time_s", 300.0)),
                            )
                        else:
                            self._send_json(400, {"ok": False, "error": f"Unknown dungeons action: {action}"})
                            return
                        self._send_json(200 if out.get("ok", True) else 400, out)
                    except (ValueError, TypeError) as exc:
                        self._send_json(400, {"ok": False, "error": f"Invalid dungeons payload: {exc}"})
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Dungeons POST: {exc}"})
                    return

                # --- Layer-5 Netcode/Voice & Real-Money Compliance POST endpoints ---
                m_net_in = re.match(r"^/v1/netcode/([^/]+)/input$", _path)
                if m_net_in:
                    body, err_code = self._read_json_body()
                    if err_code != 200:
                        self._send_json(err_code, {"error": "Invalid JSON body"} if err_code == 400 else {"error": "Payload too large"})
                        return
                    try:
                        wid = m_net_in.group(1)
                        shard = _get_layer5_netcode().get_shard(wid)
                        act = str(body.get("action") or "input").strip().lower()
                        if act == "join":
                            out = {"ok": True, "player": shard.join_player(
                                str(body.get("player_id") or "guest"),
                                float(body.get("x", 0.0)), float(body.get("y", 0.0)), float(body.get("z", 0.0)),
                                float(body.get("yaw", 0.0)), bool(body.get("vehicle_mode", False)),
                                bool(body.get("coppa_voice_blocked", False)),
                            )}
                        elif act == "lag_comp_hit":
                            out = shard.lag_comp_hit_check(
                                str(body.get("shooter_id") or "guest"),
                                str(body.get("target_id") or ""),
                                body.get("impact_pos") or [0.0, 0.0, 0.0],
                                float(body.get("shot_ts_ms", time.time() * 1000.0)),
                                float(body.get("hit_radius_m", 1.8)),
                            )
                        else:
                            out = shard.submit_input(
                                str(body.get("player_id") or "guest"),
                                int(body.get("seq", 1)),
                                float(body.get("dx", 0.0)), float(body.get("dy", 0.0)), float(body.get("dz", 0.0)),
                                float(body.get("yaw", 0.0)),
                                float(body["dt_s"]) if body.get("dt_s") is not None else None,
                                body.get("client_pos") if isinstance(body.get("client_pos"), list) else None,
                            )
                        self._send_json(200 if out.get("ok", True) else 400, out)
                    except (ValueError, TypeError) as exc:
                        self._send_json(400, {"ok": False, "error": f"Invalid netcode input: {exc}"})
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Netcode input POST: {exc}"})
                    return

                m_net_vsig = re.match(r"^/v1/netcode/([^/]+)/voice-signals$", _path)
                if m_net_vsig:
                    body, err_code = self._read_json_body()
                    if err_code != 200:
                        self._send_json(err_code, {"error": "Invalid JSON body"} if err_code == 400 else {"error": "Payload too large"})
                        return
                    try:
                        shard = _get_layer5_netcode().get_shard(m_net_vsig.group(1))
                        out = shard.post_webrtc_signal(
                            str(body.get("from_player") or "guest"),
                            str(body.get("to_player") or ""),
                            str(body.get("signal_type") or "offer"),
                            body.get("payload") if isinstance(body.get("payload"), dict) else {},
                        )
                        self._send_json(200, out)
                    except (ValueError, TypeError) as exc:
                        self._send_json(400, {"ok": False, "error": f"Invalid voice signal: {exc}"})
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Voice signal POST: {exc}"})
                    return

                if _path == "/v1/compliance/stripe-webhook":
                    if length > 1_048_576:
                        self._send_json(413, {"ok": False, "error": "payload_too_large"})
                        return
                    raw_wh = self.rfile.read(length) if length > 0 else b""
                    sig = self.headers.get("Stripe-Signature") or self.headers.get("stripe-signature") or ""
                    try:
                        res = _get_layer5_store().verify_stripe_webhook(raw_wh, sig)
                        self._send_json(200 if res.get("ok") else 400, res)
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Stripe webhook POST: {exc}"})
                    return

                m_gdpr_del = re.match(r"^/v1/compliance/gdpr/([^/]+)/delete$", _path)
                if m_gdpr_del:
                    try:
                        pid = urllib.parse.unquote(m_gdpr_del.group(1))
                        self._send_json(200, _get_layer5_store().delete_player_data_gdpr(pid))
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"GDPR delete POST: {exc}"})
                    return

                if _path.startswith("/v1/compliance/"):
                    body, err_code = self._read_json_body()
                    if err_code != 200:
                        self._send_json(err_code, {"error": "Invalid JSON body"} if err_code == 400 else {"error": "Payload too large"})
                        return
                    try:
                        st5 = _get_layer5_store()
                        if _path == "/v1/compliance/creators/onboard":
                            out = st5.onboard_creator_stripe(
                                str(body.get("creator_id") or ""),
                                str(body.get("email") or ""),
                                str(body.get("country") or "US"),
                                str(body.get("tax_form") or "W-9"),
                            )
                        elif _path == "/v1/compliance/creators/kyc":
                            out = st5.update_creator_kyc(
                                str(body.get("creator_id") or ""),
                                str(body.get("kyc_status") or "verified_payout_ready"),
                                bool(body.get("tax_form_verified", True)),
                            )
                        elif _path == "/v1/compliance/sales":
                            out = st5.record_gross_sale(
                                str(body.get("world_id") or "neon_harbor"),
                                str(body.get("creator_id") or ""),
                                str(body.get("buyer_id") or "guest"),
                                int(body.get("gross_cents", 0)),
                                str(body.get("currency") or "usd"),
                                body.get("idempotency_key"),
                            )
                        elif _path == "/v1/compliance/payouts":
                            out = st5.execute_creator_payout(
                                str(body.get("creator_id") or ""),
                                body.get("idempotency_key"),
                            )
                        elif _path == "/v1/compliance/coppa/register":
                            out = st5.register_player_age(
                                str(body.get("player_id") or "guest"),
                                int(body.get("birth_year", 2000)),
                                body.get("email"),
                                body.get("parent_email"),
                            )
                        elif _path == "/v1/compliance/coppa/approve":
                            out = st5.approve_parental_consent(
                                str(body.get("player_id") or ""),
                                str(body.get("consent_token") or ""),
                                bool(body.get("allow_friends_voice", True)),
                            )
                        elif _path == "/v1/compliance/anticheat/evaluate":
                            out = st5.evaluate_anticheat_telemetry(
                                str(body.get("player_id") or "guest"),
                                str(body.get("world_id") or "neon_harbor"),
                                float(body.get("max_speed_mps", 0.0)),
                                float(body.get("teleport_delta_m", 0.0)),
                                float(body.get("dps_ratio", 1.0)),
                                float(body.get("currency_delta_per_min", 0.0)),
                            )
                        elif _path == "/v1/compliance/anticheat/appeal":
                            act = str(body.get("action") or "submit").strip().lower()
                            if act == "review":
                                out = st5.review_sanction_appeal(
                                    str(body.get("appeal_id") or ""),
                                    str(body.get("reviewer_id") or "mod_owner"),
                                    str(body.get("decision") or "uphold"),
                                    str(body.get("notes") or ""),
                                )
                            else:
                                out = st5.submit_sanction_appeal(
                                    str(body.get("sanction_id") or ""),
                                    str(body.get("player_id") or "guest"),
                                    str(body.get("statement") or ""),
                                )
                        else:
                            self._send_json(404, {"ok": False, "error": "unknown_compliance_route"})
                            return
                        self._send_json(200 if out.get("ok", True) else 400, out)
                    except (ValueError, TypeError) as exc:
                        self._send_json(400, {"ok": False, "error": f"Invalid compliance payload: {exc}"})
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Compliance POST: {exc}"})
                    return

                # --- Layer-6 Living Ecology, Creator SDK & Cloud Save POST endpoints ---
                m_eco = re.match(r"^/v1/worlds/([^/]+)/ecology$", _path)
                if m_eco:
                    body, err_code = self._read_json_body()
                    if err_code != 200:
                        self._send_json(err_code, {"error": "Invalid JSON body"} if err_code == 400 else {"error": "Payload too large"})
                        return
                    try:
                        out = _get_layer6_ecology().step_ecology(m_eco.group(1), float(body.get("hours", 1.0)))
                        self._send_json(200, out)
                    except (ValueError, TypeError) as exc:
                        self._send_json(400, {"ok": False, "error": f"Invalid ecology step: {exc}"})
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Ecology POST: {exc}"})
                    return

                if _path == "/v1/creator-sdk/run":
                    body, err_code = self._read_json_body()
                    if err_code != 200:
                        self._send_json(err_code, {"error": "Invalid JSON body"} if err_code == 400 else {"error": "Payload too large"})
                        return
                    try:
                        _ensure_omniworld_path()
                        import cereworld_aaa_layer6_ecology_sdk_cinematics as l6
                        if isinstance(body.get("nodes"), list):
                            out = l6.CreatorScriptSandbox.compile_and_run_trigger_graph(
                                body["nodes"],
                                str(body.get("trigger") or "on_enter_zone"),
                                body.get("ctx") if isinstance(body.get("ctx"), dict) else {},
                            )
                        else:
                            out = l6.CreatorScriptSandbox.execute_script(
                                str(body.get("source") or ""),
                                str(body.get("hook") or "on_tick"),
                                body.get("ctx") if isinstance(body.get("ctx"), dict) else {},
                            )
                        self._send_json(200, out)
                    except (ValueError, TypeError) as exc:
                        self._send_json(400, {"ok": False, "error": f"Creator SDK rejected: {exc}"})
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Creator SDK POST: {exc}"})
                    return

                m_acct_post = re.match(r"^/v1/accounts/([^/]+)/(link|wallet|cloud-save|qr-handoff)$", _path)
                if m_acct_post:
                    aid = urllib.parse.unquote(m_acct_post.group(1))
                    sub = m_acct_post.group(2)
                    body, err_code = self._read_json_body()
                    if err_code != 200:
                        self._send_json(err_code, {"error": "Invalid JSON body"} if err_code == 400 else {"error": "Payload too large"})
                        return
                    try:
                        st6 = _get_layer6_store()
                        if sub == "link":
                            out = st6.link_identity(
                                aid,
                                str(body.get("handle") or aid),
                                str(body.get("provider") or "passkey"),
                                body.get("provider_subject"),
                            )
                        elif sub == "wallet":
                            out = st6.credit_wallet(
                                aid,
                                earned_gold_delta=int(body.get("earned_gold_delta", 0)),
                                platform=body.get("platform"),
                                purchased_vc_delta=int(body.get("purchased_vc_delta", 0)),
                            )
                        elif sub == "cloud-save":
                            out = st6.sync_cloud_save(
                                aid,
                                str(body.get("device_id") or "web_1"),
                                int(body.get("device_clock", 1)),
                                xp=int(body.get("xp", 0)),
                                level=int(body.get("level", 1)),
                                unlocked_items=body.get("unlocked_items") if isinstance(body.get("unlocked_items"), list) else [],
                                consumable_deltas=body.get("consumable_deltas") if isinstance(body.get("consumable_deltas"), list) else [],
                            )
                        else:
                            act = str(body.get("action") or "create").strip().lower()
                            if act == "redeem":
                                out = st6.redeem_qr_handoff(
                                    str(body.get("token") or ""),
                                    str(body.get("target_device") or "mobile_ios"),
                                )
                            else:
                                out = st6.create_qr_handoff(
                                    aid,
                                    str(body.get("world_id") or "neon_harbor"),
                                    body.get("pos") if isinstance(body.get("pos"), list) else None,
                                    str(body.get("source_device") or "desktop_web"),
                                    int(body.get("ttl_s", 120)),
                                )
                        self._send_json(200 if out.get("ok", True) else 400, out)
                    except (ValueError, TypeError) as exc:
                        self._send_json(400, {"ok": False, "error": f"Invalid account {sub} payload: {exc}"})
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": f"Account POST {sub}: {exc}"})
                    return

                self._send_json(404, {"ok": False, "error": "not found"})
                return

            if _post_path in ("/v1/tools/format_guard", "/v1/tools/python_verify", "/v1/tools/adaptive_plan",
                              "/v1/tools/code_verify", "/v1/tools/repo_diff", "/v1/tools/tool_guard",
                              "/v1/tools/citation_verify", "/v1/tools/structured_validate"):
                body, err_code = self._read_json_body()
                if err_code != 200:
                    self._send_json(err_code, {"error": "Invalid JSON body"} if err_code == 400 else {"error": "Payload too large"})
                    return
                try:
                    if _post_path == "/v1/tools/format_guard":
                        from format_constraint_guard import guard_response as _fgr
                        res = _fgr(str(body.get("prompt") or ""), str(body.get("draft") or ""))
                        self._send_json(200, {"ok": True, **res})
                    elif _post_path == "/v1/tools/python_verify":
                        from python_sympy_tir import run_sandboxed_python as _rsp
                        code = str(body.get("code") or "")
                        timeout_s = min(8.0, float(body.get("timeout_s", 4.0)))
                        res = _rsp(code, timeout_s=timeout_s)
                        self._send_json(200 if res.get("ok") else 400, res)
                    elif _post_path == "/v1/tools/code_verify":
                        from code_sandbox_tir import verify_python_candidate as _cvs
                        res = _cvs(str(body.get("code") or ""), str(body.get("prompt") or ""), timeout_s=min(8.0, float(body.get("timeout_s", 4.0))))
                        self._send_json(200 if res.get("ok") else 400, res)
                    elif _post_path == "/v1/tools/repo_diff":
                        from repo_diff_guard import verify_diff_against_repo as _vdr
                        res = _vdr(str(body.get("diff_text") or ""), str(body.get("repo_dir") or ""))
                        self._send_json(200 if res.get("ok") else 400, res)
                    elif _post_path == "/v1/tools/tool_guard":
                        from tool_call_graph_guard import validate_and_repair_tool_calls as _vgc
                        res = _vgc(body.get("tool_calls") or [], body.get("schemas") or {})
                        self._send_json(200, {"ok": True, **res})
                    elif _post_path == "/v1/tools/citation_verify":
                        from citation_tkg_guard import verify_citations_against_tkg as _vcg
                        text_in = str(body.get("text") or "")
                        res = _vcg(text_in)
                        self._send_json(200, {"ok": True, **res})
                    elif _post_path == "/v1/tools/structured_validate":
                        from format_constraint_guard import validate_structured_output as _vso
                        res = _vso(
                            str(body.get("text") or body.get("output_text") or ""),
                            str(body.get("fmt") or "json"),
                            body.get("schema") if isinstance(body.get("schema"), dict) else None,
                        )
                        self._send_json(200 if res.get("ok") else 400, res)
                    else:
                        from adaptive_compute_policy import build_7axis_compute_plan as _b7, policy_to_headers as _p7h
                        plan = _b7(str(body.get("prompt") or ""), phase=str(body.get("phase") or "general"), domain=str(body.get("domain") or "general"), has_tools=bool(body.get("has_tools")), prompt_chars=len(str(body.get("prompt") or "")))
                        self._send_json(200, {"ok": True, "plan": plan, "headers": _p7h(plan)})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return

            if _post_path == "/v1/decision/decide":
                body, err_code = self._read_json_body(max_bytes=24_000_000)
                if err_code != 200:
                    self._send_json(err_code, {"error": "Invalid JSON body"} if err_code == 400 else {"error": "Payload too large"})
                    return
                code, res = engine.handle_prm_decision(body if isinstance(body, dict) else {})
                self._send_json(code, res)
                return

            if _post_path in ("/v1/brain/cockpit", "/v1/brain/memory", "/v1/brain/taste", "/v1/brain/event", "/v1/brain/experiment", "/v1/brain/pod"):
                body, err_code = self._read_json_body()
                if err_code != 200:
                    self._send_json(err_code, {"error": "Invalid JSON body"} if err_code == 400 else {"error": "Payload too large"})
                    return
                try:
                    if _post_path == "/v1/brain/pod":
                        res_code, res = engine.handle_axon_pod(body if isinstance(body, dict) else {})
                        self._send_json(res_code, res)
                        return
                    if _post_path == "/v1/brain/cockpit":
                        from brain_evolution_loop import build_brain_cockpit_snapshot as _bcs
                        res = _bcs()
                    elif _post_path == "/v1/brain/memory":
                        from brain_cognition_core import BrainMemoryStore
                        store = BrainMemoryStore()
                        try:
                            if body.get("recall"):
                                res = {"ok": True, "memories": store.recall_memories(str(body.get("query") or ""), tiers=body.get("tiers"), scope=body.get("scope"), limit=int(body.get("limit", 6)))}
                            else:
                                res = store.store_memory(str(body.get("tier") or "episodic"), str(body.get("scope") or "global"), str(body.get("content") or ""), tags=str(body.get("tags") or ""), importance=float(body.get("importance", 0.7)))
                        finally:
                            store.close()
                    elif _post_path == "/v1/brain/taste":
                        from brain_cognition_core import BrainMemoryStore
                        store = BrainMemoryStore()
                        try:
                            res = store.record_human_taste_rule(
                                str(body.get("rule_text") or ""),
                                bad_example=str(body.get("bad_example") or ""),
                                good_example=str(body.get("good_example") or ""),
                                scope=str(body.get("scope") or "global"),
                            )
                        finally:
                            store.close()
                    elif _post_path == "/v1/brain/event":
                        from brain_science_nervous_trust import EventNervousRouter
                        if not hasattr(engine, "_brain_event_router") or engine._brain_event_router is None:
                            engine._brain_event_router = EventNervousRouter()
                        res = engine._brain_event_router.dispatch(str(body.get("event_type") or ""), payload=body.get("payload"))
                    else:
                        from brain_science_nervous_trust import evaluate_ab_experiment as _ea
                        res = _ea(
                            ctrl_pass=int(body.get("ctrl_pass", 0)),
                            ctrl_n=int(body.get("ctrl_n", 0)),
                            treat_pass=int(body.get("treat_pass", 0)),
                            treat_n=int(body.get("treat_n", 0)),
                            alpha=float(body.get("alpha", 0.05)),
                        )
                    self._send_json(200 if res.get("ok", True) else 400, res)
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return

            if self.path.startswith("/v1/audio/transcriptions"):
                raw_in = self.rfile.read(length)
                ctype_in = self.headers.get("Content-Type", "")
                code, ctype_out, raw_out, extra = engine.handle_audio_transcriptions(raw_in, ctype_in, in_hdrs)
                self._send(code, ctype_out, raw_out, extra)
                return

            if self.path.startswith("/v1/audio/speech"):
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                code, ctype_out, raw_out, extra = engine.handle_audio_speech(body, in_hdrs)
                self._send(code, ctype_out, raw_out, extra)
                return

            if self.path == "/v1/cereworld/analytics/ingest":
                if length > 4_194_304:
                    self._send(413, "application/json", b'{"error":"payload_too_large"}')
                    return
                raw_in = self.rfile.read(length)
                try:
                    data = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                try:
                    _ensure_omniworld_path()
                    from cereworld_spatial_analytics_engine import SpatialAnalyticsStore
                    _store = SpatialAnalyticsStore()
                    _wid = str(data.get("world_id", "default"))
                    _sid = str(data.get("session_id", "anon"))
                    _pid = str(data.get("player_id", "anon"))
                    _opt_out = bool(data.get("opt_out", False))
                    _events = data.get("events")
                    _frames = data.get("frames")
                    _receipt: dict[str, Any] = {"ok": True}
                    if _events and isinstance(_events, list):
                        _receipt["ingest"] = _store.ingest_events(
                            world_id=_wid,
                            session_id=_sid,
                            player_id=_pid,
                            events=_events,
                            opt_out=_opt_out,
                        )
                    if _frames and isinstance(_frames, list):
                        _receipt["flight"] = _store.record_flight_frames(
                            world_id=_wid,
                            session_id=_sid,
                            player_id=_pid,
                            frames=_frames,
                            opt_out=_opt_out,
                        )
                    self._send(200, "application/json", json.dumps(_receipt).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"analytics/ingest: {exc}"}).encode("utf-8"))
                return

            if self.path.startswith("/v1/cereworld/godmode/action"):
                if length > 4_194_304:
                    self._send(413, "application/json", b'{"error":"payload_too_large"}')
                    return
                raw_in = self.rfile.read(length)
                try:
                    _body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(_body, dict):
                    self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from cereworld_god_mode_ops import GodModeOpsStore  # type: ignore[import-not-found]
                    _wid = str(_body.get("world_id") or _body.get("world") or "neon_harbor")
                    _actor = str(_body.get("actor_id") or _body.get("actor") or "creator_owner")
                    _action = str(_body.get("action") or "")
                    _target = str(_body.get("target_player") or "")
                    _params = _body.get("params")
                    if not isinstance(_params, dict):
                        _params = {}
                    try:
                        _confidence = float(_body.get("confidence", 1.0))
                    except (TypeError, ValueError):
                        self._send(400, "application/json", b'{"error":"confidence must be numeric"}')
                        return
                    _res = GodModeOpsStore().execute_action(
                        world_id=_wid,
                        actor_id=_actor,
                        action=_action,
                        target_player=_target,
                        params=_params,
                        confidence=_confidence,
                    )
                    self._send(int(_res.get("status", 200)), "application/json", json.dumps(_res).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"godmode/action: {exc}"}).encode("utf-8"))
                return

            if self.path.startswith("/v1/cereworld/godmode/moderators"):
                if length > 4_194_304:
                    self._send(413, "application/json", b'{"error":"payload_too_large"}')
                    return
                raw_in = self.rfile.read(length)
                try:
                    _body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(_body, dict):
                    self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from cereworld_god_mode_ops import GodModeOpsStore  # type: ignore[import-not-found]
                    _store = GodModeOpsStore()
                    _wid = str(_body.get("world_id") or _body.get("world") or "neon_harbor")
                    _actor = str(_body.get("actor_id") or _body.get("actor") or "creator_owner")
                    _op = str(_body.get("op") or "").strip().lower()
                    _target = str(_body.get("target_id") or _body.get("target_player") or "")
                    _role = str(_body.get("role") or "")
                    _actor_kind = str(_body.get("actor_kind") or "human")
                    _display_name = str(_body.get("display_name") or "")
                    if _op == "recruit":
                        _res = _store.recruit_moderator(
                            world_id=_wid,
                            actor_id=_actor,
                            target_id=_target,
                            role=_role,
                            actor_kind=_actor_kind,
                            display_name=_display_name,
                        )
                    elif _op == "revoke":
                        _res = _store.revoke_moderator(world_id=_wid, actor_id=_actor, target_id=_target)
                    else:
                        _res = {"ok": False, "error": "op must be recruit or revoke"}
                        self._send(400, "application/json", json.dumps(_res).encode("utf-8"))
                        return
                    self._send(200, "application/json", json.dumps(_res).encode("utf-8"))
                except PermissionError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "RBAC_FORBIDDEN"}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "BAD_REQUEST"}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"ok": False, "error": f"godmode/moderators: {exc}"}).encode("utf-8"))
                return

            if self.path == "/v1/cereworld/archevolve/sensory-review":
                if length > 4_194_304:
                    self._send(413, "application/json", b'{"error":"payload_too_large"}')
                    return
                raw_in = self.rfile.read(length)
                try:
                    data = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                try:
                    _ensure_omniworld_path()
                    from cereworld_archevolve_sensory_slots import score_world_diff_with_sensory_slots  # type: ignore[import-not-found]
                    _wid = str(data.get("world_id", "neon_harbor"))
                    _frames = data.get("flight_frames") or []
                    _diff = data.get("diff_features") or []
                    _hist = data.get("obs_history") or None
                    _review = score_world_diff_with_sensory_slots(
                        _wid,
                        _frames,
                        _diff,
                        _hist,
                    )
                    self._send(200, "application/json", json.dumps({"ok": True, "review": _review}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"archevolve/sensory-review: {exc}"}).encode("utf-8"))
                return

            if urllib.parse.urlsplit(self.path).path == "/v1/cereworld/avatar/voice-convert":
                if length > 4_194_304:
                    self._send(413, "application/json", b'{"error":"payload_too_large"}')
                    return
                raw_in = self.rfile.read(length)
                try:
                    data = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(data, dict):
                    self._send(400, "application/json", b'{"error":"JSON body must be an object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from cereworld_living_face_and_voice_vc import VoiceConverterEngine, VoiceImpersonationDeniedError, _make_test_wav  # type: ignore[import-not-found]
                    _voice_id = str(data.get("voice_id", "cw_voice_001"))
                    _biome = data.get("biome") or None
                    _wav_b64 = data.get("wav_b64")
                    if _wav_b64 is not None and not isinstance(_wav_b64, str):
                        self._send(400, "application/json", b'{"error":"wav_b64 must be a string"}')
                        return
                    if _wav_b64:
                        try:
                            _wav_bytes = base64.b64decode(_wav_b64)
                        except (ValueError, binascii.Error) as exc:
                            self._send(400, "application/json", json.dumps({"error": f"invalid wav_b64: {exc}"}).encode("utf-8"))
                            return
                    else:
                        _wav_bytes = _make_test_wav(duration_s=0.15)
                    try:
                        _out_wav, _meta = VoiceConverterEngine().convert_wav_bytes(_wav_bytes, voice_id=_voice_id, biome=_biome)
                    except VoiceImpersonationDeniedError as exc:
                        self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "guardrail": "anti_impersonation"}).encode("utf-8"))
                        return
                    self._send(200, "application/json", json.dumps({"ok": True, "meta": _meta, "wav_b64": base64.b64encode(_out_wav).decode("ascii")}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"avatar/voice-convert: {exc}"}).encode("utf-8"))
                return

            if urllib.parse.urlsplit(self.path).path == "/v1/cereworld/polyglot/route":
                if length > 4_194_304:
                    self._send(413, "application/json", b'{"error":"payload_too_large"}')
                    return
                raw_in = self.rfile.read(length)
                try:
                    data = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(data, dict):
                    self._send(400, "application/json", b'{"error":"JSON body must be an object"}')
                    return
                _listeners = data.get("listeners", [
                    {"listener_id": "l1", "preferred_lang": "ja", "accent_mode": "native", "bilingual_subtitles": True},
                    {"listener_id": "l2", "preferred_lang": "es", "accent_mode": "native", "bilingual_subtitles": True},
                ])
                if not isinstance(_listeners, list):
                    self._send(400, "application/json", b'{"error":"listeners must be a list"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from cereworld_polyglot_babel_engine import route_polyglot_utterance  # type: ignore[import-not-found]
                    _result = route_polyglot_utterance(
                        speaker_id=str(data.get("speaker_id", "player_1")),
                        speaker_lang=str(data.get("speaker_lang", "en")),
                        voice_id=str(data.get("voice_id", "cw_voice_001")),
                        text=str(data.get("text", "Watch out! Look at that broken bridge.")),
                        listeners=_listeners,
                        prosody_input=data.get("prosody_input") or None,
                        relationship=str(data.get("relationship", "neutral")),
                        trust=float(data.get("trust", 0.5)),
                    )
                    self._send(200, "application/json", json.dumps({"ok": True, "routed": _result}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"polyglot/route: {exc}"}).encode("utf-8"))
                return

            if urllib.parse.urlsplit(self.path).path == "/v1/cereworld/cyber/radio/tune":
                if length > 1_048_576:
                    self._send(413, "application/json", b'{"error":"payload_too_large"}')
                    return
                raw_in = self.rfile.read(length)
                try:
                    data = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(data, dict):
                    self._send(400, "application/json", b'{"error":"JSON body must be an object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from cereworld_cyber_living_media import SpatialRadioNetwork  # type: ignore[import-not-found]
                    radios = SpatialRadioNetwork()
                    tuned = radios.tune_station(
                        radio_id=str(data.get("radio_id", "ramen_boombox")),
                        station_id=str(data.get("station_id", "synthwave_fm_104")),
                    )
                    dj = radios.generate_ai_dj_line(
                        weather=str(data.get("weather", "clear")),
                        recent_event=str(data.get("recent_event", "")),
                    )
                    self._send(200, "application/json", json.dumps({"ok": True, "tuned": tuned, "ai_dj_line": dj}).encode("utf-8"))
                except (KeyError, ValueError) as exc:
                    self._send(400, "application/json", json.dumps({"error": f"radio/tune: {exc}"}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"radio/tune: {exc}"}).encode("utf-8"))
                return

            if urllib.parse.urlsplit(self.path).path == "/v1/cereworld/founders/conference":
                if length > 4_194_304:
                    self._send(413, "application/json", b'{"error":"payload_too_large"}')
                    return
                raw_in = self.rfile.read(length)
                try:
                    data = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(data, dict):
                    self._send(400, "application/json", b'{"error":"JSON body must be an object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from cereworld_founders_campus import FoundersCampusStore  # type: ignore[import-not-found]
                    store = FoundersCampusStore()
                    try:
                        action = str(data.get("action", "snapshot")).strip().lower()
                        if action == "join":
                            res = store.join_participant(
                                str(data.get("participant_id", "")),
                                str(data.get("display_name", "")),
                                role=str(data.get("role", "founder")),
                                preferred_lang=str(data.get("preferred_lang", "en")),
                                pos=data.get("pos", [0.0, 0.0, 0.0]),
                                zone_id=str(data.get("zone_id", "matrix_construct_lobby")),
                                is_on_stage=bool(data.get("is_on_stage", False)),
                                has_video=bool(data.get("has_video", True)),
                                has_screen_share=bool(data.get("has_screen_share", False)),
                            )
                        elif action == "start_pitch":
                            res = store.start_demo_day_pitch(
                                str(data.get("founder_id", "")),
                                str(data.get("startup_name", "")),
                                pitch_duration_s=int(data.get("pitch_duration_s", 180)),
                                screen_share_active=bool(data.get("screen_share_active", True)),
                            )
                        elif action == "reaction":
                            try:
                                res = store.post_reaction(
                                    str(data.get("participant_id", "")),
                                    str(data.get("kind", "clap")),
                                )
                            except ValueError as exc:
                                self._send(400, "application/json", json.dumps({"error": f"reaction: {exc}"}).encode("utf-8"))
                                return
                        elif action == "chat":
                            res = store.send_room_chat(
                                str(data.get("participant_id", "")),
                                str(data.get("zone_id", "matrix_construct_lobby")),
                                str(data.get("message", "")),
                                source_lang=str(data.get("source_lang", "en")),
                            )
                        elif action == "investor_card":
                            res = store.drop_investor_card(
                                str(data.get("investor_id", "")),
                                str(data.get("founder_id", "")),
                                str(data.get("note", "")),
                                check_size_tier=str(data.get("check_size_tier", "seed_500k_2m")),
                            )
                        elif action == "mentor_notes":
                            res = store.save_mentor_notes(
                                str(data.get("pod_id", "")),
                                str(data.get("mentor_id", "")),
                                str(data.get("founder_id", "")),
                                str(data.get("summary", "")),
                                data.get("action_items", []),
                            )
                        elif action == "snapshot":
                            res = store.get_campus_snapshot()
                        else:
                            self._send(400, "application/json", json.dumps({"ok": False, "error": f"unknown action: {action}"}).encode("utf-8"))
                            return
                        snap = store.get_campus_snapshot()
                    finally:
                        store.close()
                    self._send(200, "application/json", json.dumps({"ok": True, "result": res, "snapshot": snap}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"founders/conference: {exc}"}).encode("utf-8"))
                return

            if urllib.parse.urlsplit(self.path).path == "/v1/cereworld/tabletop/action":
                if length > 262_144:
                    self._send(413, "application/json", b'{"error":"payload_too_large"}')
                    return
                raw_in = self.rfile.read(length)
                try:
                    data = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(data, dict):
                    self._send(400, "application/json", b'{"error":"JSON body must be an object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from cereworld_tabletop_minigames import handle_tabletop_api  # type: ignore[import-not-found]
                    res = handle_tabletop_api(data)
                    status_code = 200 if res.get("ok") else 400
                    self._send(status_code, "application/json", json.dumps(res).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"tabletop/action: {exc}"}).encode("utf-8"))
                return

            if urllib.parse.urlsplit(self.path).path == "/v1/cereworld/legends/action":
                if length > 262_144:
                    self._send(413, "application/json", b'{"error":"payload_too_large"}')
                    return
                raw_in = self.rfile.read(length)
                try:
                    data = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(data, dict):
                    self._send(400, "application/json", b'{"error":"JSON body must be an object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from cereworld_cerelegends_engine import handle_legends_api  # type: ignore[import-not-found]
                    res = handle_legends_api(data)
                    self._send(200 if res.get("ok") else 400, "application/json", json.dumps(res).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"legends/action: {exc}"}).encode("utf-8"))
                return

            if urllib.parse.urlsplit(self.path).path in (
                "/v1/cereworld/axongfx/render",
                "/v1/cereworld/axongfx/stream_frame",
                "/v1/cereworld/sensory/render",
                "/v1/cereworld/cerebuild/forge",
                "/v1/cereworld/core/tick",
                "/v1/cereworld/core/hot_reload",
                "/v1/cereworld/core/scars",
            ):
                _route = urllib.parse.urlsplit(self.path).path
                _max_len = 1_048_576 if _route == "/v1/cereworld/sensory/render" else 262_144
                if length > _max_len:
                    self._send(413, "application/json", b'{"error":"payload_too_large"}')
                    return
                raw_in = self.rfile.read(length)
                try:
                    data = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(data, dict):
                    self._send(400, "application/json", b'{"error":"JSON body must be an object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from cereworld_live_engine_api import (  # type: ignore[import-not-found]
                        handle_axongfx_render,
                        handle_axongfx_stream_frame,
                        handle_cerebuild_forge,
                        handle_core_hot_reload,
                        handle_core_scars,
                        handle_core_tick,
                        handle_sensory_render,
                    )
                    if _route == "/v1/cereworld/axongfx/render":
                        _code, _pay = handle_axongfx_render(data)
                    elif _route == "/v1/cereworld/axongfx/stream_frame":
                        _code, _pay = handle_axongfx_stream_frame(data)
                    elif _route == "/v1/cereworld/sensory/render":
                        _code, _pay = handle_sensory_render(data)
                    elif _route == "/v1/cereworld/cerebuild/forge":
                        _code, _pay = handle_cerebuild_forge(data)
                    elif _route == "/v1/cereworld/core/tick":
                        _code, _pay = handle_core_tick(data)
                    elif _route == "/v1/cereworld/core/hot_reload":
                        _code, _pay = handle_core_hot_reload(data)
                    else:
                        _code, _pay = handle_core_scars("POST", {}, data)
                    self._send(_code, "application/json", json.dumps(_pay).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"axongfx/core: {exc}"}).encode("utf-8"))
                return

            if urllib.parse.urlsplit(self.path).path in ("/v1/cereworld/aethergate/voice", "/v1/mel/tts"):
                if length > 65_536:
                    self._send(413, "application/json", b'{"error":"payload_too_large"}')
                    return
                raw_in = self.rfile.read(length)
                try:
                    data = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(data, dict):
                    self._send(400, "application/json", b'{"error":"JSON body must be an object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from cereworld_neural_tts import synthesize_neural_tts_wav  # type: ignore[import-not-found]
                    spd_val = data.get("speed")
                    res = synthesize_neural_tts_wav(
                        str(data.get("text") or ""),
                        voice=str(data.get("voice") or ""),
                        figure_id=str(data.get("figure_id") or ""),
                        speed=float(spd_val) if isinstance(spd_val, (int, float)) else None,
                    )
                    if not res.get("ok"):
                        self._send(400, "application/json", json.dumps(res).encode("utf-8"))
                        return
                    self._send(200, "audio/wav", res["wav_bytes"])
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"neural_tts: {exc}"}).encode("utf-8"))
                return

            if urllib.parse.urlsplit(self.path).path == "/v1/cereworld/campaign/action":
                if length > 262_144:
                    self._send(413, "application/json", b'{"error":"payload_too_large"}')
                    return
                raw_in = self.rfile.read(length)
                try:
                    data = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(data, dict):
                    self._send(400, "application/json", b'{"error":"JSON body must be an object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from cereworld_blockbuster_campaigns import handle_campaign_api  # type: ignore[import-not-found]
                    res = handle_campaign_api(data)
                    self._send(200 if res.get("ok") else 400, "application/json", json.dumps(res).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"campaign/action: {exc}"}).encode("utf-8"))
                return

            if urllib.parse.urlsplit(self.path).path == "/v1/cereworld/aethergate/zones/action":
                if length > 262_144:
                    self._send(413, "application/json", b'{"error":"payload_too_large"}')
                    return
                raw_in = self.rfile.read(length)
                try:
                    data = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(data, dict):
                    self._send(400, "application/json", b'{"error":"JSON body must be an object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from cereworld_aethergate_zones import handle_aethergate_zones_api  # type: ignore[import-not-found]
                    res = handle_aethergate_zones_api(data)
                    self._send(200 if res.get("ok") else 400, "application/json", json.dumps(res).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"aethergate/zones/action: {exc}"}).encode("utf-8"))
                return

            if urllib.parse.urlsplit(self.path).path == "/v1/cereworld/aethergate/founders-line/action":
                if length > 262_144:
                    self._send(413, "application/json", b'{"error":"payload_too_large"}')
                    return
                raw_in = self.rfile.read(length)
                try:
                    data = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(data, dict):
                    self._send(400, "application/json", b'{"error":"JSON body must be an object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from cereworld_aethergate_founders_line import handle_aethergate_founders_api  # type: ignore[import-not-found]
                    res = handle_aethergate_founders_api(data)
                    self._send(200 if res.get("ok") else 400, "application/json", json.dumps(res).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"founders-line/action: {exc}"}).encode("utf-8"))
                return

            if urllib.parse.urlsplit(self.path).path == "/v1/cereworld/onboarding/survey":
                if length > 1_048_576:
                    self._send(413, "application/json", b'{"error":"payload_too_large"}')
                    return
                raw_in = self.rfile.read(length)
                try:
                    data = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(data, dict):
                    self._send(400, "application/json", b'{"error":"JSON body must be an object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from cereworld_onboarding_funnel_gauntlet import DEFAULT_SURVEY_DB, DEFAULT_SURVEY_JSONL, OnboardingSurveyStore  # type: ignore[import-not-found]

                    def _num(name: str, default: float, *, min_v: float = 0.0, max_v: float = 5.0) -> float:
                        if name not in data or data.get(name) in (None, ""):
                            return default
                        try:
                            val = float(data.get(name))
                        except (TypeError, ValueError):
                            raise ValueError(f"{name} must be numeric")
                        return max(min_v, min(max_v, val))

                    survey = {
                        "world_id": str(data.get("world_id") or "aethergate_frontier"),
                        "respondent_id": str(data.get("respondent_id") or "human_player"),
                        "is_synthetic_mel": bool(data.get("is_synthetic_mel", False)),
                        "level_reached": int(_num("level_reached", 3.0, min_v=1.0, max_v=3.0)),
                        "q1_welcome_5s": _num("q1_welcome_5s", 0.0),
                        "q2_controls_clarity": _num("q2_controls_clarity", 0.0),
                        "q3_next_step_clarity": _num("q3_next_step_clarity", 0.0),
                        "q4_why_this_world": _num("q4_why_this_world", 0.0),
                        "q5_upsell_discovery": _num("q5_upsell_discovery", 0.0),
                        "q6_npc_aliveness": _num("q6_npc_aliveness", 0.0),
                        "q7_overall_fun": _num("q7_overall_fun", 0.0),
                        "nps_0_to_10": int(_num("nps_0_to_10", 0.0, min_v=0.0, max_v=10.0)),
                        "biggest_confusion": str(data.get("biggest_confusion", "")),
                        "favorite_moment": str(data.get("favorite_moment", "")),
                        "funnel_stages": data.get("funnel_stages") if isinstance(data.get("funnel_stages"), dict) else {},
                    }
                    store = OnboardingSurveyStore(DEFAULT_SURVEY_DB, jsonl_path=DEFAULT_SURVEY_JSONL)
                    try:
                        res = store.save_survey(survey)
                        total = store.count()
                    finally:
                        store.close()
                    self._send(200, "application/json", json.dumps({"ok": True, "saved": res, "surveys_total": total}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": f"onboarding/survey: {exc}"}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"onboarding/survey: {exc}"}).encode("utf-8"))
                return

            if urllib.parse.urlsplit(self.path).path == "/v1/cereworld/friends-lounge/action":
                if length > 1_048_576:
                    self._send(413, "application/json", b'{"ok": false, "error": "payload_too_large"}')
                    return
                raw_in = self.rfile.read(length)
                try:
                    data = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"ok": False, "error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(data, dict):
                    self._send(400, "application/json", b'{"ok": false, "error": "JSON body must be an object"}')
                    return
                store = None
                try:
                    _ensure_omniworld_path()
                    from cereworld_friends_lounge import FriendsLoungeStore  # type: ignore[import-not-found]
                    _body_player = str(data.get("player_id", "player_1"))
                    action = str(data.get("action", "")).strip().lower()
                    store = FriendsLoungeStore()
                    if action == "aria_chat":
                        res = store.chat_with_aria(
                            _body_player,
                            str(data.get("message", "")),
                            str(data.get("mode", "make_friends")),
                            str(data.get("target_language", "en")),
                        )
                    elif action == "find_new_people":
                        res = store.connect_random_match(
                            _body_player,
                            str(data.get("mode", "any")),
                            str(data.get("target_language", "any")),
                        )
                    elif action == "leave_pool":
                        res = store.leave_random_pool(_body_player)
                    elif action == "create_invite":
                        res = store.create_invite_link(
                            _body_player,
                            str(data.get("mode", "make_friends")),
                            str(data.get("target_language", "en")),
                            str(data.get("note", "")),
                        )
                    elif action == "redeem_invite":
                        res = store.redeem_invite_link(
                            str(data.get("token", "")),
                            _body_player,
                        )
                    elif action == "block_partner":
                        res = store.block_partner(_body_player, str(data.get("partner_id", "")))
                    else:
                        self._send(400, "application/json", json.dumps({"ok": False, "error": f"unknown action: {action}"}).encode("utf-8"))
                        return
                    self._send(200, "application/json", json.dumps({"ok": True, "result": res}).encode("utf-8"))
                except (ValueError, KeyError) as exc:
                    self._send(400, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"ok": False, "error": f"friends-lounge/action: {exc}"}).encode("utf-8"))
                finally:
                    if store is not None:
                        try:
                            store.close()
                        except Exception:
                            pass
                return
            if urllib.parse.urlsplit(self.path).path == "/v1/cereworld/lab/action":
                if length > 1_048_576:
                    self._send(413, "application/json", b'{"ok": false, "error": "payload_too_large"}')
                    return
                raw_in = self.rfile.read(length)
                try:
                    data = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"ok": False, "error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(data, dict):
                    self._send(400, "application/json", b'{"ok": false, "error": "JSON body must be an object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from cereworld_world_lab import WorldLabStore  # type: ignore[import-not-found]
                    world_id = str(data.get("world_id", "founders_campus"))
                    action = str(data.get("action", "snapshot")).strip().lower()
                    store = WorldLabStore()
                    try:
                        if action == "vote_prototype":
                            res = store.vote_prototype(
                                world_id,
                                str(data.get("duel_id", "")),
                                str(data.get("choice", "a")),
                                str(data.get("player_id", "player_1")),
                            )
                        elif action == "submit_proposal":
                            res = store.submit_proposal(
                                world_id,
                                str(data.get("author_id", "player_1")),
                                str(data.get("title", "")),
                                str(data.get("description", "")),
                                str(data.get("category", "feature")),
                            )
                        elif action == "vote_proposal":
                            res = store.vote_proposal(
                                str(data.get("proposal_id", "")),
                                str(data.get("voter_id", "player_1")),
                                str(data.get("direction", "up")),
                            )
                        elif action == "mark_shipped":
                            res = store.mark_proposal_shipped(
                                str(data.get("proposal_id", "")),
                                str(data.get("creator_actor_id", "creator_owner")),
                                str(data.get("ship_notes", "")),
                            )
                        elif action == "conversational_intake":
                            res = store.conversational_intake(
                                world_id,
                                str(data.get("author_id", "player_1")),
                                str(data.get("utterance", "")),
                                data.get("session_id"),
                                bool(data.get("finalize", False)),
                            )
                        elif action == "ad_feedback":
                            res = store.submit_ad_feedback(
                                world_id,
                                str(data.get("creative_id", "")),
                                str(data.get("reviewer_id", "player_1")),
                                str(data.get("thumb", "up")),
                                str(data.get("feedback_text", "")),
                                str(data.get("input_mode", "text")),
                                data.get("paired_creative_id"),
                                bool(data.get("is_synthetic_mel", False)),
                            )
                        elif action == "dual_ad_feedback":
                            res = store.submit_dual_ad_feedback(
                                world_id,
                                str(data.get("reviewer_id", "player_1")),
                                str(data.get("ad_a_id", "")),
                                str(data.get("ad_b_id", "")),
                                thumb_a=data.get("thumb_a"),
                                feedback_a=str(data.get("feedback_a", "")),
                                thumb_b=data.get("thumb_b"),
                                feedback_b=str(data.get("feedback_b", "")),
                                preferred_winner=data.get("preferred_winner"),
                                input_mode=str(data.get("input_mode", "text")),
                                is_synthetic_mel=bool(data.get("is_synthetic_mel", False)),
                            )
                        elif action == "run_mel_focus_group":
                            res = store.run_mel_ad_focus_group(world_id)
                        elif action == "packaging_duel_next":
                            res = store.get_packaging_card_duel(world_id, str(data.get("player_id", "player_1")))
                        elif action == "packaging_duel_vote":
                            res = store.submit_packaging_card_vote(
                                world_id,
                                str(data.get("player_id", "player_1")),
                                data.get("card_a") or {},
                                data.get("card_b") or {},
                                str(data.get("verdict", "a")),
                                str(data.get("feedback_text", "")),
                                str(data.get("input_mode", "text")),
                                str(data.get("suggested_arm_type", "")),
                                str(data.get("suggested_content", "")),
                                str(data.get("style_archetype", "steam_capsule")),
                                bool(data.get("is_synthetic_mel", False)),
                            )
                        elif action == "packaging_suggest_arm":
                            res = store.suggest_packaging_variant(
                                world_id,
                                str(data.get("player_id", "player_1")),
                                str(data.get("arm_type", "title")),
                                str(data.get("content", "")),
                                str(data.get("style_archetype", "steam_capsule")),
                                str(data.get("input_mode", "text")),
                            )
                        elif action == "evaluate_packaging_prizes":
                            res = store.evaluate_packaging_co_creator_prizes(world_id)
                        elif action == "run_mel_packaging_duels":
                            res = store.run_mel_packaging_duels(world_id)
                        elif action == "snapshot":
                            res = store.get_lab_snapshot(world_id)
                        else:
                            self._send(400, "application/json", json.dumps({"ok": False, "error": f"unknown action: {action}"}).encode("utf-8"))
                            return
                        lab = store.get_lab_snapshot(world_id)
                    finally:
                        store.conn.close()
                    self._send(200, "application/json", json.dumps({"ok": True, "result": res, "lab": lab}).encode("utf-8"))
                except (ValueError, KeyError) as exc:
                    self._send(400, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"ok": False, "error": f"lab/action: {exc}"}).encode("utf-8"))
                return

            if urllib.parse.urlsplit(self.path).path == "/v1/cereworld/experiments/thumbnails/event":
                try:
                    if length > 1_048_576:
                        self._send(413, "application/json", json.dumps({"error": "body too large"}).encode("utf-8"))
                        return
                    raw_in = self.rfile.read(length) if length else b"{}"
                    data = json.loads(raw_in.decode("utf-8") or "{}")
                    if not isinstance(data, dict):
                        self._send(400, "application/json", json.dumps({"error": "body must be a JSON object"}).encode("utf-8"))
                        return
                    _ensure_omniworld_path()
                    from cereworld_thumbnail_ab_bandit import ThumbnailBanditStore  # type: ignore[import-not-found]
                    world_id = str(data.get("world_id", "founders_campus"))
                    visitor_id = str(data.get("visitor_id", "visitor_1"))
                    event_type = str(data.get("event_type", "click"))
                    bstore = ThumbnailBanditStore()
                    try:
                        res = bstore.record_packaging_event(world_id, visitor_id, event_type)
                        lb = bstore.get_experiment_leaderboard(world_id)
                    except (ValueError, KeyError) as exc:
                        self._send(400, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                        return
                    finally:
                        bstore.close()
                    self._send(200, "application/json", json.dumps({
                        "ok": True,
                        "event": res,
                        "winning_packaging": lb["winning_packaging"],
                    }).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"experiments/thumbnails/event: {exc}"}).encode("utf-8"))
                return

            _cpath = urllib.parse.urlsplit(self.path).path
            if _cpath == "/v1/cereworld/construct/start" or _cpath.startswith("/v1/cereworld/construct/") or _cpath == "/v1/cereworld/godmode/playtest-gates":
                if length > 4_194_304:
                    self._send(413, "application/json", b'{"error":"payload_too_large"}')
                    return
                raw = self.rfile.read(length)
                try:
                    _ensure_omniworld_path()
                    try:
                        _body = json.loads(raw.decode("utf-8") or "{}")
                        if not isinstance(_body, dict):
                            self._send(400, "application/json", json.dumps({"error": "JSON body must be an object"}).encode("utf-8"))
                            return
                    except (ValueError, UnicodeDecodeError):
                        self._send(400, "application/json", json.dumps({"error": "invalid JSON body"}).encode("utf-8"))
                        return
                    if _cpath == "/v1/cereworld/construct/start":
                        from cereworld_matrix_creator_studio import MatrixCreatorStudioStore  # type: ignore[import-not-found]
                        _res = MatrixCreatorStudioStore().start_session(str(_body.get("owner_id", "cklaus")))
                        self._send(_res.get('status') if isinstance(_res.get('status'), int) else (200 if _res.get('ok', True) else 400), "application/json", json.dumps(_res).encode("utf-8"))
                    elif _cpath == "/v1/cereworld/construct/reply":
                        from cereworld_matrix_creator_studio import MatrixCreatorStudioStore  # type: ignore[import-not-found]
                        _sid = str(_body.get("session_id") or "")
                        _msg = str(_body.get("message") or "")
                        _use_llm = bool(_body.get("use_llm", True))
                        if not _sid:
                            self._send(400, "application/json", json.dumps({"error": "session_id required"}).encode("utf-8"))
                            return
                        _res = MatrixCreatorStudioStore().reply(_sid, _msg, use_llm=_use_llm)
                        self._send(_res.get('status') if isinstance(_res.get('status'), int) else (200 if _res.get('ok', True) else 400), "application/json", json.dumps(_res).encode("utf-8"))
                    elif _cpath == "/v1/cereworld/construct/build":
                        from cereworld_matrix_creator_studio import MatrixCreatorStudioStore  # type: ignore[import-not-found]
                        _sid = str(_body.get("session_id") or "")
                        if not _sid:
                            self._send(400, "application/json", json.dumps({"error": "session_id required"}).encode("utf-8"))
                            return
                        _res = MatrixCreatorStudioStore().confirm_and_build(
                            _sid,
                            overrides=_body.get("overrides") if isinstance(_body.get("overrides"), dict) else None,
                            sync=bool(_body.get("sync", False)),
                        )
                        self._send(_res.get('status') if isinstance(_res.get('status'), int) else (200 if _res.get('ok', True) else 400), "application/json", json.dumps(_res).encode("utf-8"))
                    elif _cpath == "/v1/cereworld/godmode/playtest-gates":
                        from cereworld_matrix_creator_studio import MatrixCreatorStudioStore  # type: ignore[import-not-found]
                        _store = MatrixCreatorStudioStore()
                        _wid = str(_body.get("world_id") or "aethergate_frontier")
                        _op = str(_body.get("op") or "")
                        _mode = str(_body.get("mode") or "rapid")
                        _actor = str(_body.get("actor_id") or "creator_owner")
                        if _op == "run_playtest":
                            _res = _store.run_playtest_gate(_wid, mode=_mode, actor_id=_actor)
                        elif _op == "publish_public":
                            _res = _store.publish_world_public(_wid, actor_id=_actor)
                        elif _op == "unlock_growth_kit":
                            _res = _store.unlock_growth_kit(_wid, actor_id=_actor)
                        else:
                            self._send(400, "application/json", json.dumps({"error": f"unknown playtest-gates op: {_op}"}).encode("utf-8"))
                            return
                        self._send(_res.get('status') if isinstance(_res.get('status'), int) else (200 if _res.get('ok', True) else 400), "application/json", json.dumps(_res).encode("utf-8"))
                    else:
                        self._send(404, "application/json", json.dumps({"error": f"unknown construct path: {_cpath}"}).encode("utf-8"))
                except (PermissionError, ValueError) as exc:
                    _code = 403 if isinstance(exc, PermissionError) else 400
                    self._send(_code, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"construct/playtest-gates: {exc}"}).encode("utf-8"))
                return

            if urllib.parse.urlsplit(self.path).path.startswith("/v1/cereworld/godmode/"):
                if length > 4_194_304:
                    self._send(413, "application/json", b'{"error":"payload_too_large"}')
                    return
                raw_in = self.rfile.read(length)
                try:
                    _body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(_body, dict):
                    self._send(400, "application/json", json.dumps({"error": "JSON body must be an object"}).encode("utf-8"))
                    return
                _gpath = urllib.parse.urlsplit(self.path).path
                _ensure_omniworld_path()
                from cereworld_god_mode_ops import GodModeOpsStore
                _wid = str(_body.get("world_id", "neon_harbor"))
                _actor = str(_body.get("actor_id", "anon"))
                try:
                    if _gpath == "/v1/cereworld/godmode/action":
                        _res = GodModeOpsStore().execute_action(
                            world_id=_wid,
                            actor_id=_actor,
                            action=str(_body.get("action", "chat")),
                            target_player=str(_body.get("target_player", "")),
                            params=_body.get("params", {}),
                            confidence=float(_body.get("confidence", 1.0)),
                        )
                        _code = int(_res.get("status", 200))
                        self._send(_code, "application/json", json.dumps(_res).encode("utf-8"))
                    elif _gpath == "/v1/cereworld/godmode/moderators":
                        _op = _body.get("op", "recruit")
                        if _op == "recruit":
                            _rec = GodModeOpsStore().recruit_moderator(
                                world_id=_wid,
                                actor_id=_actor,
                                target_id=str(_body.get("target_id", "")),
                                role=str(_body.get("role", "moderator")),
                                actor_kind=str(_body.get("actor_kind", "human")),
                                display_name=str(_body.get("display_name", "")),
                            )
                            self._send(200, "application/json", json.dumps(_rec).encode("utf-8"))
                        elif _op == "revoke":
                            _rec = GodModeOpsStore().revoke_moderator(
                                world_id=_wid,
                                actor_id=_actor,
                                target_id=str(_body.get("target_id", "")),
                            )
                            self._send(200, "application/json", json.dumps(_rec).encode("utf-8"))
                        else:
                            self._send(400, "application/json", json.dumps({"error": f"unknown op: {_op}"}).encode("utf-8"))
                    elif _gpath == "/v1/cereworld/godmode/snapshot":
                        _snap = GodModeOpsStore().get_god_mode_snapshot(world_id=_wid, actor_id=_actor)
                        self._send(200, "application/json", json.dumps(_snap).encode("utf-8"))
                    elif _gpath == "/v1/cereworld/godmode/compile-living-world":
                        from cereworld_blockbuster_lore_voice_upgrade import compile_living_world_pipeline  # type: ignore[import-not-found]
                        _res = compile_living_world_pipeline(_wid)
                        self._send(200 if _res.get("ok") else 400, "application/json", json.dumps(_res).encode("utf-8"))
                    else:
                        self._send(404, "application/json", json.dumps({"error": f"unknown godmode path: {_gpath}"}).encode("utf-8"))
                except (PermissionError, ValueError) as exc:
                    _code = 403 if isinstance(exc, PermissionError) else 400
                    self._send(_code, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"godmode: {exc}"}).encode("utf-8"))
                return

            if self.path in (
                "/v1/fusen/decide",
                "/v1/fusen/decide_batch",
                "/v1/fusen/decide_multihead",
                "/v1/fusen/calibrate_rlcd",
                "/v1/fusen/train_rlcd_lora",
            ):
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                path_map = {
                    "/v1/fusen/decide": ("/decide", 30.0),
                    "/v1/fusen/decide_batch": ("/decide_batch", 45.0),
                    "/v1/fusen/decide_multihead": ("/decide_multihead", 30.0),
                    "/v1/fusen/calibrate_rlcd": ("/calibrate_rlcd", 120.0),
                    "/v1/fusen/train_rlcd_lora": ("/train_rlcd_lora", 300.0),
                }
                subpath, timeout_s = path_map[self.path]
                code, res = engine.call_decision_backend(subpath, body, timeout_s=timeout_s)
                if code == 200 and subpath == "/decide":
                    with engine._lock:
                        engine.stats["tier0_fusen_decision"] += 1
                elif code == 200 and subpath == "/decide_batch":
                    with engine._lock:
                        engine.stats["tier0_fusen_decision"] += int(res.get("count", 1))
                elif code == 200 and subpath == "/decide_multihead":
                    with engine._lock:
                        engine.stats["tier0_fusen_decision"] += 4
                self._send(code, "application/json", json.dumps(res).encode("utf-8"), {"X-Fusen-Tier": "tier_0_fusen_decision"})
                return

            if self.path == "/v1/media/relight":
                _MAX_RELIGHT = 8 * 1024 * 1024
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > _MAX_RELIGHT:
                    self._send(400, "application/json", b'{"ok":false,"error":"invalid body size"}')
                    return
                raw_in = self.rfile.read(min(length, _MAX_RELIGHT))
                try:
                    body = json.loads(raw_in.decode("utf-8"))
                except Exception:
                    self._send(400, "application/json", b'{"ok":false,"error":"invalid JSON"}')
                    return
                if not isinstance(body, dict):
                    self._send(400, "application/json", b'{"ok":false,"error":"body must be a JSON object"}')
                    return
                req = urllib.request.Request(
                    "http://127.0.0.1:18508/v1/relight",
                    data=raw_in,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=20) as resp:
                        out_bytes = resp.read()
                        ctype = resp.headers.get("Content-Type", "application/json")
                        self._send(resp.status, ctype, out_bytes)
                except urllib.error.HTTPError as exc:
                    try:
                        out_bytes = exc.read()
                    except Exception:
                        out_bytes = b'{"ok":false,"error":"upstream_error"}'
                    self._send(exc.code, "application/json", out_bytes)
                except (urllib.error.URLError, OSError, Exception):
                    self._send(503, "application/json", b'{"ok":false,"error":"neural_relight_lens_offline"}')
                return

            if self.path == "/v1/media/render":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(body, dict):
                    self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                    return
                mode = str(body.get("mode") or "music_video")
                if mode not in ("music_video", "video", "image"):
                    self._send(400, "application/json", b'{"error":"invalid mode"}')
                    return
                prompt = str(body.get("prompt") or "")
                _ALLOWED_CODECS = {"libx264", "h264_nvenc"}
                _ALLOWED_FMT = {"mp4", "mpg"}
                try:
                    width = int(body.get("width") or 320)
                    height = int(body.get("height") or 180)
                    render_size = int(body.get("render_size") or 64)
                    fps = int(body.get("fps") or 16)
                    duration_s = float(body.get("duration_s") or 2.0)
                    bpm = float(body.get("bpm") or 120.0)
                except (TypeError, ValueError):
                    self._send(400, "application/json", b'{"error":"invalid numeric parameter"}')
                    return
                codec = str(body.get("codec") or "libx264")
                fmt = str(body.get("fmt") or "mp4")
                if codec not in _ALLOWED_CODECS or fmt not in _ALLOWED_FMT:
                    self._send(400, "application/json", b'{"error":"codec or fmt not allowed"}')
                    return

                # Optional cinema/music-video quality params (default 'draft' preserves existing callers/schema)
                quality = str(body.get("quality") or "draft")
                if quality not in ("cinema", "draft"):
                    self._send(400, "application/json", b'{"error":"invalid quality"}')
                    return
                style = str(body.get("style") or "cyberpunk")
                if style not in ("cyberpunk", "solar", "emerald"):
                    self._send(400, "application/json", b'{"error":"invalid style"}')
                    return
                audio_mode = str(body.get("audio_mode") or "synth")
                if audio_mode not in ("synth", "musicgen"):
                    self._send(400, "application/json", b'{"error":"invalid audio_mode"}')
                    return
                use_ast_critic = bool(body.get("use_ast_critic", False))
                raw_title = str(body.get("title") or "omni_cinema")
                safe_title = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_title).strip("_")[:48] or "omni_cinema"

                width = max(64, min(width, 1280))
                height = max(64, min(height, 720))
                render_size = max(32, min(render_size, width, height))
                fps = max(1, min(fps, 30))
                duration_s = max(0.1, min(duration_s, 15.0))
                bpm = max(1.0, min(bpm, 1000.0))

                if mode == "music_video" and quality == "cinema" and fmt == "mp4":
                    try:
                        _omni_dir = str(Path(__file__).resolve().parent.parent / "omniworld")
                        if _omni_dir not in sys.path:
                            sys.path.insert(0, _omni_dir)
                        import cinema_music_video_pipeline as _cmv
                        import torch as _torch
                        out_dir = Path(os.environ.get("FUSEN_MEDIA_DIR", "/var/lib/axon-forge/media"))
                        render_dev = "cuda:0" if _torch.cuda.is_available() else "cpu"
                        result = _cmv.render_cinema_music_video(
                            prompt=prompt or "cyberpunk neon synthwave",
                            title=safe_title,
                            out_dir=out_dir,
                            duration_s=duration_s,
                            fps=fps,
                            width=width - (width % 2),
                            height=height - (height % 2),
                            bpm=bpm,
                            style=style,
                            audio_mode=audio_mode,
                            device=render_dev,
                            codec=codec,
                            use_ast_critic=use_ast_critic,
                            max_iters=2,
                        )
                    except Exception as exc:
                        self._send(500, "application/json", json.dumps({"error": f"cinema render failed: {exc}"}).encode("utf-8"))
                        return
                    media_path = str((result.get("media") or {}).get("path") or "")
                    name = Path(media_path).name if media_path else ""
                    if not name:
                        self._send(500, "application/json", b'{"error":"cinema render returned no path"}')
                        return
                    contact_path = str((result.get("contact_sheet") or {}).get("path") or "")
                    mel_path = str((result.get("mel_spectrogram") or {}).get("path") or "")
                    out: dict = {
                        "path": media_path,
                        "contact_sheet_url": f"/v1/media/files/{Path(contact_path).name}" if contact_path else "",
                        "mel_spectrogram_url": f"/v1/media/files/{Path(mel_path).name}" if mel_path else "",
                        "critic": result.get("critic"),
                        "audio_dsp": result.get("audio_dsp"),
                    }
                else:
                    try:
                        _omni_dir = str(Path(__file__).resolve().parent.parent / "omniworld")
                        if _omni_dir not in sys.path:
                            sys.path.insert(0, _omni_dir)
                        import media_export as _me
                        out_dir = Path(os.environ.get("FUSEN_MEDIA_DIR", "/var/lib/axon-forge/media"))
                        result = _me.render_media(
                            mode=mode,
                            prompt=prompt,
                            out_dir=out_dir,
                            width=width,
                            height=height,
                            render_size=render_size,
                            fps=fps,
                            duration_s=duration_s,
                            bpm=bpm,
                            codec=codec,
                            fmt=fmt,
                        )
                    except Exception as exc:
                        self._send(500, "application/json", json.dumps({"error": f"render failed: {exc}"}).encode("utf-8"))
                        return
                    name = Path(str(result.get("path") or "")).name
                    if not name:
                        self._send(500, "application/json", b'{"error":"render returned no path"}')
                        return
                    out = dict(result)
                out["file_url"] = f"/v1/media/files/{name}"
                out["player_url"] = f"/v1/media/player/{name}"
                self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                return

            if self.path == "/v1/bucket1/proof/verify":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"ok": False, "error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                smt2 = str(body.get("smt2") or "").strip()
                if not smt2:
                    self._send(400, "application/json", json.dumps({"ok": False, "error": "missing smt2 field"}).encode("utf-8"))
                    return
                _b1 = _get_bucket1_oracles()
                if _b1 is None:
                    self._send(503, "application/json", json.dumps({"ok": False, "error": "bucket1_oracles_unavailable"}).encode("utf-8"))
                    return
                cert = _b1.verify_smt2_with_z3_bucket1(
                    smt2,
                    declaration_name=str(body.get("name") or "live_claim"),
                    expected_verdict=body.get("expected_verdict"),
                )
                self._send(200, "application/json", json.dumps(cert).encode("utf-8"))
                return

            if self.path == "/v1/fusen/outcome":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                code, res = engine.handle_fusen_outcome(body)
                self._send(code, "application/json", json.dumps(res).encode("utf-8"), {"X-Fusen-Tier": "tier_0_fusen_decision"})
                return

            if self.path == "/v1/fusen/escalate_agy":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                code, res = engine.handle_escalate_agy(body)
                self._send(code, "application/json", json.dumps(res).encode("utf-8"), {"X-Fusen-Tier": "tier_3_agy_neon"})
                return

            if self.path == "/v1/fusen/mode-recommend":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                res = engine.recommend_micode_mode(body)
                self._send(200 if res.get("ok") else 400, "application/json", json.dumps(res).encode("utf-8"))
                return

            if self.path == "/v1/fusen/fanout":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                code, res = handle_fanout_request(
                    body,
                    gpu0_url=engine.gpu0_url,
                    gpu1_url=engine.loopgate_url,
                    gpu0_token_file=DEFAULT_GPU0_TOKEN_FILE,
                )
                with engine._lock:
                    engine.stats["fanout_runs"] = int(engine.stats.get("fanout_runs", 0)) + 1
                    engine.stats["fanout_total_candidates"] = int(
                        engine.stats.get("fanout_total_candidates", 0)
                    ) + int(res.get("total_candidates") or 0)
                self._send(code, "application/json", json.dumps(res).encode("utf-8"), {"X-Fusen-Tier": "tier_0_fusen_decision"})
                return

            if self.path == "/v1/fusen/cereworld_graft_rank":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                code, res = engine.handle_cereworld_graft_rank(body)
                self._send(code, "application/json", json.dumps(res).encode("utf-8"), {"X-Fusen-Tier": "path_a_cereworld_graft"})
                return

            if self.path in ("/v1/fusen/safety_check", "/v1/fusen/rank_files", "/v1/fusen/triage"):
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if self.path == "/v1/fusen/safety_check":
                    code, res = engine.handle_safety_check(body)
                elif self.path == "/v1/fusen/rank_files":
                    code, res = engine.handle_rank_files(body)
                else:
                    code, res = engine.handle_triage(body)
                self._send(code, "application/json", json.dumps(res).encode("utf-8"), {"X-Fusen-Tier": "tier_0_fusen_decision"})
                return

            model_name, action = parse_gemini_rest_path(self.path)
            if action in ("generateContent", "streamGenerateContent", "countTokens"):
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return

                if action == "countTokens":
                    text_to_count = "".join(str(p.get("text") or "") for c in body.get("contents", []) if isinstance(c, dict) for p in c.get("parts", []) if isinstance(p, dict))
                    tokens = max(1, len(text_to_count) // 4)
                    self._send(200, "application/json", json.dumps({"totalTokens": tokens}).encode("utf-8"), {"X-Fusen-Tier": "tier_0_local"})
                    return

                oai_body = gemini_request_to_openai(body, model_name or "")
                oai_body["stream"] = False

                code, ctype, raw_out, extra = engine.handle_inference("openai", oai_body, in_hdrs, stream_writer=None)
                
                if code != 200:
                    self._send(code, "application/json", raw_out, extra)
                    return

                try:
                    oai_obj = json.loads(raw_out.decode("utf-8"))
                    gem_obj = openai_response_to_gemini(oai_obj, model_name or "")
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"translation error: {exc}"}).encode("utf-8"))
                    return

                if action == "streamGenerateContent":
                    if "alt=sse" in self.path:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        self.wfile.write(f"data: {json.dumps(gem_obj)}\n\n".encode("utf-8"))
                        return
                    else:
                        self._send(200, "application/json", json.dumps([gem_obj]).encode("utf-8"), {"X-Fusen-Tier": "tier_0_local"} | (extra or {}))
                        return
                else:
                    self._send(200, "application/json", json.dumps(gem_obj).encode("utf-8"), {"X-Fusen-Tier": "tier_0_local"} | (extra or {}))
                    return

            if self.path.startswith("/v1/messages"):
                shape = "anthropic"
            elif self.path.startswith("/v1/chat/completions"):
                shape = "openai"
            elif self.path in ("/v1/engagement/event", "/v1/engagement/streak/claim", "/v1/engagement/daily/claim", "/v1/engagement/friends"):
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    _ensure_omniworld_path()
                    from cereworld_engagement_engine import EngagementEngineStore  # type: ignore[import-not-found]
                    eng = EngagementEngineStore()
                    if self.path == "/v1/engagement/event":
                        res = eng.record_event(
                            user_id=str(body.get("user_id") or "cklaus"),
                            event=str(body.get("event") or ""),
                            world_id=str(body.get("world_id") or "aethergate_frontier"),
                            party_bonus=bool(body.get("party_bonus", False)),
                        )
                    elif self.path == "/v1/engagement/streak/claim":
                        res = eng.claim_daily_streak(str(body.get("user_id") or "cklaus"))
                    elif self.path == "/v1/engagement/daily/claim":
                        res = eng.claim_daily_quest(str(body.get("user_id") or "cklaus"), str(body.get("quest_id") or ""))
                    else:
                        act = str(body.get("action") or "add").lower()
                        if act == "remove":
                            res = eng.remove_friend(str(body.get("user_id") or "cklaus"), str(body.get("friend_id") or ""))
                        else:
                            res = eng.add_friend(str(body.get("user_id") or "cklaus"), str(body.get("friend_id") or ""))
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"engagement: {exc}"}).encode("utf-8"))
                return
            elif self.path.startswith("/v1/worlds/") and ("/community/" in self.path and self.path.endswith("/like")):
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    parts = [p for p in self.path.split("/") if p]
                    if len(parts) != 6 or parts[0] != "v1" or parts[1] != "worlds" or parts[3] != "community":
                        self._send(400, "application/json", json.dumps({"error": "invalid community like path"}).encode("utf-8"))
                        return
                    _ensure_omniworld_path()
                    from cereworld_engagement_engine import EngagementEngineStore  # type: ignore[import-not-found]
                    res = EngagementEngineStore().like_community_item(parts[2], parts[4], str(body.get("voter_id") or "cklaus"))
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except KeyError as exc:
                    self._send(404, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"community/like: {exc}"}).encode("utf-8"))
                return
            elif self.path.startswith("/v1/worlds/") and (self.path.endswith("/community") or self.path.endswith("/leaderboard") or self.path.endswith("/events")):
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    parts = [p for p in self.path.split("/") if p]
                    if len(parts) != 4 or parts[0] != "v1" or parts[1] != "worlds":
                        self._send(400, "application/json", json.dumps({"error": "invalid engagement world path"}).encode("utf-8"))
                        return
                    _ensure_omniworld_path()
                    from cereworld_engagement_engine import EngagementEngineStore  # type: ignore[import-not-found]
                    eng = EngagementEngineStore()
                    if parts[3] == "community":
                        item = eng.post_community_item(
                            world_id=parts[2],
                            author_id=str(body.get("author_id") or "cklaus"),
                            kind=str(body.get("kind") or "blueprint"),
                            title=str(body.get("title") or ""),
                            image_url=str(body.get("image_url") or ""),
                            blueprint_entities=body.get("blueprint_entities") if isinstance(body.get("blueprint_entities"), list) else [],
                            description=str(body.get("description") or ""),
                        )
                        res = {"ok": True, "item": item}
                    elif parts[3] == "leaderboard":
                        res = eng.record_score(parts[2], str(body.get("board") or "architect_score"), str(body.get("user_id") or "cklaus"), float(body.get("score") or 0))
                    else:
                        ev = eng.schedule_event(
                            world_id=parts[2],
                            actor_id=str(body.get("actor_id") or "cklaus"),
                            title=str(body.get("title") or ""),
                            description=str(body.get("description") or ""),
                            bonus_label=str(body.get("bonus_label") or "Live Event"),
                            hours_duration=int(body.get("hours_duration") or 48),
                        )
                        res = {"ok": True, "event": ev}
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"worlds/engagement: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/worlds/create":
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    _ensure_omniworld_path()
                    from cereworld_world_lobby_and_tenants import WorldTenantStore  # type: ignore[import-not-found]
                    prof = WorldTenantStore().create_tenant_world(
                        world_id=str(body.get("world_id") or ""),
                        title=str(body.get("title") or ""),
                        owner_id=str(body.get("owner_id") or "cklaus"),
                        gameplay_type=str(body.get("gameplay_type") or "Open-World Sandbox"),
                        description=str(body.get("description") or ""),
                        template_world_id=str(body.get("template_world_id") or "aethergate_frontier"),
                        visibility=str(body.get("visibility") or "public"),
                        accent=str(body.get("accent") or ""),
                    )
                    self._send(200, "application/json", json.dumps({"ok": True, "profile": prof}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"worlds/create: {exc}"}).encode("utf-8"))
                return
            elif self.path.startswith("/v1/worlds/") and self.path.endswith("/members/role"):
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    parts = [p for p in self.path.split("/") if p]
                    if len(parts) != 5 or parts[0] != "v1" or parts[1] != "worlds":
                        self._send(400, "application/json", json.dumps({"error": "invalid role path"}).encode("utf-8"))
                        return
                    _ensure_omniworld_path()
                    from cereworld_world_lobby_and_tenants import WorldTenantStore  # type: ignore[import-not-found]
                    member = WorldTenantStore().set_member_role(
                        world_id=parts[2],
                        actor_id=str(body.get("actor_id") or ""),
                        target_user_id=str(body.get("target_user_id") or ""),
                        new_role=str(body.get("role") or ""),
                    )
                    self._send(200, "application/json", json.dumps({"ok": True, "member": member}).encode("utf-8"))
                except PermissionError as exc:
                    self._send(403, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"worlds/role: {exc}"}).encode("utf-8"))
                return
            elif self.path.startswith("/v1/worlds/") and self.path.endswith("/transfer-owner"):
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    parts = [p for p in self.path.split("/") if p]
                    if len(parts) != 4 or parts[0] != "v1" or parts[1] != "worlds":
                        self._send(400, "application/json", json.dumps({"error": "invalid transfer path"}).encode("utf-8"))
                        return
                    _ensure_omniworld_path()
                    from cereworld_world_lobby_and_tenants import WorldTenantStore  # type: ignore[import-not-found]
                    res = WorldTenantStore().transfer_ownership(
                        world_id=parts[2],
                        actor_id=str(body.get("actor_id") or ""),
                        new_owner_id=str(body.get("new_owner_id") or ""),
                    )
                    self._send(200, "application/json", json.dumps({"ok": True, **res}).encode("utf-8"))
                except PermissionError as exc:
                    self._send(403, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"worlds/transfer: {exc}"}).encode("utf-8"))
                return
            elif self.path.startswith("/v1/worlds/") and self.path.endswith("/invites/accept"):
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    parts = [p for p in self.path.split("/") if p]
                    if len(parts) != 5 or parts[0] != "v1" or parts[1] != "worlds":
                        self._send(400, "application/json", json.dumps({"error": "invalid invite accept path"}).encode("utf-8"))
                        return
                    _ensure_omniworld_path()
                    from cereworld_world_lobby_and_tenants import WorldTenantStore  # type: ignore[import-not-found]
                    res = WorldTenantStore().accept_invite(
                        world_id=parts[2],
                        token=str(body.get("token") or ""),
                        user_id=str(body.get("user_id") or ""),
                        display_name=str(body.get("display_name") or ""),
                    )
                    self._send(200, "application/json", json.dumps({"ok": True, **res}).encode("utf-8"))
                except KeyError as exc:
                    self._send(404, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"worlds/invites/accept: {exc}"}).encode("utf-8"))
                return
            elif self.path.startswith("/v1/worlds/") and self.path.endswith("/invites"):
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    parts = [p for p in self.path.split("/") if p]
                    if len(parts) != 4 or parts[0] != "v1" or parts[1] != "worlds":
                        self._send(400, "application/json", json.dumps({"error": "invalid invite path"}).encode("utf-8"))
                        return
                    _ensure_omniworld_path()
                    from cereworld_world_lobby_and_tenants import WorldTenantStore  # type: ignore[import-not-found]
                    inv = WorldTenantStore().create_invite(
                        world_id=parts[2],
                        actor_id=str(body.get("actor_id") or ""),
                        role=str(body.get("role") or "member"),
                        max_uses=int(body.get("max_uses") or 5),
                        expires_hours=int(body.get("expires_hours") or 168),
                    )
                    self._send(200, "application/json", json.dumps({"ok": True, "invite": inv}).encode("utf-8"))
                except PermissionError as exc:
                    self._send(403, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"worlds/invites: {exc}"}).encode("utf-8"))
                return
            elif self.path.startswith("/v1/worlds/") and self.path.endswith("/presence"):
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    parts = [p for p in self.path.split("/") if p]
                    if len(parts) != 4 or parts[0] != "v1" or parts[1] != "worlds":
                        self._send(400, "application/json", json.dumps({"error": "invalid presence path"}).encode("utf-8"))
                        return
                    _ensure_omniworld_path()
                    from cereworld_world_lobby_and_tenants import WorldTenantStore  # type: ignore[import-not-found]
                    raw_pos = body.get("pos")
                    pos_t = (float(raw_pos[0]), float(raw_pos[1]), float(raw_pos[2])) if isinstance(raw_pos, list) and len(raw_pos) == 3 else None
                    pres = WorldTenantStore().record_presence(
                        world_id=parts[2],
                        user_id=str(body.get("user_id") or "cklaus"),
                        shard_id=str(body.get("shard_id") or "shard_1"),
                        pos=pos_t,
                    )
                    self._send(200, "application/json", json.dumps({"ok": True, "presence": pres}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"worlds/presence: {exc}"}).encode("utf-8"))
                return
            elif self.path.startswith("/v1/worlds/") and (self.path.endswith("/moderate/mute") or self.path.endswith("/moderate/kick")):
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    parts = [p for p in self.path.split("/") if p]
                    if len(parts) != 5 or parts[0] != "v1" or parts[1] != "worlds":
                        self._send(400, "application/json", json.dumps({"error": "invalid moderation path"}).encode("utf-8"))
                        return
                    _ensure_omniworld_path()
                    from cereworld_world_lobby_and_tenants import WorldTenantStore  # type: ignore[import-not-found]
                    store = WorldTenantStore()
                    if parts[4] == "mute":
                        res = store.mute_player(
                            world_id=parts[2],
                            actor_id=str(body.get("actor_id") or ""),
                            target_user_id=str(body.get("target_user_id") or ""),
                            minutes=int(body.get("minutes") or 15),
                            reason=str(body.get("reason") or ""),
                            unmute=bool(body.get("unmute", False)),
                        )
                    else:
                        res = store.kick_player(
                            world_id=parts[2],
                            actor_id=str(body.get("actor_id") or ""),
                            target_user_id=str(body.get("target_user_id") or ""),
                            reason=str(body.get("reason") or ""),
                        )
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except PermissionError as exc:
                    self._send(403, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"worlds/moderate: {exc}"}).encode("utf-8"))
                return
            elif self.path.startswith("/v1/worlds/") and self.path.endswith("/chat"):
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    parts = [p for p in self.path.split("/") if p]
                    if len(parts) != 4 or parts[0] != "v1" or parts[1] != "worlds":
                        self._send(400, "application/json", json.dumps({"error": "invalid chat path"}).encode("utf-8"))
                        return
                    _ensure_omniworld_path()
                    from cereworld_world_lobby_and_tenants import WorldTenantStore  # type: ignore[import-not-found]
                    rp = body.get("pos") or [0.0, 0.0, 0.0]
                    pos_t = (float(rp[0]), float(rp[1]), float(rp[2])) if isinstance(rp, list) and len(rp) == 3 else (0.0, 0.0, 0.0)
                    res = WorldTenantStore().post_chat_message(
                        world_id=parts[2],
                        sender_id=str(body.get("sender_id") or "cklaus"),
                        text=str(body.get("text") or ""),
                        channel=str(body.get("channel") or "local"),
                        pos=pos_t,
                        target_user=str(body.get("target_user") or ""),
                        shard_id=str(body.get("shard_id") or "shard_1"),
                    )
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except PermissionError as exc:
                    self._send(403, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"worlds/chat: {exc}"}).encode("utf-8"))
                return
            elif self.path.startswith("/v1/worlds/") and ("/huddle/join" in self.path or "/huddle/leave" in self.path or "/huddle/signal" in self.path):
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    parts = [p for p in self.path.split("/") if p]
                    if len(parts) != 5 or parts[0] != "v1" or parts[1] != "worlds" or parts[3] != "huddle":
                        self._send(400, "application/json", json.dumps({"error": "invalid huddle path"}).encode("utf-8"))
                        return
                    _ensure_omniworld_path()
                    from cereworld_world_lobby_and_tenants import WorldTenantStore  # type: ignore[import-not-found]
                    store = WorldTenantStore()
                    if parts[4] == "join":
                        res = store.huddle_join(
                            world_id=parts[2],
                            user_id=str(body.get("user_id") or "cklaus"),
                            audio=bool(body.get("audio", True)),
                            video=bool(body.get("video", True)),
                            screen=bool(body.get("screen", False)),
                        )
                    elif parts[4] == "leave":
                        res = store.huddle_leave(parts[2], str(body.get("user_id") or "cklaus"))
                    else:
                        res = store.huddle_signal(
                            world_id=parts[2],
                            from_user=str(body.get("from_user") or "cklaus"),
                            to_user=str(body.get("to_user") or ""),
                            kind=str(body.get("kind") or "ice"),
                            payload=dict(body.get("payload") or {}),
                        )
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except PermissionError as exc:
                    self._send(403, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"worlds/huddle: {exc}"}).encode("utf-8"))
                return
            elif self.path.startswith("/v1/worlds/") and self.path.endswith("/favorite"):
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    parts = [p for p in self.path.split("/") if p]
                    if len(parts) != 4 or parts[0] != "v1" or parts[1] != "worlds":
                        self._send(400, "application/json", json.dumps({"error": "invalid favorite path"}).encode("utf-8"))
                        return
                    _ensure_omniworld_path()
                    from cereworld_world_lobby_and_tenants import WorldTenantStore  # type: ignore[import-not-found]
                    res = WorldTenantStore().toggle_favorite(
                        world_id=parts[2],
                        user_id=str(body.get("user_id") or "anon"),
                    )
                    self._send(200, "application/json", json.dumps({"ok": True, **res}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"worlds/favorite: {exc}"}).encode("utf-8"))
                return
            elif self.path.startswith("/v1/worlds/") and self.path.endswith("/shards"):
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    parts = [p for p in self.path.split("/") if p]
                    if len(parts) != 4 or parts[0] != "v1" or parts[1] != "worlds":
                        self._send(400, "application/json", json.dumps({"error": "invalid shards path"}).encode("utf-8"))
                        return
                    _ensure_omniworld_path()
                    from cereworld_world_lobby_and_tenants import WorldTenantStore  # type: ignore[import-not-found]
                    shard = WorldTenantStore().create_shard(
                        world_id=parts[2],
                        creator_id=str(body.get("creator_id") or "cklaus"),
                        label=str(body.get("label") or "Private VIP Shard"),
                        visibility=str(body.get("visibility") or "invite_only"),
                        capacity=int(body.get("capacity") or 16),
                    )
                    self._send(200, "application/json", json.dumps({"ok": True, "shard": shard}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"worlds/shards: {exc}"}).encode("utf-8"))
                return
            elif self.path.startswith("/v1/worlds/") and self.path.endswith("/fork"):
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    parts = [p for p in self.path.split("/") if p]
                    if len(parts) != 4 or parts[0] != "v1" or parts[1] != "worlds":
                        self._send(400, "application/json", json.dumps({"error": "invalid fork path"}).encode("utf-8"))
                        return
                    _ensure_omniworld_path()
                    from cereworld_world_lobby_and_tenants import WorldTenantStore  # type: ignore[import-not-found]
                    prof = WorldTenantStore().fork_world(
                        source_world_id=parts[2],
                        new_world_id=str(body.get("new_world_id") or ""),
                        new_title=str(body.get("new_title") or ""),
                        new_owner_id=str(body.get("new_owner_id") or "alex_explorer"),
                        visibility=str(body.get("visibility") or "public"),
                    )
                    self._send(200, "application/json", json.dumps({"ok": True, "profile": prof}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"worlds/fork: {exc}"}).encode("utf-8"))
                return
            elif self.path.startswith("/v1/worlds/") and self.path.endswith("/playtime"):
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    parts = [p for p in self.path.split("/") if p]
                    if len(parts) != 4 or parts[0] != "v1" or parts[1] != "worlds":
                        self._send(400, "application/json", json.dumps({"error": "invalid playtime path"}).encode("utf-8"))
                        return
                    _ensure_omniworld_path()
                    from cereworld_world_lobby_and_tenants import WorldTenantStore  # type: ignore[import-not-found]
                    res = WorldTenantStore().record_playtime(
                        world_id=parts[2],
                        user_id=str(body.get("user_id") or "anon"),
                        minutes=float(body.get("minutes") or 1.0),
                    )
                    self._send(200, "application/json", json.dumps({"ok": True, **res}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"worlds/playtime: {exc}"}).encode("utf-8"))
                return
            elif self.path.startswith("/v1/worlds/") and "/reviews/" in self.path and self.path.endswith("/vote"):
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    parts = [p for p in self.path.split("/") if p]
                    if len(parts) != 6 or parts[0] != "v1" or parts[1] != "worlds" or parts[3] != "reviews":
                        self._send(400, "application/json", json.dumps({"error": "invalid vote path"}).encode("utf-8"))
                        return
                    _ensure_omniworld_path()
                    from cereworld_world_lobby_and_tenants import WorldTenantStore  # type: ignore[import-not-found]
                    rev = WorldTenantStore().vote_review(
                        world_id=parts[2],
                        review_id=parts[4],
                        voter_id=str(body.get("voter_id") or "voter_1"),
                        helpful=bool(body.get("helpful", True)),
                    )
                    self._send(200, "application/json", json.dumps({"ok": True, "review": rev}).encode("utf-8"))
                except KeyError as exc:
                    self._send(404, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"worlds/reviews/vote: {exc}"}).encode("utf-8"))
                return
            elif self.path.startswith("/v1/worlds/") and self.path.endswith("/reviews"):
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    parts = [p for p in self.path.split("/") if p]
                    if len(parts) != 4 or parts[0] != "v1" or parts[1] != "worlds":
                        self._send(400, "application/json", json.dumps({"error": "invalid reviews path"}).encode("utf-8"))
                        return
                    _ensure_omniworld_path()
                    from cereworld_world_lobby_and_tenants import WorldTenantStore  # type: ignore[import-not-found]
                    rev = WorldTenantStore().submit_review(
                        world_id=parts[2],
                        author_id=str(body.get("author_id") or "guest"),
                        recommended=bool(body.get("recommended", True)),
                        body=str(body.get("body") or ""),
                        author_name=str(body.get("author_name") or ""),
                    )
                    self._send(200, "application/json", json.dumps({"ok": True, "review": rev}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"worlds/reviews: {exc}"}).encode("utf-8"))
                return
            elif self.path.startswith("/v1/worlds/") and any(
                self.path.split("?", 1)[0].endswith(s)
                for s in ("/saves", "/ghosts", "/party", "/photos")
            ):
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    import urllib.parse as _up
                    _ensure_omniworld_path()
                    from cereworld_aaa_gameplay_systems import handle_aaa_world_post  # type: ignore[import-not-found]
                    sp = _up.urlsplit(self.path)
                    parts = [p for p in sp.path.split("/") if p]
                    if len(parts) != 4 or parts[1] != "worlds":
                        self._send(400, "application/json", json.dumps({"error": "invalid aaa path"}).encode("utf-8"))
                        return
                    wid = parts[2]
                    resource = parts[3]
                    out = handle_aaa_world_post(wid, resource, body)
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"aaa_world/post: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/worlds/experiments/exposure":
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    _omni_dir = str(Path(__file__).resolve().parent.parent / "omniworld")
                    if _omni_dir not in sys.path:
                        sys.path.insert(0, _omni_dir)
                    from cereworld_worldpack_config import WorldPackStore  # type: ignore[import-not-found]
                    store = WorldPackStore()
                    rec = store.record_exposure(
                        world_id=str(body.get("world_id") or "aethergate_frontier"),
                        player_id=str(body.get("player_id") or "anon"),
                        assignments=dict(body.get("assignments") or {}),
                        event=str(body.get("event") or "load"),
                        metric=dict(body.get("metric") or {}),
                    )
                    self._send(200, "application/json", json.dumps({"ok": True, "record": rec}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"worlds/exposure: {exc}"}).encode("utf-8"))
                return
            elif self.path.startswith("/v1/worlds/") and self.path.endswith("/config"):
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    parts = [p for p in self.path.split("/") if p]
                    if len(parts) != 4 or parts[0] != "v1" or parts[1] != "worlds" or parts[3] != "config":
                        self._send(400, "application/json", json.dumps({"error": "invalid worldpack save path"}).encode("utf-8"))
                        return
                    wid = parts[2]
                    _omni_dir = str(Path(__file__).resolve().parent.parent / "omniworld")
                    if _omni_dir not in sys.path:
                        sys.path.insert(0, _omni_dir)
                    from cereworld_worldpack_config import WorldPackStore  # type: ignore[import-not-found]
                    store = WorldPackStore()
                    saved = store.save_worldpack(wid, body)
                    self._send(200, "application/json", json.dumps({"ok": True, "worldpack": saved}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"worlds/save: {exc}"}).encode("utf-8"))
                return
            elif self.path.startswith("/v1/worlds/") and any(self.path.split("?", 1)[0].endswith(s) for s in ("/catalog-policy", "/custom-items", "/validate-item")):
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    parts = [p for p in self.path.split("?", 1)[0].split("/") if p]
                    if len(parts) != 4 or parts[1] != "worlds":
                        self._send(400, "application/json", json.dumps({"error": "invalid catalog path"}).encode("utf-8"))
                        return
                    wid, action = parts[2], parts[3]
                    _ensure_omniworld_path()
                    from cereworld_theme_catalog import get_theme_catalog_store  # type: ignore[import-not-found]
                    from cereworld_world_lobby_and_tenants import WorldTenantStore  # type: ignore[import-not-found]
                    cstore = get_theme_catalog_store()
                    if action == "validate-item":
                        out = cstore.validate_item_for_world(wid, str(body.get("item_id") or ""))
                        self._send(int(out.get("status", 200)), "application/json", json.dumps(out).encode("utf-8"))
                        return
                    actor_user = str(body.get("user") or body.get("actor_id") or "cklaus").strip().lstrip("@")
                    perms = WorldTenantStore().get_viewer_permissions(wid, actor_user)
                    actor_role = str(perms.get("role") or "member")
                    if action == "catalog-policy":
                        out = cstore.update_world_policy(wid, body, actor_role=actor_role)
                    else:
                        out = cstore.create_custom_item(wid, body, actor_id=f"@{actor_user}", actor_role=actor_role)
                    self._send(int(out.get("status", 200)), "application/json", json.dumps(out).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"catalog/post: {exc}"}).encode("utf-8"))
                return
            elif self.path.startswith("/v1/worlds/") and any(
                self.path.split("?", 1)[0].endswith(s)
                for s in (
                    "/progression",
                    "/progression/grant-xp",
                    "/progression/unlock-skill",
                    "/progression/elo-match",
                    "/progression/prestige",
                    "/npcs",
                    "/npcs/delete",
                    "/studio-config",
                    "/studio-config/test-lootbox",
                )
            ):
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    parts = [p for p in self.path.split("?", 1)[0].split("/") if p]
                    if len(parts) not in (4, 5) or parts[1] != "worlds":
                        self._send(400, "application/json", json.dumps({"error": "invalid world systems path"}).encode("utf-8"))
                        return
                    wid = parts[2]
                    sub = "/".join(parts[3:])
                    _ensure_omniworld_path()
                    from cereworld_world_lobby_and_tenants import WorldTenantStore  # type: ignore[import-not-found]
                    actor_user = str(body.get("user") or body.get("player_id") or body.get("actor_id") or "cklaus").strip().lstrip("@") or "cklaus"
                    if sub.startswith("progression"):
                        from cereworld_progression_engine import get_progression_store  # type: ignore[import-not-found]
                        pstore = get_progression_store()
                        if sub == "progression":
                            perms = WorldTenantStore().get_viewer_permissions(wid, actor_user)
                            out = pstore.update_world_config(wid, body, actor_role=str(perms.get("role") or "member"), actor_id=f"@{actor_user}")
                        elif sub == "progression/grant-xp":
                            out = pstore.grant_xp(wid, actor_user, int(body.get("amount", 500)), source=str(body.get("source") or "combat"))
                        elif sub == "progression/unlock-skill":
                            out = pstore.unlock_skill(wid, actor_user, str(body.get("branch") or ""), str(body.get("skill_id") or ""))
                        elif sub == "progression/elo-match":
                            out = pstore.record_elo_match(wid, actor_user, int(body.get("opponent_elo", 1200)), bool(body.get("won", True)))
                        elif sub == "progression/prestige":
                            out = pstore.trigger_prestige(wid, actor_user)
                        else:
                            out = {"ok": False, "status": 404, "error": "unknown_progression_action"}
                    else:
                        from cereworld_npc_cast_and_forge import get_npc_cast_store  # type: ignore[import-not-found]
                        nstore = get_npc_cast_store()
                        perms = WorldTenantStore().get_viewer_permissions(wid, actor_user)
                        actor_role = str(perms.get("role") or "member")
                        if sub.startswith("studio-config"):
                            if not perms.get("can_edit") or actor_role not in ("owner", "admin", "contributor"):
                                out = {"ok": False, "status": 403, "error": "forbidden"}
                            else:
                                from cereworld_world_studio_config import get_world_studio_config_store  # type: ignore[import-not-found]
                                scstore = get_world_studio_config_store()
                                if sub == "studio-config":
                                    out = scstore.update_config(wid, body, reset_defaults=bool(body.get("reset_defaults")))
                                elif sub == "studio-config/test-lootbox":
                                    rolls = max(1, min(int(body.get("rolls", 10)), 1000))
                                    out = scstore.simulate_lootbox_roll(wid, str(body.get("box_id") or ""), rolls=rolls, seed=body.get("seed"))
                                else:
                                    out = {"ok": False, "status": 404, "error": "unknown_studio_config_action"}
                        elif sub == "npcs":
                            out = nstore.create_custom_npc(wid, body, actor_id=f"@{actor_user}", actor_role=actor_role)
                        elif sub == "npcs/delete":
                            out = nstore.delete_custom_npc(wid, str(body.get("npc_id") or ""), actor_role=actor_role)
                        else:
                            out = {"ok": False, "status": 404, "error": "unknown_npc_action"}
                    self._send(int(out.get("status", 200)), "application/json", json.dumps(out).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"world_systems/post: {exc}"}).encode("utf-8"))
                return
            elif self.path.startswith("/v1/auth/") or (
                self.path.startswith("/v1/worlds/")
                and any(
                    self.path.split("?", 1)[0].endswith(s)
                    for s in (
                        "/sync/state",
                        "/rules",
                        "/rules/delete",
                        "/rules/evaluate",
                        "/scene/objects",
                        "/rules/state-machine",
                        "/snapshots/rollback",
                    )
                )
            ):
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    p0 = self.path.split("?", 1)[0]
                    parts = [p for p in p0.split("/") if p]
                    _ensure_omniworld_path()
                    if p0.startswith("/v1/auth/"):
                        from cereworld_realtime_sync import get_session_store  # type: ignore[import-not-found]
                        ss = get_session_store()
                        tok = str(body.get("token") or self.headers.get("X-Cere-Token") or "")
                        if p0 == "/v1/auth/session":
                            out = ss.create_session(
                                str(body.get("handle") or ""),
                                display_name=str(body.get("display_name") or ""),
                                prefs=body.get("preferences") if isinstance(body.get("preferences"), dict) else None,
                            )
                        elif p0 == "/v1/auth/preferences":
                            out = ss.update_preferences(tok, body.get("preferences") if isinstance(body.get("preferences"), dict) else body)
                        elif p0 == "/v1/auth/logout":
                            out = ss.logout(tok)
                        else:
                            out = {"ok": False, "status": 404, "error": "unknown_auth_endpoint"}
                        self._send(int(out.get("status", 200)), "application/json", json.dumps(out).encode("utf-8"))
                        return
                    wid = parts[2]
                    sub = "/".join(parts[3:])
                    if sub == "sync/state":
                        from cereworld_realtime_sync import get_realtime_sync_hub  # type: ignore[import-not-found]

                        def _sync_float(value: Any) -> float:
                            try:
                                parsed = float(value)
                            except (TypeError, ValueError):
                                return 0.0
                            return parsed if math.isfinite(parsed) else 0.0

                        pose = dict(body)
                        pose.pop("teleport_token", None)
                        raw_speed = max(0.0, _sync_float(pose.get("speed")))
                        pose["speed"] = raw_speed
                        pose["x"] = max(-300.0, min(300.0, _sync_float(pose.get("x"))))
                        pose["y"] = max(-50.0, min(200.0, _sync_float(pose.get("y"))))
                        pose["z"] = max(-300.0, min(300.0, _sync_float(pose.get("z"))))
                        out = get_realtime_sync_hub().upsert_state(
                            wid,
                            str(body.get("shard") or "shard_1"),
                            str(body.get("player_id") or body.get("user") or "guest"),
                            pose,
                            max_speed=45.0,
                            allow_teleport=False,
                        )
                    else:
                        from cereworld_creator_rules_engine import get_creator_rules_store  # type: ignore[import-not-found]
                        rstore = get_creator_rules_store()
                        if sub == "rules/evaluate":
                            out = rstore.evaluate_event(wid, str(body.get("trigger") or ""), body.get("payload") if isinstance(body.get("payload"), dict) else body)
                        else:
                            from cereworld_world_lobby_and_tenants import WorldTenantStore  # type: ignore[import-not-found]
                            actor_user = str(body.get("user") or body.get("actor_id") or "cklaus").strip().lstrip("@") or "cklaus"
                            perms = WorldTenantStore().get_viewer_permissions(wid, actor_user)
                            actor_role = str(perms.get("role") or "member")
                            if sub == "rules":
                                out = rstore.create_rule(wid, body, actor_id=f"@{actor_user}", actor_role=actor_role)
                            elif sub == "rules/delete":
                                out = rstore.delete_rule(wid, str(body.get("rule_id") or ""), actor_role=actor_role)
                            elif sub in ("scene/objects", "rules/state-machine", "snapshots/rollback"):
                                if actor_role not in ("owner", "admin", "contributor"):
                                    out = {"ok": False, "status": 403, "error": "studio_rbac_forbidden"}
                                else:
                                    import re as _re, uuid as _uuid
                                    from cereworld_aaa_youtube_study_library import assert_safe_target  # type: ignore[import-not-found]
                                    safe_wid = _re.sub(r"[^a-zA-Z0-9_-]", "", wid) or "aethergate_frontier"
                                    sdir = Path("/var/lib/axon-forge/studio_state")
                                    assert_safe_target(sdir)
                                    sdir.mkdir(parents=True, exist_ok=True)
                                    sfile = sdir / f"{safe_wid}_{sub.replace('/', '_')}.json"
                                    cur = json.loads(sfile.read_text(encoding="utf-8")) if sfile.is_file() else {"items": []}
                                    items = list(cur.get("items") or [])
                                    op = str(body.get("op") or "upsert").strip().lower()
                                    out = None
                                    if sub == "scene/objects" and op == "delete":
                                        oid = str(body.get("object_id") or "")
                                        items = [it for it in items if str(it.get("object_id")) != oid]
                                        cur["items"] = items
                                    elif sub == "snapshots/rollback" and body.get("snapshot_id"):
                                        sid = str(body.get("snapshot_id"))
                                        matched = next((it for it in items if str(it.get("snapshot_id")) == sid), None)
                                        if not matched:
                                            out = {"ok": False, "status": 404, "error": "snapshot_not_found"}
                                        else:
                                            cur["active_snapshot_id"] = sid
                                            sfile.write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")
                                            out = {"ok": True, "status": 200, "world_id": safe_wid, "rolled_back_to": sid, "snapshot": matched}
                                    else:
                                        entry = dict(body)
                                        entry.setdefault("id", f"{sub.split('/')[-1]}_{_uuid.uuid4().hex[:8]}")
                                        if sub == "scene/objects":
                                            entry.setdefault("object_id", entry["id"])
                                        elif sub == "snapshots/rollback":
                                            entry.setdefault("snapshot_id", entry["id"])
                                        entry["updated_by"] = f"@{actor_user}"
                                        items.append(entry)
                                        cur["items"] = items[-100:]
                                    if out is None:
                                        sfile.write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")
                                        out = {"ok": True, "status": 200, "world_id": safe_wid, "resource": sub, "count": len(cur.get("items") or [])}
                            else:
                                out = {"ok": False, "status": 404, "error": "unknown_rules_endpoint"}
                    self._send(int(out.get("status", 200)), "application/json", json.dumps(out).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"sync_auth_rules/post: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/omniworld/imagine":
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    state = _get_omniworld_state()
                    from cereworld_unified_engine import (  # type: ignore[import-not-found]
                        imagine_simulate_repair,
                    )
                    skills = body.get("skills") or []
                    if not skills:
                        prompt = str(body.get("prompt") or "").lower()
                        if "bpm" in prompt:
                            skills = [{"skill": "orbit_beat_drop", "args": {"bpm": 120, "intensity": 0.5}}]
                        elif "rain" in prompt:
                            skills = [{"skill": "set_physics_env", "args": {"gravity": 9.81, "wind": 0.1, "friction": 0.05}}]
                        elif "spawn" in prompt:
                            skills = [{"skill": "spawn_entity", "args": {"prim_id": "entity_1", "pos": [0, 0, 0], "scale": [1, 1, 1], "color": "blue", "mass": 1.0}}]
                        elif "gravity" in prompt:
                            skills = [{"skill": "set_physics_env", "args": {"gravity": 9.81, "wind": 0.0, "friction": 0.0}}]
                        elif "economy" in prompt or "resource" in prompt:
                            skills = [{"skill": "rebalance_economy", "args": {"resource": "general", "delta": 0.0}}]
                        else:
                            skills = [{"skill": "conservation_check"}]
                    with _omniworld_lock:
                        result = imagine_simulate_repair(state, skills, rollout_steps=int(body.get("rollout_steps") or 10))
                        out = {
                            "diag_tuples": result.get("diag_tuples", []),
                            "repaired_skills": result.get("repaired_skills", []),
                            "after_merkle": result.get("after_merkle", ""),
                            "usda": state.to_usda(),
                            "state": state.to_dict(),
                        }
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omniworld/imagine: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/omniworld/survival/build":
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    op = str(body.get("op") or "place").strip().lower()
                    with _omniworld_lock:
                        sess = _get_aethergate_session()
                        builder = sess["builder"]
                        if op == "dismantle":
                            res = builder.dismantle_piece(str(body.get("piece_id") or ""), sess["inventory"])
                        elif op == "export_prefab":
                            res = builder.export_prefab(str(body.get("name") or "Aethergate Outpost"))
                        else:
                            bp_id = str(body.get("blueprint_id") or "stone_foundation")
                            gp = body.get("grid_pos")
                            grid_pos = tuple(int(v) for v in gp[:3]) if isinstance(gp, list) and len(gp) == 3 else (0, 0, 0)
                            res = builder.place_piece(
                                player_id="player_1",
                                blueprint_id=bp_id,
                                inventory=sess["inventory"],
                                grid_pos=grid_pos,
                                rotation_deg=int(body.get("rotation_deg") or 0),
                            )
                        out = {"ok": bool(res.get("ok", True)), "result": res, "gameplay": _aethergate_snapshot(sess)}
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"omniworld/survival/build: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/omniworld/rumor/action":
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    act = str(body.get("action") or "heist").strip().lower()
                    with _omniworld_lock:
                        sess = _get_aethergate_session()
                        rumors = sess["rumors"]
                        if act == "intercept":
                            intercepted = []
                            for c in list(sess["active_couriers"]):
                                rumors.intercept_courier(c["courier_id"])
                                intercepted.append(c["courier_id"])
                            sess["active_couriers"] = []
                            res = {"ok": bool(intercepted), "intercepted": intercepted}
                        elif act == "arrive":
                            res = rumors.step_time(15.0, auto_forward=True)
                            sess["active_couriers"] = []
                        elif act == "help_merchant":
                            pkts = rumors.record_event(
                                actor_id="player_1", event_kind="heroic_defense", origin_town="ironhaven_bazaar",
                                victim_faction="merchant_guild", severity=-0.65, witnesses=["bazaar_merchant_1"],
                            )
                            sess["courier_seq"] += 1
                            cid = f"courier_{sess['courier_seq']}"
                            if pkts:
                                rumors.dispatch_courier(courier_id=cid, packet=pkts[0], from_town="ironhaven_bazaar", to_town="sanctum", travel_time_s=8.0)
                                sess["active_couriers"].append({"courier_id": cid, "from": "ironhaven_bazaar", "to": "sanctum", "kind": "heroic_defense"})
                            sess["gold"] += 45
                            res = {"ok": True, "courier_id": cid, "event": "heroic_defense", "packets": len(pkts)}
                        else:
                            pkts = rumors.record_event(
                                actor_id="player_1", event_kind="bazaar_heist", origin_town="ironhaven_bazaar",
                                victim_faction="merchant_guild", severity=0.85, witnesses=["witness_guard_1"],
                            )
                            sess["courier_seq"] += 1
                            cid = f"courier_{sess['courier_seq']}"
                            if pkts:
                                rumors.dispatch_courier(courier_id=cid, packet=pkts[0], from_town="ironhaven_bazaar", to_town="sanctum", travel_time_s=8.0)
                                rumors.dispatch_courier(courier_id=cid + "_arena", packet=pkts[0], from_town="ironhaven_bazaar", to_town="duskmarket_arena", travel_time_s=10.0)
                                sess["active_couriers"].append({"courier_id": cid, "from": "ironhaven_bazaar", "to": "sanctum", "kind": "bazaar_heist"})
                                sess["active_couriers"].append({"courier_id": cid + "_arena", "from": "ironhaven_bazaar", "to": "duskmarket_arena", "kind": "bazaar_heist"})
                            sess["gold"] += 90
                            res = {"ok": True, "courier_id": cid, "event": "bazaar_heist", "packets": len(pkts)}
                        out = {"ok": True, "result": res, "gameplay": _aethergate_snapshot(sess)}
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"omniworld/rumor/action: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/omniworld/dungeon/enter":
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    with _omniworld_lock:
                        sess = _get_aethergate_session()
                        seed = int(body.get("seed") or (420 + sess["dungeon_clears"] * 17))
                        dng = sess["dungeon_gen"].generate(seed=seed, grid_w=5, grid_h=5)
                        sess["dungeon_clears"] += 1
                        sess["gold"] += 120
                        sess["inventory"]["stone"] += 8
                        sess["inventory"]["obsidian"] += 6
                        sess["inventory"]["emerald_shard"] += 4
                        sess["quest"] = f"Sunken Rift Dungeon #{sess['dungeon_clears']} cleared! Build your base or test Twin-Town rumors."
                        out = {"ok": True, "dungeon": dng, "reward": {"gold": 120, "stone": 8, "obsidian": 6, "emerald_shard": 4}, "gameplay": _aethergate_snapshot(sess)}
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"omniworld/dungeon/enter: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/omniworld/ghost-future":
                # Drain body early to keep HTTP/1.1 keep-alive safe
                if length > 0:
                    _ = self.rfile.read(length)
                try:
                    with _omniworld_lock:
                        sess = _get_aethergate_session()
                        ws = {"gold": sess["gold"], "hp": sess["hp"], "reputation": 0.5, "base_pieces": sess["builder"].base_stats().get("piece_count", 0)}
                        branches = sess["ghost_eng"].project_ghost_futures(
                            ws,
                            [
                                {"action": "raid_bazaar", "gold_delta": 90, "reputation_delta": -0.6, "risk": 0.72},
                                {"action": "defend_merchant", "gold_delta": 45, "reputation_delta": 0.55, "risk": 0.22},
                                {"action": "fortify_sanctum_base", "gold_delta": -20, "reputation_delta": 0.35, "risk": 0.08},
                            ],
                            horizon_steps=10,
                        )
                        out = {"ok": True, "horizon_s": 10, "branches": branches, "gameplay": _aethergate_snapshot(sess)}
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"omniworld/ghost-future: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/omnisurface/os/intent":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(body, dict):
                    self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from omnisurface_os_bridge import OSPolicyError  # type: ignore[import-not-found]
                    bridge = _get_omnisurface_os_bridge()
                    res = bridge.dispatch_intent(
                        surface_id=str(body.get("surface_id") or "surf_agent_hud"),
                        capability=str(body.get("capability") or ""),
                        action=str(body.get("action") or ""),
                        payload=body.get("payload") if isinstance(body.get("payload"), dict) else {},
                    )
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except OSPolicyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "POLICY_DENIED"}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/os/intent: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/omnisurface/fleet/intent":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(body, dict):
                    self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from omnisurface_fleet_hub import get_fleet_hub  # type: ignore[import-not-found]
                    from omnisurface_node_agent import NodePolicyError  # type: ignore[import-not-found]
                    hub = get_fleet_hub()
                    res = hub.dispatch_fleet_intent(
                        target_node=str(body.get("target_node") or "local"),
                        surface_id=str(body.get("surface_id") or "surf_agent_hud"),
                        capability=str(body.get("capability") or ""),
                        action=str(body.get("action") or ""),
                        payload=body.get("payload") if isinstance(body.get("payload"), dict) else {},
                    )
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except NodePolicyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "POLICY_DENIED"}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/fleet/intent: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/omnisurface/fleet/compile-intent":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(body, dict):
                    self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from omnisurface_fleet_hub import get_fleet_hub  # type: ignore[import-not-found]
                    from omnisurface_node_agent import NodePolicyError  # type: ignore[import-not-found]
                    hub = get_fleet_hub()
                    res = hub.compile_intent_with_loopgate(
                        goal_text=str(body.get("goal_text") or body.get("goal") or ""),
                        target_node=str(body.get("target_node") or "local"),
                        use_llm=bool(body.get("use_llm", True)),
                    )
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except NodePolicyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "POLICY_DENIED"}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/fleet/compile-intent: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/omnisurface/fleet/register":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(body, dict):
                    self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from omnisurface_fleet_hub import get_fleet_hub  # type: ignore[import-not-found]
                    from omnisurface_node_agent import NodePolicyError  # type: ignore[import-not-found]
                    hub = get_fleet_hub()
                    res = hub.register_node(
                        node_id=str(body.get("node_id") or ""),
                        ip=str(body.get("ip") or ""),
                        port=int(body.get("port") or 18499),
                        os_name=str(body.get("os_name") or body.get("os") or "linux"),
                    )
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except NodePolicyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "POLICY_DENIED"}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/fleet/register: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/omnisurface/fleet/focus":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(body, dict):
                    self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from omnisurface_fleet_hub import get_fleet_hub  # type: ignore[import-not-found]
                    from omnisurface_node_agent import NodePolicyError  # type: ignore[import-not-found]
                    mode = str(body.get("mode") or "available")
                    quiet_hours = body.get("quiet_hours")
                    if isinstance(quiet_hours, dict):
                        quiet_enabled = bool(quiet_hours["enabled"]) if "enabled" in quiet_hours else None
                        quiet_start = str(quiet_hours["start"]) if quiet_hours.get("start") else None
                        quiet_end = str(quiet_hours["end"]) if quiet_hours.get("end") else None
                    else:
                        quiet_enabled = bool(body["quiet_enabled"]) if "quiet_enabled" in body else None
                        quiet_start = str(body["quiet_start"]) if body.get("quiet_start") else None
                        quiet_end = str(body["quiet_end"]) if body.get("quiet_end") else None
                    hub = get_fleet_hub()
                    state = hub.set_focus_mode(
                        mode=mode,
                        quiet_enabled=quiet_enabled,
                        quiet_start=quiet_start,
                        quiet_end=quiet_end,
                    )
                    self._send(200, "application/json", json.dumps({"ok": True, "focus": state}).encode("utf-8"))
                except NodePolicyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "POLICY_DENIED"}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/fleet/focus: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/omnisurface/fleet/desktops":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(body, dict):
                    self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from omnisurface_fleet_hub import get_fleet_hub  # type: ignore[import-not-found]
                    from omnisurface_node_agent import NodePolicyError  # type: ignore[import-not-found]
                    hub = get_fleet_hub()
                    act = str(body.get("action") or "switch").strip().lower()
                    if act == "create":
                        res = hub.create_desktop(str(body.get("name") or ""))
                    elif act == "rename":
                        res = hub.rename_desktop(str(body.get("desktop_id") or ""), str(body.get("name") or ""))
                    elif act == "move_app":
                        res = hub.move_app_to_desktop(str(body.get("app_id") or ""), str(body.get("desktop_id") or ""))
                    else:
                        res = hub.switch_desktop(str(body.get("desktop_id") or "desk_1"))
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except NodePolicyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "POLICY_DENIED"}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/fleet/desktops: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/omnisurface/fleet/notifications":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(body, dict):
                    self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from omnisurface_fleet_hub import get_fleet_hub  # type: ignore[import-not-found]
                    from omnisurface_node_agent import NodePolicyError  # type: ignore[import-not-found]
                    hub = get_fleet_hub()
                    act = str(body.get("action") or "push").strip().lower()
                    if act == "clear":
                        res = hub.clear_notifications()
                    else:
                        res = hub.push_notification(
                            title=str(body.get("title") or "OmniSurface"),
                            body=str(body.get("body") or ""),
                            level=str(body.get("level") or "info"),
                            source=str(body.get("source") or "system"),
                        )
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except NodePolicyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "POLICY_DENIED"}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/fleet/notifications: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/omnisurface/telemetry/beacon":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(body, dict):
                    self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from omnisurface_rsi_telemetry import TelemetryPolicyError, get_rsi_telemetry  # type: ignore[import-not-found]
                    rec = get_rsi_telemetry().record_browser_beacon(body)
                    self._send(200, "application/json", json.dumps({"ok": True, "record": rec}).encode("utf-8"))
                except TelemetryPolicyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "POLICY_DENIED"}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/telemetry/beacon: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/omnisurface/rsi/feedback":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(body, dict):
                    self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from omnisurface_rsi_telemetry import TelemetryPolicyError, get_rsi_telemetry  # type: ignore[import-not-found]
                    rec = get_rsi_telemetry().harvest_intent_feedback(
                        goal=str(body.get("goal") or ""),
                        target_node=str(body.get("target_node") or "local"),
                        compiler_backend=str(body.get("compiler_backend") or "omnisurface"),
                        compiled_steps=body.get("compiled_steps") if isinstance(body.get("compiled_steps"), list) else [],
                        outcome=str(body.get("outcome") or "applied"),
                        corrected_steps=body.get("corrected_steps") if isinstance(body.get("corrected_steps"), list) else None,
                    )
                    self._send(200, "application/json", json.dumps({"ok": True, "record": rec}).encode("utf-8"))
                except TelemetryPolicyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "POLICY_DENIED"}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/rsi/feedback: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/omnisurface/mipoint/mp1":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(body, dict):
                    self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from omnisurface_mipoint_bridge import MiPointPolicyError, get_mipoint_engine  # type: ignore[import-not-found]
                    res = get_mipoint_engine().handle_mp1(body)
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except MiPointPolicyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "POLICY_DENIED"}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/mipoint/mp1: {exc}"}).encode("utf-8"))
                return
            elif self.path in ("/v1/omnisurface/mirooms/send", "/v1/omnisurface/mirooms/ack"):
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(body, dict):
                    self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from omnisurface_mirooms_bridge import MiRoomsPolicyError, get_mirooms_bridge  # type: ignore[import-not-found]
                    br = get_mirooms_bridge()
                    if self.path.endswith("/ack"):
                        res = br.ack_escalation(str(body.get("id") or ""))
                    else:
                        res = br.post_room_message(
                            slug=str(body.get("room") or ""),
                            body=str(body.get("body") or ""),
                            dry_run=bool(body.get("dry_run", False)),
                        )
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except MiRoomsPolicyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "POLICY_DENIED"}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(502, "application/json", json.dumps({"ok": False, "error": f"{self.path}: {exc}"}).encode("utf-8"))
                return
            elif self.path in (
                "/v1/omnisurface/minotes/capture",
                "/v1/omnisurface/minotes/toggle-task",
                "/v1/omnisurface/minotes/pin",
                "/v1/omnisurface/minotes/color",
                "/v1/omnisurface/minotes/theme",
                "/v1/omnisurface/minotes/archive",
                "/v1/omnisurface/minotes/uncheck-all",
                "/v1/omnisurface/minotes/reminder",
                "/v1/omnisurface/minotes/attach",
                "/v1/omnisurface/minotes/ocr",
                "/v1/omnisurface/minotes/send-to-mel",
                "/v1/omnisurface/minotes/reorder",
                "/v1/omnisurface/minotes/reorder-block",
                "/v1/omnisurface/minotes/indent-block",
                "/v1/omnisurface/minotes/copy",
                "/v1/omnisurface/minotes/toggle-checkboxes",
                "/v1/omnisurface/minotes/batch",
                "/v1/omnisurface/minotes/share",
                "/v1/omnisurface/minotes/import-keep",
                "/v1/omnisurface/minotes/auto-tidy",
                "/v1/omnisurface/minotes/scan-pdf",
                "/v1/omnisurface/minotes/sign-pdf",
                "/v1/omnisurface/minotes/id-cards",
                "/v1/omnisurface/minotes/ask-vault",
                "/v1/omnisurface/minotes/meeting",
                "/v1/omnisurface/minotes/ledger",
                "/v1/omnisurface/minotes/clip",
                "/v1/omnisurface/minotes/ingest-email",
                "/v1/omnisurface/minotes/revisions",
                "/v1/omnisurface/minotes/restore-revision",
                "/v1/omnisurface/minotes/sign-requests",
                "/v1/omnisurface/minotes/complete-sign-request",
            ):
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(body, dict):
                    self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from omnisurface_minotes_bridge import MiNotesPolicyError, get_minotes_bridge  # type: ignore[import-not-found]
                    br = get_minotes_bridge()
                    if self.path.endswith("/toggle-task"):
                        res = br.toggle_task(str(body.get("block_id") or ""))
                    elif self.path.endswith("/pin"):
                        res = br.pin_page(str(body.get("page_id") or ""), bool(body.get("pinned", True)))
                    elif self.path.endswith("/color"):
                        res = br.set_card_color(str(body.get("page_id") or ""), str(body.get("color") or "default"))
                    elif self.path.endswith("/theme"):
                        res = br.set_card_theme(str(body.get("page_id") or ""), str(body.get("theme") or "none"))
                    elif self.path.endswith("/archive"):
                        res = br.archive_page(str(body.get("page_id") or ""), bool(body.get("archived", True)))
                    elif self.path.endswith("/uncheck-all"):
                        res = br.uncheck_all_tasks(str(body.get("page_id") or ""))
                    elif self.path.endswith("/reminder"):
                        res = br.set_reminder(
                            str(body.get("page_id") or ""),
                            str(body.get("reminder_at") or ""),
                            str(body.get("recurring") or ""),
                        )
                    elif self.path.endswith("/attach"):
                        res = br.attach_media(
                            filename=str(body.get("filename") or "photo.png"),
                            mime=str(body.get("mime") or "image/png"),
                            data_b64=str(body.get("data_b64") or ""),
                            page_id=str(body.get("page_id") or ""),
                            title=str(body.get("title") or ""),
                            caption=str(body.get("caption") or ""),
                        )
                    elif self.path.endswith("/ocr"):
                        res = br.ocr_image(
                            image_b64=str(body.get("image_b64") or ""),
                            asset_id=str(body.get("asset_id") or ""),
                            page_id=str(body.get("page_id") or ""),
                            prompt=str(body.get("prompt") or ""),
                        )
                    elif self.path.endswith("/send-to-mel"):
                        res = br.send_to_mel(
                            str(body.get("page_id") or ""),
                            room_slug=str(body.get("room_slug") or "general"),
                            dry_run=bool(body.get("dry_run", False)),
                        )
                    elif self.path.endswith("/reorder"):
                        pids = body.get("page_ids")
                        res = br.reorder_cards(pids if isinstance(pids, list) else [])
                    elif self.path.endswith("/reorder-block"):
                        res = br.reorder_block(
                            str(body.get("block_id") or ""),
                            direction=str(body.get("direction") or ""),
                            target_block_id=str(body.get("target_block_id") or ""),
                        )
                    elif self.path.endswith("/indent-block"):
                        res = br.indent_block(str(body.get("block_id") or ""), int(body.get("indent", 1)))
                    elif self.path.endswith("/copy"):
                        res = br.duplicate_page(str(body.get("page_id") or ""))
                    elif self.path.endswith("/toggle-checkboxes"):
                        res = br.toggle_checkboxes(str(body.get("page_id") or ""))
                    elif self.path.endswith("/share"):
                        res = br.share_to_room(
                            str(body.get("page_id") or ""),
                            room_slug=str(body.get("room_slug") or ""),
                            dry_run=bool(body.get("dry_run", False)),
                        )
                    elif self.path.endswith("/batch"):
                        pids = body.get("page_ids")
                        res = br.batch_action(
                            pids if isinstance(pids, list) else [],
                            str(body.get("action") or ""),
                            str(body.get("value") or ""),
                        )
                    elif self.path.endswith("/import-keep"):
                        res = br.import_google_keep_takeout(
                            data_b64=str(body.get("data_b64") or ""),
                            filename=str(body.get("filename") or "takeout.zip"),
                            dry_run=bool(body.get("dry_run", False)),
                        )
                    elif self.path.endswith("/auto-tidy"):
                        res = br.auto_tidy_with_mel(
                            days=int(body.get("days", 7)),
                            apply=bool(body.get("apply", False)),
                        )
                    elif self.path.endswith("/scan-pdf"):
                        imgs = body.get("images_b64")
                        res = br.scan_images_to_pdf(
                            imgs if isinstance(imgs, list) else [],
                            title=str(body.get("title") or "Scanned Document"),
                            contrast_boost=bool(body.get("contrast_boost", True)),
                        )
                    elif self.path.endswith("/sign-pdf"):
                        res = br.sign_pdf_document(
                            signature_b64=str(body.get("signature_b64") or ""),
                            page_image_b64=str(body.get("page_image_b64") or ""),
                            signer_name=str(body.get("signer_name") or ""),
                            title=str(body.get("title") or "Signed Document"),
                            x_pct=float(body.get("x_pct", 0.60)),
                            y_pct=float(body.get("y_pct", 0.80)),
                            w_pct=float(body.get("w_pct", 0.30)),
                            add_date=bool(body.get("add_date", True)),
                        )
                    elif self.path.endswith("/id-cards"):
                        res = br.save_id_card(
                            card_type=str(body.get("card_type") or "custom"),
                            label=str(body.get("label") or ""),
                            fields=body.get("fields") if isinstance(body.get("fields"), dict) else None,
                            front_b64=str(body.get("front_b64") or ""),
                            back_b64=str(body.get("back_b64") or ""),
                            expiry_date=str(body.get("expiry_date") or ""),
                            barcode_value=str(body.get("barcode_value") or ""),
                            mrz_line1=str(body.get("mrz_line1") or ""),
                            mrz_line2=str(body.get("mrz_line2") or ""),
                            create_expiry_reminder=bool(body.get("create_expiry_reminder", True)),
                        )
                    elif self.path.endswith("/ask-vault"):
                        from omnisurface_minotes_suite import get_minotes_suite  # type: ignore[import-not-found]
                        res = get_minotes_suite().ask_my_vault(str(body.get("question") or ""), use_llm=bool(body.get("use_llm", True)))
                    elif self.path.endswith("/meeting"):
                        from omnisurface_minotes_suite import get_minotes_suite  # type: ignore[import-not-found]
                        res = get_minotes_suite().process_meeting_note(
                            title=str(body.get("title") or ""),
                            transcript=str(body.get("transcript") or ""),
                            rough_bullets=str(body.get("rough_bullets") or ""),
                            attendees=str(body.get("attendees") or ""),
                        )
                    elif self.path.endswith("/ledger"):
                        from omnisurface_minotes_suite import get_minotes_suite  # type: ignore[import-not-found]
                        res = get_minotes_suite().save_ledger_entry(
                            ledger_type=str(body.get("ledger_type") or "receipts"),
                            vendor=str(body.get("vendor") or ""),
                            entry_date=str(body.get("entry_date") or ""),
                            amount=body.get("amount", 0.0),
                            category=str(body.get("category") or "general"),
                            warranty_expiry=str(body.get("warranty_expiry") or ""),
                            notes=str(body.get("notes") or ""),
                            raw_receipt_text=str(body.get("raw_receipt_text") or ""),
                        )
                    elif self.path.endswith("/clip"):
                        from omnisurface_minotes_suite import get_minotes_suite  # type: ignore[import-not-found]
                        res = get_minotes_suite().clip_web_article(
                            url=str(body.get("url") or ""),
                            title=str(body.get("title") or ""),
                            html=str(body.get("html") or ""),
                            markdown=str(body.get("markdown") or ""),
                        )
                    elif self.path.endswith("/ingest-email"):
                        from omnisurface_minotes_suite import get_minotes_suite  # type: ignore[import-not-found]
                        res = get_minotes_suite().ingest_email_message(
                            raw_rfc822=str(body.get("raw_rfc822") or ""),
                            subject=str(body.get("subject") or ""),
                            sender=str(body.get("sender") or ""),
                            body_text=str(body.get("body_text") or ""),
                        )
                    elif self.path.endswith("/revisions"):
                        from omnisurface_minotes_suite import get_minotes_suite  # type: ignore[import-not-found]
                        res = get_minotes_suite().record_revision(str(body.get("page_id") or ""), author=str(body.get("author") or "user"))
                    elif self.path.endswith("/restore-revision"):
                        from omnisurface_minotes_suite import get_minotes_suite  # type: ignore[import-not-found]
                        res = get_minotes_suite().restore_revision(str(body.get("page_id") or ""), str(body.get("revision_id") or ""))
                    elif self.path.endswith("/sign-requests"):
                        from omnisurface_minotes_suite import get_minotes_suite  # type: ignore[import-not-found]
                        res = get_minotes_suite().create_sign_request(
                            title=str(body.get("title") or ""),
                            signer_email=str(body.get("signer_email") or ""),
                            message=str(body.get("message") or ""),
                        )
                    elif self.path.endswith("/complete-sign-request"):
                        from omnisurface_minotes_suite import get_minotes_suite  # type: ignore[import-not-found]
                        res = get_minotes_suite().complete_sign_request(
                            str(body.get("token") or ""),
                            signature_b64=str(body.get("signature_b64") or ""),
                            signer_name=str(body.get("signer_name") or ""),
                        )
                    else:
                        raw_items = body.get("items")
                        items_arg = [str(x) for x in raw_items] if isinstance(raw_items, list) else None
                        res = br.quick_capture(
                            content=str(body.get("content") or ""),
                            title=str(body.get("title") or ""),
                            is_journal=bool(body.get("is_journal", False)),
                            mode=str(body.get("mode") or "note"),
                            items=items_arg,
                            dry_run=bool(body.get("dry_run", False)),
                        )
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except MiNotesPolicyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "POLICY_DENIED"}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"ok": False, "error": f"{self.path}: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/omnisurface/telemetry/ingest":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(body, dict):
                    self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from mi_telemetry_sdk import MiTelemetryPolicyError, get_mi_telemetry_collector  # type: ignore[import-not-found]
                    res = get_mi_telemetry_collector().ingest(body)
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except MiTelemetryPolicyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "POLICY_DENIED"}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"ok": False, "error": f"telemetry/ingest: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/omnisurface/mimouse/config":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(body, dict):
                    self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from omnisurface_mimouse_bridge import get_mimouse_sdk  # type: ignore[import-not-found]
                    sdk = get_mimouse_sdk()
                    act = str(body.get("action") or "update").strip().lower()
                    dry_run = bool(body.get("dry_run", False))
                    if act == "rollback":
                        res = sdk.rollback_config(str(body.get("backup_id") or ""))
                    elif act == "upsert_client":
                        rng = body.get("range")
                        rng_clean = [int(rng[0]), int(rng[1])] if isinstance(rng, list) and len(rng) == 2 else None
                        ips_in = body.get("ips")
                        ips_clean = [str(x).strip() for x in ips_in if str(x).strip()] if isinstance(ips_in, list) else None
                        res = sdk.upsert_client(
                            hostname=str(body.get("hostname") or "").strip(),
                            position=str(body.get("position") or "left").strip().lower(),
                            ips=ips_clean,
                            range_pct=rng_clean,
                            activate_on_startup=bool(body.get("activate_on_startup", True)),
                            port=int(body.get("port") or 4242),
                            dry_run=dry_run,
                        )
                    elif act == "set_agent_grants":
                        it_raw = body.get("idle_timeout")
                        res = sdk.set_agent_grants(
                            target=str(body.get("target") or "self"),
                            input_g=str(body["input"]) if body.get("input") else None,
                            screen_g=str(body["screen"]) if body.get("screen") else None,
                            clipboard_g=str(body["clipboard"]) if body.get("clipboard") else None,
                            idle_timeout=int(it_raw) if it_raw is not None and str(it_raw) != "" else None,
                            dry_run=dry_run,
                        )
                    else:
                        patch = body.get("patch") if isinstance(body.get("patch"), dict) else {}
                        res = sdk.update_config(patch, dry_run=dry_run)
                    code = 200 if res.get("ok") else 400
                    self._send(code, "application/json", json.dumps(res).encode("utf-8"))
                except PermissionError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "POLICY_DENIED"}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/mimouse/config: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/omnisurface/flight-recorder/record":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                try:
                    _ensure_omniworld_path()
                    from omnisurface_flight_recorder import FlightRecorderSafetyError, get_omnisurface_flight_recorder  # type: ignore[import-not-found]
                    client_ip = str(self.client_address[0]) if self.client_address else ""
                    res = get_omnisurface_flight_recorder().record_snapshot(
                        session_id=str(body.get("session_id") or "anon"),
                        state=body.get("state") if isinstance(body.get("state"), dict) else {},
                        recent_actions=body.get("recent_actions") if isinstance(body.get("recent_actions"), list) else [],
                        image_data_url=str(body.get("image_data_url") or ""),
                        trigger=str(body.get("trigger") or "auto"),
                        client_ip=client_ip,
                    )
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except FlightRecorderSafetyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/flight-recorder/record: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/omnisurface/ui-grounding":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                try:
                    _ensure_omniworld_path()
                    from fusen_specialist_lanes import SpecialistSafetyError, analyze_ui_screenshot  # type: ignore[import-not-found]
                    res = analyze_ui_screenshot(
                        image_url_or_b64=str(body.get("image_url") or body.get("image_b64") or ""),
                        dom_boxes=body.get("dom_boxes") if isinstance(body.get("dom_boxes"), list) else None,
                    )
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except SpecialistSafetyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except (ValueError, FileNotFoundError) as exc:
                    self._send(400, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omnisurface/ui-grounding: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/taste-arena/vote":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                try:
                    _ensure_omniworld_path()
                    from cereworld_taste_arena import submit_taste_vote  # type: ignore[import-not-found]
                    res = submit_taste_vote(
                        category=str(body.get("category") or "all"),
                        target_biome=str(body.get("target_biome") or "taste_arena"),
                        option_ids=body.get("option_ids") if isinstance(body.get("option_ids"), list) else None,
                        winner_id=str(body.get("winner_id") or ""),
                        mode=str(body.get("mode") or "hot_or_not"),
                        hot_verdict=body.get("hot_verdict"),
                        reason=str(body.get("reason") or ""),
                        voter=str(body.get("voter") or "cklaus"),
                    )
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except Exception as exc:
                    exc_name = type(exc).__name__
                    if exc_name == "TasteArenaPolicyError":
                        self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                    elif isinstance(exc, ValueError):
                        self._send(400, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                    else:
                        self._send(500, "application/json", json.dumps({"error": f"taste-arena/vote: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/audio/taste":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                try:
                    _ensure_omniworld_path()
                    from fusen_specialist_lanes import SpecialistSafetyError, evaluate_audio_taste  # type: ignore[import-not-found]
                    res = evaluate_audio_taste(
                        media_url_or_b64=str(body.get("url") or body.get("audio_url") or body.get("audio_b64") or ""),
                        kind=str(body.get("kind") or "auto"),
                        mode=str(body.get("mode") or "fast"),
                        image_url_or_b64=body.get('image_url_or_b64') or body.get('image_b64'),
                        target_biome=body.get('target_biome'),
                        asset_id=body.get('asset_id') or body.get('filename')
                    )
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except SpecialistSafetyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except (ValueError, FileNotFoundError) as exc:
                    self._send(400, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"audio/taste: {exc}"}).encode("utf-8"))
                return
            elif self.path in (
                "/v1/cereworld/sensory-bus/encode",
                "/v1/cereworld/sensory-bus/forecast",
                "/v1/cereworld/sensory-bus/ocr",
                "/v1/cereworld/sensory-bus/emotion",
            ):
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                try:
                    _ensure_omniworld_path()
                    from cereomni_sensory_bus import SensorySafetyError, assert_safe_text, run_slot_via_venv  # type: ignore[import-not-found]
                    payload = dict(body) if isinstance(body, dict) else {}
                    if self.path.endswith("/forecast"):
                        payload["slot"] = "telemetry"
                    elif self.path.endswith("/ocr"):
                        payload["slot"] = "ocr"
                        payload.setdefault("extract_text", True)
                    elif self.path.endswith("/emotion"):
                        payload["slot"] = "emotion"
                    assert_safe_text(json.dumps(payload))
                    res = run_slot_via_venv(payload)
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except SensorySafetyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except (ValueError, FileNotFoundError) as exc:
                    self._send(400, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"cereworld/sensory-bus: {exc}"}).encode("utf-8"))
                return
            elif self.path in ("/v1/cyber/triage", "/v1/cyber/decompile"):
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                try:
                    _ensure_omniworld_path()
                    from fusen_cyber_lanes import (  # type: ignore[import-not-found]
                        CyberSafetyError,
                        run_assembly_decompile,
                        run_cyber_triage,
                    )
                    max_toks = int(body.get("max_new_tokens") or body.get("max_tokens") or 220)
                    dry_run = bool(body.get("dry_run", False))
                    if self.path == "/v1/cyber/triage":
                        res = run_cyber_triage(
                            str(body.get("text") or body.get("log") or body.get("prompt") or ""),
                            task=str(body.get("task") or "triage"),
                            max_new_tokens=max_toks,
                            dry_run=dry_run,
                        )
                    else:
                        res = run_assembly_decompile(
                            str(body.get("asm") or body.get("assembly") or body.get("text") or ""),
                            max_new_tokens=max_toks,
                            dry_run=dry_run,
                        )
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except CyberSafetyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except (ValueError, FileNotFoundError) as exc:
                    self._send(400, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"cyber lane: {exc}"}).encode("utf-8"))
                return
            elif self.path in (
                "/v1/omnisurface/os-depth/remote-input",
                "/v1/omnisurface/os-depth/webrtc",
                "/v1/omnisurface/os-depth/display",
                "/v1/omnisurface/os-depth/hardware",
                "/v1/omnisurface/os-depth/security",
            ):
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(body, dict):
                    self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from omnisurface_os_depth import OSDepthPolicyError, get_os_depth  # type: ignore[import-not-found]
                    od = get_os_depth()
                    if self.path.endswith("/remote-input"):
                        res = od.handle_remote_input(
                            event_type=str(body.get("event_type") or "click"),
                            x=int(body.get("x") or 0),
                            y=int(body.get("y") or 0),
                            button=str(body.get("button") or "left"),
                            text=str(body.get("text") or ""),
                            key=str(body.get("key") or ""),
                        )
                    elif self.path.endswith("/webrtc"):
                        res = od.webrtc_post_signal(
                            session_id=str(body.get("session_id") or "default"),
                            sender=str(body.get("sender") or "peer"),
                            kind=str(body.get("kind") or "offer"),
                            payload=body.get("payload") if isinstance(body.get("payload"), dict) else {},
                        )
                    elif self.path.endswith("/display"):
                        res = od.set_display_config(
                            scale=float(body["scale"]) if "scale" in body and body["scale"] is not None else None,
                            night_light_enabled=bool(body["night_light_enabled"]) if "night_light_enabled" in body else None,
                            night_light_kelvin=int(body["night_light_kelvin"]) if "night_light_kelvin" in body and body["night_light_kelvin"] is not None else None,
                            arrangement=str(body["arrangement"]) if body.get("arrangement") else None,
                        )
                    elif self.path.endswith("/hardware"):
                        res = od.set_hardware_control(
                            power_profile=str(body["power_profile"]) if body.get("power_profile") else None,
                            cam_enabled=bool(body["cam_enabled"]) if "cam_enabled" in body else None,
                            mic_enabled=bool(body["mic_enabled"]) if "mic_enabled" in body else None,
                        )
                    else:
                        act = str(body.get("action") or "").strip().lower()
                        if act == "set_pin":
                            res = od.set_lock_pin(str(body.get("pin") or ""))
                        elif act == "lock":
                            res = od.lock_session()
                        elif act == "unlock":
                            res = od.unlock_session(str(body.get("pin") or ""))
                        elif act == "keyring_set":
                            res = od.keyring_set(str(body.get("name") or ""), str(body.get("secret") or ""), str(body.get("passphrase") or ""))
                        elif act == "keyring_get":
                            res = od.keyring_get(str(body.get("name") or ""), str(body.get("passphrase") or ""))
                        elif act == "keyring_delete":
                            res = od.keyring_delete(str(body.get("name") or ""))
                        elif act == "set_permission":
                            res = od.set_permission(str(body.get("app_id") or ""), str(body.get("capability") or ""), str(body.get("decision") or "ask"))
                        else:
                            raise ValueError(f"Unsupported security action {act!r}")
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except OSDepthPolicyError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "POLICY_DENIED"}).encode("utf-8"))
                except (ValueError, PermissionError) as exc:
                    self._send(400, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"{self.path}: {exc}"}).encode("utf-8"))
                return
            elif self.path in ("/v1/omnisurface/remote/action", "/v1/omnisurface/axond/action"):
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(body, dict):
                    self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    from omnisurface_fleet_hub import get_fleet_hub  # type: ignore[import-not-found]
                    hub = get_fleet_hub()
                    act = str(body.get("action") or "status")
                    if self.path.endswith("/remote/action"):
                        res = hub.handle_remote_action(act, body)
                    else:
                        res = hub.handle_axond_action(act, body)
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except PermissionError as exc:
                    self._send(403, "application/json", json.dumps({"ok": False, "error": str(exc), "code": "POLICY_DENIED"}).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"{self.path}: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/omniworld/worlds/update":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(body, dict):
                    self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                    return
                try:
                    reg = _get_multiworld_registry()
                    delta = reg.update_world(
                        str(body.get("world_id") or "default"),
                        str(body.get("entity_id") or "entity_0"),
                        body.get("patch") if isinstance(body.get("patch"), dict) else {},
                    )
                    self._send(200, "application/json", json.dumps(delta).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omniworld/worlds/update: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/omniworld/interrupt":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(body, dict):
                    self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                    return
                try:
                    bus = _get_async_interrupt_bus()
                    ev_type = str(body.get("event_type") or "").strip()
                    if ev_type:
                        out = bus.push_interrupt(
                            ev_type,
                            world_id=str(body.get("world_id") or "default"),
                            severity=str(body.get("severity") or "high"),
                            payload=body.get("payload") if isinstance(body.get("payload"), dict) else {},
                        )
                    else:
                        out = bus.drain_for_llm(int(body.get("max_items") or 8))
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"omniworld/interrupt: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/media/studio":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(body, dict):
                    self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    import torch as _torch
                    import cereworld_production_studio as _cps  # type: ignore[import-not-found]
                    fmt_name = str(body.get("format_name") or "ad_60s")
                    if fmt_name not in _cps.FORMAT_PRESETS:
                        self._send(400, "application/json", json.dumps({"error": f"invalid format_name {fmt_name!r}"}).encode("utf-8"))
                        return
                    style = str(body.get("style") or "cyberpunk")
                    if style not in ("cyberpunk", "solar", "emerald"):
                        self._send(400, "application/json", b'{"error":"invalid style"}')
                        return
                    audio_mode = str(body.get("audio_mode") or "synth")
                    if audio_mode not in ("synth", "musicgen"):
                        self._send(400, "application/json", b'{"error":"invalid audio_mode"}')
                        return
                    dur = max(0.5, min(float(body.get("duration_s") or 3.0), 15.0))
                    out_dir = Path(os.environ.get("FUSEN_MEDIA_DIR", "/var/lib/axon-forge/media"))
                    safe_title = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(body.get("title") or "studio_clip")).strip("_")[:48] or "studio_clip"
                    res = _cps.render_production(
                        format_name=fmt_name,
                        prompt=str(body.get("prompt") or "CereWorld AI-OS studio production"),
                        title=safe_title,
                        out_dir=out_dir,
                        duration_s=dur,
                        style=style,
                        audio_mode=audio_mode,
                        device="cuda:0" if _torch.cuda.is_available() else "cpu",
                    )
                    mp4_name = Path(str((res.get("media") or {}).get("path") or "")).name
                    srt_name = Path(str(res.get("srt_path") or "")).name
                    board_name = Path(str((res.get("storyboard") or {}).get("path") or "")).name
                    out = {
                        "ok": True,
                        "format_name": fmt_name,
                        "file_url": f"/v1/media/files/{mp4_name}" if mp4_name else "",
                        "player_url": f"/v1/media/player/{mp4_name}" if mp4_name else "",
                        "srt_url": f"/v1/media/files/{srt_name}" if srt_name else "",
                        "storyboard_url": f"/v1/media/files/{board_name}" if board_name else "",
                        "mean_shot_score": res.get("mean_shot_score"),
                        "audio_mix": res.get("audio_mix"),
                        "continuity": res.get("continuity"),
                    }
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"media/studio: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/innervoice/melete-avatar":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(body, dict):
                    self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                    return
                try:
                    dreamer = _get_innervoice_dreamer()
                    out_dir = Path(os.environ.get("FUSEN_MEDIA_DIR", "/var/lib/axon-forge/media"))
                    n_iters = max(1, min(int(body.get("n_iters") or 2), 5))
                    res = dreamer.design_melete_avatar(
                        concept_prompt=str(body.get("concept_prompt") or "obsidian emerald circuitry calm crystalline voice"),
                        n_iters=n_iters,
                        out_dir=out_dir,
                    )
                    png_name = Path(str(res.get("preview_png") or "")).name
                    res["preview_url"] = f"/v1/media/files/{png_name}" if png_name else ""
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"innervoice/melete-avatar: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/innervoice/playtest32":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(body, dict):
                    self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    import torch as _torch
                    import cereworld_32agent_world_improver as _imp  # type: ignore[import-not-found]
                    style = str(body.get("style") or "emerald")
                    if style not in ("cyberpunk", "solar", "emerald"):
                        self._send(400, "application/json", b'{"error":"invalid style"}')
                        return
                    n_rounds = max(1, min(int(body.get("rounds") or 3), 6))
                    out_dir = Path(os.environ.get("FUSEN_MEDIA_DIR", "/var/lib/axon-forge/media"))
                    res = _imp.improve_world(
                        style=style,
                        n_rounds=n_rounds,
                        target_score=float(body.get("target_score") or 8.6),
                        device="cuda:0" if _torch.cuda.is_available() else "cpu",
                        preview_dir=out_dir,
                    )
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"innervoice/playtest32: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/innervoice/playtest32-v2":
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if not isinstance(body, dict):
                    self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                    return
                try:
                    _ensure_omniworld_path()
                    import torch as _torch
                    import cereworld_world_v2_upgrade as _v2  # type: ignore[import-not-found]
                    room = str(body.get("room") or "room_arena")
                    if room not in ("room_sanctum", "room_arena", "room_observatory", "room_market"):
                        self._send(400, "application/json", b'{"error":"invalid room"}')
                        return
                    n_rounds = max(1, min(int(body.get("rounds") or 3), 5))
                    live_llm = bool(body.get("live_llm", False))
                    out_dir = Path(os.environ.get("FUSEN_MEDIA_DIR", "/var/lib/axon-forge/media"))
                    res = _v2.run_upgraded_32agent_session(
                        active_room=room,
                        n_rounds=n_rounds,
                        live_llm=live_llm,
                        device="cuda:0" if _torch.cuda.is_available() else "cpu",
                        out_dir=out_dir,
                    )
                    for k_src, k_url in (
                        ("multiview_before_png", "multiview_before_url"),
                        ("multiview_after_png", "multiview_after_url"),
                        ("layer_a_cam0_png", "layer_a_cam0_url"),
                        ("layer_b_cam0_png", "layer_b_cam0_url"),
                        ("usda_path", "usda_url"),
                    ):
                        nm = Path(str(res.get(k_src) or "")).name
                        res[k_url] = f"/v1/media/files/{nm}" if nm else ""
                    self._send(200, "application/json", json.dumps(res).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"innervoice/playtest32-v2: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/game/editor/prompt":
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    if not isinstance(body, dict):
                        self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                        return
                    prompt = str(body.get("prompt") or "").strip()
                    if not prompt:
                        self._send(400, "application/json", json.dumps({"error": "prompt required"}).encode("utf-8"))
                        return
                    with _omniworld_lock:
                        out = _get_live_scene_editor().prompt_edit(prompt)
                        payload = json.dumps(out).encode("utf-8")
                    self._send(200, "application/json", payload)
                except (ValueError, TypeError) as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"game/editor/prompt: {exc}"}).encode("utf-8"))
                return
            elif self.path in ("/v1/game/editor/undo", "/v1/game/editor/redo"):
                try:
                    if length > 0:
                        self.rfile.read(length)
                    with _omniworld_lock:
                        ed = _get_live_scene_editor()
                        res = ed.undo() if self.path.endswith("undo") else ed.redo()
                        payload = json.dumps({"ok": bool(res.get("ok")), "result": res, "state": ed.state}).encode("utf-8")
                    self._send(200, "application/json", payload)
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"editor/timeline: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/game/avatar/customize":
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    if not isinstance(body, dict):
                        self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                        return
                    op = str(body.get("op") or "tweak").strip().lower()
                    with _omniworld_lock:
                        creator = _get_avatar_creator()
                        if op == "select_preset":
                            out = creator.select_preset(str(body.get("avatar_id") or "melete_emerald_guardian"))
                        elif op == "randomize":
                            out = creator.randomize(int(body.get("seed") or 42))
                        elif op == "undo":
                            out = creator.undo()
                        elif op == "redo":
                            out = creator.redo()
                        elif op == "save":
                            out = creator.save_custom_avatar(str(body.get("name") or "Custom Hero"))
                        else:
                            patch = body.get("patch") if isinstance(body.get("patch"), dict) else {k: v for k, v in body.items() if k != "op"}
                            out = creator.tweak(patch)
                        payload = json.dumps(out).encode("utf-8")
                    self._send(200, "application/json", payload)
                except (ValueError, KeyError, TypeError) as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"game/avatar/customize: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/game/avatar/render-portrait":
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    outfit_name = str(body.get("outfit_name") or "") if isinstance(body, dict) else ""
                    hair_color_name = str(body.get("hair_color_name") or "") if isinstance(body, dict) else ""
                    _ensure_omniworld_path()
                    from cereworld_3d_avatar_creator import render_custom_photoreal_portrait  # type: ignore[import-not-found]
                    with _omniworld_lock:
                        creator = _get_avatar_creator()
                        traits_snap = copy.deepcopy(creator.current)
                    out = render_custom_photoreal_portrait(
                        traits_snap, outfit_name=outfit_name, hair_color_name=hair_color_name
                    )
                    code = 200 if out.get("ok") else 500
                    self._send(code, "application/json", json.dumps(out).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"game/avatar/render-portrait: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/game/stream/plan":
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    if not isinstance(body, dict):
                        self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                        return
                    raw_hashes = body.get("client_have_hashes")
                    if raw_hashes is None:
                        have_hashes: set[str] = set()
                    elif isinstance(raw_hashes, list):
                        have_hashes = {str(h) for h in raw_hashes}
                    else:
                        raise ValueError("client_have_hashes must be a JSON list of hash strings")
                    yaw_val = float(body["player_yaw_deg"]) if body.get("player_yaw_deg") is not None else 0.0
                    fov_val = float(body["fov_deg"]) if body.get("fov_deg") is not None else 90.0
                    budget_val = int(body["max_bytes_per_tick"]) if body.get("max_bytes_per_tick") is not None else 65536
                    with _omniworld_lock:
                        streamer = _get_progressive_streamer()
                        plan = streamer.plan_stream(
                            player_pos=body.get("player_pos") if body.get("player_pos") is not None else [0.0, 0.0, 0.0],
                            player_yaw_deg=yaw_val,
                            player_room=str(body.get("player_room") or "room_sanctum"),
                            adjacent_rooms=body.get("adjacent_rooms") if body.get("adjacent_rooms") is not None else [],
                            actors=body.get("actors") if body.get("actors") is not None else [],
                            client_have_hashes=have_hashes,
                            dialogue_target=body.get("dialogue_target"),
                            fov_deg=fov_val,
                            max_bytes_per_tick=budget_val,
                        )
                        payload = json.dumps({"ok": True, **plan}).encode("utf-8")
                    self._send(200, "application/json", payload)
                except (ValueError, KeyError, TypeError) as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"game/stream/plan: {exc}"}).encode("utf-8"))
                return
            elif self.path in ("/v1/mel/cos/priorities", "/v1/mel/cos/decisions", "/v1/mel/cos/settings"):
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    _ensure_omniworld_path()
                    from melete_chief_of_staff import check_mel_owner_access, get_cos_store  # type: ignore[import-not-found]
                    gate = check_mel_owner_access(str(body.get("user") or ""))
                    if not gate["ok"]:
                        self._send(403, "application/json", json.dumps(gate).encode("utf-8"))
                        return
                    st = get_cos_store()
                    if self.path == "/v1/mel/cos/priorities":
                        act = str(body.get("action") or "add").lower()
                        if act == "toggle":
                            out = st.toggle_priority(str(body.get("id") or ""))
                        elif act == "delete":
                            out = st.delete_priority(str(body.get("id") or ""))
                        else:
                            out = st.add_priority(str(body.get("title") or ""), str(body.get("level") or "P1"))
                    elif self.path == "/v1/mel/cos/decisions":
                        act = str(body.get("action") or "add").lower()
                        if act == "resolve":
                            out = st.resolve_decision(str(body.get("id") or ""), str(body.get("outcome") or ""))
                        else:
                            out = st.add_decision(str(body.get("title") or ""), str(body.get("context") or ""))
                    else:
                        out = st.update_settings(body)
                    self._send(int(out.get("status", 200)), "application/json", json.dumps(out).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"mel/cos: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/mel/talk":
                try:
                    import base64 as _b64
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    if not isinstance(body, dict):
                        self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                        return
                    user_text = body.get("user_text")
                    audio_b64 = str(body.get("audio_b64") or "").strip()
                    audio_bytes = _b64.b64decode(audio_b64) if audio_b64 else None
                    audio_mime = str(body.get("audio_mime") or "audio/webm")
                    include_tts = bool(body.get("include_tts", True))
                    eng = _get_mel_voice_engine()
                    vid = body.get("voice_id")
                    ven = body.get("voice_engine")
                    spd = body.get("voice_speed")
                    out = eng.talk(
                        user_text=str(user_text) if user_text is not None else None,
                        audio_bytes=audio_bytes,
                        audio_mime=audio_mime,
                        include_tts=include_tts,
                        voice_id=str(vid) if isinstance(vid, str) else None,
                        voice_engine=str(ven) if isinstance(ven, str) else None,
                        voice_speed=float(spd) if isinstance(spd, (int, float)) else None,
                    )
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except (ValueError, KeyError, TypeError) as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"mel/talk: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/mel/voices/audition":
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    if not isinstance(body, dict):
                        self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                        return
                    spd = body.get("speed")
                    ven = body.get("voice_engine")
                    eng = _get_mel_voice_engine()
                    out = eng.audition_voice(
                        voice_id=str(body["voice_id"]) if isinstance(body.get("voice_id"), str) else None,
                        voice_engine=str(ven) if isinstance(ven, str) else None,
                        sample_text=str(body.get("sample_text", "")),
                        speed=float(spd) if isinstance(spd, (int, float)) else None,
                    )
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except (ValueError, KeyError, TypeError) as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"mel/voices/audition: {exc}"}).encode("utf-8"))
                return
            elif self.path in ("/v1/mel/voice-config", "/v1/mel/voices/config"):
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    if not isinstance(body, dict):
                        self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                        return
                    spd = body.get("voice_speed")
                    eng = _get_mel_voice_engine()
                    out = eng.set_voice_config(
                        voice_engine=str(body["voice_engine"]) if isinstance(body.get("voice_engine"), str) else None,
                        voice_id=str(body["voice_id"]) if isinstance(body.get("voice_id"), str) else None,
                        voice_speed=float(spd) if isinstance(spd, (int, float)) else None,
                    )
                    self._send(200, "application/json", json.dumps({"ok": True, **out}).encode("utf-8"))
                except (ValueError, KeyError, TypeError) as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"mel/voice-config: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/mel/duplex":
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    if not isinstance(body, dict):
                        self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                        return
                    vid = body.get("voice_id")
                    eng = _get_mel_voice_engine()
                    out = eng.duplex_turn(
                        str(body.get("user_text") or ""),
                        voice_id=str(vid) if isinstance(vid, str) else None,
                    )
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except (ValueError, KeyError, TypeError) as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"mel/duplex: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/mel/barge-in":
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    if not isinstance(body, dict):
                        self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                        return
                    eng = _get_mel_voice_engine()
                    out = eng.barge_in_cancel(reason=str(body.get("reason") or "user_interrupted"))
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except (ValueError, KeyError, TypeError) as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"mel/barge-in: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/debug/session/event":
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    if isinstance(body, list):
                        events = body
                        sid = str((events[0].get("session_id") if events and isinstance(events[0], dict) else "") or "anon")
                    elif isinstance(body, dict):
                        events = body.get("events") if isinstance(body.get("events"), list) else ([body] if body else [])
                        sid = str(body.get("session_id") or (events[0].get("session_id") if events and isinstance(events[0], dict) else "") or "anon")
                    else:
                        self._send(400, "application/json", b'{"error":"body must be JSON object or list"}')
                        return
                    client_ip = str(self.client_address[0]) if self.client_address else ""
                    rec = _get_browser_recorder()
                    out = rec.record_events(sid, events, client_ip=client_ip)
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except (ValueError, KeyError, TypeError) as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"debug/session/event: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/debug/session/voice-feedback":
                try:
                    import base64 as _b64
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    if not isinstance(body, dict):
                        self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                        return
                    sid = str(body.get("session_id") or "anon")
                    transcript = str(body.get("transcript") or "").strip()
                    audio_b64 = str(body.get("audio_b64") or "").strip()
                    if not transcript and audio_b64:
                        audio_bytes = _b64.b64decode(audio_b64)
                        audio_mime = str(body.get("audio_mime") or "audio/webm")
                        _ensure_omniworld_path()
                        from cereworld_mel_voice_and_journal import transcribe_audio_local_fallback  # type: ignore[import-not-found]
                        transcript = transcribe_audio_local_fallback(audio_bytes, audio_mime)
                    if not transcript:
                        transcript = "(no speech detected)"
                    include_snapshot = bool(body.get("include_snapshot", True))
                    snapshot = dict(body.get("snapshot")) if isinstance(body.get("snapshot"), dict) else None
                    snapshot_url = ""
                    clip_url = ""
                    media_dir = Path("/var/lib/axon-forge/media")
                    if include_snapshot and snapshot and isinstance(snapshot.get("canvas_data_url"), str):
                        cdu = snapshot.pop("canvas_data_url", "")
                        if cdu.startswith("data:image/jpeg;base64,") or cdu.startswith("data:image/png;base64,"):
                            try:
                                ext = "png" if cdu.startswith("data:image/png") else "jpg"
                                raw_img = _b64.b64decode(cdu.split(",", 1)[1], validate=True)
                                if 0 < len(raw_img) <= 450_000:
                                    media_dir.mkdir(parents=True, exist_ok=True)
                                    fname = f"fb_snap_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}.{ext}"
                                    (media_dir / fname).write_bytes(raw_img)
                                    snapshot_url = f"/v1/media/files/{fname}"
                            except Exception:
                                snapshot_url = ""
                    clip_b64 = str(body.get("clip_b64") or "").strip()
                    if include_snapshot and clip_b64:
                        try:
                            clip_mime = str(body.get("clip_mime") or "video/webm").lower()
                            clip_ext = "mp4" if "mp4" in clip_mime else "webm"
                            raw_clip = _b64.b64decode(clip_b64, validate=True)
                            if 0 < len(raw_clip) <= 6_000_000:
                                media_dir.mkdir(parents=True, exist_ok=True)
                                cfname = f"fb_clip_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}.{clip_ext}"
                                (media_dir / cfname).write_bytes(raw_clip)
                                clip_url = f"/v1/media/files/{cfname}"
                        except Exception:
                            clip_url = ""
                    # 7-day retention pruning (no snapshot count limit) for fb_snap_* and fb_clip_*
                    if media_dir.exists() and (snapshot_url or clip_url):
                        try:
                            cutoff = time.time() - (7 * 86400)
                            for pat in ("fb_snap_*", "fb_clip_*"):
                                for old_f in media_dir.glob(pat):
                                    if old_f.stat().st_mtime < cutoff:
                                        old_f.unlink(missing_ok=True)
                        except Exception:
                            pass
                    client_ip = str(self.client_address[0]) if self.client_address else ""
                    rec = _get_browser_recorder()
                    out = rec.record_voice_feedback(
                        session_id=sid,
                        transcript=transcript,
                        url=str(body.get("url") or ""),
                        mouse=body.get("mouse") if isinstance(body.get("mouse"), dict) else None,
                        hovered_element=body.get("hovered_element") if isinstance(body.get("hovered_element"), dict) else None,
                        mouse_trail=body.get("mouse_trail") if isinstance(body.get("mouse_trail"), list) else None,
                        viewport=body.get("viewport") if isinstance(body.get("viewport"), dict) else None,
                        client_ip=client_ip,
                        include_snapshot=include_snapshot,
                        snapshot=snapshot,
                        snapshot_url=snapshot_url,
                        clip_url=clip_url,
                    )
                    # Auto-route to MiNotes + OmniSurface Notifications so feedback surfaces automatically
                    minotes_saved = False
                    try:
                        _ensure_omniworld_path()
                        from omnisurface_minotes_bridge import get_minotes_bridge  # type: ignore[import-not-found]
                        hov = body.get("hovered_element") if isinstance(body.get("hovered_element"), dict) else {}
                        hov_desc = f"{hov.get('tag', '')}#{hov.get('id', '')} {hov.get('txt', '')}".strip()
                        host_hdr = str(self.headers.get("Host") or "").strip()
                        proto = str(self.headers.get("X-Forwarded-Proto") or "http").strip()
                        lines = [
                            transcript,
                            "",
                            f"- Page: {str(body.get('url') or '')[:240]}",
                            f"- Snapshot included: {'yes' if include_snapshot else 'no'}",
                        ]
                        if hov_desc:
                            lines.append(f"- Element: {hov_desc[:160]}")
                        if snapshot_url:
                            full_snap = f"{proto}://{host_hdr}{snapshot_url}" if host_hdr else snapshot_url
                            lines.append(f"- Screenshot: {full_snap}")
                        if clip_url:
                            full_clip = f"{proto}://{host_hdr}{clip_url}" if host_hdr else clip_url
                            lines.append(f"- Video Clip (up to 15s): {full_clip}")
                        lines.append("#voice-feedback")
                        mn_res = get_minotes_bridge().quick_capture(
                            "\n".join(lines),
                            title=f"Feedback: {transcript[:44]}",
                            mode="note",
                        )
                        minotes_saved = bool(mn_res.get("ok"))
                    except Exception:
                        minotes_saved = False
                    try:
                        _ensure_omniworld_path()
                        from omnisurface_fleet_hub import get_fleet_hub  # type: ignore[import-not-found]
                        get_fleet_hub().push_notification(
                            title="Voice Feedback" + (" + Snapshot" if include_snapshot else ""),
                            body=transcript[:160],
                            level="info",
                            source="voice_feedback",
                        )
                    except Exception:
                        pass
                    out["minotes_saved"] = minotes_saved
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except (ValueError, KeyError, TypeError) as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"debug/session/voice-feedback: {exc}"}).encode("utf-8"))
                return
            elif self.path == "/v1/mel/reflect":
                try:
                    raw_in = self.rfile.read(length)
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                    if not isinstance(body, dict):
                        self._send(400, "application/json", b'{"error":"body must be JSON object"}')
                        return
                    topic = str(body.get("topic") or "")
                    eng = _get_mel_voice_engine()
                    out = eng.reflect_inner_voice(topic=topic)
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except (ValueError, KeyError, TypeError) as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": f"mel/reflect: {exc}"}).encode("utf-8"))
                return
            elif self.path.startswith("/v1/rpg/"):
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                try:
                    if self.path == "/v1/rpg/quest/accept":
                        out = _get_rpg_7day_store().accept_quest(str(body.get("user_id", "cklaus")), str(body.get("quest_id", "")))
                    elif self.path == "/v1/rpg/quest/progress":
                        out = _get_rpg_7day_store().progress_quest(str(body.get("user_id", "cklaus")), str(body.get("quest_id", "")), int(body.get("step_delta", 1)))
                    elif self.path == "/v1/rpg/character/equip":
                        out = _get_rpg_7day_store().equip_item(str(body.get("user_id", "cklaus")), str(body.get("item_id", "")))
                    elif self.path == "/v1/rpg/combat/engage":
                        out = _get_rpg_7day_store().combat_engage(str(body.get("user_id", "cklaus")), str(body.get("enemy_id", "")), str(body.get("skill_id", "basic_strike")))
                    elif self.path == "/v1/rpg/world/interact":
                        out = _get_rpg_7day_store().interact_world_object(str(body.get("user_id", "cklaus")), str(body.get("object_id", "")))
                    elif self.path == "/v1/rpg/vendor/buy":
                        out = _get_rpg_7day_store().vendor_buy(str(body.get("user_id", "cklaus")), str(body.get("item_id", "")), int(body.get("qty", 1)), str(body.get("zone", "sanctum")))
                    elif self.path == "/v1/rpg/vendor/sell":
                        out = _get_rpg_7day_store().vendor_sell(str(body.get("user_id", "cklaus")), str(body.get("item_id", "")), int(body.get("qty", 1)), str(body.get("zone", "sanctum")))
                    elif self.path == "/v1/rpg/market/list":
                        out = _get_rpg_7day_store().market_list(str(body.get("seller_id", "cklaus")), str(body.get("item_id", "")), int(body.get("qty", 1)), int(body.get("price_gold", 30)))
                    elif self.path == "/v1/rpg/market/buyout":
                        out = _get_rpg_7day_store().market_buyout(str(body.get("buyer_id", "cklaus")), str(body.get("listing_id", "")))
                    elif self.path == "/v1/rpg/trade/execute":
                        out = _get_rpg_7day_store().trade_execute(str(body.get("from_user", "cklaus")), str(body.get("to_user", "")), int(body.get("offer_gold", 0)), str(body.get("request_item_id", "")), int(body.get("request_qty", 1)))
                    elif self.path == "/v1/rpg/craft":
                        out = _get_rpg_7day_store().craft_item(str(body.get("user_id", "cklaus")), str(body.get("recipe_id", "")))
                    else:
                        self._send(404, "application/json", json.dumps({"error": "unknown rpg endpoint"}).encode("utf-8"))
                        return
                    self._send(200, "application/json", json.dumps(out).encode("utf-8"))
                except ValueError as exc:
                    self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self._send(500, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
                return
            else:
                if length > 0:
                    try:
                        self.rfile.read(min(length, 1024 * 1024))
                    except Exception:
                        pass
                self._send(404, "application/json", b'{"error":"unsupported endpoint"}')
                return
            raw_in = self.rfile.read(length)
            try:
                body = json.loads(raw_in.decode("utf-8"))
            except Exception as exc:
                self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                return
            sw = _HandlerStreamWriter(self) if bool(body.get("stream", False)) else None
            code, ctype, raw_out, extra = engine.handle_inference(shape, body, in_hdrs, stream_writer=sw)
            if sw is not None and sw.headers_sent:
                sw.finish()
                return
            self._send(code, ctype, raw_out, extra)

    return Handler


def _run_self_test() -> int:
    _SELF_OK = True
    _wrong_acc = 0

    def _check(name: str, cond: bool) -> None:
        nonlocal _SELF_OK
        if not cond:
            _SELF_OK = False
            print(f"[self-test] FAIL: {name}", file=sys.stderr)

    # --- Check 1: AST structural check on Handler.do_POST ---
    src_path = Path(__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))

    def _find_make_handler(node: ast.AST):
        for n in ast.walk(node):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "make_handler":
                return n
        return None

    mh = _find_make_handler(tree)
    _check("make_handler found in AST", mh is not None)
    handler_cls = None
    do_post_fn = None
    if mh is not None:
        for n in ast.walk(mh):
            if isinstance(n, ast.ClassDef) and n.name == "Handler":
                handler_cls = n
                for m in n.body:
                    if isinstance(m, ast.FunctionDef) and m.name == "do_POST":
                        do_post_fn = m
                        break
                break
    _check("Handler.do_POST found in AST", do_post_fn is not None)
    if do_post_fn is not None:
        # Locate the main inference dispatch chain starting at `/v1/messages` and verify:
        #   1) It terminates in a final `else:` block calling `self._send(404, ...)` and returning.
        #   2) There is NO stray `if` statement between this chain and `raw_in = self.rfile.read(length)`
        #      (which would split the `if/elif/else` chain and send `/v1/messages` + `/v1/chat/completions` to 404).
        msg_idx = -1
        for idx, stmt in enumerate(do_post_fn.body):
            if isinstance(stmt, ast.If) and "/v1/messages" in ast.unparse(stmt.test):
                msg_idx = idx
                break
        chain_found = False
        no_stray_after = False
        if msg_idx >= 0:
            cur = do_post_fn.body[msg_idx]
            while isinstance(cur, ast.If) and cur.orelse:
                if len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
                    cur = cur.orelse[0]
                else:
                    else_src = "\n".join(ast.unparse(s) for s in cur.orelse)
                    if "404" in else_src and isinstance(cur.orelse[-1], ast.Return):
                        chain_found = True
                    break
            next_stmt = do_post_fn.body[msg_idx + 1] if (msg_idx + 1) < len(do_post_fn.body) else None
            no_stray_after = (next_stmt is not None) and (not isinstance(next_stmt, ast.If)) and ("rfile.read" in ast.unparse(next_stmt))
        _check("dispatch chain terminates with final else/404", chain_found)
        _check("no stray top-level If splitting dispatch chain", no_stray_after)

    # --- Check 2: in-process dispatch check with mock engine ---
    class _MockEngine:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        def handle_inference(self, api_shape: str, body: dict, incoming_headers: dict, stream_writer=None):
            self.calls.append((api_shape, json.dumps(body)))
            payload = json.dumps({"ok": True, "shape": api_shape}).encode("utf-8")
            return (200, "application/json", payload, {})

    _mock = _MockEngine()
    Handler = make_handler(_mock)

    def _dispatch(path: str, body: dict):
        body_bytes = json.dumps(body).encode("utf-8")

        class _Handler(Handler):
            def __init__(self) -> None:
                self.rfile = io.BytesIO(body_bytes)
                self.wfile = io.BytesIO()
                self.request_version = "HTTP/1.0"
                self._response_code = 0
                self._headers_out: list[tuple[str, str]] = []

            def handle(self) -> None:
                self.path = path
                self.headers = {
                    "Content-Length": str(len(body_bytes)),
                    "Content-Type": "application/json",
                }
                try:
                    self.do_POST()
                except Exception as exc:  # noqa: BLE001
                    self._response_code = 500
                    self._headers_out.append(("X-Self-Error", str(exc)))
                    self.wfile.write(str(exc).encode("utf-8"))

            def send_response(self, code: int) -> None:
                self._response_code = code

            def send_header(self, k: str, v: str) -> None:
                self._headers_out.append((k, v))

            def end_headers(self) -> None:
                pass

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

        h = _Handler()
        h.handle()
        return h

    _check("POST /v1/messages dispatches to engine", _dispatch("/v1/messages", {"model": "fusen", "messages": []})._response_code == 200)
    _check("POST /v1/chat/completions dispatches to engine", _dispatch("/v1/chat/completions", {"model": "fusen", "messages": []})._response_code == 200)
    _unknown = _dispatch("/v1/unknown-route", {"model": "fusen"})
    _check("POST /v1/unknown-route returns 404", _unknown._response_code == 404)
    _check("unknown-route body says unsupported endpoint", b"unsupported endpoint" in _unknown.wfile.getvalue())

    # --- Check 3: Research TKG grounding injection (hermetic FTS5 temp DB) ---
    import tempfile as _tf
    _rtkg_db_path: Path | None = None
    try:
        _rtkg_fd, _rtkg_db_str = _tf.mkstemp(suffix=".sqlite")
        os.close(_rtkg_fd)
        _rtkg_db_path = Path(_rtkg_db_str)
        _conn = sqlite3.connect(str(_rtkg_db_path))
        _conn.execute("CREATE TABLE papers (paper_id TEXT PRIMARY KEY, published TEXT, hf_upvotes INTEGER, title TEXT, code_urls_json TEXT, summary TEXT, priority_score REAL DEFAULT 0.0)")
        _conn.execute("CREATE VIRTUAL TABLE papers_fts USING fts5(paper_id UNINDEXED, title, summary)")
        _conn.execute("INSERT INTO papers VALUES ('2401.00001', '2024-01-01T00:00:00Z', 42, 'Transformer Architecture Benchmark: Latest Research on Papers', '[]', 'We evaluate the latest transformer architecture benchmark for research papers.', 0.0)")
        _conn.execute("INSERT INTO papers_fts VALUES ('2401.00001', 'Transformer Architecture Benchmark: Latest Research on Papers', 'We evaluate the latest transformer architecture benchmark for research papers.')")
        _conn.commit()
        _conn.close()

        # Research prompt should inject grounding
        _rt_body = {"messages": [{"role": "user", "content": "What is the latest transformer architecture benchmark paper on arxiv?"}]}
        _rt_new, _rt_meta = inject_research_tkg_grounding_into_body(
            _rt_body, db_path=_rtkg_db_path, force=True, api_shape="openai",
        )
        _check("rtkg: research prompt gets hits", _rt_meta["hits"] == 1)
        # Grounding must land in the LAST USER message, never the system prompt (prefix-cache preservation)
        _check("rtkg: grounding block injected into last user message", "[RESEARCH TKG GROUNDING]" in str(_rt_new["messages"][-1].get("content", "")))
        _check("rtkg: system prompt remains unchanged", all(
            not (isinstance(_m, dict) and str(_m.get("role") or "").strip().lower() == "system")
            or "[RESEARCH TKG GROUNDING]" not in str(_m.get("content", ""))
            for _m in _rt_new.get("messages", [])
        ) and len(_rt_new.get("messages", [])) == 1)

        # Unrelated greeting should not trigger
        _rt_greet = {"messages": [{"role": "user", "content": "hello how are you"}]}
        _rt_g_new, _rt_g_meta = inject_research_tkg_grounding_into_body(
            _rt_greet, db_path=_rtkg_db_path, api_shape="openai",
        )
        _check("rtkg: greeting skipped", _rt_g_meta["hits"] == 0)

        # Idempotent: second call on already-grounded body must not double-inject
        _rt_body2, _rt_meta2 = inject_research_tkg_grounding_into_body(
            _rt_new, db_path=_rtkg_db_path, force=True, api_shape="openai",
        )
        _check("rtkg: idempotent on second call", _rt_meta2["hits"] == 0)
        _check("rtkg: idempotent: no double-injected grounding block",
               str((_rt_body2 or _rt_new)["messages"][-1].get("content", "")).count("[RESEARCH TKG GROUNDING]") == 1)
        _check("rtkg: idempotent: no extra messages added", len((_rt_body2 or _rt_new).get("messages", [])) == 1)
    except Exception as _rtkg_exc:
        _check(f"rtkg: unexpected error {_rtkg_exc}", False)
    finally:
        if _rtkg_db_path is not None:
            try:
                _rtkg_db_path.unlink(missing_ok=True)
            except Exception:
                pass

    # --- Check 3b: Theorem TKG grounding injection (hermetic FTS5 temp DB) ---
    _ttkg_db_path: Path | None = None
    try:
        _ttkg_fd, _ttkg_db_str = _tf.mkstemp(suffix=".sqlite")
        os.close(_ttkg_fd)
        _ttkg_db_path = Path(_ttkg_db_str)
        _conn = sqlite3.connect(str(_ttkg_db_path))
        _conn.execute(
            "CREATE TABLE theorems("
            "theorem_id TEXT PRIMARY KEY, paper_id TEXT, paper_title TEXT, published TEXT,"
            " kind TEXT, label TEXT, hypotheses TEXT, conclusion TEXT, statement_latex TEXT,"
            " proof_strategy TEXT, techniques_json TEXT, uses_labels_json TEXT,"
            " lean4_status TEXT, lean4_file TEXT, priority_score REAL)"
        )
        _conn.execute(
            "CREATE VIRTUAL TABLE theorems_fts USING fts5("
            "theorem_id UNINDEXED, paper_id, title, kind, hypotheses, conclusion, proof_strategy, techniques)"
        )
        _conn.execute(
            "INSERT INTO theorems VALUES("
            "'2401.00001__spectral_norm_1', '2401.00001', 'Spectral Norm Bounds for Matrix Concentration',"
            " '2024-01-01T00:00:00Z', 'theorem', 'thm:spectralnorm',"
            " 'For a random matrix with independent entries and spectral norm bounded by the coherence parameter',"
            " 'the spectral norm concentrates around its mean with sub-Gaussian tail bound',"
            " '\\\\|A\\\\|_{op} \\\\leq C\\\\sqrt{n}',"
            " 'Apply the non-commutative Khintchine inequality and a union bound over an epsilon-net; induction on rank',"
            " '[]', '[]', 'formalization_queued', NULL, 0.7)"
        )
        _conn.execute(
            "INSERT INTO theorems_fts VALUES("
            "'2401.00001__spectral_norm_1', '2401.00001',"
            " 'Spectral Norm Bounds for Matrix Concentration', 'theorem',"
            " 'For a random matrix with independent entries and spectral norm bounded by the coherence parameter',"
            " 'the spectral norm concentrates around its mean with sub-Gaussian tail bound',"
            " 'Apply the non-commutative Khintchine inequality and a union bound over an epsilon-net; induction on rank',"
            " 'spectral norm concentration')"
        )
        _conn.commit()
        _conn.close()

        # Theorem/proof prompt should inject theorem grounding
        _tt_body = {"messages": [{"role": "user", "content": "prove the spectral norm bound theorem"}]}
        _tt_new, _tt_meta = inject_research_tkg_grounding_into_body(
            _tt_body, theorem_db_path=_ttkg_db_path, force=True, api_shape="openai",
        )
        _check("ttkg: theorem prompt gets theorem_hits == 1", _tt_meta.get("theorem_hits") == 1)
        # Grounding must land in the LAST USER message, never the system prompt (prefix-cache preservation)
        _check("ttkg: theorem grounding block injected into last user message", "[THEOREM TKG GROUNDING]" in str(_tt_new["messages"][-1].get("content", "")))
        _check("ttkg: system prompt remains unchanged", all(
            not (isinstance(_m, dict) and str(_m.get("role") or "").strip().lower() == "system")
            or "[THEOREM TKG GROUNDING]" not in str(_m.get("content", ""))
            for _m in _tt_new.get("messages", [])
        ) and len(_tt_new.get("messages", [])) == 1)

        # Unrelated greeting should not trigger theorem grounding
        _tt_greet = {"messages": [{"role": "user", "content": "hello how are you"}]}
        _tt_g_new, _tt_g_meta = inject_research_tkg_grounding_into_body(
            _tt_greet, theorem_db_path=_ttkg_db_path, api_shape="openai",
        )
        _check("ttkg: greeting theorem_hits == 0", _tt_g_meta.get("theorem_hits") == 0)

        # Idempotent: second call on already-grounded body must not double-inject
        _tt_body2, _tt_meta2 = inject_research_tkg_grounding_into_body(
            _tt_new, theorem_db_path=_ttkg_db_path, force=True, api_shape="openai",
        )
        _check("ttkg: idempotent on second call", _tt_meta2.get("theorem_hits") == 0)
        _check("ttkg: idempotent: no double-injected grounding block",
               str((_tt_body2 or _tt_new)["messages"][-1].get("content", "")).count("[THEOREM TKG GROUNDING]") == 1)
        _check("ttkg: idempotent: no extra messages added", len((_tt_body2 or _tt_new).get("messages", [])) == 1)
    except Exception as _ttkg_exc:
        _check(f"ttkg: unexpected error {_ttkg_exc}", False)
    finally:
        if _ttkg_db_path is not None:
            try:
                _ttkg_db_path.unlink(missing_ok=True)
            except Exception:
                pass

    # --- Check 4: canonicalize_tool_arguments repairs bash aliases and sorts keys ---
    try:
        _cta_bash_cmd = canonicalize_tool_arguments("bash", {"cmd": "ls"})
        _cta_bash_cmd_parsed = json.loads(_cta_bash_cmd)
        _check("cta: bash {'cmd':'ls'} -> {'command':'ls'}", _cta_bash_cmd_parsed == {"command": "ls"})

        _cta_plain_str = canonicalize_tool_arguments("bash", "echo hi")
        _cta_plain_str_parsed = json.loads(_cta_plain_str)
        _check("cta: plain string 'echo hi' -> {'command':'echo hi'}", _cta_plain_str_parsed == {"command": "echo hi"})

        _cta_sort = canonicalize_tool_arguments("read_file", {"z": 1, "a": 2, "m": 3})
        _check("cta: JSON keys sorted deterministically", _cta_sort == '{"a":2,"m":3,"z":1}')

        _cta_fenced = canonicalize_tool_arguments("bash", '```json\n{"cmd": "pwd"}\n```')
        _cta_fenced_parsed = json.loads(_cta_fenced)
        _check("cta: fenced JSON bash alias repaired", _cta_fenced_parsed == {"command": "pwd"})

        _cta_non_bash_plain = canonicalize_tool_arguments("read_file", "not json")
        _check("cta: non-bash plain string -> {}", _cta_non_bash_plain == "{}")
    except Exception as _cta_exc:
        _check(f"cta: unexpected error {_cta_exc}", False)

    # wrong acceptance: only two inference endpoints should hit handle_inference
    _wrong_acc = max(0, len(_mock.calls) - 2)

    print(json.dumps({
        "self_test_pass": _SELF_OK,
        "WrongAcc": _wrong_acc,
        "checks": {
            "ast_structural": _SELF_OK,
            "messages_dispatched": len(_mock.calls) >= 1,
            "chat_completions_dispatched": len(_mock.calls) == 2,
            "unknown_route_404": _unknown._response_code == 404,
        },
    }, indent=2), flush=True)

    return 0 if _SELF_OK else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Fusen Virtual Meta-Model Router (:18496)")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--gpu0-url", default=DEFAULT_GPU0_URL)
    ap.add_argument("--loopgate-url", default=DEFAULT_LOOPGATE_URL)
    ap.add_argument(
        "--unix-socket",
        default=os.environ.get("FUSEN_UNIX_SOCKET", ""),
        help="Optional AF_UNIX Unix Domain Socket path (e.g. /run/axon/fusen.sock); disabled by default.",
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run hermetic self-test (AST + in-process dispatch checks) and exit.",
    )
    args = ap.parse_args()

    if args.self_test:
        return _run_self_test()

    engine = FusenRouterEngine(gpu0_url=args.gpu0_url, loopgate_url=args.loopgate_url, start_poller=True)
    unix_server: ThreadingUnixHTTPServer | None = None
    unix_thread: threading.Thread | None = None
    if args.unix_socket:
        unix_server = create_unix_http_server(args.unix_socket, engine)
        unix_thread = threading.Thread(target=unix_server.serve_forever, name="fusen-unix-listener", daemon=True)
        unix_thread.start()

    ready_evt: dict[str, Any] = {
        "event": "fusen_router_ready",
        "listen": f"http://{args.host}:{args.port}",
        "models": [m["id"] for m in FUSEN_MODELS],
    }
    if args.unix_socket:
        ready_evt["unix_socket"] = args.unix_socket
    print(json.dumps(ready_evt), flush=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if unix_server is not None:
            unix_server.shutdown()
            unix_server.server_close()
            try:
                if os.path.exists(args.unix_socket):
                    os.unlink(args.unix_socket)
            except OSError:
                pass
        engine.close()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
