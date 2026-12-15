#!/usr/bin/env python3
"""CereWorld Multi-Tenant World Lobby, 5-Tier RBAC, Invites & Steam-Style World Profiles.

Built directly on top of WorldPack v1 (cereworld_worldpack_config.py):
  - Strictly 1 Owner per world + configurable Admin, Contributor, Moderator, and Member roles
  - Expiring, role-scoped Invite Links (create / accept / revoke)
  - Verified playtime tracking per (world_id, player_id)
  - Player Reviews (Recommended thumbs-up / Not Recommended thumbs-down) stamped with playtime
  - Deduplicated community Helpfulness Voting ("Was this review helpful? Yes / No")
  - Storefront World Lobby UI (/v1/worlds/lobby) & Steam-style World Profile UI (/v1/worlds/<id>)
"""
from __future__ import annotations

import argparse
import copy
import html as _html
import json
import os
import re
import secrets
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

try:
    from cereworld_worldpack_config import (  # type: ignore[import-not-found]
        DEFAULT_CHAT_CONFIG, DEFAULT_WORLDPACKS,
        WorldPackStore,
        _is_forbidden_text,
        sanitize_world_id,
    )
except ImportError:
    import sys as _sys

    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from cereworld_worldpack_config import (  # type: ignore[import-not-found]
        DEFAULT_CHAT_CONFIG, DEFAULT_WORLDPACKS,
        WorldPackStore,
        _is_forbidden_text,
        sanitize_world_id,
    )

SCHEMA = "cereworld.world_tenant.v1"

ROLES: tuple[str, ...] = ("member", "moderator", "contributor", "admin", "owner")
ROLE_RANK: dict[str, int] = {
    "member": 1,
    "moderator": 2,
    "contributor": 3,
    "admin": 4,
    "owner": 5,
}
ROLE_PERMISSIONS: dict[str, frozenset[str]] = {
    "member": frozenset({"play", "review", "vote"}),
    "moderator": frozenset({"play", "review", "vote", "moderate_reviews", "moderate_players"}),
    "contributor": frozenset({"play", "review", "vote", "edit_world", "moderate_players"}),
    "admin": frozenset({
        "play", "review", "vote", "edit_world", "moderate_reviews", "moderate_players",
        "edit_config", "create_invite", "manage_members",
    }),
    "owner": frozenset({
        "play", "review", "vote", "edit_world", "moderate_reviews", "moderate_players",
        "edit_config", "create_invite", "manage_members",
        "manage_admins", "transfer_ownership", "delete_world",
    }),
}

VALID_USER_ID = re.compile(r"^[a-zA-Z0-9_.-]{1,48}$")
VALID_VISIBILITY = frozenset({"public", "unlisted", "invite_only"})

FLAG_FEATURE_LABELS: dict[str, str] = {
    "sky_dome": "3D Atmospheric Sky & Starfield",
    "realtime_shadows": "Real-Time 1024px Soft Shadows",
    "bloom_postfx": "HDR Bloom & Filmic Post-FX",
    "survival_building": "In-World Survival Base Building",
    "epistemic_rumors": "Twin-Town Epistemic Rumors",
    "wfc_dungeon": "Procedural WFC Dungeons",
    "ghost_futures": "10s Counterfactual Ghost Futures",
    "vehicle_driving": "Drivable 3D Vehicles",
    "playable_avatar": "Playable 3rd-Person Avatar",
    "world_audio": "3D Spatial Audio & Adaptive Music",
    "roaming_npcs": "Autonomous Roaming Town NPCs",
    "prompt_bar": "Live Prompt-to-3D World Builder",
}


def sanitize_user_id(user_id: str) -> str:
    if not isinstance(user_id, str):
        raise ValueError("user_id must be a string")
    u = user_id.strip()
    if ".." in u or "/" in u or "\\" in u or not VALID_USER_ID.fullmatch(u):
        raise ValueError(f"invalid user_id: {user_id!r}")
    return u.lower()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso_now() -> str:
    return _utc_now().isoformat()


def _compute_rating_summary(reviews: list[dict[str, Any]]) -> dict[str, Any]:
    visible = [r for r in reviews if not r.get("hidden", False)]
    total = len(visible)
    pos = sum(1 for r in visible if bool(r.get("recommended")))
    neg = total - pos
    pct = round((pos / total) * 100.0, 1) if total > 0 else 0.0
    if total == 0:
        label = "No Reviews Yet"
    elif pct >= 95.0 and total >= 5:
        label = "Overwhelmingly Positive"
    elif pct >= 80.0:
        label = "Very Positive"
    elif pct >= 70.0:
        label = "Mostly Positive"
    elif pct >= 45.0:
        label = "Mixed"
    else:
        label = "Mostly Negative"
    return {
        "total_reviews": total,
        "positive_count": pos,
        "negative_count": neg,
        "positive_pct": pct,
        "rating_label": label,
    }


def _derive_top_features(worldpack: dict[str, Any], custom: list[str] | None = None) -> list[str]:
    feats: list[str] = list(custom or [])
    flags = worldpack.get("feature_flags") or {}
    for k, label in FLAG_FEATURE_LABELS.items():
        if flags.get(k) and label not in feats:
            feats.append(label)
    return feats[:8]


def _seed_defaults() -> dict[str, dict[str, Any]]:
    return {
        "aethergate_frontier": {
            "world_id": "aethergate_frontier",
            "title": "Aethergate Frontier",
            "gameplay_type": "Open-World RPG & AI Sandbox",
            "description": (
                "Explore four connected districts — Emerald Sanctum, Starlight Observatory, Obsidian Arena, "
                "and Twilight Bazaar. Build bases from harvested stone and obsidian, drive the UV-textured Crimson GT, "
                "intercept fleeing rumor couriers before allied towns turn hostile, and preview 10-second counterfactual Ghost Futures."
            ),
            "release_date": "2026-12-11",
            "version": "v2.4",
            "visibility": "public",
            "owner_id": "cklaus",
            "thumbnail_url": "/v1/media/files/thumb_aethergate_frontier.jpg",
            "trailer_url": "/v1/media/files/melete_zimage_wan2_2_cinema.mp4",
            "trailer_duration_label": "1:18 Cinematic Trailer",
            "photos": [
                {"url": "/v1/media/files/world_aethergate_cover.png", "caption": "Emerald Sanctum live WebGL2 vista with UV-textured Mel & Crimson GT"},
                {"url": "/v1/media/files/melete_avatar_layerB_zimage.png", "caption": "Melete — Emerald Guardian photoreal Z-Image-Turbo hero render"},
                {"url": "/v1/media/files/cereworld_v2_layerB_zimage_arena.png", "caption": "Obsidian Arena Layer-B photoreal atmosphere"},
                {"url": "/v1/media/files/cereworld_cinema_neon_horizon_musicgen_20261211T153445Z_contact.png", "caption": "Multi-shot cinema storyboard & soundtrack preview"},
            ],
            "top_features": [
                "UV-Textured Photoreal 3D Heroes & Vehicles",
                "Live Prompt-to-3D World Builder",
                "Twin-Town Epistemic Rumor Propagation",
                "In-World Survival Base Building",
                "10s Counterfactual Ghost Futures",
                "Real-Time 1024px Soft Shadows & Sky Dome",
            ],
            "members": {
                "cklaus": {"user_id": "cklaus", "display_name": "cklaus", "role": "owner", "joined_at": "2026-12-11T12:00:00+00:00"},
                "melete_ai": {"user_id": "melete_ai", "display_name": "Melete (Guardian AI)", "role": "admin", "joined_at": "2026-12-11T12:05:00+00:00"},
                "kael_builder": {"user_id": "kael_builder", "display_name": "Kael", "role": "contributor", "joined_at": "2026-12-11T13:10:00+00:00"},
                "lyra_mod": {"user_id": "lyra_mod", "display_name": "Lyra", "role": "moderator", "joined_at": "2026-12-11T14:00:00+00:00"},
                "orion_scout": {"user_id": "orion_scout", "display_name": "Orion", "role": "member", "joined_at": "2026-12-11T15:20:00+00:00"},
            },
            "playtime_minutes": {
                "cklaus": 940.0,
                "kael_builder": 612.0,
                "lyra_mod": 384.0,
                "orion_scout": 215.0,
                "sable_trader": 168.0,
            },
            "invites": {},
            "ai_agents_count": 9,
            "max_server_size": 16,
            "total_visits": 1240,
            "favorites": ['cklaus', 'kael_builder'],
            "content_maturity": 'Mild Fantasy',
            "voice_chat_enabled": True,
            "supported_devices": ['Desktop WebGL2', 'Gamepad', 'Mobile'],
            "updated_at": '2026-12-11',
            "changelog": [{'version': 'v2.4', 'date': '2026-12-11', 'notes': 'Added Twilight Bazaar, UV-textured Crimson GT, Ghost Futures'}],
            "active_sessions": {},
            "shards": {'shard_1': {'shard_id': 'shard_1', 'label': 'Public Arena', 'visibility': 'public', 'creator_id': 'cklaus', 'capacity': 16}},
            "reviews": [
                {
                    "review_id": "rev_af_1",
                    "world_id": "aethergate_frontier",
                    "author_id": "kael_builder",
                    "author_name": "Kael",
                    "recommended": True,
                    "body": (
                        "Intercepting a Bazaar courier on the bridge before he could warn Obsidian Arena is one of the coolest "
                        "emergent mechanics I have ever played. Plus typing 'red sports car' and immediately jumping in to drive around Sanctum feels magical."
                    ),
                    "playtime_hours": 10.2,
                    "created_at": "2026-12-11T18:10:00+00:00",
                    "updated_at": "2026-12-11T18:10:00+00:00",
                    "helpful_yes": 24,
                    "helpful_no": 1,
                    "voters": {},
                    "hidden": False,
                },
                {
                    "review_id": "rev_af_2",
                    "world_id": "aethergate_frontier",
                    "author_id": "orion_scout",
                    "author_name": "Orion",
                    "recommended": True,
                    "body": (
                        "The new 3D starfield sky dome, soft shadows, and Mel's UV-textured armor lifted the atmosphere massively. "
                        "Survival base building + Ghost Futures preview make exploring the WFC dungeons super replayable."
                    ),
                    "playtime_hours": 3.6,
                    "created_at": "2026-12-11T19:45:00+00:00",
                    "updated_at": "2026-12-11T19:45:00+00:00",
                    "helpful_yes": 15,
                    "helpful_no": 0,
                    "voters": {},
                    "hidden": False,
                },
                {
                    "review_id": "rev_af_3",
                    "world_id": "aethergate_frontier",
                    "author_id": "sable_trader",
                    "author_name": "Sable",
                    "recommended": True,
                    "body": (
                        "Love that you can export the entire world as a JSON WorldPack and remix it with friends. "
                        "Would love even more interior furniture blueprints in the next drop!"
                    ),
                    "playtime_hours": 2.8,
                    "created_at": "2026-12-11T20:30:00+00:00",
                    "updated_at": "2026-12-11T20:30:00+00:00",
                    "helpful_yes": 9,
                    "helpful_no": 1,
                    "voters": {},
                    "hidden": False,
                },
            ],
        },
        "sunset_speedway": {
            "world_id": "sunset_speedway",
            "title": "Sunset Speedway",
            "gameplay_type": "Arcade Racing & 3D Driving",
            "description": (
                "A golden-hour driving showcase running on the exact same CereWorld engine via a downloadable WorldPack config. "
                "Drop straight behind the wheel of the UV-textured Crimson GT Coupe with warm sunset lighting, drift physics, "
                "and zero RPG clutter."
            ),
            "release_date": "2026-12-11",
            "version": "v1.0",
            "visibility": "public",
            "owner_id": "cklaus",
            "thumbnail_url": "/v1/media/files/thumb_sunset_speedway.jpg",
            "trailer_url": "/v1/media/files/cereworld_cinema_neon_horizon_musicgen_20261211T153445Z.mp4",
            "trailer_duration_label": "1:05 Golden-Hour Showcase",
            "photos": [
                {"url": "/v1/media/files/world_sunset_speedway_cover.png", "caption": "Golden Sunset Speedway with amber HUD & Crimson GT Coupe"},
                {"url": "/v1/media/files/cereworld_cinema_cyberpunk_crisp_v2_20261211T154223Z_contact.png", "caption": "High-speed night & sunset lighting shots"},
                {"url": "/v1/media/files/avatar_kael_obsidian_vanguard_zimage.png", "caption": "Driver avatar portrait in Avatar Studio"},
            ],
            "top_features": [
                "Instant Click-to-Drive Crimson GT Coupe",
                "60 FPS Ackermann Steering & Handbrake Drift",
                "Golden Sunset Atmospheric Sky Dome",
                "Zero-Clutter Racing HUD (Config-Driven)",
                "Dynamic WebAudio Engine RPM Synth",
            ],
            "members": {
                "cklaus": {"user_id": "cklaus", "display_name": "cklaus", "role": "owner", "joined_at": "2026-12-11T15:00:00+00:00"},
                "vega_driver": {"user_id": "vega_driver", "display_name": "Vega", "role": "contributor", "joined_at": "2026-12-11T16:15:00+00:00"},
            },
            "playtime_minutes": {"cklaus": 210.0, "vega_driver": 318.0},
            "invites": {},
            "ai_agents_count": 5,
            "max_server_size": 16,
            "total_visits": 485,
            "favorites": ['vega_driver'],
            "content_maturity": 'All Ages',
            "voice_chat_enabled": True,
            "supported_devices": ['Desktop WebGL2', 'Gamepad'],
            "updated_at": '2026-12-11',
            "changelog": [{'version': 'v1.0', 'date': '2026-12-11', 'notes': 'Initial golden-hour racing showcase'}],
            "active_sessions": {},
            "shards": {'shard_1': {'shard_id': 'shard_1', 'label': 'Public Circuit', 'visibility': 'public', 'creator_id': 'cklaus', 'capacity': 16}},
            "reviews": [
                {
                    "review_id": "rev_ss_1",
                    "world_id": "sunset_speedway",
                    "author_id": "vega_driver",
                    "author_name": "Vega",
                    "recommended": True,
                    "body": "Crazy that this entire racing mood, golden sky, and trimmed HUD comes from a 3 KB JSON WorldPack. Drifting around the Sanctum ring feels super responsive.",
                    "playtime_hours": 5.3,
                    "created_at": "2026-12-11T20:15:00+00:00",
                    "updated_at": "2026-12-11T20:15:00+00:00",
                    "helpful_yes": 12,
                    "helpful_no": 0,
                    "voters": {},
                    "hidden": False,
                },
            ],
        },
        "zen_sanctuary": {
            "world_id": "zen_sanctuary",
            "title": "Zen Sanctuary",
            "gameplay_type": "Architectural Survival Builder",
            "description": (
                "A calm, minimalist architectural sandbox where combat and rumor systems are disabled by feature flag. "
                "Focus purely on designing stone sanctuaries, glowing crystal gardens, and serene bridges under the starlight sky."
            ),
            "release_date": "2026-12-11",
            "version": "v1.0",
            "visibility": "public",
            "owner_id": "cklaus",
            "thumbnail_url": "/v1/media/files/thumb_zen_sanctuary.jpg",
            "trailer_url": "/v1/media/files/cereworld_cinema_cyberpunk_crisp_v2_20261211T154223Z.mp4",
            "trailer_duration_label": "1:12 Calm Architecture Tour",
            "photos": [
                {"url": "/v1/media/files/cereworld_v2_layerB_zimage_arena.png", "caption": "Serene Obsidian Courtyard & Starlight Dome"},
                {"url": "/v1/media/files/avatar_lyra_neon_alchemist_zimage.png", "caption": "Architect Avatar Preset"},
                {"url": "/v1/media/files/world_aethergate_cover.png", "caption": "Sanctum Plaza nocturnal lighting"},
            ],
            "top_features": [
                "Peaceful Zero-Combat Feature-Flag Mode",
                "Survival Socket-Snapping Base Builder",
                "Minimalist Low-Occlusion Sky-Blue HUD",
                "Portable WorldPack JSON Export & Remix",
            ],
            "members": {
                "cklaus": {"user_id": "cklaus", "display_name": "cklaus", "role": "owner", "joined_at": "2026-12-11T16:00:00+00:00"},
                "lyra_mod": {"user_id": "lyra_mod", "display_name": "Lyra", "role": "admin", "joined_at": "2026-12-11T16:30:00+00:00"},
            },
            "playtime_minutes": {"cklaus": 140.0, "lyra_mod": 275.0},
            "invites": {},
            "ai_agents_count": 3,
            "max_server_size": 16,
            "total_visits": 310,
            "favorites": ['lyra_mod'],
            "content_maturity": 'All Ages',
            "voice_chat_enabled": True,
            "supported_devices": ['Desktop WebGL2', 'Mobile'],
            "updated_at": '2026-12-11',
            "changelog": [{'version': 'v1.0', 'date': '2026-12-11', 'notes': 'Initial peaceful architectural builder'}],
            "active_sessions": {},
            "shards": {'shard_1': {'shard_id': 'shard_1', 'label': 'Public Sanctuary', 'visibility': 'public', 'creator_id': 'cklaus', 'capacity': 16}},
            "reviews": [
                {
                    "review_id": "rev_zs_1",
                    "world_id": "zen_sanctuary",
                    "author_id": "lyra_mod",
                    "author_name": "Lyra",
                    "recommended": True,
                    "body": "My favorite chill builder world. Turning off combat/rumors via WorldPack flags makes it feel like a cozy architectural studio.",
                    "playtime_hours": 4.6,
                    "created_at": "2026-12-11T20:50:00+00:00",
                    "updated_at": "2026-12-11T20:50:00+00:00",
                    "helpful_yes": 8,
                    "helpful_no": 0,
                    "voters": {},
                    "hidden": False,
                },
            ],
        },
        "taste_arena": {
            "world_id": "taste_arena",
            "title": "Taste Arena (Hot or Not)",
            "gameplay_type": "3D Taste Gallery & A/B Arena",
            "description": (
                "Compare 2 soundtracks, 2-4 rotating 3D characters, landmarks & VFX in Hot-or-Not or A/B duels "
                "to earn Gold/XP and grow CereWorld Taste TKG."
            ),
            "release_date": "2026-12-13",
            "version": "v1.0",
            "owner_id": "cklaus",
            "thumbnail_url": "/v1/media/files/thumb_taste_arena.jpg?v=20261214b",
            "members": {"cklaus": "owner"},
            "default_shard": "shard_1",
            "shards": {
                "shard_1": {
                    "shard_id": "shard_1",
                    "label": "Main Tasting Hall",
                    "visibility": "public",
                    "creator_id": "cklaus",
                    "capacity": 24,
                },
            },
            "active_sessions": {},
            "reviews": [],
            "invites": {},
            "favorites": ["cklaus"],
            "playtime_minutes": {"cklaus": 15.0},
            "ai_agents_count": 4,
            "max_server_size": 24,
            "total_visits": 42,
            "content_maturity": "All Ages",
            "voice_chat_enabled": True,
            "supported_devices": ["Desktop WebGL2", "Mobile"],
            "updated_at": "2026-12-13",
            "changelog": [
                {
                    "version": "v1.0",
                    "date": "2026-12-13",
                    "notes": "Launch 3D Taste Arena with Soundtrack Duel, 2-4 Character Turntables, Hot-or-Not & Bradley-Terry Elo",
                },
            ],
        },
        "founders_campus": {
            "world_id": "founders_campus",
            "title": "Venture City — Founders Campus",
            "gameplay_type": "3D Spatial Startup Campus & Demo Day",
            "description": (
                "Meet founders, investors, and mentors in a sunlit waterfront 3D campus: pitch live with "
                "WebRTC screen-share in the Demo Day Auditorium, chat with natural spatial proximity audio, "
                "meet privately in soundproof Mentor Pods, or jump via Matrix portals to every world."
            ),
            "release_date": "2026-12-14",
            "version": "v1.0",
            "visibility": "public",
            "owner_id": "cklaus",
            "thumbnail_url": "/v1/media/files/thumb_founders_campus.jpg?v=20261214b",
            "top_features": [
                "Demo Day 3D Auditorium + Live Screen Share",
                "Soundproof Glass Mentor Pods",
                "Spatial Proximity Audio & Polyglot Babel-Fish",
                "Matrix Construct Multi-World Portals",
            ],
            "members": {
                "cklaus": {
                    "user_id": "cklaus",
                    "display_name": "cklaus",
                    "role": "owner",
                    "joined_at": "2026-12-14T00:00:00Z",
                },
            },
            "voice_chat_enabled": True,
            "supported_devices": ["Desktop WebGL2", "Mobile"],
            "max_server_size": 60,
            "ai_agents_count": 6,
            "total_visits": 18,
            "content_maturity": "All Ages",
            "updated_at": "2026-12-14",
            "default_shard": "shard_1",
            "shards": {
                "shard_1": {
                    "shard_id": "shard_1",
                    "label": "Demo Day Plaza",
                    "visibility": "public",
                    "creator_id": "cklaus",
                    "capacity": 60,
                },
            },
            "active_sessions": {},
            "reviews": [],
            "invites": {},
            "favorites": ["cklaus"],
            "playtime_minutes": {"cklaus": 20.0},
            "changelog": [
                {
                    "version": "v1.0",
                    "date": "2026-12-14",
                    "notes": "Launch Venture City — Founders Campus with Demo Day Auditorium, Founder Studios, Soundproof Mentor Pods & Matrix Portals",
                },
            ],
        },
    }


DEFAULT_TENANTS: dict[str, dict[str, Any]] = _seed_defaults()


class WorldTenantStore:
    """Multi-tenant RBAC, signed invite links, playtime & player reviews store."""

    def __init__(
        self,
        state_dir: Path = Path("/var/lib/axon-forge/world_tenants"),
        worldpack_store: WorldPackStore | None = None,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.worldpack_store = worldpack_store if worldpack_store is not None else WorldPackStore()
        if _is_forbidden_text(str(self.state_dir)):
            raise ValueError("forbidden state_dir")

    def _safe_state_path(self, world_id: str) -> Path:
        wid = sanitize_world_id(world_id)
        p = (self.state_dir / f"{wid}.tenant.json").resolve()
        if self.state_dir.resolve() not in p.parents:
            raise ValueError(f"unsafe tenant path for {world_id!r}")
        return p

    def _atomic_write(self, dest: Path, data: dict[str, Any]) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(self.state_dir), prefix=dest.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, sort_keys=True)
            os.replace(tmp_name, dest)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def _enforce_single_owner(self, state: dict[str, Any]) -> None:
        owners = [uid for uid, m in state.get("members", {}).items() if m.get("role") == "owner"]
        if len(owners) != 1 or owners[0] != state.get("owner_id"):
            raise ValueError("tenant invariant violation: every world must have strictly 1 owner")

    def _load_state(self, world_id: str) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        fp = self._safe_state_path(wid)
        if fp.exists():
            loaded = json.loads(fp.read_text(encoding="utf-8"))
            if "chat" not in loaded or not isinstance(loaded.get("chat"), dict):
                loaded["chat"] = dict(DEFAULT_CHAT_CONFIG)
            return loaded
        if wid in DEFAULT_TENANTS:
            return copy.deepcopy(DEFAULT_TENANTS[wid])
        # Synthesize tenant record if a custom WorldPack exists without a tenant file yet
        wp = self.worldpack_store.get_worldpack(wid)
        return {
            "world_id": wid,
            "title": wp.get("title", wid),
            "gameplay_type": "Custom 3D World",
            "description": wp.get("description", "Custom CereWorld WorldPack."),
            "release_date": _utc_now().strftime("%Y-%m-%d"),
            "version": "v1.0",
            "visibility": "public",
            "owner_id": "cklaus",
            "thumbnail_url": (
                f"/v1/media/files/thumb_{wid}.jpg"
                if (Path("/var/lib/axon-forge/media") / f"thumb_{wid}.jpg").exists()
                else "/v1/media/files/world_aethergate_cover.png"
            ),
            "trailer_url": "/v1/media/files/melete_zimage_wan2_2_cinema.mp4",
            "trailer_duration_label": "1:18 World Preview",
            "photos": [{"url": "/v1/media/files/world_aethergate_cover.png", "caption": wp.get("title", wid)}],
            "top_features": _derive_top_features(wp),
            "members": {
                "cklaus": {"user_id": "cklaus", "display_name": "cklaus", "role": "owner", "joined_at": _iso_now()},
            },
            "playtime_minutes": {},
            "invites": {},
            "reviews": [],
            "chat": dict(DEFAULT_CHAT_CONFIG),
            "chat_messages": [],
            "muted_users": {},
            "kicked_users": {},
            "huddle_peers": {},
            "huddle_signals": [],
        }

    def _save_state(self, state: dict[str, Any]) -> None:
        self._enforce_single_owner(state)
        if _is_forbidden_text(json.dumps(state, sort_keys=True)):
            raise ValueError("forbidden GPU-1 or frozen-baseline reference detected")
        state["schema"] = SCHEMA
        self._atomic_write(self._safe_state_path(state["world_id"]), state)

    def get_role(self, world_id: str, user_id: str) -> str | None:
        st = self._load_state(world_id)
        uid = sanitize_user_id(user_id)
        m = st.get("members", {}).get(uid)
        return str(m["role"]) if m else None

    def has_permission(self, world_id: str, user_id: str, action: str) -> bool:
        role = self.get_role(world_id, user_id)
        if role is None:
            return False
        return action in ROLE_PERMISSIONS.get(role, frozenset())

    def create_tenant_world(
        self,
        world_id: str,
        title: str,
        owner_id: str,
        gameplay_type: str = "Open-World Sandbox",
        description: str = "",
        template_world_id: str = "aethergate_frontier",
        visibility: str = "public",
        accent: str = "",
    ) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        oid = sanitize_user_id(owner_id)
        if visibility not in VALID_VISIBILITY:
            raise ValueError(f"invalid visibility: {visibility!r}")
        if self._safe_state_path(wid).exists() or wid in DEFAULT_TENANTS:
            raise ValueError(f"world already exists: {wid!r}")
        tpl_id = sanitize_world_id(template_world_id)
        base_wp = self.worldpack_store.get_worldpack(tpl_id)
        new_wp = copy.deepcopy(base_wp)
        new_wp["world_id"] = wid
        new_wp["title"] = str(title or wid).strip()[:80]
        new_wp["description"] = str(description or f"Created by {oid} in CereWorld.").strip()[:600]
        if accent and re.fullmatch(r"^#[0-9a-fA-F]{6}$", accent.strip()):
            new_wp["ui"]["accent"] = accent.strip()
        new_wp["ui"]["brand_label"] = new_wp["title"].upper()[:24]
        saved_wp = self.worldpack_store.save_worldpack(wid, new_wp)

        tpl_tenant = DEFAULT_TENANTS.get(tpl_id, DEFAULT_TENANTS["aethergate_frontier"])
        state = {
            "schema": SCHEMA,
            "world_id": wid,
            "title": saved_wp["title"],
            "gameplay_type": str(gameplay_type or "Open-World Sandbox").strip()[:64],
            "description": saved_wp["description"],
            "release_date": _utc_now().strftime("%Y-%m-%d"),
            "version": "v1.0",
            "visibility": visibility,
            "owner_id": oid,
            "thumbnail_url": tpl_tenant["thumbnail_url"],
            "trailer_url": tpl_tenant["trailer_url"],
            "trailer_duration_label": tpl_tenant["trailer_duration_label"],
            "photos": copy.deepcopy(tpl_tenant["photos"]),
            "top_features": _derive_top_features(saved_wp),
            "members": {
                oid: {"user_id": oid, "display_name": oid, "role": "owner", "joined_at": _iso_now()},
            },
            "playtime_minutes": {oid: 15.0},
            "invites": {},
            "reviews": [],
        }
        self._save_state(state)
        return self.get_world_profile(wid)

    def set_member_role(self, world_id: str, actor_id: str, target_user_id: str, new_role: str) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        aid = sanitize_user_id(actor_id)
        tid = sanitize_user_id(target_user_id)
        role = str(new_role or "").strip().lower()
        if role not in ROLES:
            raise ValueError(f"invalid role: {new_role!r}")
        if role == "owner":
            raise ValueError("cannot assign 'owner' directly; use transfer_ownership() to preserve 1-owner invariant")

        st = self._load_state(wid)
        actor_role = (st.get("members", {}).get(aid) or {}).get("role")
        if actor_role not in ("owner", "admin"):
            raise PermissionError(f"user {aid!r} lacks permission to manage roles")
        if tid == st["owner_id"]:
            raise PermissionError("cannot change the owner's role; use transfer_ownership()")
        target_cur = (st.get("members", {}).get(tid) or {}).get("role")
        if actor_role == "admin":
            if role == "admin" or target_cur == "admin":
                raise PermissionError("only the world owner can assign or modify admins")

        existing = st["members"].get(tid) or {
            "user_id": tid,
            "display_name": tid,
            "joined_at": _iso_now(),
        }
        existing["role"] = role
        st["members"][tid] = existing
        self._save_state(st)
        return copy.deepcopy(existing)

    def transfer_ownership(self, world_id: str, actor_id: str, new_owner_id: str) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        aid = sanitize_user_id(actor_id)
        nid = sanitize_user_id(new_owner_id)
        st = self._load_state(wid)
        if aid != st["owner_id"]:
            raise PermissionError("only the current owner can transfer ownership")
        if nid == aid:
            return {"owner_id": aid, "transferred": False}
        st["members"][aid]["role"] = "admin"
        nxt = st["members"].get(nid) or {"user_id": nid, "display_name": nid, "joined_at": _iso_now()}
        nxt["role"] = "owner"
        st["members"][nid] = nxt
        st["owner_id"] = nid
        self._save_state(st)
        return {"world_id": wid, "previous_owner": aid, "owner_id": nid, "transferred": True}

    def create_invite(
        self,
        world_id: str,
        actor_id: str,
        role: str = "member",
        max_uses: int = 5,
        expires_hours: int = 168,
    ) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        aid = sanitize_user_id(actor_id)
        r = str(role or "member").strip().lower()
        if r not in ("member", "moderator", "contributor", "admin"):
            raise ValueError(f"invites cannot grant role {r!r}")
        st = self._load_state(wid)
        actor_role = (st.get("members", {}).get(aid) or {}).get("role")
        if actor_role not in ("owner", "admin"):
            raise PermissionError(f"user {aid!r} cannot create invites")
        if r == "admin" and actor_role != "owner":
            raise PermissionError("only the world owner can create admin invites")

        token = f"cw_{secrets.token_urlsafe(12)}"
        now = _utc_now()
        exp = now + timedelta(hours=max(1, min(720, int(expires_hours))))
        inv = {
            "token": token,
            "world_id": wid,
            "role": r,
            "created_by": aid,
            "created_at": now.isoformat(),
            "expires_at": exp.isoformat(),
            "max_uses": max(1, min(500, int(max_uses))),
            "uses": 0,
            "revoked": False,
            "invite_url": f"/v1/worlds/{wid}?invite={token}",
        }
        st.setdefault("invites", {})[token] = inv
        self._save_state(st)
        return copy.deepcopy(inv)

    def revoke_invite(self, world_id: str, actor_id: str, token: str) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        aid = sanitize_user_id(actor_id)
        st = self._load_state(wid)
        if (st.get("members", {}).get(aid) or {}).get("role") not in ("owner", "admin"):
            raise PermissionError("only owner/admin can revoke invites")
        inv = st.get("invites", {}).get(token)
        if not inv:
            raise KeyError("invite not found")
        inv["revoked"] = True
        self._save_state(st)
        return copy.deepcopy(inv)

    def accept_invite(self, world_id: str, token: str, user_id: str, display_name: str = "") -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        uid = sanitize_user_id(user_id)
        st = self._load_state(wid)
        inv = st.get("invites", {}).get(token)
        if not inv:
            raise KeyError("invalid invite token")
        if inv.get("revoked"):
            raise ValueError("invite token has been revoked")
        if int(inv.get("uses", 0)) >= int(inv.get("max_uses", 1)):
            raise ValueError("invite token has reached max uses")
        exp = datetime.fromisoformat(inv["expires_at"])
        if _utc_now() > exp:
            raise ValueError("invite token has expired")
        if uid == st["owner_id"]:
            return {"world_id": wid, "user_id": uid, "role": "owner", "already_owner": True}

        inv["uses"] = int(inv.get("uses", 0)) + 1
        cur = st["members"].get(uid)
        granted = inv["role"]
        # Never accidentally downgrade an existing higher-ranked member via an invite link
        if cur and ROLE_RANK.get(cur["role"], 0) >= ROLE_RANK.get(granted, 0):
            final_role = cur["role"]
        else:
            final_role = granted
        member = {
            "user_id": uid,
            "display_name": (display_name or (cur or {}).get("display_name") or uid).strip()[:48],
            "role": final_role,
            "joined_at": (cur or {}).get("joined_at") or _iso_now(),
        }
        st["members"][uid] = member
        self._save_state(st)
        return {"world_id": wid, "member": copy.deepcopy(member), "invite_uses": inv["uses"]}

    def _build_presence(self, st: dict[str, Any], now_ts: float | None = None) -> dict[str, Any]:
        now = time.time() if now_ts is None else float(now_ts)
        sessions = st.get("active_sessions") or {}
        live_sessions = {
            uid: info for uid, info in sessions.items()
            if isinstance(info, dict) and (now - float(info.get("last_seen_ts", 0.0))) <= 120.0
        }
        ai_cnt = max(0, int(st.get("ai_agents_count", 3)))
        max_srv = max(1, int(st.get("max_server_size", 16)))
        wid = str(st.get("world_id", "aethergate_frontier"))
        raw_shards = st.get("shards") or {
            "shard_1": {
                "shard_id": "shard_1",
                "label": "Public Main Shard",
                "visibility": "public",
                "creator_id": st.get("owner_id", "cklaus"),
                "capacity": max_srv,
            }
        }
        shard_humans: dict[str, int] = {}
        for info in live_sessions.values():
            sid = str(info.get("shard_id") or "shard_1")
            shard_humans[sid] = shard_humans.get(sid, 0) + 1
        shard_list: list[dict[str, Any]] = []
        for idx, (sid, sdef) in enumerate(raw_shards.items()):
            cap = max(1, int(sdef.get("capacity", max_srv)))
            h_cnt = shard_humans.get(sid, 0)
            s_ai = ai_cnt if idx == 0 else max(1, ai_cnt // 2)
            shard_list.append({
                "shard_id": sid,
                "label": str(sdef.get("label") or sid),
                "visibility": str(sdef.get("visibility") or "public"),
                "creator_id": str(sdef.get("creator_id") or st.get("owner_id", "cklaus")),
                "humans": h_cnt,
                "ai": s_ai,
                "capacity": cap,
                "join_url": f"/v1/media/omni-viewer?world={wid}&shard={sid}",
            })
        h_total = len(live_sessions)
        return {
            "online_humans": h_total,
            "online_ai": ai_cnt,
            "online_total": h_total + ai_cnt,
            "max_server_size": max_srv,
            "shards": shard_list,
        }

    def record_presence(
        self,
        world_id: str,
        user_id: str,
        shard_id: str = "shard_1",
        pos: tuple[float, float, float] | None = None,
    ) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        uid = sanitize_user_id(user_id)
        sid = sanitize_world_id(shard_id or "shard_1")
        st = self._load_state(wid)
        now = time.time()
        sessions = st.setdefault("active_sessions", {})
        # Prune stale sessions (> 120s)
        for k in [k for k, v in sessions.items() if not isinstance(v, dict) or (now - float(v.get("last_seen_ts", 0.0))) > 120.0]:
            sessions.pop(k, None)
        is_new_visit = uid not in sessions
        prev_pos = (sessions.get(uid) or {}).get("pos", [0.0, 0.0, 5.2])
        cur_pos = [round(float(pos[0]), 2), round(float(pos[1]), 2), round(float(pos[2]), 2)] if pos and len(pos) == 3 else prev_pos
        sessions[uid] = {"shard_id": sid, "last_seen_ts": now, "pos": cur_pos}
        if is_new_visit:
            st["total_visits"] = int(st.get("total_visits", 0)) + 1
        shards = st.setdefault("shards", {})
        if sid not in shards:
            shards[sid] = {
                "shard_id": sid,
                "label": "Public Main Shard" if sid == "shard_1" else sid,
                "visibility": "public",
                "creator_id": st.get("owner_id", "cklaus"),
                "capacity": int(st.get("max_server_size", 16)),
            }
        self._save_state(st)
        pres = self._build_presence(st, now)
        pres["total_visits"] = int(st.get("total_visits", 0))
        pres["world_id"] = wid
        return pres

    def create_shard(
        self,
        world_id: str,
        creator_id: str,
        label: str = "Private VIP Shard",
        visibility: str = "invite_only",
        capacity: int = 16,
    ) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        cid = sanitize_user_id(creator_id)
        if visibility not in VALID_VISIBILITY:
            raise ValueError(f"invalid shard visibility: {visibility!r}")
        st = self._load_state(wid)
        shards = st.setdefault("shards", {})
        if len(shards) >= 32:
            raise ValueError("maximum shard count (32) reached for world")
        sid = f"vip_{secrets.token_hex(3)}"
        cap = max(2, min(64, int(capacity)))
        shard = {
            "shard_id": sid,
            "label": str(label or "Private VIP Shard").strip()[:48],
            "visibility": visibility,
            "creator_id": cid,
            "capacity": cap,
            "join_url": f"/v1/media/omni-viewer?world={wid}&shard={sid}",
        }
        shards[sid] = shard
        self._save_state(st)
        return copy.deepcopy(shard)

    def get_viewer_permissions(self, world_id: str, user_id: str) -> dict[str, Any]:
        """Return active viewer permissions with expired mute/kick pruning."""
        wid = sanitize_world_id(world_id)
        st = self._load_state(wid)
        uid = sanitize_user_id(user_id)
        now = time.time()
        mutes = st.get("muted_users", {})
        kicks = st.get("kicked_users", {})
        pruned_mutes = {k: v for k, v in mutes.items() if v.get("until_ts", 0) > now}
        pruned_kicks = {k: v for k, v in kicks.items() if v.get("until_ts", 0) > now}
        if len(pruned_mutes) != len(mutes) or len(pruned_kicks) != len(kicks):
            st["muted_users"] = pruned_mutes
            st["kicked_users"] = pruned_kicks
            self._save_state(st)
        role = st.get("members", {}).get(uid, {}).get("role", "member")
        try:
            wp = self.worldpack_store.get_worldpack(wid)
        except KeyError:
            wp = DEFAULT_WORLDPACKS["aethergate_frontier"]
        pub_editor = bool((wp.get("feature_flags") or {}).get("public_sandbox_editor", False))
        return {
            "world_id": wid,
            "user_id": uid,
            "role": role,
            "can_edit": (role in ("owner", "admin", "contributor")) or pub_editor,
            "can_moderate_players": role in ("owner", "admin", "contributor", "moderator"),
            "muted": uid in pruned_mutes,
            "muted_until": pruned_mutes.get(uid, {}).get("until_ts", 0),
            "kicked": uid in pruned_kicks,
            "kick_reason": pruned_kicks.get(uid, {}).get("reason", ""),
        }

    def mute_player(self, world_id: str, actor_id: str, target_user_id: str, minutes: int = 15, reason: str = "", unmute: bool = False) -> dict[str, Any]:
        """Enforce hierarchy & mute/unmute player in tenant world."""
        wid = sanitize_world_id(world_id)
        aid = sanitize_user_id(actor_id)
        tid = sanitize_user_id(target_user_id)
        if not self.has_permission(wid, aid, "moderate_players"):
            raise PermissionError("actor lacks moderate_players permission")
        st = self._load_state(wid)
        owner_id = st.get("owner_id", "")
        a_role = st.get("members", {}).get(aid, {}).get("role", "member")
        t_role = st.get("members", {}).get(tid, {}).get("role", "member")
        if aid == tid:
            raise PermissionError("cannot mute/kick self")
        if tid == owner_id:
            raise PermissionError("cannot mute owner")
        if aid != owner_id and ROLE_RANK.get(a_role, 0) <= ROLE_RANK.get(t_role, 0):
            raise PermissionError("cannot mute equal or higher rank")
        if unmute:
            st.get("muted_users", {}).pop(tid, None)
        else:
            st.setdefault("muted_users", {})[tid] = {
                "until_ts": time.time() + max(1, int(minutes)) * 60,
                "reason": str(reason or "Moderation")[:120],
            }
            if tid in st.get("huddle_peers", {}):
                st["huddle_peers"][tid]["audio"] = False
        self._save_state(st)
        return {"ok": True, "muted": not unmute, "target": tid, "unmuted": unmute}

    def kick_player(self, world_id: str, actor_id: str, target_user_id: str, reason: str = "") -> dict[str, Any]:
        """Kick player, enforce hierarchy & remove active session."""
        wid = sanitize_world_id(world_id)
        aid = sanitize_user_id(actor_id)
        tid = sanitize_user_id(target_user_id)
        if not self.has_permission(wid, aid, "moderate_players"):
            raise PermissionError("actor lacks moderate_players permission")
        st = self._load_state(wid)
        owner_id = st.get("owner_id", "")
        a_role = st.get("members", {}).get(aid, {}).get("role", "member")
        t_role = st.get("members", {}).get(tid, {}).get("role", "member")
        if aid == tid:
            raise PermissionError("cannot mute/kick self")
        if tid == owner_id:
            raise PermissionError("cannot kick owner")
        if aid != owner_id and ROLE_RANK.get(a_role, 0) <= ROLE_RANK.get(t_role, 0):
            raise PermissionError("cannot kick equal or higher rank")
        st.get("active_sessions", {}).pop(tid, None)
        st.get("huddle_peers", {}).pop(tid, None)
        st.setdefault("kicked_users", {})[tid] = {
            "until_ts": time.time() + 120,
            "reason": str(reason or "Kicked by moderator")[:120],
        }
        self._save_state(st)
        return {"ok": True, "kicked": True, "target": tid}

    def list_world_players(self, world_id: str, shard_id: str = "shard_1") -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        st = self._load_state(wid)
        now = time.time()
        humans: list[dict[str, Any]] = []
        for uid, s in (st.get("active_sessions") or {}).items():
            if not isinstance(s, dict):
                continue
            if s.get("shard_id", "shard_1") == shard_id and (now - float(s.get("last_seen_ts", 0))) <= 120.0:
                humans.append({
                    "user_id": uid,
                    "display_name": st.get("members", {}).get(uid, {}).get("display_name", uid),
                    "role": st.get("members", {}).get(uid, {}).get("role", "member"),
                    "muted": uid in st.get("muted_users", {}) and st["muted_users"][uid].get("until_ts", 0) > now,
                    "pos": s.get("pos", [0.0, 0.0, 5.2]),
                })
        ai_citizens = [
            {"user_id": "melete_ai", "display_name": "Melete (Guardian AI)", "role": "ai_guardian", "pos": [2.6, 0.0, 2.2]},
            {"user_id": "npc_bazaar_1", "display_name": "Bazaar Merchant", "role": "ai_citizen", "pos": [-21.0, 0.0, 3.0]},
            {"user_id": "npc_arena_1", "display_name": "Arena Warden", "role": "ai_citizen", "pos": [22.0, 0.0, 2.0]},
            {"user_id": "npc_obs_1", "display_name": "Starlight Scholar", "role": "ai_citizen", "pos": [2.0, 0.0, -21.0]},
        ]
        ai_cap = max(1, int(st.get("ai_agents_count", 4)))
        return {"humans": humans, "ai_citizens": ai_citizens[:ai_cap], "shard_id": shard_id}

    def post_chat_message(
        self,
        world_id: str,
        sender_id: str,
        text: str,
        channel: str = "local",
        pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        target_user: str = "",
        shard_id: str = "shard_1",
    ) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        sid = sanitize_user_id(sender_id)
        perms = self.get_viewer_permissions(wid, sid)
        if perms["muted"]:
            raise PermissionError("sender is currently muted")
        try:
            wp = self.worldpack_store.get_worldpack(wid)
        except KeyError:
            wp = DEFAULT_WORLDPACKS["aethergate_frontier"]
        chat_cfg = dict(DEFAULT_CHAT_CONFIG)
        chat_cfg.update(wp.get("chat") or {})
        if not chat_cfg.get("enabled", True):
            raise PermissionError("chat is disabled for this world")

        txt = str(text or "").strip()[:400]
        if not txt:
            raise ValueError("empty chat message")

        if txt.startswith("/shout ") or txt.startswith("/s "):
            if not chat_cfg.get("allow_shout", True):
                raise PermissionError("shout disabled for this world")
            channel = "shout"
            txt = txt.split(maxsplit=1)[1].strip()
        elif txt.startswith("/w ") or txt.startswith("/dm "):
            if not chat_cfg.get("allow_dm", True):
                raise PermissionError("direct messages disabled for this world")
            parts = txt.split(maxsplit=2)
            if len(parts) < 3:
                raise ValueError("usage: /w @user <message>")
            target_user = sanitize_user_id(parts[1].lstrip("@"))
            txt = parts[2].strip()
            channel = "dm"
        elif txt.startswith("/mute ") or txt.startswith("/kick "):
            parts = txt.split(maxsplit=2)
            if len(parts) < 2:
                raise ValueError("usage: /mute @user [mins] or /kick @user [reason]")
            tgt = sanitize_user_id(parts[1].lstrip("@"))
            act = "mute" if txt.startswith("/mute") else "kick"
            if act == "mute":
                mins = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 15
                self.mute_player(wid, sid, tgt, minutes=mins, reason=f"muted by @{sid}")
            else:
                self.kick_player(wid, sid, tgt, reason=parts[2] if len(parts) > 2 else f"kicked by @{sid}")
            # Reload fresh state after mute/kick so we don't clobber moderation write!
            st = self._load_state(wid)
            msgs = st.setdefault("chat_messages", [])
            next_id = (int(msgs[-1]["id"]) + 1) if msgs and isinstance(msgs[-1].get("id"), int) else (len(msgs) + 1)
            msg = {
                "id": next_id,
                "ts": time.time(),
                "sender_id": "system",
                "sender_name": "System",
                "channel": "system",
                "text": f"@{tgt} was {act}ed by @{sid}",
                "pos": [0.0, 0.0, 0.0],
                "target_user": "",
                "shard_id": shard_id,
                "is_ai": False,
            }
            msgs.append(msg)
            st["chat_messages"] = msgs[-120:]
            self._save_state(st)
            return {"ok": True, "message": msg}

        if channel == "dm" and target_user:
            target_user = sanitize_user_id(target_user.lstrip("@"))

        st = self._load_state(wid)
        msgs = st.setdefault("chat_messages", [])
        next_id = (int(msgs[-1]["id"]) + 1) if msgs and isinstance(msgs[-1].get("id"), int) else (len(msgs) + 1)
        user_msg = {
            "id": next_id,
            "ts": time.time(),
            "sender_id": sid,
            "sender_name": st.get("members", {}).get(sid, {}).get("display_name", sid),
            "channel": channel,
            "text": txt,
            "pos": [round(float(pos[0]), 2), round(float(pos[1]), 2), round(float(pos[2]), 2)],
            "target_user": target_user,
            "shard_id": shard_id,
            "is_ai": False,
        }
        msgs.append(user_msg)
        ai_msg = None
        if channel == "local" and chat_cfg.get("ai_proximity_replies", True):
            d = ((float(pos[0]) - 2.6) ** 2 + (float(pos[2]) - 2.2) ** 2) ** 0.5
            if d <= 18.0 or "mel" in txt.lower():
                ai_msg = {
                    "id": next_id + 1,
                    "ts": time.time(),
                    "sender_id": "melete_ai",
                    "sender_name": "Melete (Guardian AI)",
                    "channel": "local",
                    "text": f"I hear you, {user_msg['sender_name']}! Sanctum skies are clear tonight — let me know if you want to explore or build.",
                    "pos": [2.6, 0.0, 2.2],
                    "target_user": "",
                    "shard_id": shard_id,
                    "is_ai": True,
                }
                msgs.append(ai_msg)
        st["chat_messages"] = msgs[-120:]
        self._save_state(st)
        return {"ok": True, "message": user_msg, "ai_reply": ai_msg}

    def get_chat_messages(
        self,
        world_id: str,
        viewer_id: str,
        pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        since_id: int = 0,
        shard_id: str = "shard_1",
    ) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        vid = sanitize_user_id(viewer_id)
        st = self._load_state(wid)
        try:
            wp = self.worldpack_store.get_worldpack(wid)
        except KeyError:
            wp = DEFAULT_WORLDPACKS["aethergate_frontier"]
        radius = float((wp.get("chat") or {}).get("proximity_radius_m", DEFAULT_CHAT_CONFIG["proximity_radius_m"]))
        out: list[dict[str, Any]] = []
        for m in st.get("chat_messages", []):
            mid = int(m.get("id", 0)) if isinstance(m.get("id"), int) else 0
            if mid <= int(since_id):
                continue
            if m.get("shard_id", "shard_1") != shard_id:
                continue
            ch = m.get("channel", "local")
            if ch == "dm" and m.get("sender_id") != vid and m.get("target_user") != vid:
                continue
            if ch == "local" and m.get("sender_id") != vid:
                mp = m.get("pos") or [0.0, 0.0, 0.0]
                if len(mp) != 3:
                    continue
                d = ((float(mp[0]) - float(pos[0])) ** 2 + (float(mp[2]) - float(pos[2])) ** 2) ** 0.5
                if d > radius:
                    continue
            out.append(m)
        return {"messages": out, "perms": self.get_viewer_permissions(wid, vid)}

    def huddle_join(self, world_id: str, user_id: str, audio: bool = True, video: bool = True, screen: bool = False) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        uid = sanitize_user_id(user_id)
        try:
            wp = self.worldpack_store.get_worldpack(wid)
        except KeyError:
            wp = DEFAULT_WORLDPACKS["aethergate_frontier"]
        if not (wp.get("feature_flags") or {}).get("huddle_voice_video", True):
            raise PermissionError("huddle voice & video disabled for world")
        perms = self.get_viewer_permissions(wid, uid)
        if perms["muted"]:
            audio = False
        st = self._load_state(wid)
        st.setdefault("huddle_peers", {})[uid] = {
            "user_id": uid,
            "display_name": st.get("members", {}).get(uid, {}).get("display_name", uid),
            "audio": bool(audio),
            "video": bool(video),
            "screen": bool(screen),
            "ts": time.time(),
        }
        self._save_state(st)
        return {"ok": True, "peer": st["huddle_peers"][uid]}

    def huddle_leave(self, world_id: str, user_id: str) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        st = self._load_state(wid)
        st.get("huddle_peers", {}).pop(sanitize_user_id(user_id), None)
        self._save_state(st)
        return {"ok": True}

    def huddle_signal(self, world_id: str, from_user: str, to_user: str, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        st = self._load_state(wid)
        existing = st.get("huddle_signals", [])
        next_id = (int(existing[-1]["id"]) + 1) if existing else 1
        st.setdefault("huddle_signals", []).append({
            "id": next_id,
            "from_user": sanitize_user_id(from_user),
            "to_user": sanitize_user_id(to_user),
            "kind": str(kind)[:32],
            "payload": payload if isinstance(payload, dict) else {},
            "ts": time.time(),
        })
        st["huddle_signals"] = st["huddle_signals"][-80:]
        self._save_state(st)
        return {"ok": True, "signal_id": next_id}

    def huddle_state(self, world_id: str, user_id: str, since_id: int = 0) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        uid = sanitize_user_id(user_id)
        st = self._load_state(wid)
        now = time.time()
        peers = [p for pid, p in st.get("huddle_peers", {}).items() if pid != uid and (now - float(p.get("ts", 0))) <= 60.0]
        sigs = [s for s in st.get("huddle_signals", []) if s.get("to_user") == uid and int(s.get("id", 0)) > int(since_id)]
        return {"peers": peers, "signals": sigs}

    def toggle_favorite(self, world_id: str, user_id: str) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        uid = sanitize_user_id(user_id)
        st = self._load_state(wid)
        favs = list(st.get("favorites") or [])
        if uid in favs:
            favs = [u for u in favs if u != uid]
            favorited = False
        else:
            favs.append(uid)
            favorited = True
        st["favorites"] = favs
        self._save_state(st)
        return {"world_id": wid, "user_id": uid, "favorited": favorited, "favorites_count": len(favs)}

    def fork_world(
        self,
        source_world_id: str,
        new_world_id: str,
        new_title: str,
        new_owner_id: str,
        visibility: str = "public",
    ) -> dict[str, Any]:
        src_id = sanitize_world_id(source_world_id)
        dst_id = sanitize_world_id(new_world_id)
        oid = sanitize_user_id(new_owner_id)
        if visibility not in VALID_VISIBILITY:
            raise ValueError(f"invalid visibility: {visibility!r}")
        if self._safe_state_path(dst_id).exists() or dst_id in DEFAULT_TENANTS:
            raise ValueError(f"world already exists: {dst_id!r}")

        src_st = self._load_state(src_id)
        src_wp = self.worldpack_store.get_worldpack(src_id)
        new_wp = copy.deepcopy(src_wp)
        new_wp["world_id"] = dst_id
        new_wp["title"] = str(new_title or dst_id).strip()[:80]
        new_wp["ui"]["brand_label"] = new_wp["title"].upper()[:24]
        saved_wp = self.worldpack_store.save_worldpack(dst_id, new_wp)

        today = _utc_now().strftime("%Y-%m-%d")
        new_st = {
            "schema": SCHEMA,
            "world_id": dst_id,
            "title": saved_wp["title"],
            "gameplay_type": src_st.get("gameplay_type", "Custom Remix"),
            "description": f"Remixed from {src_st.get('title', src_id)} by @{oid}. " + str(src_st.get("description", ""))[:420],
            "release_date": today,
            "updated_at": today,
            "version": "v1.0",
            "visibility": visibility,
            "owner_id": oid,
            "forked_from": src_id,
            "thumbnail_url": src_st.get("thumbnail_url", "/v1/media/files/world_aethergate_cover.png"),
            "trailer_url": src_st.get("trailer_url", "/v1/media/files/melete_zimage_wan2_2_cinema.mp4"),
            "trailer_duration_label": src_st.get("trailer_duration_label", "World Preview"),
            "photos": copy.deepcopy(src_st.get("photos") or []),
            "top_features": _derive_top_features(saved_wp, src_st.get("top_features")),
            "ai_agents_count": int(src_st.get("ai_agents_count", 5)),
            "max_server_size": int(src_st.get("max_server_size", 16)),
            "total_visits": 1,
            "favorites": [oid],
            "content_maturity": src_st.get("content_maturity", "All Ages"),
            "voice_chat_enabled": bool(src_st.get("voice_chat_enabled", True)),
            "supported_devices": list(src_st.get("supported_devices") or ["Desktop WebGL2", "Gamepad"]),
            "changelog": [{"version": "v1.0", "date": today, "notes": f"Forked from {src_id} by @{oid}"}],
            "active_sessions": {},
            "shards": {
                "shard_1": {
                    "shard_id": "shard_1",
                    "label": "Public Main Shard",
                    "visibility": "public",
                    "creator_id": oid,
                    "capacity": int(src_st.get("max_server_size", 16)),
                }
            },
            "members": {
                oid: {"user_id": oid, "display_name": oid, "role": "owner", "joined_at": _iso_now()},
            },
            "playtime_minutes": {oid: 10.0},
            "invites": {},
            "reviews": [],
        }
        self._save_state(new_st)
        return self.get_world_profile(dst_id)

    def record_playtime(self, world_id: str, user_id: str, minutes: float) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        uid = sanitize_user_id(user_id)
        mins = max(0.0, min(600.0, float(minutes)))
        st = self._load_state(wid)
        pt = st.setdefault("playtime_minutes", {})
        pt[uid] = round(float(pt.get(uid, 0.0)) + mins, 2)
        # Auto-update existing author's review playtime stamp
        for rev in st.get("reviews", []):
            if rev.get("author_id") == uid:
                rev["playtime_hours"] = round(pt[uid] / 60.0, 1)
        self._save_state(st)
        return {"world_id": wid, "user_id": uid, "playtime_minutes": pt[uid], "playtime_hours": round(pt[uid] / 60.0, 1)}

    def submit_review(
        self,
        world_id: str,
        author_id: str,
        recommended: bool,
        body: str,
        author_name: str = "",
    ) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        aid = sanitize_user_id(author_id)
        text = str(body or "").strip()
        if len(text) < 4:
            raise ValueError("review body must be at least 4 characters")
        if len(text) > 2000:
            text = text[:2000]
        if _is_forbidden_text(text):
            raise ValueError("forbidden content in review")

        st = self._load_state(wid)
        mins = float(st.get("playtime_minutes", {}).get(aid, 0.0))
        hrs = round(mins / 60.0, 1)
        disp = (author_name or (st.get("members", {}).get(aid) or {}).get("display_name") or aid).strip()[:48]
        now = _iso_now()
        reviews = st.setdefault("reviews", [])
        for rev in reviews:
            if rev.get("author_id") == aid:
                rev["recommended"] = bool(recommended)
                rev["body"] = text
                rev["author_name"] = disp
                rev["playtime_hours"] = hrs
                rev["updated_at"] = now
                self._save_state(st)
                return copy.deepcopy(rev)

        rev = {
            "review_id": f"rev_{wid[:6]}_{secrets.token_hex(4)}",
            "world_id": wid,
            "author_id": aid,
            "author_name": disp,
            "recommended": bool(recommended),
            "body": text,
            "playtime_hours": hrs,
            "created_at": now,
            "updated_at": now,
            "helpful_yes": 0,
            "helpful_no": 0,
            "voters": {},
            "hidden": False,
        }
        reviews.append(rev)
        self._save_state(st)
        return copy.deepcopy(rev)

    def vote_review(self, world_id: str, review_id: str, voter_id: str, helpful: bool) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        vid = sanitize_user_id(voter_id)
        st = self._load_state(wid)
        for rev in st.get("reviews", []):
            if rev.get("review_id") == review_id:
                voters = rev.setdefault("voters", {})
                new_vote = "yes" if helpful else "no"
                prev = voters.get(vid)
                if prev == new_vote:
                    return copy.deepcopy(rev)
                if prev == "yes":
                    rev["helpful_yes"] = max(0, int(rev.get("helpful_yes", 0)) - 1)
                elif prev == "no":
                    rev["helpful_no"] = max(0, int(rev.get("helpful_no", 0)) - 1)
                if new_vote == "yes":
                    rev["helpful_yes"] = int(rev.get("helpful_yes", 0)) + 1
                else:
                    rev["helpful_no"] = int(rev.get("helpful_no", 0)) + 1
                voters[vid] = new_vote
                self._save_state(st)
                return copy.deepcopy(rev)
        raise KeyError(f"review not found: {review_id!r}")

    def moderate_review(self, world_id: str, actor_id: str, review_id: str, hidden: bool) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        aid = sanitize_user_id(actor_id)
        if not self.has_permission(wid, aid, "moderate_reviews"):
            raise PermissionError(f"user {aid!r} lacks moderate_reviews permission")
        st = self._load_state(wid)
        for rev in st.get("reviews", []):
            if rev.get("review_id") == review_id:
                rev["hidden"] = bool(hidden)
                self._save_state(st)
                return copy.deepcopy(rev)
        raise KeyError(f"review not found: {review_id!r}")

    def list_lobby_worlds(self) -> list[dict[str, Any]]:
        wids: list[str] = []
        seen: set[str] = set()
        for w in self.worldpack_store.list_worlds():
            wid = w["world_id"]
            if wid not in seen:
                seen.add(wid)
                wids.append(wid)
        if self.state_dir.exists():
            for fp in sorted(self.state_dir.glob("*.tenant.json")):
                wid = fp.name.replace(".tenant.json", "")
                if wid not in seen:
                    try:
                        sanitize_world_id(wid)
                        seen.add(wid)
                        wids.append(wid)
                    except ValueError:
                        continue

        cards: list[dict[str, Any]] = []
        for wid in wids:
            st = self._load_state(wid)
            try:
                wp = self.worldpack_store.get_worldpack(wid)
            except KeyError:
                wp = DEFAULT_WORLDPACKS["aethergate_frontier"]
            rating = _compute_rating_summary(st.get("reviews", []))
            total_hrs = round(sum(float(v) for v in st.get("playtime_minutes", {}).values()) / 60.0, 1)
            presence = self._build_presence(st)
            cards.append({
                "world_id": wid,
                "title": st.get("title", wp.get("title", wid)),
                "gameplay_type": st.get("gameplay_type", "3D World"),
                "description": st.get("description", ""),
                "release_date": st.get("release_date", "2026-12-11"),
                "updated_at": st.get("updated_at", st.get("release_date", "2026-12-11")),
                "version": st.get("version", "v1.0"),
                "visibility": st.get("visibility", "public"),
                "owner_id": st.get("owner_id", "cklaus"),
                "forked_from": st.get("forked_from", ""),
                "accent": (wp.get("ui") or {}).get("accent", "#2dd4bf"),
                "thumbnail_url": st.get("thumbnail_url", "/v1/media/files/world_aethergate_cover.png"),
                "member_count": len(st.get("members", {})),
                "total_playtime_hours": total_hrs,
                "total_visits": int(st.get("total_visits", 0)),
                "favorites_count": len(st.get("favorites") or []),
                "content_maturity": st.get("content_maturity", "All Ages"),
                "voice_chat_enabled": bool(st.get("voice_chat_enabled", True)),
                "presence": presence,
                "top_features": _derive_top_features(wp, st.get("top_features"))[:4],
                "rating": rating,
                "profile_url": f"/v1/worlds/{wid}",
                "play_url": f"/v1/media/omni-viewer?world={wid}",
            })
        return cards

    def get_world_profile(self, world_id: str) -> dict[str, Any]:
        wid = sanitize_world_id(world_id)
        st = self._load_state(wid)
        try:
            wp = self.worldpack_store.get_worldpack(wid)
        except KeyError:
            wp = DEFAULT_WORLDPACKS["aethergate_frontier"]
        rating = _compute_rating_summary(st.get("reviews", []))
        visible_reviews = [copy.deepcopy(r) for r in st.get("reviews", []) if not r.get("hidden", False)]
        visible_reviews.sort(key=lambda r: (int(r.get("helpful_yes", 0)) - int(r.get("helpful_no", 0)), r.get("created_at", "")), reverse=True)
        for r in visible_reviews:
            r.pop("voters", None)
        members = sorted(
            st.get("members", {}).values(),
            key=lambda m: (-ROLE_RANK.get(m.get("role", "member"), 0), m.get("user_id", "")),
        )
        active_invites = [
            inv for inv in st.get("invites", {}).values()
            if not inv.get("revoked") and int(inv.get("uses", 0)) < int(inv.get("max_uses", 1))
        ]
        total_hrs = round(sum(float(v) for v in st.get("playtime_minutes", {}).values()) / 60.0, 1)
        presence = self._build_presence(st)
        world_quality: dict[str, Any] | None = None
        try:
            from cereworld_world_design_bench import evaluate_seeded_world
            world_quality = evaluate_seeded_world(wid)
        except Exception:
            world_quality = None
        return {
            "schema": SCHEMA,
            "world_id": wid,
            "title": st.get("title", wp.get("title", wid)),
            "gameplay_type": st.get("gameplay_type", "3D World"),
            "description": st.get("description", ""),
            "release_date": st.get("release_date", "2026-12-11"),
            "updated_at": st.get("updated_at", st.get("release_date", "2026-12-11")),
            "version": st.get("version", "v1.0"),
            "visibility": st.get("visibility", "public"),
            "owner_id": st.get("owner_id", "cklaus"),
            "forked_from": st.get("forked_from", ""),
            "accent": (wp.get("ui") or {}).get("accent", "#2dd4bf"),
            "merkle_root": wp.get("merkle_root", ""),
            "thumbnail_url": st.get("thumbnail_url", "/v1/media/files/world_aethergate_cover.png"),
            "trailer_url": st.get("trailer_url", "/v1/media/files/melete_zimage_wan2_2_cinema.mp4"),
            "trailer_duration_label": st.get("trailer_duration_label", "Cinematic Trailer"),
            "photos": list(st.get("photos") or []),
            "top_features": _derive_top_features(wp, st.get("top_features")),
            "feature_flags": dict(wp.get("feature_flags") or {}),
            "camera_modes": dict(wp.get("camera_modes") or {}),
            "presence": presence,
            "total_visits": int(st.get("total_visits", 0)),
            "favorites_count": len(st.get("favorites") or []),
            "max_server_size": int(st.get("max_server_size", 16)),
            "content_maturity": st.get("content_maturity", "All Ages"),
            "voice_chat_enabled": bool(st.get("voice_chat_enabled", True)),
            "supported_devices": list(st.get("supported_devices") or ["Desktop WebGL2", "Gamepad"]),
            "changelog": list(st.get("changelog") or []),
            "members": members,
            "member_count": len(members),
            "active_invites_count": len(active_invites),
            "total_playtime_hours": total_hrs,
            "rating": rating,
            "reviews": visible_reviews,
            "world_quality": world_quality,
            "play_url": f"/v1/media/omni-viewer?world={wid}",
            "config_url": f"/v1/worlds/{wid}/config.json",
        }


# ---------------------------------------------------------------------------
# Storefront HTML Renderers: World Lobby & Steam-Style World Profile Page
# ---------------------------------------------------------------------------

def render_world_lobby_html(worlds: list[dict[str, Any]]) -> str:
    worlds_json = json.dumps(worlds).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>CereWorld Lobby — Discover &amp; Create 3D Worlds</title>
<style>
:root{{--bg:#070c16;--panel:#0e1726;--card:#111d30;--border:rgba(148,163,184,.18);--accent:#2dd4bf;--text:#e6eef8;--muted:#94a3b8;}}
*{{box-sizing:border-box}}
body{{margin:0;background:radial-gradient(circle at 20% 0%,#0f2738 0%,var(--bg) 52%);color:var(--text);font:14px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;min-height:100vh}}
.nav{{position:sticky;top:0;z-index:20;display:flex;align-items:center;justify-content:space-between;gap:12px;padding:12px 24px;background:rgba(7,12,22,.88);backdrop-filter:blur(12px);border-bottom:1px solid var(--border)}}
.brand{{font-weight:800;letter-spacing:.08em;color:var(--accent);font-size:15px;text-decoration:none}}
.nav-links{{display:flex;align-items:center;gap:8px;flex-wrap:wrap}}
.nav-links a,.btn{{background:#132338;color:var(--text);border:1px solid var(--border);border-radius:8px;padding:7px 12px;font-size:12.5px;font-weight:600;text-decoration:none;cursor:pointer;transition:.15s}}
.nav-links a:hover,.btn:hover{{border-color:var(--accent);color:#fff}}
.btn-primary{{background:linear-gradient(135deg,#0d9488,#2563eb);border:none;color:#fff;font-weight:700}}
.btn-primary:hover{{filter:brightness(1.1)}}
.wrap{{max-width:1280px;margin:0 auto;padding:28px 24px 64px}}
.hero{{display:flex;align-items:flex-end;justify-content:space-between;gap:20px;flex-wrap:wrap;margin-bottom:22px}}
.hero h1{{margin:0 0 6px;font-size:30px;letter-spacing:-.02em}}
.hero p{{margin:0;color:var(--muted);max-width:680px}}
.controls{{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-bottom:20px;background:rgba(14,23,38,.75);border:1px solid var(--border);border-radius:12px;padding:10px 14px}}
.pills{{display:flex;gap:6px;flex-wrap:wrap}}
.pill{{background:#0b1525;color:var(--muted);border:1px solid var(--border);border-radius:999px;padding:5px 12px;font-size:12px;font-weight:600;cursor:pointer}}
.pill.active,.pill:hover{{background:rgba(45,212,191,.15);border-color:var(--accent);color:#fff}}
.search-row{{display:flex;gap:8px;align-items:center}}
.search-row input,.search-row select{{background:#09111f;color:#fff;border:1px solid var(--border);border-radius:8px;padding:7px 11px;font-size:12.5px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(350px,1fr));gap:18px}}
.card{{background:var(--card);border:1px solid var(--border);border-radius:14px;overflow:hidden;display:flex;flex-direction:column;transition:transform .16s,border-color .16s;cursor:pointer}}
.card:hover{{transform:translateY(-3px);border-color:rgba(45,212,191,.55)}}
.thumb-wrap{{position:relative;aspect-ratio:16/9;background:#08101c;overflow:hidden}}
.thumb-wrap img{{width:100%;height:100%;object-fit:cover;display:block}}
.badge-type{{position:absolute;left:10px;top:10px;background:rgba(7,12,22,.84);border:1px solid rgba(255,255,255,.16);color:#f8fafc;border-radius:999px;padding:4px 10px;font-size:11px;font-weight:700}}
.badge-vis{{position:absolute;right:10px;top:10px;background:rgba(13,148,136,.85);color:#fff;border-radius:999px;padding:3px 9px;font-size:10.5px;font-weight:700;text-transform:uppercase}}
.badge-live{{position:absolute;left:10px;bottom:10px;background:rgba(6,13,24,.88);border:1px solid rgba(74,222,128,.45);color:#dcfce7;border-radius:999px;padding:3px 10px;font-size:11px;font-weight:700;display:inline-flex;align-items:center;gap:6px}}
.live-dot{{width:7px;height:7px;border-radius:50%;background:#4ade80;box-shadow:0 0 8px #4ade80}}
.shelves{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px;margin-bottom:20px}}
.shelf{{background:rgba(14,23,38,.72);border:1px solid var(--border);border-radius:12px;padding:12px 14px}}
.shelf h3{{margin:0 0 8px;font-size:13px;letter-spacing:.03em;color:#e2e8f0}}
.shelf-row{{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:6px 8px;border-radius:8px;background:rgba(7,12,22,.55);margin-bottom:6px;text-decoration:none;color:var(--text);border:1px solid transparent}}
.shelf-row:hover{{border-color:var(--accent)}}
.spotlight{{position:relative;border-radius:16px;overflow:hidden;border:1px solid rgba(45,212,191,.35);margin-bottom:20px;min-height:210px;display:flex;align-items:flex-end;background:#0a1424}}
.spotlight-bg{{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;opacity:.38;filter:saturate(1.15)}}
.spotlight-grad{{position:absolute;inset:0;background:linear-gradient(90deg,rgba(7,12,22,.95) 0%,rgba(7,12,22,.74) 55%,rgba(7,12,22,.28) 100%)}}
.spotlight-body{{position:relative;z-index:2;padding:22px 24px;max-width:680px}}
.player-pill{{background:rgba(251,191,36,.12);border:1px solid rgba(251,191,36,.38);color:#fde68a;border-radius:999px;padding:5px 11px;font-size:12px;font-weight:700;white-space:nowrap}}
.nav-links a.active{{background:rgba(45,212,191,.16);border-color:var(--accent);color:#fff}}
.owner-btn{{background:none;border:none;color:#7dd3fc;font:inherit;font-weight:700;padding:0;cursor:pointer;text-decoration:underline}}
.card-body{{padding:15px 16px 16px;display:flex;flex-direction:column;gap:9px;flex:1}}
.card-top{{display:flex;justify-content:space-between;align-items:flex-start;gap:10px}}
.card-title{{margin:0;font-size:18px;font-weight:800;color:#fff}}
.owner-line{{font-size:12px;color:var(--muted)}}
.desc{{margin:0;font-size:13px;color:#cbd5e1;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}}
.rating-row{{display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:12px;padding:7px 10px;background:rgba(7,12,22,.55);border-radius:8px;border:1px solid rgba(148,163,184,.12)}}
.rat-pos{{color:#4ade80;font-weight:700}}
.feats{{display:flex;flex-wrap:wrap;gap:5px}}
.feat{{background:rgba(148,163,184,.12);color:#cbd5e1;border-radius:6px;padding:2px 7px;font-size:11px}}
.card-actions{{display:flex;gap:8px;margin-top:auto;padding-top:4px}}
.card-actions a{{flex:1;text-align:center}}
.modal-bg{{position:fixed;inset:0;background:rgba(3,7,14,.78);backdrop-filter:blur(6px);display:none;align-items:center;justify-content:center;z-index:50;padding:16px}}
.modal-bg.open{{display:flex}}
.modal{{width:100%;max-width:480px;background:var(--panel);border:1px solid var(--border);border-radius:14px;padding:20px}}
.modal h2{{margin:0 0 12px;font-size:18px}}
.field{{margin-bottom:10px}}
.field label{{display:block;font-size:12px;color:var(--muted);margin-bottom:4px}}
.field input,.field select,.field textarea{{width:100%;background:#08111e;color:#fff;border:1px solid var(--border);border-radius:8px;padding:8px 10px;font:inherit}}
.nav-sel{{background:#0d1a2d;color:#e6eef8;border:1px solid var(--border);border-radius:8px;padding:6px 8px;font-size:12px;font-weight:700;cursor:pointer}}
@media(max-width:760px){{
  .nav{{padding:10px 12px;flex-wrap:wrap}}
  .wrap{{padding:16px 12px 48px}}
  .hero h1{{font-size:22px}}
  .grid{{grid-template-columns:1fr}}
  .shelves{{grid-template-columns:1fr}}
  .search-row{{width:100%;flex-wrap:wrap}}
  .search-row input,.search-row select{{flex:1;min-width:120px}}
}}
</style>
</head>
<body>
<nav class="nav">
  <div style="display:flex;align-items:center;gap:14px;flex-wrap:wrap;">
    <a class="brand" href="/v1/worlds/lobby">CEREWORLD</a>
    <div class="nav-links">
      <a class="active" href="/v1/worlds/lobby">Worlds</a>
      <a href="/v1/media/omni-viewer">Play 3D</a>
      <a href="/v1/game/avatar-creator">My Hero</a>
    </div>
  </div>
  <div class="nav-links">
    <select id="lobbyLangSel" class="nav-sel" aria-label="Language" onchange="setLobbyLocale(this.value)">
      <option value="en">🌐 EN</option>
      <option value="es">🌐 ES</option>
      <option value="ja">🌐 JA</option>
      <option value="pt">🌐 PT</option>
      <option value="ko">🌐 KO</option>
      <option value="de">🌐 DE</option>
      <option value="fr">🌐 FR</option>
    </select>
    <select id="lobbyRegionSel" class="nav-sel" aria-label="Region" onchange="setLobbyRegion(this.value)">
      <option value="GLOBAL">🌍 Global</option>
      <option value="NA">🇺🇸 NA</option>
      <option value="EU">🇪🇺 EU</option>
      <option value="LATAM">🇧🇷 LATAM</option>
      <option value="APAC">🌏 APAC</option>
      <option value="JP">🇯🇵 JP</option>
      <option value="KR">🇰🇷 KR</option>
    </select>
    <span class="player-pill" id="navPlayerPill">🔥 @cklaus</span>
    <button class="btn btn-primary" id="btnOpenCreate" onclick="window.location.href='/v1/worlds/create-construct'">+ Create World</button>
  </div>
</nav>

<main class="wrap">
  <section class="hero">
    <div>
      <h1 id="lobbyHeroTitle">Explore Living 3D Worlds</h1>
      <p id="lobbyHeroDesc">Step straight into living 3D worlds in your browser — zero downloads. Meet AI friends who remember you, pitch on a waterfront stage, learn a language by the fireplace, or co-create what ships next.</p>
    </div>
    <div id="lobbyCount" style="color:#94a3b8;font-size:13px;font-weight:600;"></div>
  </section>

  <section class="shelves" id="discoveryShelves"></section>

  <section class="controls">
    <div class="pills" id="genrePills"></div>
    <div class="search-row">
      <span id="ownerChip" style="display:none;background:rgba(56,189,248,.16);color:#7dd3fc;border:1px solid rgba(56,189,248,.4);border-radius:999px;padding:4px 10px;font-size:11.5px;font-weight:700;cursor:pointer;" onclick="clearOwnerFilter()"></span>
      <input id="qSearch" type="search" placeholder="Search worlds or owners..." oninput="renderCards()"/>
      <select id="sortSel" aria-label="Sort Worlds" onchange="renderCards()">
        <option value="active">Most Active Now</option>
        <option value="regional">Trending in My Region</option>
        <option value="ai">Most Alive AI Worlds</option>
        <option value="rating">Top Rated</option>
        <option value="playtime">Most Played</option>
        <option value="visits">Most Visited</option>
        <option value="newest">Newest</option>
      </select>
    </div>
  </section>

  <section class="grid" id="worldGrid"></section>
</main>

<div class="modal-bg" id="createModal" onclick="if(event.target===this)openCreateModal(false)">
  <div class="modal">
    <h2>Create Your Own World</h2>
    <div class="field"><label>World Title</label><input id="cwTitle" placeholder="e.g. Emerald Drift Harbor"/></div>
    <div class="field"><label>World ID (URL slug)</label><input id="cwId" placeholder="e.g. emerald_drift_harbor"/></div>
    <div class="field"><label>Owner Handle (sole Owner)</label><input id="cwOwner" value="cklaus"/></div>
    <div class="field"><label>Gameplay Type</label><input id="cwType" value="Open-World Co-Op Sandbox"/></div>
    <div class="field"><label>Base WorldPack Template</label>
      <select id="cwTpl">
        <option value="aethergate_frontier">Aethergate Frontier (Full RPG + Vehicles + Survival)</option>
        <option value="neon_harbor">Neon Harbor (Cyber-Dock Social Hub)</option>
        <option value="sunset_speedway">Sunset Speedway (Golden-Hour Racing)</option>
        <option value="zen_sanctuary">Zen Sanctuary (Peaceful Architectural Builder)</option>
        <option value="sunken_catacombs">Sunken Catacombs (Co-Op Dungeon Delve)</option>
        <option value="taste_arena">Taste Arena (Culinary Battle Stage)</option>
        <option value="founders_campus">Founders Campus (Builder Coliving Hub)</option>
        <option value="chat_sandbox">Chat Sandbox (Casual Social Playground)</option>
      </select>
    </div>
    <div class="field"><label>Visibility</label>
      <select id="cwVis">
        <option value="public">Public (Listed in Lobby)</option>
        <option value="unlisted">Unlisted (Direct Link)</option>
        <option value="invite_only">Invite Only (Members &amp; Invite Links)</option>
      </select>
    </div>
    <div class="field"><label>Description</label><textarea id="cwDesc" rows="3" placeholder="What makes your world unforgettable?"></textarea></div>
    <div id="cwErr" style="color:#f87171;font-size:12px;margin-bottom:8px;"></div>
    <div style="display:flex;gap:8px;justify-content:flex-end;">
      <button class="btn" onclick="openCreateModal(false)">Cancel</button>
      <button class="btn btn-primary" onclick="submitCreateWorld()">Create &amp; Open Profile</button>
    </div>
  </div>
</div>

<script>
const WORLDS = {worlds_json};
let activeGenre = 'ALL';
let activeOwner = '';

function esc(s){{ return String(s||'').replace(/[&<>"]/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c])); }}

function initPills(){{
  const genres = ['ALL', ...Array.from(new Set(WORLDS.map(w => w.gameplay_type)))];
  const box = document.getElementById('genrePills');
  box.innerHTML = genres.map(g => `<button class="pill ${{g===activeGenre?'active':''}}" onclick="setGenre('${{esc(g)}}')">${{g==='ALL'?'All Worlds':esc(g)}}</button>`).join('');
}}
window.setGenre = function(g){{ activeGenre = g; initPills(); renderCards(); }};
window.filterByOwner = function(owner){{
  activeOwner = owner || '';
  const chip = document.getElementById('ownerChip');
  if (chip) {{
    chip.style.display = activeOwner ? 'inline-block' : 'none';
    chip.textContent = 'Owner: @' + activeOwner + ' ✕';
  }}
  renderCards();
}};
window.clearOwnerFilter = function(){{ window.filterByOwner(''); }};

function trackPackagingClick(worldId){{
  if (!worldId) return;
  try {{
    fetch('/v1/cereworld/experiments/thumbnails/event', {{
      method: 'POST',
      keepalive: true,
      headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify({{world_id: worldId, visitor_id: window.__cereVisitorId || 'lobby_guest', event_type: 'click'}})
    }}).catch(() => {{}});
  }} catch (_) {{}}
}}

function renderShelves(){{
  const box = document.getElementById('discoveryShelves');
  if (!box) return;
  const topWorld = WORLDS.slice().sort((a,b) => ((b.presence||{{}}).online_total||0) - ((a.presence||{{}}).online_total||0))[0];
  let recentIds = [];
  try {{ recentIds = JSON.parse(localStorage.getItem('cereworld_recent_worlds_v1') || '[]'); }} catch (_) {{}}
  const recentWorlds = recentIds.map(id => WORLDS.find(w => w.world_id === id)).filter(Boolean).slice(0, 3);

  let html = '';
  if (topWorld) {{
    const p = topWorld.presence || {{online_humans:0, online_ai:0, online_total:0}};
    html += `<div class="spotlight" style="grid-column:1/-1;">
      <img class="spotlight-bg" src="${{esc(topWorld.thumbnail_url)}}" alt="${{esc(topWorld.title)}}"/>
      <div class="spotlight-grad"></div>
      <div class="spotlight-body">
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:8px;">
          <span style="background:rgba(45,212,191,.18);color:#5eead4;border:1px solid rgba(45,212,191,.45);border-radius:999px;padding:2px 10px;font-size:11px;font-weight:800;">FEATURED SPOTLIGHT</span>
          <span style="background:rgba(6,13,24,.85);border:1px solid rgba(74,222,128,.45);color:#dcfce7;border-radius:999px;padding:2px 10px;font-size:11px;font-weight:700;">● ${{p.online_total}} Active · ${{p.online_humans}} Humans · ${{p.online_ai}} AI</span>
        </div>
        <h2 style="margin:0 0 6px;font-size:26px;font-weight:800;color:#fff;">${{esc(topWorld.title)}}</h2>
        <p style="margin:0 0 12px;color:#cbd5e1;font-size:13.5px;">${{esc(topWorld.description)}}</p>
        <div style="display:flex;gap:10px;flex-wrap:wrap;">
          <a class="btn btn-primary" href="${{esc(topWorld.play_url)}}" onclick="trackPackagingClick('${{esc(topWorld.world_id)}}')">▶ Play Now</a>
          <a class="btn" href="${{esc(topWorld.profile_url)}}">Watch Trailer &amp; Profile</a>
        </div>
      </div>
    </div>`;
  }}
  if (recentWorlds.length) {{
    const rows = recentWorlds.map(w => {{
      const p = w.presence || {{online_humans:0, online_ai:0, online_total:0}};
      return `<a class="shelf-row" href="${{esc(w.play_url)}}"><span><strong>${{esc(w.title)}}</strong> · ${{esc(w.gameplay_type)}}</span><span style="color:#4ade80;font-size:11.5px;font-weight:700">▶ Resume · ${{p.online_total}} Active</span></a>`;
    }}).join('');
    html += `<div class="shelf" style="grid-column:1/-1;"><h3>▶ Continue Playing</h3>${{rows}}</div>`;
  }}
  box.innerHTML = html;
}}

fetch('/v1/engagement/dashboard?user=cklaus').then(r => r.ok ? r.json() : null).then(d => {{
  const el = document.getElementById('navPlayerPill');
  if (el && d) el.textContent = '🔥 Day ' + ((d.streak||{{}}).current_day || 1) + ' · @' + d.user_id + ' · ' + d.gold + 'g';
}}).catch(()=>{{}});

const LOBBY_I18N = {{
  en: {{ h1: 'Explore Living 3D Worlds', desc: 'Step straight into living 3D worlds in your browser — zero downloads. Meet AI friends who remember you, pitch on a waterfront stage, learn a language by the fireplace, or co-create what ships next.', create: '+ Create World', search: 'Search worlds or owners...', profile: 'World Profile', play: '▶ Play Now', unit: 'playable world' }},
  es: {{ h1: 'Explora Mundos 3D Vivos', desc: 'Entra directamente a mundos 3D vivos desde tu navegador, sin descargas. Conoce amigos con IA que te recuerdan, presenta tu proyecto en un escenario frente al mar, aprende un idioma junto a la chimenea o co-crea lo que vendrá.', create: '+ Crear Mundo', search: 'Buscar mundos o creadores...', profile: 'Ver Perfil', play: '▶ Jugar Ahora', unit: 'mundo jugable' }},
  ja: {{ h1: '生き生きとした3Dワールドを探索', desc: 'ダウンロード不要、ブラウザですぐに生き生きとした3Dワールドへ。あなたのことを覚えていてくれるAIの友達と出会い、海辺のステージで発表し、暖炉のそばで言語を学んだり、一緒に新作を作り上げましょう。', create: '+ ワールド作成', search: 'ワールドや作成者を検索...', profile: 'プロフィール', play: '▶ 今すぐプレイ', unit: '件のワールド' }},
  pt: {{ h1: 'Explore Mundos 3D Vivos', desc: 'Entre direto em mundos 3D vivos no seu navegador — sem downloads. Conheça amigos de IA que lembram você, apresente seu projeto em um palco à beira-mar, aprenda um idioma junto à lareira ou co-crie o que vem a seguir.', create: '+ Criar Mundo', search: 'Buscar mundos ou criadores...', profile: 'Ver Perfil', play: '▶ Jogar Agora', unit: 'mundo jogável' }},
  ko: {{ h1: '살아있는 3D 월드 탐험', desc: '다운로드 없이 브라우저에서 바로 살아있는 3D 세상으로 들어오세요. 당신을 기억하는 AI 친구를 만나, 수변 스테이지에서 발표하고, 난로 옆에서 언어를 배우거나, 함께 새로운 작품을 만들어 보세요.', create: '+ 월드 만들기', search: '월드 또는 제작자 검색...', profile: '월드 프로필', play: '▶ 지금 플레이', unit: '개의 월드' }},
  de: {{ h1: 'Erkunde lebende 3D-Welten', desc: 'Tauche direkt in lebende 3D-Welten ein — ohne Downloads, direkt im Browser. Triff KI-Freunde, die dich erinnern, pitch auf einer Waterfront-Bühne, lerne eine Sprache am Kamin oder erschaffe mit, was als Nächstes kommt.', create: '+ Welt Erstellen', search: 'Welten oder Ersteller suchen...', profile: 'Weltprofil', play: '▶ Jetzt Spielen', unit: 'spielbare Welt' }},
  fr: {{ h1: 'Explorez des Mondes 3D Vivants', desc: 'Entrez directement dans des mondes 3D vivants depuis votre navigateur — sans téléchargement. Rencontrez des amis IA qui vous mémorisent, présentez votre projet sur une scène en bord de mer, apprenez une langue près de la cheminée ou co-créez la suite.', create: '+ Créer un Monde', search: 'Rechercher mondes ou créateurs...', profile: 'Profil du Monde', play: '▶ Jouer', unit: 'monde jouable' }},
}};
const REGION_AFFINITY = {{
  aethergate_frontier: {{ GLOBAL: 1.25, NA: 1.38, EU: 1.28, LATAM: 1.02, APAC: 1.15, JP: 1.02, KR: 1.48 }},
  sunset_speedway: {{ GLOBAL: 1.15, NA: 1.22, EU: 1.22, LATAM: 1.52, APAC: 1.08, JP: 0.94, KR: 1.04 }},
  zen_sanctuary: {{ GLOBAL: 1.05, NA: 0.98, EU: 1.12, LATAM: 0.92, APAC: 1.36, JP: 1.62, KR: 1.24 }},
}};
let activeLang = 'en';
let activeRegion = 'GLOBAL';
function regionScore(w, reg){{
  const m = REGION_AFFINITY[w.world_id] || {{}};
  const mult = m[reg] || 1.0;
  const base = ((w.presence||{{}}).online_total || 10) + (w.rating ? w.rating.positive_pct : 80) * 0.25;
  return base * mult;
}}
window.setLobbyLocale = function(lang){{
  activeLang = LOBBY_I18N[lang] ? lang : 'en';
  try {{ localStorage.setItem('cere_lang', activeLang); }} catch (_) {{}}
  const d = LOBBY_I18N[activeLang];
  const s = document.getElementById('lobbyLangSel'); if (s) s.value = activeLang;
  const h1 = document.getElementById('lobbyHeroTitle'); if (h1) h1.textContent = d.h1;
  const ds = document.getElementById('lobbyHeroDesc'); if (ds) ds.textContent = d.desc;
  const bc = document.getElementById('btnOpenCreate'); if (bc) bc.textContent = d.create;
  const qs = document.getElementById('qSearch'); if (qs) qs.placeholder = d.search;
  document.documentElement.lang = activeLang;
  renderCards();
}};
window.setLobbyRegion = function(reg){{
  activeRegion = reg || 'GLOBAL';
  try {{ localStorage.setItem('cere_region', activeRegion); }} catch (_) {{}}
  const s = document.getElementById('lobbyRegionSel'); if (s) s.value = activeRegion;
  if (activeRegion !== 'GLOBAL') {{
    const ss = document.getElementById('sortSel');
    if (ss) ss.value = 'regional';
  }}
  renderCards();
}};
window.__cereLobbyState = () => ({{ lang: activeLang, region: activeRegion, orderedWorldIds: Array.from(document.querySelectorAll('#worldGrid .card')).map(el => el.dataset.worldId || '') }});

function renderCards(){{
  const q = (document.getElementById('qSearch').value || '').trim().toLowerCase();
  const sort = document.getElementById('sortSel').value;
  const tr = LOBBY_I18N[activeLang] || LOBBY_I18N.en;
  let items = WORLDS.filter(w => {{
    if (activeGenre !== 'ALL' && w.gameplay_type !== activeGenre) return false;
    if (activeOwner && w.owner_id !== activeOwner) return false;
    if (q && !(w.title.toLowerCase().includes(q) || w.owner_id.toLowerCase().includes(q) || w.gameplay_type.toLowerCase().includes(q) || w.description.toLowerCase().includes(q))) return false;
    return true;
  }});
  if (sort === 'regional') items.sort((a,b) => regionScore(b, activeRegion) - regionScore(a, activeRegion));
  else if (sort === 'active') items.sort((a,b) => ((b.presence||{{}}).online_total||0) - ((a.presence||{{}}).online_total||0));
  else if (sort === 'ai') items.sort((a,b) => ((b.presence||{{}}).online_ai||0) - ((a.presence||{{}}).online_ai||0));
  else if (sort === 'rating') items.sort((a,b) => (b.rating.positive_pct - a.rating.positive_pct) || (b.rating.total_reviews - a.rating.total_reviews));
  else if (sort === 'playtime') items.sort((a,b) => b.total_playtime_hours - a.total_playtime_hours);
  else if (sort === 'visits') items.sort((a,b) => (b.total_visits||0) - (a.total_visits||0));
  else items.sort((a,b) => String(b.release_date).localeCompare(String(a.release_date)));

  document.getElementById('lobbyCount').textContent = items.length + ' ' + tr.unit + (activeLang==='en' && items.length!==1 ? 's' : '') + (activeRegion!=='GLOBAL' ? ' · ' + activeRegion : '');
  const grid = document.getElementById('worldGrid');
  grid.innerHTML = items.map(w => {{
    const p = w.presence || {{online_humans:0, online_ai:0, online_total:0}};
    const playHref = w.play_url + (w.play_url.includes('?') ? '&' : '?') + 'lang=' + encodeURIComponent(activeLang);
    return `
    <article class="card" data-world-id="${{esc(w.world_id)}}" onclick="trackPackagingClick('${{esc(w.world_id)}}');window.location.href='${{esc(w.profile_url)}}'">
      <div class="thumb-wrap">
        <img src="${{esc(w.thumbnail_url)}}" alt="${{esc(w.title)}}"/>
        <span class="badge-type">${{esc(w.gameplay_type)}}</span>
        <span class="badge-vis" style="background:${{esc(w.accent || '#0d9488')}}">${{esc(w.visibility)}}</span>
        <span class="badge-live"><span class="live-dot"></span>${{p.online_total}} Active · ${{p.online_humans}} Humans · ${{p.online_ai}} AI</span>
      </div>
      <div class="card-body">
        <div class="card-top">
          <div>
            <h2 class="card-title">${{esc(w.title)}}</h2>
            <div class="owner-line">Owner: <button type="button" class="owner-btn" onclick="event.stopPropagation();filterByOwner('${{esc(w.owner_id)}}')">@${{esc(w.owner_id)}}</button> · ${{w.total_visits || 0}} visits · ★ ${{w.favorites_count || 0}}</div>
          </div>
        </div>
        <p class="desc">${{esc(w.description)}}</p>
        <div class="rating-row">
          <span class="rat-pos">👍 ${{w.rating.total_reviews ? (w.rating.positive_pct + '% · ' + esc(w.rating.rating_label)) : 'New Release'}}</span>
          <span style="color:#94a3b8">${{w.rating.total_reviews}} review${{w.rating.total_reviews===1?'':'s'}} · ${{w.total_playtime_hours}} hrs</span>
        </div>
        <div class="feats">${{(w.top_features||[]).slice(0,3).map(f => `<span class="feat">${{esc(f)}}</span>`).join('')}}</div>
        <div class="card-actions" onclick="event.stopPropagation()">
          <a class="btn" href="${{esc(w.profile_url)}}" onclick="trackPackagingClick('${{esc(w.world_id)}}')">${{esc(tr.profile)}}</a>
          <a class="btn btn-primary" href="${{esc(playHref)}}" onclick="trackPackagingClick('${{esc(w.world_id)}}')">${{esc(tr.play)}}</a>
        </div>
      </div>
    </article>
  `;}}).join('');
}}

window.openCreateModal = function(open){{
  document.getElementById('createModal').classList.toggle('open', !!open);
  document.getElementById('cwErr').textContent = '';
}};

window.submitCreateWorld = async function(){{
  const title = document.getElementById('cwTitle').value.trim();
  let wid = document.getElementById('cwId').value.trim();
  if (!wid && title) wid = title.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '');
  const payload = {{
    world_id: wid,
    title: title || wid,
    owner_id: document.getElementById('cwOwner').value.trim() || 'cklaus',
    gameplay_type: document.getElementById('cwType').value.trim() || 'Open-World Sandbox',
    template_world_id: document.getElementById('cwTpl').value,
    visibility: document.getElementById('cwVis').value,
    description: document.getElementById('cwDesc').value.trim(),
  }};
  try {{
    const r = await fetch('/v1/worlds/create', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body:JSON.stringify(payload)}});
    const d = await r.json();
    if (!r.ok) {{ document.getElementById('cwErr').textContent = d.error || 'Could not create world'; return; }}
    window.location.href = '/v1/worlds/' + encodeURIComponent(d.profile.world_id);
  }} catch (err) {{
    document.getElementById('cwErr').textContent = String(err);
  }}
}};

initPills();
renderShelves();
{{
  const qp = new URLSearchParams(window.location.search);
  const urlLang = qp.get('lang') || '';
  const urlReg = qp.get('region') || '';
  let savedLang = '';
  try {{ savedLang = localStorage.getItem('cere_lang') || ''; }} catch (_) {{}}
  activeLang = LOBBY_I18N[urlLang] ? urlLang : (LOBBY_I18N[savedLang] ? savedLang : 'en');
  if (urlReg) {{ activeRegion = urlReg.toUpperCase(); const rs = document.getElementById('lobbyRegionSel'); if (rs) rs.value = activeRegion; const ss = document.getElementById('sortSel'); if (ss && activeRegion !== 'GLOBAL') ss.value = 'regional'; }}
  window.setLobbyLocale(activeLang);
  if (qp.get('classic_create') === '1') {{ openCreateModal(true); }}
}}
</script>
</body>
</html>"""


def render_world_profile_html(profile: dict[str, Any]) -> str:
    prof_json = json.dumps(profile).replace("</", "<\\/")
    title_esc = _html.escape(str(profile.get("title", "CereWorld")))
    accent = _html.escape(str(profile.get("accent", "#2dd4bf")))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>{title_esc} — CereWorld Profile</title>
<style>
:root{{--bg:#070c16;--panel:#0e1726;--card:#111e32;--border:rgba(148,163,184,.2);--accent:{accent};--text:#e6eef8;--muted:#94a3b8;}}
*{{box-sizing:border-box}}
body{{margin:0;background:radial-gradient(circle at 18% 0%,rgba(45,212,191,.13),var(--bg) 48%);color:var(--text);font:14px/1.55 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;min-height:100vh}}
.nav{{position:sticky;top:0;z-index:20;display:flex;align-items:center;justify-content:space-between;gap:12px;padding:12px 24px;background:rgba(7,12,22,.9);backdrop-filter:blur(12px);border-bottom:1px solid var(--border)}}
.brand{{font-weight:800;letter-spacing:.07em;color:var(--accent);text-decoration:none;font-size:14.5px}}
.nav-links{{display:flex;gap:8px;align-items:center;flex-wrap:wrap}}
.nav-links a,.btn{{background:#132338;color:var(--text);border:1px solid var(--border);border-radius:8px;padding:7px 12px;font-size:12.5px;font-weight:600;text-decoration:none;cursor:pointer}}
.nav-links a:hover,.btn:hover{{border-color:var(--accent);color:#fff}}
.wrap{{max-width:1240px;margin:0 auto;padding:24px 24px 72px}}
.crumbs{{font-size:12.5px;color:var(--muted);margin-bottom:14px}}
.crumbs a{{color:var(--accent);text-decoration:none}}
.above-fold{{display:grid;grid-template-columns:1.55fr 1fr;gap:22px;align-items:start}}
@media(max-width:920px){{.above-fold{{grid-template-columns:1fr}}}}
.stage-card,.info-card,.section-card{{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:16px}}
.media-stage{{position:relative;aspect-ratio:16/9;background:#050a12;border-radius:10px;overflow:hidden;border:1px solid rgba(255,255,255,.08)}}
.media-stage video,.media-stage img{{width:100%;height:100%;object-fit:cover;display:block}}
.stage-caption{{margin-top:8px;font-size:12px;color:var(--muted);display:flex;justify-content:space-between;gap:10px}}
.thumbs{{display:flex;gap:8px;margin-top:10px;overflow-x:auto;padding-bottom:4px}}
.thumb-btn{{flex:0 0 116px;aspect-ratio:16/9;border-radius:8px;overflow:hidden;border:2px solid transparent;padding:0;background:#08101c;cursor:pointer;position:relative}}
.thumb-btn.active{{border-color:var(--accent)}}
.thumb-btn img{{width:100%;height:100%;object-fit:cover;display:block}}
.thumb-tag{{position:absolute;bottom:3px;left:4px;background:rgba(0,0,0,.78);color:#fff;font-size:10px;padding:1px 5px;border-radius:4px;font-weight:700}}
.cover-mini{{width:100%;height:106px;object-fit:cover;border-radius:10px;margin-bottom:10px;border:1px solid var(--border)}}
.world-title{{margin:0 0 4px;font-size:24px;font-weight:800;line-height:1.15}}
.type-pill{{display:inline-block;background:rgba(45,212,191,.14);color:var(--accent);border:1px solid rgba(45,212,191,.38);border-radius:999px;padding:2px 10px;font-size:11px;font-weight:700;margin-bottom:8px}}
.meta-grid{{display:grid;grid-template-columns:1fr 1fr;gap:7px;margin:9px 0;padding:9px;background:rgba(7,12,22,.55);border-radius:10px;font-size:11.5px}}
.meta-grid span{{color:var(--muted);display:block;font-size:10.5px}}
.meta-grid strong{{color:#fff}}
.features{{display:flex;flex-wrap:wrap;gap:5px;margin:7px 0 12px}}
.feat-chip{{background:rgba(148,163,184,.12);border:1px solid rgba(148,163,184,.16);color:#e2e8f0;border-radius:6px;padding:3px 8px;font-size:11px}}
.play-cta{{display:block;width:100%;text-align:center;background:linear-gradient(135deg,#0d9488,#2563eb);color:#fff;font-size:15.5px;font-weight:800;padding:12px 16px;border-radius:11px;text-decoration:none;border:none;cursor:pointer;box-shadow:0 8px 24px rgba(13,148,136,.32);transition:transform .12s}}
.trust-strip{{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px;margin-top:16px;padding:12px 14px;background:var(--card);border:1px solid var(--border);border-radius:12px;font-size:12px}}
.trust-item span{{display:block;color:var(--muted);font-size:10.5px;text-transform:uppercase;letter-spacing:.04em}}
.trust-item strong{{color:#fff;font-size:13.5px}}
.prof-tabs{{display:flex;gap:8px;margin-bottom:14px;border-bottom:1px solid var(--border);padding-bottom:10px;overflow-x:auto;flex-wrap:nowrap}}
@media(max-width:760px){{
  .nav{{padding:10px 12px;flex-wrap:wrap}}
  .wrap{{padding:14px 12px 48px}}
  .world-title{{font-size:20px}}
}}
.prof-tab{{background:#0d1a2d;color:var(--muted);border:1px solid var(--border);border-radius:8px;padding:7px 14px;font-size:12.5px;font-weight:700;cursor:pointer}}
.prof-tab.active{{background:rgba(45,212,191,.16);border-color:var(--accent);color:#fff}}
.tab-pane{{display:none}}
.tab-pane.active{{display:block}}
.shard-row{{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:12px;background:rgba(7,12,22,.6);border:1px solid var(--border);border-radius:10px;margin-bottom:9px;flex-wrap:wrap}}
.modal-bg{{position:fixed;inset:0;background:rgba(3,7,14,.78);backdrop-filter:blur(6px);display:none;align-items:center;justify-content:center;z-index:60;padding:16px}}
.modal-bg.open{{display:flex}}
.modal{{width:100%;max-width:440px;background:var(--panel);border:1px solid var(--border);border-radius:14px;padding:18px}}
.modal input{{width:100%;background:#08101c;color:#fff;border:1px solid var(--border);border-radius:8px;padding:8px 10px;font:inherit;margin-bottom:10px}}
.play-cta:hover{{transform:translateY(-1px);filter:brightness(1.08)}}
.sub-actions{{display:flex;gap:8px;margin-top:8px}}
.sub-actions a,.sub-actions button{{flex:1;text-align:center}}
.two-col{{display:grid;grid-template-columns:1.6fr 1fr;gap:22px;margin-top:24px;align-items:start}}
@media(max-width:920px){{.two-col{{grid-template-columns:1fr}}}}
.sec-head{{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:14px}}
.sec-head h2{{margin:0;font-size:19px}}
.review-form{{background:rgba(7,12,22,.6);border:1px solid var(--border);border-radius:12px;padding:14px;margin-bottom:16px}}
.rec-toggle{{display:flex;gap:8px;margin-bottom:10px}}
.rec-btn{{flex:1;padding:9px;border-radius:8px;border:1px solid var(--border);background:#0c1728;color:#cbd5e1;font-weight:700;cursor:pointer}}
.rec-btn.up.active{{background:rgba(34,197,94,.2);border-color:#4ade80;color:#86efac}}
.rec-btn.down.active{{background:rgba(239,68,68,.2);border-color:#f87171;color:#fca5a5}}
.review-form input,.review-form textarea,.team-panel input,.team-panel select{{width:100%;background:#08101c;color:#fff;border:1px solid var(--border);border-radius:8px;padding:8px 10px;font:inherit;margin-bottom:8px}}
.rev-card{{background:rgba(8,14,26,.72);border:1px solid var(--border);border-radius:12px;padding:14px;margin-bottom:12px}}
.rev-head{{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:8px}}
.rev-badge{{display:inline-flex;align-items:center;gap:6px;font-weight:800;font-size:13.5px}}
.rev-badge.pos{{color:#4ade80}}
.rev-badge.neg{{color:#f87171}}
.rev-meta{{font-size:12px;color:var(--muted)}}
.rev-body{{margin:0 0 12px;color:#dbe7f5;white-space:pre-wrap}}
.rev-foot{{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;padding-top:9px;border-top:1px solid rgba(148,163,184,.12);font-size:12px;color:var(--muted)}}
.vote-btns{{display:flex;gap:6px;align-items:center}}
.vote-btn{{background:#0d1a2d;color:#cbd5e1;border:1px solid var(--border);border-radius:7px;padding:4px 10px;font-size:12px;cursor:pointer}}
.vote-btn:hover{{border-color:var(--accent);color:#fff}}
.member-row{{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:8px 10px;background:rgba(7,12,22,.55);border:1px solid rgba(148,163,184,.12);border-radius:8px;margin-bottom:7px;font-size:12.5px}}
.role-tag{{font-size:11px;font-weight:700;padding:2px 8px;border-radius:999px;text-transform:uppercase;background:rgba(45,212,191,.16);color:var(--accent)}}
.role-tag.owner{{background:rgba(245,158,11,.22);color:#fbbf24}}
.invite-banner{{background:rgba(13,148,136,.18);border:1px solid var(--accent);border-radius:10px;padding:10px 14px;margin-bottom:14px;display:none;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}}
</style>
</head>
<body>
<nav class="nav">
  <div style="display:flex;align-items:center;gap:14px;flex-wrap:wrap;">
    <a class="brand" href="/v1/worlds/lobby">CEREWORLD</a>
    <div class="nav-links">
      <a href="/v1/worlds/lobby">Worlds</a>
      <a href="/v1/media/omni-viewer">Play 3D</a>
      <a href="/v1/game/avatar-creator">My Hero</a>
    </div>
  </div>
  <span style="background:rgba(251,191,36,.12);border:1px solid rgba(251,191,36,.38);color:#fde68a;border-radius:999px;padding:5px 11px;font-size:12px;font-weight:700;" id="profPlayerPill">🔥 @cklaus</span>
</nav>

<main class="wrap">
  <div class="crumbs"><a href="/v1/worlds/lobby">World Lobby</a> / <span id="crumbTitle">{title_esc}</span></div>
  <div class="invite-banner" id="inviteBanner">
    <span id="inviteBannerMsg">You've been invited to join this world!</span>
    <div style="display:flex;gap:8px;align-items:center;">
      <input id="invJoinUser" value="guest_player" style="background:#08101c;color:#fff;border:1px solid var(--border);border-radius:7px;padding:6px 9px;width:140px;"/>
      <button class="btn" style="background:var(--accent);color:#041019;border:none;font-weight:800;" onclick="acceptInviteNow()">Accept Invite</button>
    </div>
  </div>

  <section class="above-fold">
    <div class="stage-card">
      <div class="media-stage" id="mediaStage"></div>
      <div class="stage-caption">
        <span id="stageCap">Cinematic Trailer</span>
        <span id="stageDur"></span>
      </div>
      <div class="thumbs" id="thumbStrip"></div>
    </div>

    <aside class="info-card">
      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
        <span class="type-pill" id="wType" style="margin:0;"></span>
        <span id="wLiveBadge" style="background:rgba(6,13,24,.88);border:1px solid rgba(74,222,128,.45);color:#86efac;border-radius:999px;padding:2px 10px;font-size:11px;font-weight:700;">● Live</span>
      </div>
      <h1 class="world-title" id="wTitle">{title_esc}</h1>
      <p id="wDesc" style="margin:6px 0 10px;color:#cbd5e1;font-size:13.5px;"></p>

      <div class="meta-grid">
        <div><span>OVERALL REVIEWS</span><strong id="mRating" style="color:#4ade80"></strong></div>
        <div><span>RELEASE DATE</span><strong id="mRelease"></strong></div>
        <div><span>WORLD OWNER</span><strong id="mOwner"></strong></div>
        <div><span>COMMUNITY</span><strong id="mCommunity"></strong></div>
      </div>

      <div style="font-size:11.5px;color:var(--muted);font-weight:700;letter-spacing:.05em;margin-top:8px;">TOP FEATURES</div>
      <div class="features" id="wFeatures"></div>

      <a class="play-cta" id="btnPlayWorld" href="#">▶ Play / Join World</a>
      <div class="sub-actions">
        <button class="btn" id="btnFavWorld" onclick="toggleFavoriteNow()">★ Favorite</button>
        <button class="btn" id="btnForkWorld" onclick="openForkModal(true)">🔁 Fork / Remix</button>
        <a class="btn" id="btnConfigJson" href="#" target="_blank">JSON</a>
      </div>
    </aside>
  </section>

  <section class="trust-strip" id="trustStrip">
    <div class="trust-item"><span>WORLD QUALITY</span><strong id="tsWorldQuality" style="color:#fbbf24">—</strong></div>
    <div class="trust-item"><span>HONEST PLAYTIME</span><strong id="tsHonestHours" style="color:#5eead4">—</strong></div>
    <div class="trust-item"><span>ACTIVE NOW (HUMANS · AI)</span><strong id="tsActive" style="color:#4ade80">—</strong></div>
    <div class="trust-item"><span>TOTAL VISITS</span><strong id="tsVisits">—</strong></div>
    <div class="trust-item"><span>FAVORITES</span><strong id="tsFavs">—</strong></div>
    <div class="trust-item"><span>SERVER SIZE</span><strong id="tsMaxSrv">—</strong></div>
    <div class="trust-item"><span>VOICE CHAT</span><strong id="tsVoice">—</strong></div>
    <div class="trust-item"><span>CONTENT MATURITY</span><strong id="tsMaturity">—</strong></div>
    <div class="trust-item"><span>UPDATED</span><strong id="tsUpdated">—</strong></div>
  </section>

  <section class="two-col">
    <div class="section-card">
      <div class="prof-tabs">
        <button type="button" class="prof-tab active" id="tabBtnReviews" onclick="setProfTab('paneReviews',this)">Player Reviews</button>
        <button type="button" class="prof-tab" id="tabBtnServers" onclick="setProfTab('paneServers',this)">Servers &amp; Shards</button>
        <button type="button" class="prof-tab" id="tabBtnCommunity" onclick="setProfTab('paneCommunity',this)">Community &amp; Blueprints</button>
        <button type="button" class="prof-tab" id="tabBtnLeaders" onclick="setProfTab('paneLeaders',this)">Leaderboards &amp; Events</button>
        <button type="button" class="prof-tab" id="tabBtnUpdates" onclick="setProfTab('paneUpdates',this)">Updates</button>
      </div>

      <div class="tab-pane active" id="paneReviews">
      <div class="sec-head">
        <h2>Player Reviews</h2>
        <select id="revSort" onchange="renderReviews()" style="background:#08101c;color:#fff;border:1px solid var(--border);border-radius:8px;padding:6px 10px;font-size:12px;">
          <option value="helpful">Most Helpful</option>
          <option value="recent">Most Recent</option>
          <option value="positive">👍 Recommended Only</option>
          <option value="negative">👎 Not Recommended Only</option>
        </select>
      </div>

      <div class="review-form">
        <div style="font-weight:700;margin-bottom:8px;font-size:13.5px;">Write a Review</div>
        <div class="rec-toggle">
          <button type="button" class="rec-btn up active" id="btnRecUp" onclick="setRec(true)">👍 Recommended</button>
          <button type="button" class="rec-btn down" id="btnRecDown" onclick="setRec(false)">👎 Not Recommended</button>
        </div>
        <input id="revAuthor" placeholder="Your player handle (e.g. alex_explorer)" value="alex_explorer"/>
        <textarea id="revBody" rows="3" placeholder="Share what you liked or what could be improved..."></textarea>
        <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;">
          <span id="revMsg" style="font-size:12px;color:var(--accent);"></span>
          <button type="button" class="btn" id="btnPostReview" style="background:linear-gradient(135deg,#0d9488,#2563eb);border:none;color:#fff;font-weight:700;" onclick="postReview()">Post Review</button>
        </div>
      </div>

      <div id="reviewList"></div>
      </div>

      <div class="tab-pane" id="paneServers">
        <div class="sec-head">
          <h2>Active World Servers &amp; Shards</h2>
          <button type="button" class="btn" id="btnNewShard" onclick="createVipShard()">+ Create Private VIP Shard</button>
        </div>
        <p style="margin:0 0 12px;color:var(--muted);font-size:12.5px;">Join a public instance or spin up a private VIP shard for your squad. Human player counts and AI citizens are always displayed transparently.</p>
        <div id="shardList"></div>
      </div>

      <div class="tab-pane" id="paneCommunity">
        <div class="sec-head">
          <h2>Community Hub &amp; 3D Blueprint Workshop</h2>
        </div>
        <div class="review-form">
          <div style="font-weight:700;margin-bottom:8px;font-size:13px;">Publish a 3D Blueprint or Screenshot</div>
          <input id="commTitle" placeholder="Blueprint or Snapshot title (e.g. Obsidian Sky Bridge)"/>
          <textarea id="commDesc" rows="2" placeholder="Describe your build or shot..."></textarea>
          <div style="display:flex;justify-content:flex-end;">
            <button type="button" class="btn" style="background:linear-gradient(135deg,#0d9488,#2563eb);border:none;color:#fff;font-weight:700;" onclick="publishCommunityItem()">Publish to Workshop</button>
          </div>
        </div>
        <div id="communityList">Loading community blueprints &amp; screenshots...</div>
      </div>

      <div class="tab-pane" id="paneLeaders">
        <div class="sec-head">
          <h2>LiveOps Events, Leaderboards &amp; Rare Badges</h2>
        </div>
        <div id="eventsBox" style="margin-bottom:14px;"></div>
        <div id="leaderboardsBox" style="margin-bottom:14px;"></div>
        <div style="font-weight:700;font-size:13.5px;margin-bottom:8px;">Global Achievements &amp; Rarity %</div>
        <div id="badgesBox"></div>
      </div>

      <div class="tab-pane" id="paneUpdates">
        <div class="sec-head">
          <h2>World Updates &amp; WorldPack Changelog</h2>
          <span style="font-size:11.5px;color:var(--muted);" id="updMerkle"></span>
        </div>
        <div id="changelogList"></div>
      </div>
    </div>

    <aside class="section-card team-panel" id="teamPanel">
      <div class="sec-head">
        <h2>World Team &amp; Roles</h2>
        <span style="font-size:11.5px;color:var(--muted);">1 Owner · RBAC</span>
      </div>
      <div id="memberList"></div>

      <div style="margin-top:16px;padding-top:14px;border-top:1px solid var(--border);">
        <div style="font-weight:700;font-size:13px;margin-bottom:8px;">Invite Players &amp; Configure Role</div>
        <input id="invActor" value="cklaus" placeholder="Acting owner/admin handle"/>
        <select id="invRole">
          <option value="member">Member (Play &amp; Review)</option>
          <option value="moderator">Moderator (Moderate Reviews &amp; Chat)</option>
          <option value="contributor">Contributor (Build &amp; Edit 3D World)</option>
          <option value="admin">Admin (Owner only · Manage Config &amp; Flags)</option>
        </select>
        <button type="button" class="btn" id="btnMakeInvite" style="width:100%;margin-bottom:8px;" onclick="createInviteLink()">Generate Role Invite Link</button>
        <div id="inviteOut" style="font-size:12px;color:#fde68a;word-break:break-all;"></div>
      </div>
    </aside>
  </section>
</main>

<div class="modal-bg" id="forkModal" onclick="if(event.target===this)openForkModal(false)">
  <div class="modal">
    <h3 style="margin:0 0 10px;">Fork &amp; Remix WorldPack</h3>
    <p style="margin:0 0 10px;color:#94a3b8;font-size:12.5px;">Clone this world's config &amp; feature flags into your own multi-tenant world where you are the sole Owner.</p>
    <input id="fkTitle" placeholder="New World Title (e.g. My Midnight Speedway)"/>
    <input id="fkId" placeholder="URL Slug (e.g. my_midnight_speedway)"/>
    <input id="fkOwner" value="alex_explorer" placeholder="Your Owner Handle"/>
    <div id="fkErr" style="color:#f87171;font-size:12px;margin-bottom:8px;"></div>
    <div style="display:flex;gap:8px;justify-content:flex-end;">
      <button class="btn" onclick="openForkModal(false)">Cancel</button>
      <button class="btn" style="background:linear-gradient(135deg,#0d9488,#2563eb);border:none;color:#fff;font-weight:700;" onclick="submitForkWorld()">Fork &amp; Open World</button>
    </div>
  </div>
</div>

<script>
let PROFILE = {prof_json};
let recChoice = true;
let activeSlide = 0; // 0 = trailer video, 1..N = photos

function esc(s){{ return String(s||'').replace(/[&<>"]/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c])); }}

function renderHeader(){{
  const cm = document.getElementById('coverMini');
  if (cm) cm.src = PROFILE.thumbnail_url;
  document.getElementById('wTitle').textContent = PROFILE.title;
  document.getElementById('wType').textContent = PROFILE.gameplay_type;
  document.getElementById('wDesc').textContent = PROFILE.description;
  const lb = document.getElementById('wLiveBadge');
  const pr = PROFILE.presence || {{online_humans:0, online_ai:0, online_total:0}};
  if (lb) lb.textContent = '● ' + pr.online_total + ' Active (' + pr.online_humans + 'H · ' + pr.online_ai + ' AI)';
  const r = PROFILE.rating || {{}};
  document.getElementById('mRating').textContent = r.total_reviews ? (r.positive_pct + '% ' + r.rating_label + ' (' + r.total_reviews + ')') : 'New Release';
  document.getElementById('mRelease').textContent = PROFILE.release_date + ' · ' + (PROFILE.version || 'v1.0');
  document.getElementById('mOwner').textContent = PROFILE.owner_id + ' (Owner)';
  document.getElementById('mCommunity').textContent = PROFILE.member_count + ' members · ' + PROFILE.total_playtime_hours + ' hrs';
  document.getElementById('wFeatures').innerHTML = (PROFILE.top_features || []).slice(0, 5).map(f => `<span class="feat-chip">${{esc(f)}}</span>`).join('');
  document.getElementById('btnPlayWorld').href = PROFILE.play_url;
  document.getElementById('btnConfigJson').href = PROFILE.config_url;
  const wq = PROFILE.world_quality || null;
  const elWq = document.getElementById('tsWorldQuality');
  const elHh = document.getElementById('tsHonestHours');
  if (wq && elWq && elHh) {{
    const tierShort = String(wq.world_quality_tier || '').split('·')[0].trim();
    elWq.textContent = Number(wq.world_quality_score || 0).toFixed(1) + '/100 · ' + tierShort;
    const badge = ((wq.playtime || {{}}).anti_inflation_audit || {{}}).honest_badge_text || '—';
    elHh.textContent = badge;
    const ctx = wq.context || {{}};
    elHh.title = 'NPC Cast: ' + (ctx.npc_cast_count || 0) + ' · Catalog Items: ' + (ctx.catalog_items_matching || 0) + ' · Levels 1-100: ' + (ctx.levels_enabled ? (ctx.progression_preset || 'ON') : 'OFF');
  }}
  const p = PROFILE.presence || {{online_humans:0, online_ai:0, online_total:0, max_server_size:16, shards:[]}};
  document.getElementById('tsActive').textContent = p.online_total + ' (' + p.online_humans + ' Humans · ' + p.online_ai + ' AI)';
  document.getElementById('tsVisits').textContent = String(PROFILE.total_visits || 0);
  document.getElementById('tsFavs').textContent = '★ ' + String(PROFILE.favorites_count || 0);
  document.getElementById('btnFavWorld').textContent = '★ Favorite (' + String(PROFILE.favorites_count || 0) + ')';
  document.getElementById('tsMaxSrv').textContent = String(PROFILE.max_server_size || 16) + ' players';
  document.getElementById('tsVoice').textContent = PROFILE.voice_chat_enabled ? '🎙️ Enabled' : 'Off';
  document.getElementById('tsMaturity').textContent = PROFILE.content_maturity || 'All Ages';
  document.getElementById('tsUpdated').textContent = PROFILE.updated_at || PROFILE.release_date;
  const tb = document.getElementById('tabBtnServers');
  if (tb) tb.textContent = 'Servers & Shards (' + (p.shards || []).length + ')';
  renderShards();
  renderChangelog();
}}

window.setProfTab = function(paneId, btn){{
  document.querySelectorAll('.tab-pane').forEach(el => el.classList.toggle('active', el.id === paneId));
  document.querySelectorAll('.prof-tab').forEach(el => el.classList.remove('active'));
  if (btn) btn.classList.add('active');
}};

function renderShards(){{
  const box = document.getElementById('shardList');
  if (!box) return;
  const shards = ((PROFILE.presence || {{}}).shards || []);
  box.innerHTML = shards.map(s => `
    <div class="shard-row">
      <div>
        <strong>${{esc(s.label)}}</strong> <span class="role-tag" style="margin-left:6px">${{esc(s.visibility)}}</span>
        <div style="font-size:12px;color:#94a3b8;margin-top:3px">🟢 ${{s.humans}} / ${{s.capacity}} Humans · 🤖 ${{s.ai}} AI Citizens · Host: @${{esc(s.creator_id)}}</div>
      </div>
      <a class="btn" style="background:linear-gradient(135deg,#0d9488,#2563eb);border:none;color:#fff;font-weight:700;" href="${{esc(s.join_url)}}">Join Shard</a>
    </div>
  `).join('');
}}

function renderChangelog(){{
  const box = document.getElementById('changelogList');
  const mk = document.getElementById('updMerkle');
  if (mk) mk.textContent = 'Merkle: ' + String(PROFILE.merkle_root || '').slice(0, 16) + '...';
  if (!box) return;
  const logs = PROFILE.changelog || [];
  box.innerHTML = logs.length ? logs.map(c => `
    <div class="rev-card">
      <div class="rev-head"><strong>${{esc(c.version)}}</strong><span class="rev-meta">${{esc(c.date)}}</span></div>
      <p class="rev-body" style="margin:0">${{esc(c.notes)}}</p>
    </div>
  `).join('') : '<div style="color:#94a3b8;">No changelog entries yet.</div>';
}}

window.toggleFavoriteNow = async function(){{
  const uid = (document.getElementById('revAuthor') && document.getElementById('revAuthor').value.trim()) || 'alex_explorer';
  await fetch('/v1/worlds/' + encodeURIComponent(PROFILE.world_id) + '/favorite', {{
    method: 'POST',
    headers: {{'Content-Type': 'application/json'}},
    body: JSON.stringify({{user_id: uid}}),
  }});
  await refreshProfile();
}};

window.createVipShard = async function(){{
  const uid = (document.getElementById('invActor') && document.getElementById('invActor').value.trim()) || PROFILE.owner_id;
  await fetch('/v1/worlds/' + encodeURIComponent(PROFILE.world_id) + '/shards', {{
    method: 'POST',
    headers: {{'Content-Type': 'application/json'}},
    body: JSON.stringify({{creator_id: uid, label: 'Private VIP Squad Shard', visibility: 'invite_only', capacity: 8}}),
  }});
  await refreshProfile();
}};

window.openForkModal = function(open){{
  document.getElementById('forkModal').classList.toggle('open', !!open);
  document.getElementById('fkErr').textContent = '';
}};

window.submitForkWorld = async function(){{
  const title = document.getElementById('fkTitle').value.trim();
  let wid = document.getElementById('fkId').value.trim();
  if (!wid && title) wid = title.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '');
  const owner = document.getElementById('fkOwner').value.trim() || 'alex_explorer';
  const r = await fetch('/v1/worlds/' + encodeURIComponent(PROFILE.world_id) + '/fork', {{
    method: 'POST',
    headers: {{'Content-Type': 'application/json'}},
    body: JSON.stringify({{new_world_id: wid, new_title: title || wid, new_owner_id: owner}}),
  }});
  const d = await r.json();
  if (!r.ok) {{ document.getElementById('fkErr').textContent = d.error || 'Fork failed'; return; }}
  window.location.href = '/v1/worlds/' + encodeURIComponent(d.profile.world_id);
}};

function selectSlide(idx){{
  activeSlide = idx;
  const stage = document.getElementById('mediaStage');
  const cap = document.getElementById('stageCap');
  const dur = document.getElementById('stageDur');
  if (idx === 0) {{
    stage.innerHTML = `<video controls playsinline poster="${{esc(PROFILE.thumbnail_url)}}" src="${{esc(PROFILE.trailer_url)}}"></video>`;
    cap.textContent = 'Official World Trailer — ' + PROFILE.title;
    dur.textContent = PROFILE.trailer_duration_label || 'Trailer';
  }} else {{
    const ph = (PROFILE.photos || [])[idx - 1];
    if (ph) {{
      stage.innerHTML = `<img src="${{esc(ph.url)}}" alt="${{esc(ph.caption || PROFILE.title)}}"/>`;
      cap.textContent = ph.caption || PROFILE.title;
      dur.textContent = 'Screenshot ' + idx + ' / ' + (PROFILE.photos || []).length;
    }}
  }}
  document.querySelectorAll('.thumb-btn').forEach((b, i) => b.classList.toggle('active', i === idx));
}}

function renderThumbs(){{
  const strip = document.getElementById('thumbStrip');
  const items = [`<button class="thumb-btn active" onclick="selectSlide(0)"><img src="${{esc(PROFILE.thumbnail_url)}}" alt="Trailer"/><span class="thumb-tag">▶ Trailer</span></button>`];
  (PROFILE.photos || []).forEach((ph, i) => {{
    items.push(`<button class="thumb-btn" onclick="selectSlide(${{i+1}})"><img src="${{esc(ph.url)}}" alt="Photo ${{i+1}}"/><span class="thumb-tag">Photo</span></button>`);
  }});
  strip.innerHTML = items.join('');
  selectSlide(0);
}}

function renderMembers(){{
  const box = document.getElementById('memberList');
  box.innerHTML = (PROFILE.members || []).map(m => {{
    const isOwner = m.role === 'owner';
    const roleCtrl = isOwner
      ? `<span class="role-tag owner">owner</span>`
      : `<select aria-label="Role for ${{esc(m.user_id)}}" onchange="changeMemberRole('${{esc(m.user_id)}}', this.value)" style="width:auto;margin:0;padding:3px 7px;font-size:11.5px;border-radius:999px;background:#0d1c30;color:#2dd4bf;border:1px solid rgba(45,212,191,.35);">
          ${{['admin','contributor','moderator','member'].map(r => `<option value="${{r}}" ${{m.role===r?'selected':''}}>${{r}}</option>`).join('')}}
        </select>`;
    return `<div class="member-row">
      <div><strong>${{esc(m.display_name || m.user_id)}}</strong> <span style="color:#64748b">@${{esc(m.user_id)}}</span></div>
      ${{roleCtrl}}
    </div>`;
  }}).join('');
}}

window.changeMemberRole = async function(targetUid, newRole){{
  const actor = document.getElementById('invActor').value.trim() || PROFILE.owner_id;
  const out = document.getElementById('inviteOut');
  const r = await fetch('/v1/worlds/' + encodeURIComponent(PROFILE.world_id) + '/members/role', {{
    method: 'POST',
    headers: {{'Content-Type': 'application/json'}},
    body: JSON.stringify({{actor_id: actor, target_user_id: targetUid, role: newRole}}),
  }});
  const d = await r.json();
  if (!r.ok) {{ out.textContent = 'Role update blocked: ' + (d.error || 'permission denied'); await refreshProfile(); return; }}
  out.textContent = '✓ Updated @' + targetUid + ' to ' + newRole;
  await refreshProfile();
}};

window.setRec = function(isUp){{
  recChoice = !!isUp;
  document.getElementById('btnRecUp').classList.toggle('active', recChoice);
  document.getElementById('btnRecDown').classList.toggle('active', !recChoice);
}};

function renderReviews(){{
  const mode = document.getElementById('revSort').value;
  let revs = (PROFILE.reviews || []).slice();
  if (mode === 'positive') revs = revs.filter(r => r.recommended);
  else if (mode === 'negative') revs = revs.filter(r => !r.recommended);
  if (mode === 'recent') revs.sort((a,b) => String(b.created_at).localeCompare(String(a.created_at)));
  else revs.sort((a,b) => (b.helpful_yes - b.helpful_no) - (a.helpful_yes - a.helpful_no));

  const box = document.getElementById('reviewList');
  if (!revs.length) {{
    box.innerHTML = '<div style="color:#94a3b8;padding:12px;">No matching reviews yet — be the first to share your experience!</div>';
    return;
  }}
  box.innerHTML = revs.map(r => `
    <article class="rev-card">
      <div class="rev-head">
        <span class="rev-badge ${{r.recommended?'pos':'neg'}}">${{r.recommended ? '👍 Recommended' : '👎 Not Recommended'}}</span>
        <span class="rev-meta"><strong>${{esc(r.author_name || r.author_id)}}</strong> · ${{Number(r.playtime_hours || 0).toFixed(1)}} hrs on record · ${{esc(String(r.created_at||'').slice(0,10))}}</span>
      </div>
      <p class="rev-body">${{esc(r.body)}}</p>
      <div class="rev-foot">
        <span>Was this review helpful?</span>
        <div class="vote-btns">
          <button class="vote-btn" onclick="voteReview('${{esc(r.review_id)}}', true)">👍 Yes (${{r.helpful_yes || 0}})</button>
          <button class="vote-btn" onclick="voteReview('${{esc(r.review_id)}}', false)">👎 No (${{r.helpful_no || 0}})</button>
        </div>
      </div>
    </article>
  `).join('');
}}

async function refreshProfile(){{
  const r = await fetch('/v1/worlds/' + encodeURIComponent(PROFILE.world_id) + '/profile.json');
  if (r.ok) {{
    PROFILE = await r.json();
    renderHeader();
    renderMembers();
    renderReviews();
  }}
}}

window.postReview = async function(){{
  const author = document.getElementById('revAuthor').value.trim() || 'guest_player';
  const body = document.getElementById('revBody').value.trim();
  const msg = document.getElementById('revMsg');
  if (body.length < 4) {{ msg.textContent = 'Write at least 4 characters.'; return; }}
  const r = await fetch('/v1/worlds/' + encodeURIComponent(PROFILE.world_id) + '/reviews', {{
    method: 'POST',
    headers: {{'Content-Type': 'application/json'}},
    body: JSON.stringify({{author_id: author, author_name: author, recommended: recChoice, body}}),
  }});
  const d = await r.json();
  if (!r.ok) {{ msg.textContent = d.error || 'Failed to post review'; return; }}
  document.getElementById('revBody').value = '';
  msg.textContent = '✓ Review published!';
  await refreshProfile();
}};

window.voteReview = async function(rid, helpful){{
  const voter = document.getElementById('revAuthor').value.trim() || 'voter_1';
  await fetch('/v1/worlds/' + encodeURIComponent(PROFILE.world_id) + '/reviews/' + encodeURIComponent(rid) + '/vote', {{
    method: 'POST',
    headers: {{'Content-Type': 'application/json'}},
    body: JSON.stringify({{voter_id: voter, helpful: !!helpful}}),
  }});
  await refreshProfile();
}};

window.createInviteLink = async function(){{
  const actor = document.getElementById('invActor').value.trim() || PROFILE.owner_id;
  const role = document.getElementById('invRole').value;
  const out = document.getElementById('inviteOut');
  const r = await fetch('/v1/worlds/' + encodeURIComponent(PROFILE.world_id) + '/invites', {{
    method: 'POST',
    headers: {{'Content-Type': 'application/json'}},
    body: JSON.stringify({{actor_id: actor, role, max_uses: 5, expires_hours: 168}}),
  }});
  const d = await r.json();
  if (!r.ok) {{ out.textContent = 'Error: ' + (d.error || 'permission denied'); return; }}
  const fullUrl = window.location.origin + d.invite.invite_url;
  out.innerHTML = '✓ Invite (' + esc(role) + '): <a style="color:#2dd4bf" href="' + esc(fullUrl) + '">' + esc(fullUrl) + '</a>';
}};

window.acceptInviteNow = async function(){{
  const tok = new URLSearchParams(window.location.search).get('invite');
  const user = document.getElementById('invJoinUser').value.trim() || 'guest_player';
  if (!tok) return;
  const r = await fetch('/v1/worlds/' + encodeURIComponent(PROFILE.world_id) + '/invites/accept', {{
    method: 'POST',
    headers: {{'Content-Type': 'application/json'}},
    body: JSON.stringify({{token: tok, user_id: user, display_name: user}}),
  }});
  const d = await r.json();
  const msg = document.getElementById('inviteBannerMsg');
  if (!r.ok) {{ msg.textContent = 'Invite error: ' + (d.error || 'invalid'); return; }}
  msg.textContent = '✓ Welcome! You joined as ' + (d.member ? d.member.role : 'member') + '.';
  await refreshProfile();
}};

window.scrollToTeam = function(){{ document.getElementById('teamPanel').scrollIntoView({{behavior:'smooth'}}); }};

const invTok = new URLSearchParams(window.location.search).get('invite');
if (invTok) document.getElementById('inviteBanner').style.display = 'flex';

async function loadEngagementForProfile(){{
  try {{
    const r = await fetch('/v1/engagement/dashboard?user=cklaus&world=' + encodeURIComponent(PROFILE.world_id));
    if (!r.ok) return;
    const d = await r.json();
    const pp = document.getElementById('profPlayerPill');
    if (pp && d) pp.textContent = '🔥 Day ' + ((d.streak||{{}}).current_day || 1) + ' · @' + d.user_id + ' · ' + d.gold + 'g';
    const cBox = document.getElementById('communityList');
    if (cBox) {{
      const items = d.community_items || [];
      cBox.innerHTML = items.length ? items.map(it => `
        <div class="rev-card">
          <div class="rev-head">
            <strong>${{esc(it.title)}} <span class="role-tag" style="margin-left:5px">${{esc(it.kind)}}</span></strong>
            <span class="rev-meta">by @${{esc(it.author_id)}}</span>
          </div>
          <img src="${{esc(it.image_url)}}" alt="${{esc(it.title)}}" style="width:100%;max-height:180px;object-fit:cover;border-radius:8px;margin-bottom:8px;"/>
          <p class="rev-body" style="margin:0 0 10px">${{esc(it.description)}}</p>
          <div class="rev-foot">
            <button type="button" class="vote-btn" onclick="likeCommunityItem('${{esc(it.item_id)}}')">❤️ Like (${{it.likes || 0}})</button>
            ${{it.kind==='blueprint' ? `<a class="btn" style="background:linear-gradient(135deg,#0d9488,#2563eb);border:none;color:#fff;font-size:11.5px;padding:4px 10px;" href="/v1/media/omni-viewer?world=${{encodeURIComponent(PROFILE.world_id)}}&import_bp=${{encodeURIComponent(it.item_id)}}">Import Blueprint in 3D</a>` : ''}}
          </div>
        </div>
      `).join('') : '<div style="color:#94a3b8;">No community items yet — publish the first blueprint!</div>';
    }}
    const evBox = document.getElementById('eventsBox');
    if (evBox) {{
      const evs = d.events || [];
      evBox.innerHTML = evs.map(e => `
        <div class="rev-card" style="border-color:rgba(245,158,11,.55);background:rgba(45,24,8,.45)">
          <div class="rev-head"><strong style="color:#fcd34d">🔥 ${{esc(e.title)}}</strong><span class="role-tag owner">${{esc(e.bonus_label)}}</span></div>
          <p class="rev-body" style="margin:0">${{esc(e.description)}}</p>
        </div>
      `).join('');
    }}
    const lbBox = document.getElementById('leaderboardsBox');
    if (lbBox) {{
      const lbs = d.leaderboards || {{}};
      lbBox.innerHTML = Object.entries(lbs).map(([bn, rows]) => `
        <div class="rev-card">
          <strong style="color:var(--accent);text-transform:uppercase;font-size:12px;">🏆 ${{esc(bn.replace(/_/g,' '))}}</strong>
          <div style="margin-top:8px">${{(rows||[]).map(rw => `<div class="member-row"><span>#${{rw.rank}} <strong>@${{esc(rw.user_id)}}</strong></span><strong style="color:#fde68a">${{rw.score}}</strong></div>`).join('')}}</div>
        </div>
      `).join('');
    }}
    const bBox = document.getElementById('badgesBox');
    if (bBox) {{
      bBox.innerHTML = (d.achievements || []).map(a => `
        <div class="member-row">
          <div><strong>${{esc(a.icon)}} ${{esc(a.name)}}</strong> <span style="color:#94a3b8;font-size:11.5px">— ${{esc(a.desc)}}</span></div>
          <span class="role-tag">${{a.rarity_pct}}% of players</span>
        </div>
      `).join('');
    }}
  }} catch (_) {{}}
}}

window.likeCommunityItem = async function(itemId){{
  const voter = (document.getElementById('revAuthor') && document.getElementById('revAuthor').value.trim()) || 'cklaus';
  await fetch('/v1/worlds/' + encodeURIComponent(PROFILE.world_id) + '/community/' + encodeURIComponent(itemId) + '/like', {{
    method: 'POST', headers: {{'Content-Type':'application/json'}}, body: JSON.stringify({{voter_id: voter}}),
  }});
  await loadEngagementForProfile();
}};

window.publishCommunityItem = async function(){{
  const ttl = document.getElementById('commTitle').value.trim();
  const desc = document.getElementById('commDesc').value.trim();
  const author = (document.getElementById('revAuthor') && document.getElementById('revAuthor').value.trim()) || 'cklaus';
  if (ttl.length < 3) return;
  await fetch('/v1/worlds/' + encodeURIComponent(PROFILE.world_id) + '/community', {{
    method: 'POST', headers: {{'Content-Type':'application/json'}},
    body: JSON.stringify({{author_id: author, kind: 'blueprint', title: ttl, description: desc, image_url: PROFILE.thumbnail_url, blueprint_entities: [{{kind:'tower', label:ttl, x:0, z:9, scale:1.0}}]}}),
  }});
  document.getElementById('commTitle').value = '';
  document.getElementById('commDesc').value = '';
  await loadEngagementForProfile();
}};

renderHeader();
renderThumbs();
renderMembers();
renderReviews();
loadEngagementForProfile();
</script>
</body>
</html>"""


def run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}

    with tempfile.TemporaryDirectory(prefix="cere_tenants_test_") as td:
        wp_store = WorldPackStore(
            storage_dir=Path(td) / "worldpacks",
            telemetry_path=Path(td) / "exposures.jsonl",
        )
        store = WorldTenantStore(state_dir=Path(td) / "tenants", worldpack_store=wp_store)

        # 1. Create new multi-tenant world -> creator is strictly sole owner
        prof = store.create_tenant_world(
            world_id="emerald_harbor",
            title="Emerald Harbor",
            owner_id="alice",
            gameplay_type="Co-Op Survival Builder",
            description="Custom harbor world built by Alice.",
        )
        checks["create_tenant_world_ok"] = bool(
            prof["owner_id"] == "alice"
            and prof["member_count"] == 1
            and store.get_role("emerald_harbor", "alice") == "owner"
        )

        # 2. Strictly 1-owner invariant & RBAC permission enforcement
        direct_owner_blocked = False
        try:
            store.set_member_role("emerald_harbor", "alice", "bob", "owner")
        except ValueError:
            direct_owner_blocked = True
        store.set_member_role("emerald_harbor", "alice", "bob", "admin")
        admin_promote_blocked = False
        try:
            store.set_member_role("emerald_harbor", "bob", "carol", "admin")
        except PermissionError:
            admin_promote_blocked = True
        store.set_member_role("emerald_harbor", "bob", "carol", "contributor")
        store.set_member_role("emerald_harbor", "bob", "dave", "moderator")
        contrib_role_blocked = False
        try:
            store.set_member_role("emerald_harbor", "carol", "eve", "member")
        except PermissionError:
            contrib_role_blocked = True
        checks["rbac_and_single_owner_enforced"] = bool(
            direct_owner_blocked
            and admin_promote_blocked
            and contrib_role_blocked
            and store.get_role("emerald_harbor", "carol") == "contributor"
            and store.get_role("emerald_harbor", "dave") == "moderator"
        )

        # 3. Signed invite lifecycle (create -> accept -> max_uses exhausted)
        inv = store.create_invite("emerald_harbor", "bob", role="member", max_uses=1, expires_hours=24)
        acc = store.accept_invite("emerald_harbor", inv["token"], "eve", display_name="Eve")
        exhausted_blocked = False
        try:
            store.accept_invite("emerald_harbor", inv["token"], "frank")
        except ValueError:
            exhausted_blocked = True
        checks["invite_create_accept_exhaust_ok"] = bool(
            acc["member"]["role"] == "member"
            and store.get_role("emerald_harbor", "eve") == "member"
            and exhausted_blocked
        )

        # 4. Verified playtime + review (thumbs up/down) + deduplicated helpfulness voting (flip yes->no)
        store.record_playtime("emerald_harbor", "eve", 150.0)
        rev = store.submit_review("emerald_harbor", "eve", True, "Amazing harbor world, loved building docks!")
        v1 = store.vote_review("emerald_harbor", rev["review_id"], "carol", True)
        v2 = store.vote_review("emerald_harbor", rev["review_id"], "carol", True)  # idempotent duplicate
        v3 = store.vote_review("emerald_harbor", rev["review_id"], "carol", False)  # flip yes -> no
        v4 = store.vote_review("emerald_harbor", rev["review_id"], "dave", True)
        checks["playtime_reviews_and_dedup_votes_ok"] = bool(
            rev["playtime_hours"] == 2.5
            and v1["helpful_yes"] == 1
            and v2["helpful_yes"] == 1
            and v3["helpful_yes"] == 0 and v3["helpful_no"] == 1
            and v4["helpful_yes"] == 1 and v4["helpful_no"] == 1
        )

        # 5. Moderator review hiding & ownership transfer
        store.moderate_review("emerald_harbor", "dave", rev["review_id"], True)
        prof_after_mod = store.get_world_profile("emerald_harbor")
        tr = store.transfer_ownership("emerald_harbor", "alice", "bob")
        checks["moderation_and_ownership_transfer_ok"] = bool(
            len(prof_after_mod["reviews"]) == 0
            and tr["transferred"] is True
            and store.get_role("emerald_harbor", "bob") == "owner"
            and store.get_role("emerald_harbor", "alice") == "admin"
        )

        # 6. Live presence (Humans + AI split + visits), ★ favorites, private shards & 1-click Fork/Remix
        pres1 = store.record_presence("aethergate_frontier", "eve", shard_id="shard_1")
        pres2 = store.record_presence("aethergate_frontier", "eve", shard_id="shard_1")  # heartbeat refresh does not double-count visits
        fav_on = store.toggle_favorite("aethergate_frontier", "eve")
        fav_off = store.toggle_favorite("aethergate_frontier", "eve")
        vip = store.create_shard("aethergate_frontier", "cklaus", label="VIP Raid Shard", visibility="invite_only", capacity=8)
        forked = store.fork_world("sunset_speedway", "midnight_drift", "Midnight Drift Remix", "eve")
        checks["presence_shards_favorites_fork_ok"] = bool(
            pres1["online_humans"] == 1
            and pres1["online_ai"] == 9
            and pres1["online_total"] == 10
            and pres2["total_visits"] == pres1["total_visits"]
            and fav_on["favorited"] is True
            and fav_off["favorited"] is False
            and vip["shard_id"].startswith("vip_")
            and forked["owner_id"] == "eve"
            and forked["forked_from"] == "sunset_speedway"
            and store.get_role("midnight_drift", "eve") == "owner"
        )

        # 7. Lobby & Profile HTML render cleanly with all required storefront & Roblox-style elements
        lobby_html = render_world_lobby_html(store.list_lobby_worlds())
        prof_html = render_world_profile_html(store.get_world_profile("aethergate_frontier"))
        checks["lobby_and_profile_html_ok"] = bool(
            "Explore Living 3D Worlds" in lobby_html
            and "Most Active Now" in lobby_html
            and "Most Alive AI Worlds" in lobby_html
            and "Play / Join World" in prof_html
            and "Servers &amp; Shards" in prof_html
            and "Fork / Remix" in prof_html
            and "Was this review helpful?" in prof_html
            and "<video" in prof_html
        )

        # 8. Chat proximity radius & AI reply, /shout & DM privacy, Mute/Kick hierarchy, Huddle signaling
        store2 = WorldTenantStore(state_dir=Path(td) / "tenants_chat", worldpack_store=wp_store)
        store2.create_tenant_world(world_id="chat_sandbox", title="Chat Sandbox", owner_id="alice")
        store2.set_member_role("chat_sandbox", "alice", "bob", "admin")
        store2.set_member_role("chat_sandbox", "alice", "carol", "contributor")
        store2.set_member_role("chat_sandbox", "alice", "dave", "moderator")
        store2.set_member_role("chat_sandbox", "alice", "eve", "member")
        store2.record_presence("chat_sandbox", "alice", pos=(2.0, 0.0, 2.0))
        store2.post_chat_message("chat_sandbox", "alice", "Hello town!", pos=(2.0, 0.0, 2.0))
        store2.post_chat_message("chat_sandbox", "bob", "Far away chat", pos=(500.0, 0.0, 500.0))
        store2.post_chat_message("chat_sandbox", "bob", "/shout World announcement!", pos=(500.0, 0.0, 500.0))
        store2.post_chat_message("chat_sandbox", "alice", "/w @bob Secret dm for bob")
        bob_chat = store2.get_chat_messages("chat_sandbox", "bob", pos=(2.0, 0.0, 2.0))
        carol_chat = store2.get_chat_messages("chat_sandbox", "carol", pos=(2.0, 0.0, 2.0))
        dm_visible_bob = any(m["text"] == "Secret dm for bob" for m in bob_chat["messages"])
        dm_hidden_carol = all(m["text"] != "Secret dm for bob" for m in carol_chat["messages"])
        ai_reply = any(m.get("sender_id") == "melete_ai" for m in carol_chat["messages"])
        far_blocked = all(m["text"] != "Far away chat" for m in carol_chat["messages"])
        shout_seen = any(m["text"] == "World announcement!" and m["channel"] == "shout" for m in carol_chat["messages"])
        edit_rbac_ok = bool(
            store2.get_viewer_permissions("chat_sandbox", "alice")["can_edit"]
            and store2.get_viewer_permissions("chat_sandbox", "carol")["can_edit"]
            and not store2.get_viewer_permissions("chat_sandbox", "dave")["can_edit"]
            and not store2.get_viewer_permissions("chat_sandbox", "eve")["can_edit"]
        )
        try:
            store2.mute_player("chat_sandbox", "dave", "alice")
            mute_admin_block = False
        except PermissionError:
            mute_admin_block = True
        try:
            store2.mute_player("chat_sandbox", "dave", "bob")
            mute_eq_block = False
        except PermissionError:
            mute_eq_block = True
        store2.mute_player("chat_sandbox", "dave", "eve")
        eve_muted_ok = store2.get_viewer_permissions("chat_sandbox", "eve")["muted"]
        store2.kick_player("chat_sandbox", "dave", "eve", reason="spam")
        eve_kicked_ok = store2.get_viewer_permissions("chat_sandbox", "eve")["kicked"]
        pl = store2.list_world_players("chat_sandbox")

        hj = store2.huddle_join("chat_sandbox", "alice")
        store2.huddle_join("chat_sandbox", "bob")
        hs = store2.huddle_signal("chat_sandbox", "alice", "bob", "sdp", {"sdp": "test"})
        hst = store2.huddle_state("chat_sandbox", "bob")
        store2.huddle_leave("chat_sandbox", "bob")
        checks["chat_rbac_ai_huddle_ok"] = bool(
            dm_visible_bob and dm_hidden_carol and far_blocked and shout_seen and ai_reply
            and edit_rbac_ok and mute_admin_block and mute_eq_block and eve_muted_ok and eve_kicked_ok
            and len(pl["humans"]) >= 1 and len(pl["ai_citizens"]) >= 1
            and hj["ok"] and hs["ok"] and len(hst["peers"]) == 1 and len(hst["signals"]) == 1
        )

    wrong_acc = sum(1 for ok in checks.values() if not ok)
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Multi-Tenant World Lobby & Profiles")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--lobby", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2))
        return 0 if out["self_test_pass"] else 1
    store = WorldTenantStore()
    if args.lobby:
        print(json.dumps(store.list_lobby_worlds(), indent=2))
        return 0
    print(json.dumps({"schema": SCHEMA, "roles": ROLES}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
