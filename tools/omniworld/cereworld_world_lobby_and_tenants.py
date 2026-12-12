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
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

try:
    from cereworld_worldpack_config import (  # type: ignore[import-not-found]
        DEFAULT_WORLDPACKS,
        WorldPackStore,
        _is_forbidden_text,
        sanitize_world_id,
    )
except ImportError:
    import sys as _sys

    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from cereworld_worldpack_config import (  # type: ignore[import-not-found]
        DEFAULT_WORLDPACKS,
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
    "moderator": frozenset({"play", "review", "vote", "moderate_reviews"}),
    "contributor": frozenset({"play", "review", "vote", "edit_world"}),
    "admin": frozenset({
        "play", "review", "vote", "edit_world", "moderate_reviews",
        "edit_config", "create_invite", "manage_members",
    }),
    "owner": frozenset({
        "play", "review", "vote", "edit_world", "moderate_reviews",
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
            "thumbnail_url": "/v1/media/files/world_aethergate_cover.png",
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
            "thumbnail_url": "/v1/media/files/world_sunset_speedway_cover.png",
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
            "thumbnail_url": "/v1/media/files/cereworld_v2_layerB_zimage_arena.png",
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
            return json.loads(fp.read_text(encoding="utf-8"))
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
            "thumbnail_url": "/v1/media/files/world_aethergate_cover.png",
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
            cards.append({
                "world_id": wid,
                "title": st.get("title", wp.get("title", wid)),
                "gameplay_type": st.get("gameplay_type", "3D World"),
                "description": st.get("description", ""),
                "release_date": st.get("release_date", "2026-12-11"),
                "version": st.get("version", "v1.0"),
                "visibility": st.get("visibility", "public"),
                "owner_id": st.get("owner_id", "cklaus"),
                "accent": (wp.get("ui") or {}).get("accent", "#2dd4bf"),
                "thumbnail_url": st.get("thumbnail_url", "/v1/media/files/world_aethergate_cover.png"),
                "member_count": len(st.get("members", {})),
                "total_playtime_hours": total_hrs,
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
        return {
            "schema": SCHEMA,
            "world_id": wid,
            "title": st.get("title", wp.get("title", wid)),
            "gameplay_type": st.get("gameplay_type", "3D World"),
            "description": st.get("description", ""),
            "release_date": st.get("release_date", "2026-12-11"),
            "version": st.get("version", "v1.0"),
            "visibility": st.get("visibility", "public"),
            "owner_id": st.get("owner_id", "cklaus"),
            "accent": (wp.get("ui") or {}).get("accent", "#2dd4bf"),
            "merkle_root": wp.get("merkle_root", ""),
            "thumbnail_url": st.get("thumbnail_url", "/v1/media/files/world_aethergate_cover.png"),
            "trailer_url": st.get("trailer_url", "/v1/media/files/melete_zimage_wan2_2_cinema.mp4"),
            "trailer_duration_label": st.get("trailer_duration_label", "Cinematic Trailer"),
            "photos": list(st.get("photos") or []),
            "top_features": _derive_top_features(wp, st.get("top_features")),
            "feature_flags": dict(wp.get("feature_flags") or {}),
            "camera_modes": dict(wp.get("camera_modes") or {}),
            "members": members,
            "member_count": len(members),
            "active_invites_count": len(active_invites),
            "total_playtime_hours": total_hrs,
            "rating": rating,
            "reviews": visible_reviews,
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
</style>
</head>
<body>
<nav class="nav">
  <a class="brand" href="/v1/worlds/lobby">CEREWORLD LOBBY</a>
  <div class="nav-links">
    <a href="/v1/media/omni-viewer">3D World</a>
    <a href="/v1/game/avatar-creator">Avatar Studio</a>
    <a href="/v1/mel/talk">Talk to Mel</a>
    <a href="/v1/mel/journal">Journal</a>
    <button class="btn btn-primary" id="btnOpenCreate" onclick="openCreateModal(true)">+ Create World</button>
  </div>
</nav>

<main class="wrap">
  <section class="hero">
    <div>
      <h1>Explore Multi-Tenant 3D Worlds</h1>
      <p>Every world is owned by its creator, configured by a portable Merkle WorldPack, and playable instantly in WebGL2. Click any world to watch its trailer, inspect features, read player reviews, or join.</p>
    </div>
    <div id="lobbyCount" style="color:#94a3b8;font-size:13px;font-weight:600;"></div>
  </section>

  <section class="controls">
    <div class="pills" id="genrePills"></div>
    <div class="search-row">
      <input id="qSearch" type="search" placeholder="Search worlds or owners..." oninput="renderCards()"/>
      <select id="sortSel" onchange="renderCards()">
        <option value="rating">Top Rated</option>
        <option value="playtime">Most Played</option>
        <option value="newest">Newest</option>
      </select>
    </div>
  </section>

  <section class="grid" id="worldGrid"></section>
</main>

<div class="modal-bg" id="createModal" onclick="if(event.target===this)openCreateModal(false)">
  <div class="modal">
    <h2>Create Your Own Multi-Tenant World</h2>
    <div class="field"><label>World Title</label><input id="cwTitle" placeholder="e.g. Emerald Drift Harbor"/></div>
    <div class="field"><label>World ID (URL slug)</label><input id="cwId" placeholder="e.g. emerald_drift_harbor"/></div>
    <div class="field"><label>Owner Handle (sole Owner)</label><input id="cwOwner" value="cklaus"/></div>
    <div class="field"><label>Gameplay Type</label><input id="cwType" value="Open-World Co-Op Sandbox"/></div>
    <div class="field"><label>Base WorldPack Template</label>
      <select id="cwTpl">
        <option value="aethergate_frontier">Aethergate Frontier (Full RPG + Vehicles + Survival)</option>
        <option value="sunset_speedway">Sunset Speedway (Golden-Hour Racing)</option>
        <option value="zen_sanctuary">Zen Sanctuary (Peaceful Architectural Builder)</option>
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

function esc(s){{ return String(s||'').replace(/[&<>"]/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c])); }}

function initPills(){{
  const genres = ['ALL', ...Array.from(new Set(WORLDS.map(w => w.gameplay_type)))];
  const box = document.getElementById('genrePills');
  box.innerHTML = genres.map(g => `<button class="pill ${{g===activeGenre?'active':''}}" onclick="setGenre('${{esc(g)}}')">${{g==='ALL'?'All Worlds':esc(g)}}</button>`).join('');
}}
window.setGenre = function(g){{ activeGenre = g; initPills(); renderCards(); }};

function renderCards(){{
  const q = (document.getElementById('qSearch').value || '').trim().toLowerCase();
  const sort = document.getElementById('sortSel').value;
  let items = WORLDS.filter(w => {{
    if (activeGenre !== 'ALL' && w.gameplay_type !== activeGenre) return false;
    if (q && !(w.title.toLowerCase().includes(q) || w.owner_id.toLowerCase().includes(q) || w.gameplay_type.toLowerCase().includes(q) || w.description.toLowerCase().includes(q))) return false;
    return true;
  }});
  if (sort === 'rating') items.sort((a,b) => (b.rating.positive_pct - a.rating.positive_pct) || (b.rating.total_reviews - a.rating.total_reviews));
  else if (sort === 'playtime') items.sort((a,b) => b.total_playtime_hours - a.total_playtime_hours);
  else items.sort((a,b) => String(b.release_date).localeCompare(String(a.release_date)));

  document.getElementById('lobbyCount').textContent = items.length + ' playable world' + (items.length===1?'':'s');
  const grid = document.getElementById('worldGrid');
  grid.innerHTML = items.map(w => `
    <article class="card" onclick="window.location.href='${{esc(w.profile_url)}}'">
      <div class="thumb-wrap">
        <img src="${{esc(w.thumbnail_url)}}" alt="${{esc(w.title)}}"/>
        <span class="badge-type">${{esc(w.gameplay_type)}}</span>
        <span class="badge-vis" style="background:${{esc(w.accent || '#0d9488')}}">${{esc(w.visibility)}}</span>
      </div>
      <div class="card-body">
        <div class="card-top">
          <div>
            <h2 class="card-title">${{esc(w.title)}}</h2>
            <div class="owner-line">Owner: <strong style="color:#e2e8f0">${{esc(w.owner_id)}}</strong> · ${{w.member_count}} members · ${{w.total_playtime_hours}} hrs played</div>
          </div>
        </div>
        <p class="desc">${{esc(w.description)}}</p>
        <div class="rating-row">
          <span class="rat-pos">👍 ${{w.rating.total_reviews ? (w.rating.positive_pct + '% · ' + esc(w.rating.rating_label)) : 'New Release'}}</span>
          <span style="color:#94a3b8">${{w.rating.total_reviews}} review${{w.rating.total_reviews===1?'':'s'}}</span>
        </div>
        <div class="feats">${{(w.top_features||[]).slice(0,3).map(f => `<span class="feat">${{esc(f)}}</span>`).join('')}}</div>
        <div class="card-actions" onclick="event.stopPropagation()">
          <a class="btn" href="${{esc(w.profile_url)}}">World Profile</a>
          <a class="btn btn-primary" href="${{esc(w.play_url)}}">▶ Play Now</a>
        </div>
      </div>
    </article>
  `).join('');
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
renderCards();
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
.cover-mini{{width:100%;aspect-ratio:16/7;object-fit:cover;border-radius:10px;margin-bottom:12px;border:1px solid var(--border)}}
.world-title{{margin:0 0 4px;font-size:26px;font-weight:800;line-height:1.15}}
.type-pill{{display:inline-block;background:rgba(45,212,191,.14);color:var(--accent);border:1px solid rgba(45,212,191,.38);border-radius:999px;padding:2px 10px;font-size:11.5px;font-weight:700;margin-bottom:10px}}
.meta-grid{{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:12px 0;padding:10px;background:rgba(7,12,22,.55);border-radius:10px;font-size:12px}}
.meta-grid span{{color:var(--muted);display:block;font-size:11px}}
.meta-grid strong{{color:#fff}}
.features{{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0 16px}}
.feat-chip{{background:rgba(148,163,184,.12);border:1px solid rgba(148,163,184,.16);color:#e2e8f0;border-radius:7px;padding:4px 9px;font-size:11.5px}}
.play-cta{{display:block;width:100%;text-align:center;background:linear-gradient(135deg,#0d9488,#2563eb);color:#fff;font-size:16px;font-weight:800;padding:14px 18px;border-radius:11px;text-decoration:none;border:none;cursor:pointer;box-shadow:0 8px 24px rgba(13,148,136,.32);transition:transform .12s}}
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
  <a class="brand" href="/v1/worlds/lobby">← WORLD LOBBY</a>
  <div class="nav-links">
    <a href="/v1/media/omni-viewer">3D World</a>
    <a href="/v1/game/avatar-creator">Avatar Studio</a>
    <a href="/v1/mel/talk">Talk to Mel</a>
  </div>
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
      <img class="cover-mini" id="coverMini" alt="{title_esc}"/>
      <h1 class="world-title" id="wTitle">{title_esc}</h1>
      <span class="type-pill" id="wType"></span>
      <p id="wDesc" style="margin:0 0 8px;color:#cbd5e1;font-size:13.5px;"></p>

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
        <a class="btn" id="btnConfigJson" href="#" target="_blank">WorldPack JSON</a>
        <button class="btn" onclick="scrollToTeam()">Team &amp; Invites</button>
      </div>
    </aside>
  </section>

  <section class="two-col">
    <div class="section-card">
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

<script>
let PROFILE = {prof_json};
let recChoice = true;
let activeSlide = 0; // 0 = trailer video, 1..N = photos

function esc(s){{ return String(s||'').replace(/[&<>"]/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c])); }}

function renderHeader(){{
  document.getElementById('coverMini').src = PROFILE.thumbnail_url;
  document.getElementById('wTitle').textContent = PROFILE.title;
  document.getElementById('wType').textContent = PROFILE.gameplay_type;
  document.getElementById('wDesc').textContent = PROFILE.description;
  const r = PROFILE.rating || {{}};
  document.getElementById('mRating').textContent = r.total_reviews ? (r.positive_pct + '% ' + r.rating_label + ' (' + r.total_reviews + ')') : 'New Release';
  document.getElementById('mRelease').textContent = PROFILE.release_date + ' · ' + (PROFILE.version || 'v1.0');
  document.getElementById('mOwner').textContent = PROFILE.owner_id + ' (Owner)';
  document.getElementById('mCommunity').textContent = PROFILE.member_count + ' members · ' + PROFILE.total_playtime_hours + ' hrs';
  document.getElementById('wFeatures').innerHTML = (PROFILE.top_features || []).map(f => `<span class="feat-chip">${{esc(f)}}</span>`).join('');
  document.getElementById('btnPlayWorld').href = PROFILE.play_url;
  document.getElementById('btnConfigJson').href = PROFILE.config_url;
}}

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

renderHeader();
renderThumbs();
renderMembers();
renderReviews();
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

        # 6. Lobby & Profile HTML render cleanly with all required storefront elements
        lobby_html = render_world_lobby_html(store.list_lobby_worlds())
        prof_html = render_world_profile_html(store.get_world_profile("aethergate_frontier"))
        checks["lobby_and_profile_html_ok"] = bool(
            "Explore Multi-Tenant 3D Worlds" in lobby_html
            and "aethergate_frontier" in lobby_html
            and "Play / Join World" in prof_html
            and "Was this review helpful?" in prof_html
            and "<video" in prof_html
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
