#!/usr/bin/env python3
"""CereWorld Progressive On-Demand Character Streaming Engine.

Implements "download only what you need" real-time 3D character streaming:
  1. SharedRigDeduplicator: Merkle SHA-256 content-addressed shared assets
     (`smplx_17_bone_rig`, `standard_16_facial_pack`) downloaded once per client
     and reused across all characters sharing the skeleton or facial pack.
  2. ProgressiveLODPackager: Deterministic 4-tier zlib-compressed Merkle-hashed
     progressive LOD chunks sliced from any Deformable3DGSAvatar:
       - LOD 3 (dna_proxy, < 2 KB): traits DNA, bounds, dominant RGB, shared rig
         hash, and 32-splat silhouette proxy for instant zero-freeze spawn (>45m
         or adjacent room prefetch).
       - LOD 2 (crowd_mid): 256-splat int16-quantized body + u8 colors + bone
         indices for 18-45m crowds.
       - LOD 1 (gameplay_full): full splat_count quantized rigged body + PBR
         material descriptors + locomotion rig reference for 4-18m.
       - LOD 0 (hero_closeup): high-precision float32 head/face splats + full
         body + shared 16-state close-up facial pack hash + eye-gaze/lip-sync
         parameters, streamed ONLY at <4.0m or active dialogue focus.
     Supports ETag / HTTP 304 cache validation and bit-exact byte-range slicing.
  3. DistanceFOVInterestScheduler: Room-gated, distance+FOV+dialogue priority
     scheduler with strict per-tick bandwidth budgeting.
  4. ClientAssetCacheLRU: Browser IndexedDB + GPU VRAM LRU cache with shared
     asset deduplication and hard VRAM caps that never evict pinned dialogue or
     <4m hero characters.
  5. ProgressiveCharacterStreamer: Unified runtime facade pre-indexed with all
     6 avatars from AvatarDataFactoryLibrary.

CPU-only pure Python + numpy + stdlib (zero GPU/CUDA usage; GPU 1 untouched).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import struct
import sys
import zlib
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

OMNIWORLD_DIR = Path(__file__).resolve().parent
if str(OMNIWORLD_DIR) not in sys.path:
    sys.path.insert(0, str(OMNIWORLD_DIR))

from cereworld_3d_avatar_creator import (  # noqa: E402
    AvatarDataFactoryLibrary,
    AvatarTraits,
    Deformable3DGSAvatar,
)
from cereworld_human_animation_suite import (  # noqa: E402
    BONES17,
    STANDARD_16_FACIAL_STATES,
    facial_expression_state,
)


class StreamerSafetyError(ValueError):
    """Raised when LOD, byte range, cache budget, or streaming input is invalid."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass(frozen=True)
class SharedAssetChunk:
    asset_name: str
    merkle_hash: str
    etag: str
    raw_bytes: int
    compressed_bytes: int
    payload: bytes

    def meta(self) -> Dict[str, Any]:
        return {
            "asset_name": self.asset_name,
            "merkle_hash": self.merkle_hash,
            "etag": self.etag,
            "raw_bytes": self.raw_bytes,
            "compressed_bytes": self.compressed_bytes,
        }


class SharedRigDeduplicator:
    """Content-addressed store for shared character rigs and 16-state facial packs."""

    def __init__(self) -> None:
        self._assets: Dict[str, SharedAssetChunk] = {}
        self._by_name: Dict[str, str] = {}
        self.dedup_hits: int = 0
        self.saved_bytes: int = 0
        self._register_builtin_shared_assets()

    def _register_builtin_shared_assets(self) -> None:
        rig_doc = {
            "kind": "smplx_17_bone_rig",
            "version": 1,
            "bones": list(BONES17),
            "bone_count": len(BONES17),
            "rest_pose_m": [[0.0, round(i * 0.095, 4), 0.0] for i in range(len(BONES17))],
        }
        self.register("smplx_17_bone_rig", _canonical_json_bytes(rig_doc))

        facial_states_map: Dict[str, Dict[str, float]] = {}
        for state_name in STANDARD_16_FACIAL_STATES:
            res = facial_expression_state(state_name, frame=15, fps=30.0)
            bs = res.get("blendshapes", res) if isinstance(res, dict) else {}
            facial_states_map[state_name] = {
                bk: round(float(bv), 4)
                for bk, bv in sorted(bs.items())
                if isinstance(bv, (int, float))
            }
        facial_doc = {
            "kind": "standard_16_facial_pack",
            "version": 1,
            "state_count": len(STANDARD_16_FACIAL_STATES),
            "states": facial_states_map,
        }
        self.register("standard_16_facial_pack", _canonical_json_bytes(facial_doc))

    def register(self, asset_name: str, raw_payload: bytes) -> SharedAssetChunk:
        compressed = zlib.compress(raw_payload, level=6)
        digest = _sha256_bytes(compressed)
        chunk = SharedAssetChunk(
            asset_name=asset_name,
            merkle_hash=digest,
            etag=f'"{digest[:16]}"',
            raw_bytes=len(raw_payload),
            compressed_bytes=len(compressed),
            payload=compressed,
        )
        self._assets[digest] = chunk
        self._by_name[asset_name] = digest
        return chunk

    def get_by_name(self, asset_name: str) -> SharedAssetChunk:
        if asset_name not in self._by_name:
            raise StreamerSafetyError(f"Unknown shared asset: {asset_name}")
        return self._assets[self._by_name[asset_name]]

    def get_by_hash(self, merkle_hash: str) -> SharedAssetChunk:
        if merkle_hash not in self._assets:
            raise StreamerSafetyError(f"Unknown shared asset hash: {merkle_hash}")
        return self._assets[merkle_hash]

    def resolve_for_client(
        self,
        required_hashes: Sequence[str],
        client_have_hashes: Optional[Set[str]] = None,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Return only shared assets the client does NOT already hold."""
        have = client_have_hashes or set()
        missing: List[Dict[str, Any]] = []
        saved_this_call = 0
        for h in required_hashes:
            chunk = self.get_by_hash(h)
            if h in have:
                self.dedup_hits += 1
                self.saved_bytes += chunk.compressed_bytes
                saved_this_call += chunk.compressed_bytes
            else:
                missing.append(chunk.meta())
        return missing, saved_this_call

    def stats(self) -> Dict[str, Any]:
        return {
            "shared_asset_count": len(self._assets),
            "assets": {name: self._assets[h].meta() for name, h in self._by_name.items()},
            "dedup_hits": self.dedup_hits,
            "saved_bytes": self.saved_bytes,
        }


@dataclass(frozen=True)
class LODChunk:
    avatar_id: str
    avatar_merkle_id: str
    lod: int
    tier_name: str
    splat_count: int
    merkle_hash: str
    etag: str
    raw_bytes: int
    compressed_bytes: int
    shared_deps: Tuple[str, ...]
    payload: bytes

    def meta(self) -> Dict[str, Any]:
        return {
            "avatar_id": self.avatar_id,
            "avatar_merkle_id": self.avatar_merkle_id,
            "lod": self.lod,
            "tier_name": self.tier_name,
            "splat_count": self.splat_count,
            "merkle_hash": self.merkle_hash,
            "etag": self.etag,
            "raw_bytes": self.raw_bytes,
            "compressed_bytes": self.compressed_bytes,
            "shared_deps": list(self.shared_deps),
        }


LOD_TIER_NAMES: Dict[int, str] = {
    3: "dna_proxy",
    2: "crowd_mid",
    1: "gameplay_full",
    0: "hero_closeup",
}


class ProgressiveLODPackager:
    """Slices any Deformable3DGSAvatar into 4 deterministic progressive LOD chunks."""

    def __init__(self, deduplicator: SharedRigDeduplicator) -> None:
        self.deduplicator = deduplicator
        self._packs: Dict[str, Dict[int, LODChunk]] = {}
        self._merkle_to_id: Dict[str, str] = {}

    @staticmethod
    def _sample_indices(total: int, target: int) -> np.ndarray:
        if target >= total:
            return np.arange(total, dtype=np.int32)
        return np.linspace(0, total - 1, num=target, dtype=np.int32)

    @staticmethod
    def _quantize_positions_i16(pos: np.ndarray) -> Tuple[np.ndarray, List[float], List[float]]:
        pmin = pos.min(axis=0).astype(np.float32)
        pmax = pos.max(axis=0).astype(np.float32)
        span = np.maximum(pmax - pmin, 1e-5)
        norm = np.clip((pos - pmin) / span, 0.0, 1.0)
        q = np.round(norm * 65535.0 - 32768.0).astype(np.int16)
        return q, [round(float(x), 4) for x in pmin], [round(float(x), 4) for x in pmax]

    @staticmethod
    def _pack_binary_chunk(header: Dict[str, Any], binary_blob: bytes) -> bytes:
        hdr_bytes = _canonical_json_bytes(header)
        return struct.pack("<I", len(hdr_bytes)) + hdr_bytes + binary_blob

    def package_avatar(self, avatar_id: str, avatar: Deformable3DGSAvatar) -> Dict[int, LODChunk]:
        n = int(avatar.splat_count)
        if n <= 0 or avatar.base_positions.shape != (n, 3):
            raise StreamerSafetyError(f"Invalid avatar geometry for {avatar_id}")

        rig_hash = self.deduplicator.get_by_name("smplx_17_bone_rig").merkle_hash
        facial_hash = self.deduplicator.get_by_name("standard_16_facial_pack").merkle_hash

        pos = np.asarray(avatar.base_positions, dtype=np.float32)
        col = np.asarray(avatar.colors_u8, dtype=np.uint8)
        bidx = np.asarray(avatar.bone_indices, dtype=np.int32)
        bw = np.asarray(avatar.bone_weights, dtype=np.float32)
        regions = list(avatar.regions)

        dominant_rgb = [int(round(float(c))) for c in col.mean(axis=0)]
        pmin_all = [round(float(x), 4) for x in pos.min(axis=0)]
        pmax_all = [round(float(x), 4) for x in pos.max(axis=0)]
        traits_dict = asdict(avatar.traits) if dataclasses.is_dataclass(avatar.traits) else dict(avatar.traits)

        chunks: Dict[int, LODChunk] = {}

        # LOD 3: dna_proxy (< 2048 bytes compressed) - 32-splat silhouette + DNA traits
        idx3 = self._sample_indices(n, min(32, n))
        q3, bmin3, bmax3 = self._quantize_positions_i16(pos[idx3])
        hdr3 = {
            "lod": 3,
            "tier": LOD_TIER_NAMES[3],
            "avatar_id": avatar_id,
            "merkle_id": avatar.merkle_id,
            "splat_count": int(len(idx3)),
            "traits": traits_dict,
            "dominant_rgb": dominant_rgb,
            "bounds_min": bmin3,
            "bounds_max": bmax3,
            "shared_rig": rig_hash,
        }
        blob3 = q3.tobytes() + col[idx3].tobytes()
        raw3 = self._pack_binary_chunk(hdr3, blob3)
        comp3 = zlib.compress(raw3, level=9)
        if len(comp3) >= 2048:
            raise StreamerSafetyError(
                f"LOD 3 dna_proxy for {avatar_id} exceeded 2048 B budget ({len(comp3)} B)"
            )
        h3 = _sha256_bytes(comp3)
        chunks[3] = LODChunk(
            avatar_id=avatar_id,
            avatar_merkle_id=avatar.merkle_id,
            lod=3,
            tier_name=LOD_TIER_NAMES[3],
            splat_count=int(len(idx3)),
            merkle_hash=h3,
            etag=f'"{h3[:16]}"',
            raw_bytes=len(raw3),
            compressed_bytes=len(comp3),
            shared_deps=(rig_hash,),
            payload=comp3,
        )

        # LOD 2: crowd_mid - 256-splat int16 quantized body + u8 colors + primary bone u8
        idx2 = self._sample_indices(n, min(256, n))
        q2, bmin2, bmax2 = self._quantize_positions_i16(pos[idx2])
        bone2 = np.clip(bidx[idx2, 0], 0, 255).astype(np.uint8)
        hdr2 = {
            "lod": 2,
            "tier": LOD_TIER_NAMES[2],
            "avatar_id": avatar_id,
            "merkle_id": avatar.merkle_id,
            "splat_count": int(len(idx2)),
            "bounds_min": bmin2,
            "bounds_max": bmax2,
            "shared_rig": rig_hash,
        }
        blob2 = q2.tobytes() + col[idx2].tobytes() + bone2.tobytes()
        raw2 = self._pack_binary_chunk(hdr2, blob2)
        comp2 = zlib.compress(raw2, level=6)
        h2 = _sha256_bytes(comp2)
        chunks[2] = LODChunk(
            avatar_id=avatar_id,
            avatar_merkle_id=avatar.merkle_id,
            lod=2,
            tier_name=LOD_TIER_NAMES[2],
            splat_count=int(len(idx2)),
            merkle_hash=h2,
            etag=f'"{h2[:16]}"',
            raw_bytes=len(raw2),
            compressed_bytes=len(comp2),
            shared_deps=(rig_hash,),
            payload=comp2,
        )

        # LOD 1: gameplay_full - full splat_count quantized rigged body + 2 bone weights + PBR descriptors
        q1, bmin1, bmax1 = self._quantize_positions_i16(pos)
        bidx1_u8 = np.clip(bidx, 0, 255).astype(np.uint8)
        bw1_u8 = np.clip(np.round(bw * 255.0), 0, 255).astype(np.uint8)
        hdr1 = {
            "lod": 1,
            "tier": LOD_TIER_NAMES[1],
            "avatar_id": avatar_id,
            "merkle_id": avatar.merkle_id,
            "splat_count": n,
            "bounds_min": bmin1,
            "bounds_max": bmax1,
            "pbr_maps": ["albedo", "normal", "roughness", "metallic", "ao", "emissive"],
            "shared_rig": rig_hash,
        }
        blob1 = q1.tobytes() + col.tobytes() + bidx1_u8.tobytes() + bw1_u8.tobytes()
        raw1 = self._pack_binary_chunk(hdr1, blob1)
        comp1 = zlib.compress(raw1, level=6)
        h1 = _sha256_bytes(comp1)
        chunks[1] = LODChunk(
            avatar_id=avatar_id,
            avatar_merkle_id=avatar.merkle_id,
            lod=1,
            tier_name=LOD_TIER_NAMES[1],
            splat_count=n,
            merkle_hash=h1,
            etag=f'"{h1[:16]}"',
            raw_bytes=len(raw1),
            compressed_bytes=len(comp1),
            shared_deps=(rig_hash,),
            payload=comp1,
        )

        # LOD 0: hero_closeup - full float32 positions + head/face high-precision metadata + 16 facial pack dep
        head_indices = np.asarray(
            [
                i
                for i, r in enumerate(regions)
                if any(k in str(r).lower() for k in ("head", "face", "eye", "mouth", "jaw", "brow", "hair"))
            ],
            dtype=np.int32,
        )
        if head_indices.size == 0:
            head_indices = np.arange(min(256, n), dtype=np.int32)
        hdr0 = {
            "lod": 0,
            "tier": LOD_TIER_NAMES[0],
            "avatar_id": avatar_id,
            "merkle_id": avatar.merkle_id,
            "splat_count": n,
            "head_face_splat_count": int(head_indices.size),
            "bounds_min": pmin_all,
            "bounds_max": pmax_all,
            "eye_gaze_tracking": True,
            "lip_sync_arkit_12": True,
            "facial_state_count": len(STANDARD_16_FACIAL_STATES),
            "shared_rig": rig_hash,
            "shared_facial_pack": facial_hash,
        }
        blob0 = (
            pos.astype(np.float32).tobytes()
            + col.tobytes()
            + bidx.astype(np.int16).tobytes()
            + bw.astype(np.float16).tobytes()
            + head_indices.astype(np.int32).tobytes()
        )
        raw0 = self._pack_binary_chunk(hdr0, blob0)
        comp0 = zlib.compress(raw0, level=6)
        h0 = _sha256_bytes(comp0)
        chunks[0] = LODChunk(
            avatar_id=avatar_id,
            avatar_merkle_id=avatar.merkle_id,
            lod=0,
            tier_name=LOD_TIER_NAMES[0],
            splat_count=n,
            merkle_hash=h0,
            etag=f'"{h0[:16]}"',
            raw_bytes=len(raw0),
            compressed_bytes=len(comp0),
            shared_deps=(rig_hash, facial_hash),
            payload=comp0,
        )

        self._packs[avatar_id] = chunks
        self._merkle_to_id[avatar.merkle_id] = avatar_id
        return chunks

    def resolve_avatar_id(self, avatar_id_or_hash: str) -> str:
        if avatar_id_or_hash in self._packs:
            return avatar_id_or_hash
        if avatar_id_or_hash in self._merkle_to_id:
            return self._merkle_to_id[avatar_id_or_hash]
        # Prefix match on merkle hash (>= 8 hex chars)
        if len(avatar_id_or_hash) >= 8:
            matches = [aid for mh, aid in self._merkle_to_id.items() if mh.startswith(avatar_id_or_hash)]
            if len(matches) == 1:
                return matches[0]
        raise StreamerSafetyError(f"Unknown avatar_id or merkle hash: {avatar_id_or_hash}")

    def get_lod_chunk(self, avatar_id_or_hash: str, lod: int) -> LODChunk:
        if not isinstance(lod, int) or lod not in (0, 1, 2, 3):
            raise StreamerSafetyError(f"Invalid LOD level {lod!r}; must be 0, 1, 2, or 3")
        aid = self.resolve_avatar_id(avatar_id_or_hash)
        return self._packs[aid][lod]

    def get_chunk_range(
        self,
        avatar_id_or_hash: str,
        lod: int,
        start: int,
        end: int,
    ) -> Tuple[bytes, int]:
        """Return inclusive byte slice [start, end] and total payload length."""
        chunk = self.get_lod_chunk(avatar_id_or_hash, lod)
        total = len(chunk.payload)
        if start < 0 or end < start or end >= total:
            raise StreamerSafetyError(
                f"Invalid byte range [{start}, {end}] for payload length {total}"
            )
        return chunk.payload[start : end + 1], total

    def manifest(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for aid, lods in sorted(self._packs.items()):
            out[aid] = {
                "avatar_id": aid,
                "merkle_id": lods[3].avatar_merkle_id,
                "lods": {str(k): lods[k].meta() for k in (3, 2, 1, 0)},
            }
        return out


class DistanceFOVInterestScheduler:
    """Room-gated distance + FOV + dialogue interest scheduler with per-tick byte caps."""

    def __init__(self, packager: ProgressiveLODPackager) -> None:
        self.packager = packager

    @staticmethod
    def _angle_in_fov(
        player_pos: Sequence[float],
        player_yaw_deg: float,
        actor_pos: Sequence[float],
        fov_deg: float,
    ) -> Tuple[float, bool]:
        dx = float(actor_pos[0]) - float(player_pos[0])
        dy = float(actor_pos[1]) - float(player_pos[1])
        dz = float(actor_pos[2]) - float(player_pos[2])
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist < 1e-6:
            return 0.0, True
        yaw_rad = math.radians(player_yaw_deg)
        fx, fz = math.sin(yaw_rad), math.cos(yaw_rad)
        hdist = math.sqrt(dx * dx + dz * dz)
        if hdist < 1e-6:
            return dist, True
        cos_theta = max(-1.0, min(1.0, (dx * fx + dz * fz) / hdist))
        half_fov_rad = math.radians(max(1.0, min(180.0, fov_deg)) * 0.5)
        return dist, (cos_theta >= math.cos(half_fov_rad))

    def target_lod_for_actor(
        self,
        player_pos: Sequence[float],
        player_yaw_deg: float,
        player_room: str,
        adjacent_rooms: Set[str],
        actor: Dict[str, Any],
        dialogue_target: Optional[str] = None,
        fov_deg: float = 90.0,
    ) -> Tuple[Optional[int], int, float, bool]:
        """Return (target_lod, priority_rank_lower_is_higher, distance_m, in_fov)."""
        actor_id = str(actor["actor_id"])
        room = str(actor.get("room", player_room))
        dist, in_fov = self._angle_in_fov(player_pos, player_yaw_deg, actor["pos"], fov_deg)

        if dialogue_target is not None and actor_id == dialogue_target:
            return 0, 0, dist, True

        if room != player_room:
            if room in adjacent_rooms:
                return 3, 50, dist, in_fov
            return None, 999, dist, False

        if dist < 4.0 and in_fov:
            return 0, 10, dist, True
        if dist < 6.0 and not in_fov:
            return 1, 30, dist, False
        if dist < 18.0:
            return 1, (20 if in_fov else 35), dist, in_fov
        if dist <= 45.0:
            return 2, (25 if in_fov else 40), dist, in_fov
        return 3, 45, dist, in_fov

    def schedule_tick(
        self,
        player_pos: Sequence[float],
        player_yaw_deg: float,
        player_room: str,
        adjacent_rooms: Iterable[str],
        actors: Sequence[Dict[str, Any]],
        client_have_hashes: Optional[Set[str]] = None,
        dialogue_target: Optional[str] = None,
        fov_deg: float = 90.0,
        max_bytes_per_tick: int = 65536,
    ) -> Dict[str, Any]:
        if max_bytes_per_tick <= 0:
            raise StreamerSafetyError(f"max_bytes_per_tick must be > 0, got {max_bytes_per_tick}")

        adj = set(adjacent_rooms)
        have = set(client_have_hashes or set())
        target_lods: Dict[str, Optional[int]] = {}
        evict_actors: List[str] = []
        candidates: List[Tuple[int, float, str, str, int, LODChunk]] = []

        for actor in actors:
            actor_id = str(actor["actor_id"])
            avatar_id = str(actor["avatar_id"])
            tlod, prio, dist, _ = self.target_lod_for_actor(
                player_pos=player_pos,
                player_yaw_deg=player_yaw_deg,
                player_room=player_room,
                adjacent_rooms=adj,
                actor=actor,
                dialogue_target=dialogue_target,
                fov_deg=fov_deg,
            )
            target_lods[actor_id] = tlod
            if tlod is None:
                evict_actors.append(actor_id)
                continue
            chunk = self.packager.get_lod_chunk(avatar_id, tlod)
            if chunk.merkle_hash not in have:
                candidates.append((prio, dist, actor_id, avatar_id, tlod, chunk))

        candidates.sort(key=lambda item: (item[0], item[1], item[2]))

        fetch_chunks: List[Dict[str, Any]] = []
        deferred_actors: List[str] = []
        bytes_used = 0
        dedup_saved_bytes = 0
        scheduled_shared: Set[str] = set()

        for prio, dist, actor_id, avatar_id, tlod, chunk in candidates:
            shared_needed: List[Dict[str, Any]] = []
            shared_cost = 0
            saved_here = 0
            for dep_hash in chunk.shared_deps:
                dep_chunk = self.packager.deduplicator.get_by_hash(dep_hash)
                if dep_hash in have or dep_hash in scheduled_shared:
                    saved_here += dep_chunk.compressed_bytes
                else:
                    shared_needed.append(dep_chunk.meta())
                    shared_cost += dep_chunk.compressed_bytes

            total_cost = chunk.compressed_bytes + shared_cost
            if bytes_used + total_cost > max_bytes_per_tick:
                # Try progressive fallback to LOD 3 DNA proxy if it fits and client doesn't have it
                dna_chunk = self.packager.get_lod_chunk(avatar_id, 3)
                dna_shared_cost = 0
                dna_shared_needed: List[Dict[str, Any]] = []
                for dep_hash in dna_chunk.shared_deps:
                    dep_chunk = self.packager.deduplicator.get_by_hash(dep_hash)
                    if dep_hash not in have and dep_hash not in scheduled_shared:
                        dna_shared_needed.append(dep_chunk.meta())
                        dna_shared_cost += dep_chunk.compressed_bytes
                if (
                    tlod < 3
                    and dna_chunk.merkle_hash not in have
                    and bytes_used + dna_chunk.compressed_bytes + dna_shared_cost <= max_bytes_per_tick
                ):
                    for sm in dna_shared_needed:
                        scheduled_shared.add(sm["merkle_hash"])
                    bytes_used += dna_chunk.compressed_bytes + dna_shared_cost
                    fetch_chunks.append(
                        {
                            "actor_id": actor_id,
                            "avatar_id": avatar_id,
                            "requested_lod": tlod,
                            "delivered_lod": 3,
                            "progressive_fallback": True,
                            "priority": prio,
                            "distance_m": round(dist, 3),
                            "chunk": dna_chunk.meta(),
                            "shared_chunks": dna_shared_needed,
                            "bytes": dna_chunk.compressed_bytes + dna_shared_cost,
                        }
                    )
                    have.add(dna_chunk.merkle_hash)
                deferred_actors.append(actor_id)
                continue

            for sm in shared_needed:
                scheduled_shared.add(sm["merkle_hash"])
            have.add(chunk.merkle_hash)
            bytes_used += total_cost
            dedup_saved_bytes += saved_here
            fetch_chunks.append(
                {
                    "actor_id": actor_id,
                    "avatar_id": avatar_id,
                    "requested_lod": tlod,
                    "delivered_lod": tlod,
                    "progressive_fallback": False,
                    "priority": prio,
                    "distance_m": round(dist, 3),
                    "chunk": chunk.meta(),
                    "shared_chunks": shared_needed,
                    "bytes": total_cost,
                }
            )

        return {
            "target_lods": target_lods,
            "fetch_chunks": fetch_chunks,
            "evict_actors": evict_actors,
            "deferred_actors": deferred_actors,
            "bandwidth_bytes": bytes_used,
            "max_bytes_per_tick": max_bytes_per_tick,
            "dedup_saved_bytes": dedup_saved_bytes,
        }


@dataclass
class _CacheEntry:
    key: str
    merkle_hash: str
    kind: str  # "lod" | "shared"
    size_bytes: int
    priority: int  # lower = more important
    pinned: bool
    actor_id: Optional[str] = None
    lod: Optional[int] = None


class ClientAssetCacheLRU:
    """Browser IndexedDB + GPU VRAM LRU cache with hard VRAM cap & pin protection."""

    def __init__(self, max_vram_bytes: int) -> None:
        if max_vram_bytes <= 0:
            raise StreamerSafetyError(f"max_vram_bytes must be > 0, got {max_vram_bytes}")
        self.max_vram_bytes = int(max_vram_bytes)
        self._entries: "OrderedDict[str, _CacheEntry]" = OrderedDict()
        self._shared_refs: Dict[str, Set[str]] = {}
        self.current_vram_bytes: int = 0
        self.eviction_count: int = 0
        self.shared_dedup_hits: int = 0
        self.shared_saved_bytes: int = 0

    def resident_hashes(self) -> Set[str]:
        return {e.merkle_hash for e in self._entries.values()}

    def _evict_for_space(self, needed_bytes: int) -> List[str]:
        evicted: List[str] = []
        while self.current_vram_bytes + needed_bytes > self.max_vram_bytes:
            # Choose lowest-importance (highest priority int), then oldest LRU, never pinned.
            candidates = [
                (e.priority, idx, k)
                for idx, (k, e) in enumerate(self._entries.items())
                if not e.pinned
            ]
            if not candidates:
                break
            # Evict highest priority value first (far/low importance); tie-break oldest LRU (lowest idx).
            candidates.sort(key=lambda item: (-item[0], item[1]))
            victim_key = candidates[0][2]
            victim = self._entries.pop(victim_key)
            self.current_vram_bytes -= victim.size_bytes
            self.eviction_count += 1
            evicted.append(victim_key)
            for s_key, refs in list(self._shared_refs.items()):
                refs.discard(victim_key)
        return evicted

    def put_shared(self, merkle_hash: str, size_bytes: int, owner_key: str) -> Tuple[bool, List[str]]:
        key = f"shared:{merkle_hash}"
        if key in self._entries:
            self._entries.move_to_end(key)
            self._shared_refs.setdefault(key, set()).add(owner_key)
            self.shared_dedup_hits += 1
            self.shared_saved_bytes += size_bytes
            return False, []
        evicted = self._evict_for_space(size_bytes)
        self._entries[key] = _CacheEntry(
            key=key,
            merkle_hash=merkle_hash,
            kind="shared",
            size_bytes=size_bytes,
            priority=5,  # Shared rigs/facial packs are high-reuse
            pinned=False,
        )
        self._shared_refs[key] = {owner_key}
        self.current_vram_bytes += size_bytes
        return True, evicted

    def put_lod(
        self,
        actor_id: str,
        lod: int,
        merkle_hash: str,
        size_bytes: int,
        priority: int,
        pinned: bool,
        shared_deps: Sequence[Tuple[str, int]] = (),
    ) -> Dict[str, Any]:
        key = f"actor:{actor_id}:lod{lod}"
        evicted_all: List[str] = []

        for sh_hash, sh_bytes in shared_deps:
            _, ev = self.put_shared(sh_hash, sh_bytes, owner_key=key)
            evicted_all.extend(ev)

        if key in self._entries:
            old = self._entries.pop(key)
            self.current_vram_bytes -= old.size_bytes

        evicted_all.extend(self._evict_for_space(size_bytes))
        if self.current_vram_bytes + size_bytes > self.max_vram_bytes:
            raise StreamerSafetyError(
                f"Cannot fit {key} ({size_bytes} B) within pinned VRAM budget {self.max_vram_bytes} B"
            )

        self._entries[key] = _CacheEntry(
            key=key,
            merkle_hash=merkle_hash,
            kind="lod",
            size_bytes=size_bytes,
            priority=priority,
            pinned=pinned,
            actor_id=actor_id,
            lod=lod,
        )
        self.current_vram_bytes += size_bytes
        return {
            "stored_key": key,
            "evicted_keys": evicted_all,
            "current_vram_bytes": self.current_vram_bytes,
            "max_vram_bytes": self.max_vram_bytes,
        }

    def evict_actor(self, actor_id: str) -> List[str]:
        removed: List[str] = []
        for k in [k for k, e in self._entries.items() if e.actor_id == actor_id and not e.pinned]:
            entry = self._entries.pop(k)
            self.current_vram_bytes -= entry.size_bytes
            self.eviction_count += 1
            removed.append(k)
        return removed

    def snapshot(self) -> Dict[str, Any]:
        return {
            "current_vram_bytes": self.current_vram_bytes,
            "max_vram_bytes": self.max_vram_bytes,
            "utilization": round(self.current_vram_bytes / float(self.max_vram_bytes), 4),
            "resident_keys": list(self._entries.keys()),
            "pinned_keys": [k for k, e in self._entries.items() if e.pinned],
            "eviction_count": self.eviction_count,
            "shared_dedup_hits": self.shared_dedup_hits,
            "shared_saved_bytes": self.shared_saved_bytes,
        }


class ProgressiveCharacterStreamer:
    """Unified streaming API pre-indexed with all 6 CereWorld library avatars."""

    def __init__(self, library: Optional[AvatarDataFactoryLibrary] = None) -> None:
        self.deduplicator = SharedRigDeduplicator()
        self.packager = ProgressiveLODPackager(self.deduplicator)
        self.scheduler = DistanceFOVInterestScheduler(self.packager)
        self.library = library if library is not None else AvatarDataFactoryLibrary()
        for aid, avatar in self.library.avatars.items():
            self.packager.package_avatar(aid, avatar)

    def register_custom_avatar(self, avatar_id: str, traits: AvatarTraits) -> Dict[str, Any]:
        avatar = Deformable3DGSAvatar(traits)
        chunks = self.packager.package_avatar(avatar_id, avatar)
        return {
            "avatar_id": avatar_id,
            "merkle_id": avatar.merkle_id,
            "lods": {str(k): chunks[k].meta() for k in (3, 2, 1, 0)},
        }

    def list_manifest(self) -> Dict[str, Any]:
        return {
            "avatar_count": len(self.packager._packs),
            "shared_assets": self.deduplicator.stats(),
            "avatars": self.packager.manifest(),
        }

    def get_chunk(
        self,
        avatar_id_or_hash: str,
        lod: int,
        if_none_match: Optional[str] = None,
        byte_range: Optional[Tuple[int, int]] = None,
        client_have_hashes: Optional[Set[str]] = None,
    ) -> Dict[str, Any]:
        chunk = self.packager.get_lod_chunk(avatar_id_or_hash, lod)
        if if_none_match is not None and if_none_match.strip() == chunk.etag:
            return {
                "status": 304,
                "not_modified": True,
                "etag": chunk.etag,
                "merkle_hash": chunk.merkle_hash,
                "bytes_transferred": 0,
            }

        missing_shared, saved_bytes = self.deduplicator.resolve_for_client(
            chunk.shared_deps, client_have_hashes=client_have_hashes
        )
        if byte_range is not None:
            start, end = byte_range
            slice_bytes, total = self.packager.get_chunk_range(avatar_id_or_hash, lod, start, end)
            return {
                "status": 206,
                "partial_content": True,
                "content_range": f"bytes {start}-{end}/{total}",
                "etag": chunk.etag,
                "merkle_hash": chunk.merkle_hash,
                "meta": chunk.meta(),
                "missing_shared_deps": missing_shared,
                "dedup_saved_bytes": saved_bytes,
                "bytes_transferred": len(slice_bytes),
                "payload": slice_bytes,
            }

        return {
            "status": 200,
            "not_modified": False,
            "etag": chunk.etag,
            "merkle_hash": chunk.merkle_hash,
            "meta": chunk.meta(),
            "missing_shared_deps": missing_shared,
            "dedup_saved_bytes": saved_bytes,
            "bytes_transferred": len(chunk.payload),
            "payload": chunk.payload,
        }

    def get_shared_chunk(
        self,
        name_or_hash: str,
        if_none_match: Optional[str] = None,
    ) -> Dict[str, Any]:
        try:
            chunk = self.deduplicator.get_by_name(name_or_hash)
        except StreamerSafetyError:
            chunk = self.deduplicator.get_by_hash(name_or_hash)
        if if_none_match is not None and if_none_match.strip() == chunk.etag:
            return {
                "status": 304,
                "not_modified": True,
                "etag": chunk.etag,
                "merkle_hash": chunk.merkle_hash,
                "bytes_transferred": 0,
            }
        return {
            "status": 200,
            "not_modified": False,
            "etag": chunk.etag,
            "merkle_hash": chunk.merkle_hash,
            "meta": chunk.meta(),
            "bytes_transferred": len(chunk.payload),
            "payload": chunk.payload,
        }

    def plan_stream(
        self,
        player_pos: Sequence[float],
        player_yaw_deg: float,
        player_room: str,
        adjacent_rooms: Iterable[str],
        actors: Sequence[Dict[str, Any]],
        client_have_hashes: Optional[Set[str]] = None,
        dialogue_target: Optional[str] = None,
        fov_deg: float = 90.0,
        max_bytes_per_tick: int = 65536,
    ) -> Dict[str, Any]:
        return self.scheduler.schedule_tick(
            player_pos=player_pos,
            player_yaw_deg=player_yaw_deg,
            player_room=player_room,
            adjacent_rooms=adjacent_rooms,
            actors=actors,
            client_have_hashes=client_have_hashes,
            dialogue_target=dialogue_target,
            fov_deg=fov_deg,
            max_bytes_per_tick=max_bytes_per_tick,
        )


def run_self_test() -> Dict[str, Any]:
    streamer = ProgressiveCharacterStreamer()
    manifest = streamer.list_manifest()
    avatars = list(manifest["avatars"].keys())

    # 1. All 6 avatars packaged with monotonic LOD sizes & LOD 3 < 2048 B
    c1_monotonic = len(avatars) >= 6
    lod_sizes_sample: Dict[str, int] = {}
    for aid in avatars:
        l3 = streamer.packager.get_lod_chunk(aid, 3)
        l2 = streamer.packager.get_lod_chunk(aid, 2)
        l1 = streamer.packager.get_lod_chunk(aid, 1)
        l0 = streamer.packager.get_lod_chunk(aid, 0)
        if not (
            l3.compressed_bytes < 2048
            and l3.compressed_bytes < l2.compressed_bytes < l1.compressed_bytes < l0.compressed_bytes
            and l3.splat_count < l2.splat_count < l1.splat_count
        ):
            c1_monotonic = False
        if aid == "melete_emerald_guardian":
            lod_sizes_sample = {
                "lod3_dna_bytes": l3.compressed_bytes,
                "lod2_crowd_bytes": l2.compressed_bytes,
                "lod1_gameplay_bytes": l1.compressed_bytes,
                "lod0_hero_bytes": l0.compressed_bytes,
            }

    # 2. Merkle SHA-256 + ETag HTTP 304 Not Modified cache hit
    mel_l0 = streamer.get_chunk("melete_emerald_guardian", 0)
    mel_304 = streamer.get_chunk(
        "melete_emerald_guardian", 0, if_none_match=mel_l0["etag"]
    )
    mel_by_hash = streamer.get_chunk(mel_l0["meta"]["avatar_merkle_id"], 0)
    c2_etag_304 = (
        mel_l0["status"] == 200
        and _sha256_bytes(mel_l0["payload"]) == mel_l0["merkle_hash"]
        and mel_304["status"] == 304
        and mel_304["bytes_transferred"] == 0
        and mel_by_hash["merkle_hash"] == mel_l0["merkle_hash"]
    )

    # 3. Byte-range chunk slicing reassembles bit-identically
    total_len = len(mel_l0["payload"])
    mid = total_len // 2
    r1 = streamer.get_chunk("melete_emerald_guardian", 0, byte_range=(0, mid - 1))
    r2 = streamer.get_chunk("melete_emerald_guardian", 0, byte_range=(mid, total_len - 1))
    reassembled = r1["payload"] + r2["payload"]
    c3_byte_range = (
        r1["status"] == 206
        and r2["status"] == 206
        and reassembled == mel_l0["payload"]
    )

    # 4. Shared rig + 16-facial pack deduplication across all 6 avatars
    client_hashes: Set[str] = set()
    total_saved = 0
    for idx, aid in enumerate(avatars):
        res = streamer.get_chunk(aid, 0, client_have_hashes=client_hashes)
        for dep in res["missing_shared_deps"]:
            client_hashes.add(dep["merkle_hash"])
        total_saved += res["dedup_saved_bytes"]
    c4_shared_dedup = (
        streamer.deduplicator.dedup_hits >= (len(avatars) - 1) * 2
        and total_saved > 0
    )

    # 5. Distance + FOV + Room gating (far/unrelated room -> None, 0 bytes downloaded)
    world_actors = [
        {"actor_id": "mel_close", "avatar_id": "melete_emerald_guardian", "pos": (0.0, 0.0, 2.5), "room": "room_sanctum"},
        {"actor_id": "kael_mid", "avatar_id": "kael_obsidian_vanguard", "pos": (0.0, 0.0, 11.0), "room": "room_sanctum"},
        {"actor_id": "lyra_crowd", "avatar_id": "lyra_neon_alchemist", "pos": (0.0, 0.0, 30.0), "room": "room_sanctum"},
        {"actor_id": "orion_far", "avatar_id": "orion_cyber_scout", "pos": (0.0, 0.0, 60.0), "room": "room_sanctum"},
        {"actor_id": "sable_adj", "avatar_id": "sable_bazaar_artisan", "pos": (5.0, 0.0, 5.0), "room": "room_market"},
        {"actor_id": "vega_remote", "avatar_id": "vega_starlight_synth", "pos": (0.0, 0.0, 2.0), "room": "room_citadel"},
    ]
    plan = streamer.plan_stream(
        player_pos=(0.0, 0.0, 0.0),
        player_yaw_deg=0.0,
        player_room="room_sanctum",
        adjacent_rooms=["room_market"],
        actors=world_actors,
        client_have_hashes=set(),
        dialogue_target=None,
        max_bytes_per_tick=250_000,
    )
    tl = plan["target_lods"]
    fetched_ids = {fc["actor_id"] for fc in plan["fetch_chunks"]}
    c5_distance_room_gate = (
        tl["mel_close"] == 0
        and tl["kael_mid"] == 1
        and tl["lyra_crowd"] == 2
        and tl["orion_far"] == 3
        and tl["sable_adj"] == 3
        and tl["vega_remote"] is None
        and "vega_remote" in plan["evict_actors"]
        and "vega_remote" not in fetched_ids
    )

    # 6. Dialogue target auto-promotes distant / out-of-FOV actor to LOD 0 with priority 0
    plan_dlg = streamer.plan_stream(
        player_pos=(0.0, 0.0, 0.0),
        player_yaw_deg=0.0,
        player_room="room_sanctum",
        adjacent_rooms=["room_market"],
        actors=[
            {"actor_id": "orion_behind", "avatar_id": "orion_cyber_scout", "pos": (0.0, 0.0, -12.0), "room": "room_sanctum"},
            {"actor_id": "mel_front", "avatar_id": "melete_emerald_guardian", "pos": (0.0, 0.0, 3.0), "room": "room_sanctum"},
        ],
        dialogue_target="orion_behind",
        max_bytes_per_tick=250_000,
    )
    c6_dialogue_promote = (
        plan_dlg["target_lods"]["orion_behind"] == 0
        and plan_dlg["fetch_chunks"][0]["actor_id"] == "orion_behind"
        and plan_dlg["fetch_chunks"][0]["priority"] == 0
    )

    # 7. Per-tick bandwidth cap strictly enforced + LOD 3 instant fallback
    tight_budget = 4096
    plan_tight = streamer.plan_stream(
        player_pos=(0.0, 0.0, 0.0),
        player_yaw_deg=0.0,
        player_room="room_sanctum",
        adjacent_rooms=["room_market"],
        actors=world_actors,
        max_bytes_per_tick=tight_budget,
    )
    c7_bandwidth_cap = (
        plan_tight["bandwidth_bytes"] <= tight_budget
        and len(plan_tight["fetch_chunks"]) >= 1
        and any(fc["progressive_fallback"] and fc["delivered_lod"] == 3 for fc in plan_tight["fetch_chunks"])
        and len(plan_tight["deferred_actors"]) >= 1
    )

    # 8. ClientAssetCacheLRU enforces hard VRAM cap & NEVER evicts pinned dialogue hero
    l0_mel = streamer.packager.get_lod_chunk("melete_emerald_guardian", 0)
    l1_kael = streamer.packager.get_lod_chunk("kael_obsidian_vanguard", 1)
    l1_lyra = streamer.packager.get_lod_chunk("lyra_neon_alchemist", 1)
    rig_c = streamer.deduplicator.get_by_name("smplx_17_bone_rig")
    fac_c = streamer.deduplicator.get_by_name("standard_16_facial_pack")
    tight_vram = l0_mel.compressed_bytes + rig_c.compressed_bytes + fac_c.compressed_bytes + l1_kael.compressed_bytes + 512
    cache = ClientAssetCacheLRU(max_vram_bytes=tight_vram)
    cache.put_lod(
        "mel_hero", 0, l0_mel.merkle_hash, l0_mel.compressed_bytes, priority=0, pinned=True,
        shared_deps=[(rig_c.merkle_hash, rig_c.compressed_bytes), (fac_c.merkle_hash, fac_c.compressed_bytes)],
    )
    cache.put_lod(
        "kael_npc", 1, l1_kael.merkle_hash, l1_kael.compressed_bytes, priority=30, pinned=False,
        shared_deps=[(rig_c.merkle_hash, rig_c.compressed_bytes)],
    )
    res_ev = cache.put_lod(
        "lyra_npc", 1, l1_lyra.merkle_hash, l1_lyra.compressed_bytes, priority=25, pinned=False,
        shared_deps=[(rig_c.merkle_hash, rig_c.compressed_bytes)],
    )
    snap = cache.snapshot()
    c8_lru_pin = (
        snap["current_vram_bytes"] <= tight_vram
        and "actor:mel_hero:lod0" in snap["resident_keys"]
        and "actor:kael_npc:lod1" in res_ev["evicted_keys"]
        and snap["shared_dedup_hits"] >= 2
    )

    # 9. Custom avatar dynamic registration produces valid progressive LODs
    custom = streamer.register_custom_avatar(
        "custom_ranger",
        AvatarTraits(
            avatar_id="custom_ranger",
            display_name="Custom Ranger",
            archetype="scout",
            height_m=1.78,
            build_ratio=0.95,
            armor_primary_rgb=(56, 189, 248),
            armor_accent_rgb=(16, 185, 129),
        ),
    )
    c9_custom_avatar = (
        custom["lods"]["3"]["compressed_bytes"] < 2048
        and streamer.get_chunk("custom_ranger", 3)["status"] == 200
    )

    # 10. Safety validation raises StreamerSafetyError on bad LOD / range / budget
    safety_caught = 0
    for fn in (
        lambda: streamer.get_chunk("melete_emerald_guardian", 9),
        lambda: streamer.get_chunk("melete_emerald_guardian", 0, byte_range=(50, 10)),
        lambda: ClientAssetCacheLRU(max_vram_bytes=0),
        lambda: streamer.plan_stream((0, 0, 0), 0.0, "r", [], [], max_bytes_per_tick=0),
    ):
        try:
            fn()
        except StreamerSafetyError:
            safety_caught += 1
    c10_safety_guards = safety_caught == 4

    checks = {
        "c1_monotonic_lod_and_2kb_dna": bool(c1_monotonic),
        "c2_merkle_etag_304_cache": bool(c2_etag_304),
        "c3_byte_range_bit_exact": bool(c3_byte_range),
        "c4_shared_rig_facial_dedup": bool(c4_shared_dedup),
        "c5_distance_fov_room_gate": bool(c5_distance_room_gate),
        "c6_dialogue_auto_promote_lod0": bool(c6_dialogue_promote),
        "c7_per_tick_bandwidth_cap_fallback": bool(c7_bandwidth_cap),
        "c8_vram_lru_eviction_pin_safe": bool(c8_lru_pin),
        "c9_custom_avatar_dynamic_stream": bool(c9_custom_avatar),
        "c10_safety_guards": bool(c10_safety_guards),
    }
    passed = all(checks.values())
    return {
        "passed": passed,
        "wrong_acc": sum(0 if v else 1 for v in checks.values()),
        "checks": checks,
        "melete_lod_sizes": lod_sizes_sample,
        "shared_dedup_stats": streamer.deduplicator.stats(),
        "vram_lru_snapshot": snap,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="CereWorld Progressive Character Streamer")
    parser.add_argument("--self-test", action="store_true", help="Run 10 strict streaming invariants")
    parser.add_argument("--manifest", action="store_true", help="Print full progressive streaming manifest")
    args = parser.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1
    if args.manifest:
        print(json.dumps(ProgressiveCharacterStreamer().list_manifest(), indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
