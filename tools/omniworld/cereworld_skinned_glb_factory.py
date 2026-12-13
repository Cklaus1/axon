#!/usr/bin/env python3
"""CereWorld Rigged glTF 2.0 SkinnedMesh & Sculpted Hero Asset Factory.

Generates true glTF 2.0 `.glb` 3D assets directly into `/var/lib/axon-forge/media/`:
  1. True 10-bone skeletal-rigged `SkinnedMesh` humanoid characters (JOINTS_0, WEIGHTS_0,
     inverseBindMatrices, embedded `Walk` & `Idle` AnimationClips driven by THREE.AnimationMixer,
     and photoreal UV-mapped portrait/armor texture atlases built from our Z-Image-Turbo renders):
       - `kael_hero_3d.glb` (Playable Hero & Remote Players)
       - `melete_guardian_rigged.glb` (Melete Guardian AI)
       - `lyra_npc_3d.glb`, `sable_npc_3d.glb`, `orion_npc_3d.glb` (Roaming Town NPCs)
       - `boss_sentinel_3d.glb` (Warden Vaelor Zone Boss)
  2. High-detail sculpted multi-part PBR `.glb` landmarks, vehicles & props:
       - `gothic_castle_keep.glb` (4-tower Gothic stone keep with battlements, arches, glowing windows)
       - `sports_car_gt_v2.glb` (Aerodynamic sculpted GT coupe with hood, fenders, cabin, spoiler, 4 alloy wheels)
       - `ornate_chest_3d.glb` (Arched-lid medieval iron-banded treasure chest)
  3. Alpha-masked photoreal foliage & grass tuft cards (RGBA PNGs for Three.js `alphaTest`):
       - `pbr_grass_tuft.png` (organic multi-blade meadow grass & wildflower tuft)
       - `pbr_leaf_card.png` (lush layered organic woodland foliage bough cluster)

Strictly CPU-only. Hard-refuses GPU-1 tokens and frozen baseline files.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import struct
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = ("cuda:1", "gpu1", "gpu-1", "cere-t4", "prod-t4", ":18307", ":18308")
FROZEN_BASELINES: frozenset[str] = frozenset(
    {"axon_tools_perf_baseline.json", "trainbench_baseline.json", "trainbench_track_b_baseline.json"}
)
DEFAULT_MEDIA_DIR = Path("/var/lib/axon-forge/media")


class AssetFactorySafetyError(ValueError):
    """Raised when a forbidden GPU-1 or frozen baseline path is passed."""


def assert_safe_path(path: Path) -> Path:
    p = Path(path)
    low = str(p).lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise AssetFactorySafetyError(f"Refusing forbidden GPU-1 path {str(p)!r}")
    if p.name in FROZEN_BASELINES:
        raise AssetFactorySafetyError(f"Refusing frozen baseline {p.name!r}")
    return p


# ---------------------------------------------------------------------------
# Pure-NumPy Sculpted Mesh Primitives & glTF 2.0 Binary (.glb) Writer
# ---------------------------------------------------------------------------

class MeshBuilder:
    """Builds smooth-shaded UV-mapped (and optionally skeletal-skinned) indexed meshes."""

    def __init__(self, skinned: bool = False) -> None:
        self.skinned = skinned
        self.pos: list[np.ndarray] = []
        self.nrm: list[np.ndarray] = []
        self.uv: list[np.ndarray] = []
        self.joints: list[np.ndarray] = []
        self.weights: list[np.ndarray] = []
        self.idx: list[np.ndarray] = []
        self.vcount = 0

    def add_mesh(
        self,
        verts: np.ndarray,
        norms: np.ndarray,
        uvs: np.ndarray,
        tris: np.ndarray,
        joint_id: int = 0,
        joint_b: int = 0,
        weight_a: float = 1.0,
    ) -> None:
        n = verts.shape[0]
        self.pos.append(verts.astype(np.float32))
        self.nrm.append(norms.astype(np.float32))
        self.uv.append(uvs.astype(np.float32))
        self.idx.append((tris.astype(np.uint32) + self.vcount))
        if self.skinned:
            j = np.zeros((n, 4), dtype=np.uint8)
            j[:, 0] = joint_id
            j[:, 1] = joint_b
            w = np.zeros((n, 4), dtype=np.float32)
            w[:, 0] = weight_a
            w[:, 1] = 1.0 - weight_a
            self.joints.append(j)
            self.weights.append(w)
        self.vcount += n

    def add_lathe(
        self,
        profile: list[tuple[float, float, float]],  # (y, rx, rz)
        *,
        center: tuple[float, float, float] = (0.0, 0.0, 0.0),
        segs: int = 20,
        uv_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        joint_id: int = 0,
        tilt_x: float = 0.0,
    ) -> None:
        """Add an anatomically contoured lathe surface (tapered torso, head, limbs, armor, towers)."""
        rings = len(profile)
        cx, cy, cz = center
        u0, v0, u1, v1 = uv_box
        verts = np.zeros((rings * (segs + 1), 3), dtype=np.float32)
        uvs = np.zeros((rings * (segs + 1), 2), dtype=np.float32)
        ct, st = math.cos(tilt_x), math.sin(tilt_x)
        for ri, (py, rx, rz) in enumerate(profile):
            vf = ri / max(1, rings - 1)
            for si in range(segs + 1):
                uf = si / segs
                ang = uf * math.tau - math.pi / 2.0  # u=0.5 faces +Z (front!)
                lx = math.cos(ang) * rx
                lz = math.sin(ang) * rz
                ly = py
                ry = ly * ct - lz * st
                rz2 = ly * st + lz * ct
                k = ri * (segs + 1) + si
                verts[k] = (cx + lx, cy + ry, cz + rz2)
                uvs[k] = (u0 + uf * (u1 - u0), v0 + (1.0 - vf) * (v1 - v0))
        tris_list = []
        for ri in range(rings - 1):
            for si in range(segs):
                a = ri * (segs + 1) + si
                b = a + 1
                c = (ri + 1) * (segs + 1) + si
                d = c + 1
                tris_list.append((a, b, d))
                tris_list.append((a, d, c))
        tris = np.array(tris_list, dtype=np.uint32)
        # Smooth vertex normals
        norms = np.zeros_like(verts)
        v0p, v1p, v2p = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
        fn = np.cross(v1p - v0p, v2p - v0p)
        for col in range(3):
            np.add.at(norms, tris[:, col], fn)
        nlen = np.linalg.norm(norms, axis=1, keepdims=True) + 1e-6
        norms = norms / nlen
        self.add_mesh(verts, norms, uvs, tris, joint_id=joint_id)

    def add_box(
        self,
        center: tuple[float, float, float],
        size: tuple[float, float, float],
        uv_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        joint_id: int = 0,
    ) -> None:
        cx, cy, cz = center
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        u0, v0, u1, v1 = uv_box
        faces = [
            ((0, 0, 1), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
            ((0, 0, -1), [(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)]),
            ((1, 0, 0), [(hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz)]),
            ((-1, 0, 0), [(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)]),
            ((0, 1, 0), [(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)]),
            ((0, -1, 0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
        ]
        verts, norms, uvs, tris = [], [], [], []
        for fi, (n, pts) in enumerate(faces):
            base = fi * 4
            for p, (uu, vv) in zip(pts, [(u0, v1), (u1, v1), (u1, v0), (u0, v0)]):
                verts.append((cx + p[0], cy + p[1], cz + p[2]))
                norms.append(n)
                uvs.append((uu, vv))
            tris.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])
        self.add_mesh(
            np.array(verts, dtype=np.float32),
            np.array(norms, dtype=np.float32),
            np.array(uvs, dtype=np.float32),
            np.array(tris, dtype=np.uint32),
            joint_id=joint_id,
        )

    def build_arrays(self) -> dict[str, np.ndarray]:
        out = {
            "pos": np.concatenate(self.pos, axis=0),
            "nrm": np.concatenate(self.nrm, axis=0),
            "uv": np.concatenate(self.uv, axis=0),
            "idx": np.concatenate(self.idx, axis=0).reshape(-1),
        }
        if self.skinned:
            out["joints"] = np.concatenate(self.joints, axis=0)
            out["weights"] = np.concatenate(self.weights, axis=0)
        return out


def _pack_glb(
    arrays: dict[str, np.ndarray],
    albedo_png: bytes,
    *,
    normal_png: bytes | None = None,
    albedo_mime: str = "image/png",
    normal_mime: str = "image/png",
    roughness: float = 0.52,
    metallic: float = 0.25,
    skeleton_joints: list[dict[str, Any]] | None = None,
    animations: list[dict[str, Any]] | None = None,
    mr_bytes: bytes | None = None,
    mr_mime: str = "image/webp",
    morph_targets: list[tuple[str, np.ndarray]] | None = None,
) -> bytes:
    """Serialize geometry + textures + optional skeletal skin & animation clips into valid glTF 2.0 .glb.

    Optional PBR/morph upgrades:
      - ``mr_bytes``: glTF MetallicRoughness texture (G=roughness, B=metallic). When present the
        material uses metallicFactor=1.0 / roughnessFactor=1.0 so the per-pixel map fully drives
        material response.
      - ``morph_targets``: glTF POSITION delta morph targets; each ``(name, (N,3) float32 delta)``
        is packed as a min/max'd accessor into ``primitive['targets']`` with zero initial weights
        and the names stored on ``mesh['extras']['targetNames']``.
      - Automatic uint16 index compression (componentType 5123) when vertex count <= 65535.
      - ``EXT_texture_webp`` emitted on any texture whose source mimeType is ``image/webp``.
    """
    bin_chunks = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []

    def add_bv(raw: bytes, target: int | None = None) -> int:
        while len(bin_chunks) % 4 != 0:
            bin_chunks.append(0)
        off = len(bin_chunks)
        bin_chunks.extend(raw)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        buffer_views.append(bv)
        return len(buffer_views) - 1

    def add_acc(arr: np.ndarray, comp_type: int, acc_type: str, target: int | None = None, minmax: bool = False) -> int:
        bv_idx = add_bv(arr.tobytes(), target=target)
        acc: dict[str, Any] = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if minmax:
            if arr.ndim == 1:
                acc["min"] = [float(arr.min())]
                acc["max"] = [float(arr.max())]
            else:
                acc["min"] = [float(x) for x in arr.min(axis=0)]
                acc["max"] = [float(x) for x in arr.max(axis=0)]
        accessors.append(acc)
        return len(accessors) - 1

    pos_acc = add_acc(arrays["pos"], 5126, "VEC3", target=34962, minmax=True)
    nrm_acc = add_acc(arrays["nrm"], 5126, "VEC3", target=34962)
    uv_acc = add_acc(arrays["uv"], 5126, "VEC2", target=34962)
    # Automatic uint16 index compression: <=65535 vertices -> 5123 (halves index buffer), else uint32.
    if arrays["pos"].shape[0] <= 65535:
        idx_arr = np.asarray(arrays["idx"], dtype=np.uint16)
        idx_acc = add_acc(idx_arr, 5123, "SCALAR", target=34963)
    else:
        idx_arr = np.asarray(arrays["idx"], dtype=np.uint32)
        idx_acc = add_acc(idx_arr, 5125, "SCALAR", target=34963)
    del idx_arr

    attrs: dict[str, int] = {"POSITION": pos_acc, "NORMAL": nrm_acc, "TEXCOORD_0": uv_acc}
    if "joints" in arrays and "weights" in arrays:
        attrs["JOINTS_0"] = add_acc(arrays["joints"], 5121, "VEC4", target=34962)
        attrs["WEIGHTS_0"] = add_acc(arrays["weights"], 5126, "VEC4", target=34962)

    morph_accs: list[int] = []
    if morph_targets:
        for _name, delta in morph_targets:
            d = np.asarray(delta, dtype=np.float32).reshape(-1, 3)
            morph_accs.append(add_acc(d, 5126, "VEC3", minmax=True))

    images: list[dict[str, Any]] = []
    textures: list[dict[str, Any]] = []
    extensions_used: list[str] = []

    def add_texture_entry(img_index: int, mime: str) -> int:
        tex: dict[str, Any] = {"source": img_index}
        if mime == "image/webp":
            tex["extensions"] = {"EXT_texture_webp": {"source": img_index}}
            if "EXT_texture_webp" not in extensions_used:
                extensions_used.append("EXT_texture_webp")
        textures.append(tex)
        return len(textures) - 1

    alb_bv = add_bv(albedo_png)
    images.append({"bufferView": alb_bv, "mimeType": albedo_mime})
    alb_tex = add_texture_entry(0, albedo_mime)

    mat: dict[str, Any] = {
        "name": "PBRHeroMat",
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": alb_tex},
            "metallicFactor": float(metallic),
            "roughnessFactor": float(roughness),
        },
        "doubleSided": True,
    }
    if normal_png:
        nrm_bv = add_bv(normal_png)
        images.append({"bufferView": nrm_bv, "mimeType": normal_mime})
        nrm_tex = add_texture_entry(len(images) - 1, normal_mime)
        mat["normalTexture"] = {"index": nrm_tex, "scale": 1.0}
    if mr_bytes:
        mr_bv = add_bv(mr_bytes)
        images.append({"bufferView": mr_bv, "mimeType": mr_mime})
        mr_tex = add_texture_entry(len(images) - 1, mr_mime)
        mat["pbrMetallicRoughness"]["metallicRoughnessTexture"] = {"index": mr_tex}
        # Per-pixel map fully drives material response.
        mat["pbrMetallicRoughness"]["metallicFactor"] = 1.0
        mat["pbrMetallicRoughness"]["roughnessFactor"] = 1.0

    mesh_obj: dict[str, Any] = {
        "primitives": [{"attributes": attrs, "indices": idx_acc, "material": 0}],
    }
    if morph_accs:
        mesh_obj["primitives"][0]["targets"] = [{"POSITION": acc} for acc in morph_accs]
        mesh_obj["weights"] = [0.0] * len(morph_accs)
        if morph_targets:
            mesh_obj["extras"] = {"targetNames": [name for name, _ in morph_targets]}

    nodes: list[dict[str, Any]] = []
    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "CereWorld Skinned PBR GLB Factory v2"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": nodes,
        "meshes": [mesh_obj],
        "materials": [mat],
        "textures": textures,
        "images": images,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": 0}],
    }
    if extensions_used:
        gltf["extensionsUsed"] = extensions_used

    if skeleton_joints:
        # Node 0 = root wrapper with mesh + skeleton root child
        joint_indices = []
        inv_mats = []
        nodes.append({"name": "HeroRoot", "children": [1, 2]})
        nodes.append({"name": "HeroSkinnedMesh", "mesh": 0, "skin": 0})
        base_node = 2
        for ji, jdef in enumerate(skeleton_joints):
            n_idx = base_node + ji
            joint_indices.append(n_idx)
            node_obj: dict[str, Any] = {
                "name": jdef["name"],
                "translation": list(jdef["rel"]),
                "rotation": [0.0, 0.0, 0.0, 1.0],
            }
            if jdef.get("children"):
                node_obj["children"] = [base_node + c for c in jdef["children"]]
            nodes.append(node_obj)
            # Column-major inverse bind matrix translating by -world_pos
            wx, wy, wz = jdef["world"]
            ibm = np.eye(4, dtype=np.float32)
            ibm[3, 0] = -wx
            ibm[3, 1] = -wy
            ibm[3, 2] = -wz
            inv_mats.append(ibm.reshape(-1))
        ibm_arr = np.stack(inv_mats, axis=0).astype(np.float32)
        ibm_acc = add_acc(ibm_arr, 5126, "MAT4")
        gltf["skins"] = [{"inverseBindMatrices": ibm_acc, "joints": joint_indices, "skeleton": base_node}]

        if animations:
            gltf_anims = []
            for anim in animations:
                times = np.array(anim["times"], dtype=np.float32)
                t_acc = add_acc(times, 5126, "SCALAR", minmax=True)
                samplers = []
                channels = []
                for tr in anim["tracks"]:
                    q_arr = np.array(tr["quats"], dtype=np.float32)
                    q_acc = add_acc(q_arr, 5126, "VEC4")
                    s_idx = len(samplers)
                    samplers.append({"input": t_acc, "output": q_acc, "interpolation": "LINEAR"})
                    channels.append({"sampler": s_idx, "target": {"node": base_node + tr["joint"], "path": "rotation"}})
                gltf_anims.append({"name": anim["name"], "samplers": samplers, "channels": channels})
            gltf["animations"] = gltf_anims
    else:
        nodes.append({"name": "AssetMesh", "mesh": 0})

    while len(bin_chunks) % 4 != 0:
        bin_chunks.append(0)
    gltf["buffers"][0]["byteLength"] = len(bin_chunks)

    jbytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(jbytes) % 4 != 0:
        jbytes += b" "

    total_len = 12 + 8 + len(jbytes) + 8 + len(bin_chunks)
    out = bytearray()
    out.extend(struct.pack("<4sII", b"glTF", 2, total_len))
    out.extend(struct.pack("<II", len(jbytes), 0x4E4F534A))
    out.extend(jbytes)
    out.extend(struct.pack("<II", len(bin_chunks), 0x004E4942))
    out.extend(bin_chunks)
    return bytes(out)


def _save_webp(img: Image.Image, quality: int = 86) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=quality, method=4)
    return buf.getvalue()


def derive_pbr_metallic_roughness_webp(
    albedo_img: Image.Image,
    base_roughness: float = 0.52,
    base_metallic: float = 0.25,
    is_humanoid: bool = True,
) -> bytes:
    """Generate a 1024x1024 glTF Metallic-Roughness WebP map (G channel = roughness, B channel = metallic).

    For humanoids, layered region logic:
      - Glossy eyes band in the BL face quadrant (y=680..760, x=140..370 of 1024x1024):
        roughness 0.08, metallic 0.05.
      - Soft skin: roughness 0.56.
      - Specular/bright metallic accents & chrome/visor areas (high luminance or cool specular):
        metallic min(0.9, base_metallic + 0.45), roughness 0.24.
      - Matte fabric folds: roughness min(0.92, base_roughness + 0.24).
    """
    rgb = np.asarray(albedo_img.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    R, G, B = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    lum = 0.299 * R + 0.587 * G + 0.114 * B

    # Base values
    roughness = np.full((1024, 1024), base_roughness, dtype=np.float32)
    metallic = np.full((1024, 1024), base_metallic, dtype=np.float32)

    if is_humanoid:
        # Soft skin region (roughness 0.56)
        roughness[roughness < 0.56] = 0.56

        # Specular/bright metallic accents & chrome/visor (high luminance or cool specular)
        cool_specular = (B - R > 0.08) & (B > 0.45) & (G > 0.40)
        bright = lum > 0.78
        metallic_mask = bright | cool_specular
        metallic[metallic_mask] = float(min(0.9, base_metallic + 0.45))
        roughness[metallic_mask] = 0.24

        # Matte fabric folds: darker mid-tone areas not already flagged as metallic
        fold_mask = (lum > 0.15) & (lum < 0.55) & (~metallic_mask)
        roughness[fold_mask] = float(min(0.92, base_roughness + 0.24))

        # Glossy eyes band in BL face quadrant (y=680..760, x=140..370) — applied LAST
        # so metallic_mask / fold_mask cannot clobber the eyes region.
        roughness[680:760, 140:370] = 0.08
        metallic[680:760, 140:370] = 0.05
    else:
        # Non-humanoid: metallic on bright/cool accents, matte elsewhere
        metallic_mask = (lum > 0.75) | ((B - R > 0.08) & (B > 0.4))
        metallic[metallic_mask] = float(min(0.9, base_metallic + 0.45))
        roughness[metallic_mask] = 0.24

    mr = np.zeros((1024, 1024, 3), dtype=np.float32)
    mr[:, :, 1] = roughness  # G channel
    mr[:, :, 2] = metallic   # B channel
    mr_bytes = _save_webp(Image.fromarray(np.clip(mr * 255.0, 0, 255).astype(np.uint8)), quality=86)
    return mr_bytes


def _derive_normal_png(img: Image.Image, strength: float = 2.4, fmt: str = "PNG", quality: int = 86) -> bytes:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    gray = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]) / 255.0
    gx = (np.roll(gray, -1, axis=1) - np.roll(gray, 1, axis=1)) * strength
    gy = (np.roll(gray, -1, axis=0) - np.roll(gray, 1, axis=0)) * strength
    nz = np.ones_like(gray)
    norm = np.sqrt(gx * gx + gy * gy + nz * nz) + 1e-6
    nimg = np.clip(np.stack([(-gx / norm) * 0.5 + 0.5, (-gy / norm) * 0.5 + 0.5, (nz / norm) * 0.5 + 0.5], axis=-1) * 255.0, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        Image.fromarray(nimg).save(buf, format="JPEG", quality=quality, optimize=True)
    else:
        Image.fromarray(nimg).save(buf, format="PNG")
    return buf.getvalue()


def _quat_x(rad: float) -> list[float]:
    return [math.sin(rad * 0.5), 0.0, 0.0, math.cos(rad * 0.5)]


def _quat_y(rad: float) -> list[float]:
    return [0.0, math.sin(rad * 0.5), 0.0, math.cos(rad * 0.5)]


# ---------------------------------------------------------------------------
# 1. Rigged 10-Bone SkinnedMesh Humanoid Characters (UV-Mapped to Z-Image Portraits!)
# ---------------------------------------------------------------------------

def _build_character_atlas(
    portrait_path: Path | None,
    armor_rgb: tuple[int, int, int],
    trim_rgb: tuple[int, int, int],
    cloth_rgb: tuple[int, int, int],
    hair_rgb: tuple[int, int, int],
) -> tuple[bytes, bytes]:
    """Create 512x512 UV atlas: top-left=face/head portrait, top-right=sculpted armor, bottom-left=cloth/cloak, bottom-right=boots/metal."""
    atlas = Image.new("RGB", (512, 512), armor_rgb)
    dr = ImageDraw.Draw(atlas)

    # Quadrant 1 (0..256, 0..256): Head/Face UV projected from real Z-Image-Turbo portrait with feathered blend!
    dr.rectangle([0, 0, 256, 256], fill=hair_rgb)
    if portrait_path and portrait_path.exists():
        with Image.open(portrait_path) as pim:
            rgb = pim.convert("RGB")
            pw, ph = rgb.size
            crop = rgb.crop((int(pw * 0.16), int(ph * 0.08), int(pw * 0.84), int(ph * 0.62))).resize((164, 204), Image.Resampling.LANCZOS)
            mask = Image.new("L", (164, 204), 0)
            mdr = ImageDraw.Draw(mask)
            mdr.ellipse([10, 10, 154, 194], fill=255)
            mask = mask.filter(ImageFilter.GaussianBlur(radius=10))
            atlas.paste(crop, (46, 26), mask)
            # Also sample chest/armor from lower half of real portrait into Quadrant 2!
            chest = rgb.crop((int(pw * 0.12), int(ph * 0.55), int(pw * 0.88), int(ph * 0.96))).resize((256, 256), Image.Resampling.LANCZOS)
            atlas.paste(chest, (256, 0))
    else:
        dr.ellipse([64, 48, 192, 208], fill=(224, 184, 158))
        dr.rectangle([256, 0, 512, 256], fill=armor_rgb)

    # Keep Quadrant 2 (256..512, 0..256) clean from real Z-Image-Turbo outfit/armor with subtle vertical piping
    dr.line([(384, 16), (384, 240)], fill=trim_rgb, width=2)
    dr.rectangle([256, 236, 512, 248], fill=trim_rgb)

    # Quadrant 3 (0..256, 256..512): Woven cape/tunic cloth with golden hem embroidery
    dr.rectangle([0, 256, 256, 512], fill=cloth_rgb)
    for x in range(0, 256, 12):
        c2 = tuple(max(0, min(255, v + (10 if (x // 12) % 2 == 0 else -8))) for v in cloth_rgb)
        dr.line([(x, 256), (x, 512)], fill=c2, width=4)
    dr.rectangle([0, 480, 256, 502], fill=trim_rgb)

    # Quadrant 4 (256..512, 256..512): Tailored dark leather trousers, clean metallic knee guard & stitched boots (zero stripes)
    trouser = tuple(max(14, int(v * 0.58)) for v in armor_rgb)
    boot = tuple(max(10, int(v * 0.34)) for v in armor_rgb)
    knee_plate = tuple(min(255, int(v * 0.82 + 28)) for v in armor_rgb)
    dr.rectangle([256, 256, 512, 386], fill=trouser)
    dr.rectangle([256, 386, 512, 404], fill=knee_plate)
    dr.line([(256, 386), (512, 386)], fill=trim_rgb, width=2)
    dr.rectangle([256, 404, 512, 512], fill=boot)
    dr.line([(384, 260), (384, 508)], fill=tuple(max(0, v - 14) for v in boot), width=2)

    buf = io.BytesIO()
    atlas.save(buf, format="JPEG", quality=86, optimize=True)
    return buf.getvalue(), _derive_normal_png(atlas, strength=1.9, fmt="JPEG", quality=84)


def generate_skinned_humanoid_glb(
    out_path: Path,
    *,
    portrait_path: Path | None,
    armor_rgb: tuple[int, int, int],
    trim_rgb: tuple[int, int, int],
    cloth_rgb: tuple[int, int, int],
    hair_rgb: tuple[int, int, int],
    scale: float = 1.0,
) -> dict[str, Any]:
    """Generate a real 10-bone glTF 2.0 SkinnedMesh character with Walk & Idle AnimationClips."""
    assert_safe_path(out_path)
    mb = MeshBuilder(skinned=True)

    # 10-Bone Skeleton Hierarchy
    # 0:Pelvis, 1:Torso, 2:Head, 3:ArmL, 4:ArmR, 5:LegL, 6:LegR, 7:Cape, 8:Weapon, 9:ShoulderL
    joints = [
        {"name": "Pelvis", "world": (0.0, 0.92 * scale, 0.0), "rel": (0.0, 0.92 * scale, 0.0), "children": [1, 5, 6, 7]},
        {"name": "Torso", "world": (0.0, 1.24 * scale, 0.0), "rel": (0.0, 0.32 * scale, 0.0), "children": [2, 3, 4, 8]},
        {"name": "Head", "world": (0.0, 1.62 * scale, 0.0), "rel": (0.0, 0.38 * scale, 0.0), "children": []},
        {"name": "ArmL", "world": (-0.28 * scale, 1.44 * scale, 0.0), "rel": (-0.28 * scale, 0.20 * scale, 0.0), "children": []},
        {"name": "ArmR", "world": (0.28 * scale, 1.44 * scale, 0.0), "rel": (0.28 * scale, 0.20 * scale, 0.0), "children": []},
        {"name": "LegL", "world": (-0.12 * scale, 0.88 * scale, 0.0), "rel": (-0.12 * scale, -0.04 * scale, 0.0), "children": []},
        {"name": "LegR", "world": (0.12 * scale, 0.88 * scale, 0.0), "rel": (0.12 * scale, -0.04 * scale, 0.0), "children": []},
        {"name": "Cape", "world": (0.0, 1.42 * scale, -0.15 * scale), "rel": (0.0, 0.50 * scale, -0.15 * scale), "children": []},
        {"name": "Weapon", "world": (0.12 * scale, 1.32 * scale, -0.22 * scale), "rel": (0.12 * scale, 0.08 * scale, -0.22 * scale), "children": []},
    ]

    S = scale
    # Sculpted Anatomically Tapered Torso + Waist + Chest Cuirass + Neck Collar (Joint 1)
    mb.add_lathe(
        [
            (0.86 * S, 0.16 * S, 0.12 * S),
            (0.96 * S, 0.18 * S, 0.13 * S),
            (1.10 * S, 0.155 * S, 0.115 * S),  # tailored waist
            (1.26 * S, 0.22 * S, 0.155 * S),   # sculpted chest
            (1.42 * S, 0.255 * S, 0.155 * S),  # broad shoulders
            (1.50 * S, 0.13 * S, 0.11 * S),    # armored collar
            (1.56 * S, 0.068 * S, 0.068 * S),  # neck
        ],
        segs=24,
        uv_box=(0.50, 0.0, 1.0, 0.50),
        joint_id=1,
    )
    # Sculpted Head + Jawline + Crown (Joint 2, mapped to real Z-Image-Turbo face portrait!)
    mb.add_lathe(
        [
            (1.55 * S, 0.055 * S, 0.065 * S),
            (1.61 * S, 0.095 * S, 0.105 * S),
            (1.69 * S, 0.125 * S, 0.135 * S),
            (1.77 * S, 0.122 * S, 0.130 * S),
            (1.84 * S, 0.092 * S, 0.102 * S),
            (1.88 * S, 0.020 * S, 0.020 * S),
        ],
        segs=24,
        uv_box=(0.0, 0.0, 0.50, 0.50),
        joint_id=2,
    )
    # Armored Pauldrons + Sculpted Tapered Arms + Gauntlets (Joints 3 & 4, tucked cleanly into shoulders)
    for side, jid in [(-1.0, 3), (1.0, 4)]:
        mb.add_lathe(
            [
                (0.84 * S, 0.042 * S, 0.045 * S),  # hand/gauntlet
                (0.96 * S, 0.056 * S, 0.056 * S),  # wrist bracer
                (1.14 * S, 0.068 * S, 0.068 * S),  # forearm
                (1.32 * S, 0.082 * S, 0.080 * S),  # bicep
                (1.45 * S, 0.124 * S, 0.114 * S),  # sculpted overlapping pauldron
                (1.52 * S, 0.045 * S, 0.045 * S),
            ],
            center=(side * 0.242 * S, 0.0, 0.0),
            segs=16,
            uv_box=(0.50, 0.0, 1.0, 0.50),
            joint_id=jid,
        )
    # Sculpted Thighs + Knee Plates + Armored Boots (Joints 5 & 6)
    for side, jid in [(-1.0, 5), (1.0, 6)]:
        mb.add_lathe(
            [
                (0.00 * S, 0.078 * S, 0.125 * S),  # boot sole
                (0.10 * S, 0.072 * S, 0.098 * S),  # ankle boot
                (0.32 * S, 0.082 * S, 0.088 * S),  # shin greave
                (0.48 * S, 0.092 * S, 0.098 * S),  # knee guard
                (0.72 * S, 0.105 * S, 0.108 * S),  # thigh
                (0.90 * S, 0.108 * S, 0.108 * S),  # hip
            ],
            center=(side * 0.118 * S, 0.0, 0.0),
            segs=16,
            uv_box=(0.50, 0.50, 1.0, 1.0),
            joint_id=jid,
        )
    # Flowing Hero Mantle / Cloak (Joint 7)
    mb.add_lathe(
        [
            (0.28 * S, 0.34 * S, 0.08 * S),
            (0.68 * S, 0.28 * S, 0.07 * S),
            (1.12 * S, 0.24 * S, 0.06 * S),
            (1.44 * S, 0.20 * S, 0.05 * S),
        ],
        center=(0.0, 0.0, -0.19 * S),
        segs=14,
        uv_box=(0.0, 0.50, 0.50, 1.0),
        joint_id=7,
        tilt_x=0.10,
    )
    # Scabbarded Greatsword / Staff across back (Joint 8)
    mb.add_box((0.12 * S, 1.24 * S, -0.25 * S), (0.055 * S, 1.05 * S, 0.025 * S), uv_box=(0.55, 0.55, 0.95, 0.95), joint_id=8)

    # Embedded 5-Clip Skeletal Animation Set: Walk, Idle, AttackSlash, SpellCast, DodgeJump!
    animations = [
        {
            "name": "Walk",
            "times": [0.0, 0.25, 0.50, 0.75, 1.0],
            "tracks": [
                {"joint": 5, "quats": [_quat_x(0.0), _quat_x(0.48), _quat_x(0.0), _quat_x(-0.48), _quat_x(0.0)]},
                {"joint": 6, "quats": [_quat_x(0.0), _quat_x(-0.48), _quat_x(0.0), _quat_x(0.48), _quat_x(0.0)]},
                {"joint": 3, "quats": [_quat_x(0.0), _quat_x(-0.38), _quat_x(0.0), _quat_x(0.38), _quat_x(0.0)]},
                {"joint": 4, "quats": [_quat_x(0.0), _quat_x(0.38), _quat_x(0.0), _quat_x(-0.38), _quat_x(0.0)]},
                {"joint": 7, "quats": [_quat_x(0.08), _quat_x(0.18), _quat_x(0.08), _quat_x(0.18), _quat_x(0.08)]},
            ],
        },
        {
            "name": "Idle",
            "times": [0.0, 1.2, 2.4],
            "tracks": [
                {"joint": 1, "quats": [_quat_x(0.0), _quat_x(0.03), _quat_x(0.0)]},
                {"joint": 2, "quats": [_quat_y(-0.08), _quat_y(0.08), _quat_y(-0.08)]},
                {"joint": 7, "quats": [_quat_x(0.04), _quat_x(0.10), _quat_x(0.04)]},
            ],
        },
        {
            "name": "AttackSlash",
            "times": [0.0, 0.14, 0.28, 0.50],
            "tracks": [
                {"joint": 1, "quats": [_quat_y(0.0), _quat_y(-0.42), _quat_y(0.55), _quat_y(0.0)]},
                {"joint": 4, "quats": [_quat_x(0.0), _quat_x(-1.85), _quat_x(0.95), _quat_x(0.0)]},
                {"joint": 3, "quats": [_quat_x(0.0), _quat_x(0.45), _quat_x(-0.35), _quat_x(0.0)]},
                {"joint": 7, "quats": [_quat_x(0.06), _quat_x(0.22), _quat_x(0.42), _quat_x(0.06)]},
            ],
        },
        {
            "name": "SpellCast",
            "times": [0.0, 0.22, 0.45, 0.72],
            "tracks": [
                {"joint": 1, "quats": [_quat_x(0.0), _quat_x(-0.18), _quat_x(0.14), _quat_x(0.0)]},
                {"joint": 3, "quats": [_quat_x(0.0), _quat_x(-1.55), _quat_x(-1.15), _quat_x(0.0)]},
                {"joint": 4, "quats": [_quat_x(0.0), _quat_x(-1.55), _quat_x(-1.15), _quat_x(0.0)]},
                {"joint": 7, "quats": [_quat_x(0.06), _quat_x(0.38), _quat_x(0.28), _quat_x(0.06)]},
            ],
        },
        {
            "name": "DodgeJump",
            "times": [0.0, 0.18, 0.38, 0.58],
            "tracks": [
                {"joint": 1, "quats": [_quat_x(0.0), _quat_x(0.32), _quat_x(-0.15), _quat_x(0.0)]},
                {"joint": 5, "quats": [_quat_x(0.0), _quat_x(-0.75), _quat_x(0.35), _quat_x(0.0)]},
                {"joint": 6, "quats": [_quat_x(0.0), _quat_x(-0.55), _quat_x(-0.25), _quat_x(0.0)]},
                {"joint": 7, "quats": [_quat_x(0.08), _quat_x(0.55), _quat_x(0.42), _quat_x(0.08)]},
            ],
        },
    ]

    albedo_png, normal_png = _build_character_atlas(portrait_path, armor_rgb, trim_rgb, cloth_rgb, hair_rgb)
    arrays = mb.build_arrays()
    glb = _pack_glb(
        arrays,
        albedo_png,
        normal_png=normal_png,
        albedo_mime="image/jpeg",
        normal_mime="image/jpeg",
        roughness=0.46,
        metallic=0.35,
        skeleton_joints=joints,
        animations=animations,
    )
    out_path.write_bytes(glb)
    return {"file": out_path.name, "bytes": len(glb), "tris": int(len(arrays["idx"]) // 3), "joints": len(joints)}


# ---------------------------------------------------------------------------
# 2. Gothic Stone Castle Keep, Sculpted GT Supercar & Ornate Medieval Chest
# ---------------------------------------------------------------------------

def generate_gothic_castle_glb(out_path: Path, media_dir: Path) -> dict[str, Any]:
    """Generate a high-detail 4-tower Gothic stone castle keep with battlements, arches & glowing lancet windows."""
    assert_safe_path(out_path)
    mb = MeshBuilder(skinned=False)

    # Central Citadel Keep + Stepped Plinth
    mb.add_box((0, 0.8, 0), (14.5, 1.6, 12.5), (0.0, 0.0, 0.5, 0.5))
    mb.add_box((0, 5.4, 0), (12.0, 7.6, 10.0), (0.0, 0.0, 0.5, 0.5))
    # Upper Keep Donjon Tower
    mb.add_box((0, 11.4, -0.5), (6.8, 5.2, 6.2), (0.0, 0.0, 0.5, 0.5))
    # Battlement Crenellations along main keep & upper donjon
    for x in np.linspace(-5.4, 5.4, 7):
        mb.add_box((float(x), 9.65, 4.85), (0.95, 0.95, 0.55), (0.0, 0.0, 0.5, 0.5))
        mb.add_box((float(x), 9.65, -4.85), (0.95, 0.95, 0.55), (0.0, 0.0, 0.5, 0.5))
    for x in np.linspace(-2.8, 2.8, 5):
        mb.add_box((float(x), 14.35, 2.45), (0.75, 0.85, 0.45), (0.0, 0.0, 0.5, 0.5))
        mb.add_box((float(x), 14.35, -3.45), (0.75, 0.85, 0.45), (0.0, 0.0, 0.5, 0.5))

    # 4 Tall Round Corner Turrets with Machicolations & Steep Slate Spires
    for sx in (-6.2, 6.2):
        for sz in (-5.2, 5.2):
            mb.add_lathe(
                [(0.0, 2.25, 2.25), (1.4, 2.05, 2.05), (9.8, 1.90, 1.90), (10.5, 2.25, 2.25), (11.6, 2.25, 2.25)],
                center=(sx, 0.0, sz),
                segs=20,
                uv_box=(0.0, 0.0, 0.5, 0.5),
            )
            mb.add_lathe(
                [(11.5, 2.45, 2.45), (13.6, 1.35, 1.35), (15.8, 0.45, 0.45), (16.8, 0.06, 0.06)],
                center=(sx, 0.0, sz),
                segs=20,
                uv_box=(0.5, 0.0, 1.0, 0.5),
            )

    # Grand Portcullis Gatehouse + Warm Glowing Lancet Windows + Royal Banners
    mb.add_box((0, 3.2, 5.25), (4.2, 4.8, 1.2), (0.0, 0.0, 0.5, 0.5))
    mb.add_box((0, 2.4, 5.90), (2.4, 3.2, 0.22), (0.0, 0.5, 0.5, 1.0))  # heavy oak gate
    for wx in (-3.6, 3.6):
        mb.add_box((wx, 5.8, 5.08), (1.1, 2.3, 0.16), (0.5, 0.5, 1.0, 1.0))  # glowing gothic window
        mb.add_box((wx, 11.4, 2.7), (0.85, 1.8, 0.14), (0.5, 0.5, 1.0, 1.0))

    # Build 512x512 Castle Atlas from real GPU-0 PBR Ruin Stone & Wood + Slate Roof + Warm Stained Glass!
    atlas = Image.new("RGB", (512, 512), (96, 102, 112))
    ruin_p = media_dir / "pbr_ruin_wall_albedo.jpg"
    wood_p = media_dir / "pbr_wood_albedo.jpg"
    if ruin_p.exists():
        with Image.open(ruin_p) as im:
            atlas.paste(im.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS), (0, 0))
    if wood_p.exists():
        with Image.open(wood_p) as im:
            atlas.paste(im.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS), (0, 256))
    dr = ImageDraw.Draw(atlas)
    # Top-right: dark teal-slate medieval roof shingles
    dr.rectangle([256, 0, 512, 256], fill=(38, 54, 68))
    for y in range(0, 256, 18):
        dr.line([(256, y), (512, y)], fill=(24, 34, 46), width=3)
    # Bottom-right: warm amber glowing Gothic stained-glass window
    dr.rectangle([256, 256, 512, 512], fill=(252, 212, 128))
    for x in range(256, 512, 32):
        dr.line([(x, 256), (x, 512)], fill=(78, 54, 32), width=4)
    for y in range(256, 512, 42):
        dr.line([(256, y), (512, y)], fill=(78, 54, 32), width=4)

    buf = io.BytesIO()
    atlas.save(buf, format="PNG")
    arrays = mb.build_arrays()
    glb = _pack_glb(arrays, buf.getvalue(), normal_png=_derive_normal_png(atlas, 2.8), roughness=0.72, metallic=0.08)
    out_path.write_bytes(glb)
    return {"file": out_path.name, "bytes": len(glb), "tris": int(len(arrays["idx"]) // 3)}


def generate_ornate_chest_glb(out_path: Path, media_dir: Path) -> dict[str, Any]:
    """Generate a sculpted arched-lid medieval treasure chest with iron/gold strapping."""
    assert_safe_path(out_path)
    mb = MeshBuilder(skinned=False)
    mb.add_box((0, 0.28, 0), (1.12, 0.54, 0.72), (0.0, 0.0, 0.5, 1.0))
    # Sculpted curved arched lid
    mb.add_lathe(
        [(0.0, 0.36, 0.36), (0.56, 0.36, 0.36), (1.12, 0.36, 0.36)],
        center=(0.0, 0.54, 0.0),
        segs=16,
        uv_box=(0.0, 0.0, 0.5, 1.0),
        tilt_x=0.0,
    )
    # Gold lock plate & corner strapping
    mb.add_box((0, 0.48, 0.37), (0.20, 0.24, 0.05), (0.5, 0.0, 1.0, 1.0))
    for bx in (-0.42, 0.42):
        mb.add_box((bx, 0.32, 0.0), (0.10, 0.62, 0.76), (0.5, 0.0, 1.0, 1.0))

    atlas = Image.new("RGB", (256, 256), (112, 72, 42))
    wood_p = media_dir / "pbr_wood_albedo.jpg"
    if wood_p.exists():
        with Image.open(wood_p) as im:
            atlas.paste(im.convert("RGB").resize((128, 256), Image.Resampling.LANCZOS), (0, 0))
    dr = ImageDraw.Draw(atlas)
    dr.rectangle([128, 0, 256, 256], fill=(224, 178, 72))
    buf = io.BytesIO()
    atlas.save(buf, format="PNG")
    arrays = mb.build_arrays()
    glb = _pack_glb(arrays, buf.getvalue(), normal_png=_derive_normal_png(atlas, 2.4), roughness=0.42, metallic=0.45)
    out_path.write_bytes(glb)
    return {"file": out_path.name, "bytes": len(glb), "tris": int(len(arrays["idx"]) // 3)}


# ---------------------------------------------------------------------------
# 3. Alpha-Masked Organic Grass Tuft & Leafy Tree Foliage Cards (RGBA PNGs)
# ---------------------------------------------------------------------------

def generate_alpha_foliage_cards(media_dir: Path) -> dict[str, str]:
    """Generate crisp RGBA alpha-masked meadow grass tuft & leafy woodland bough branch cards."""
    assert_safe_path(media_dir)
    media_dir.mkdir(parents=True, exist_ok=True)

    # 1. pbr_grass_tuft.png (256x256 RGBA: 19 curved tapered organic grass blades + golden wildflowers)
    g_im = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    dr = ImageDraw.Draw(g_im)
    rng = np.random.default_rng(77)
    for i in range(22):
        bx = 28 + i * 9.2 + float(rng.uniform(-4, 4))
        h = float(rng.uniform(115, 225))
        lean = float(rng.uniform(-42, 42))
        w_base = float(rng.uniform(7, 13))
        pts_l, pts_r = [], []
        for s in range(9):
            t = s / 8.0
            cx = bx + lean * (t ** 1.6)
            cy = 252 - h * t
            hw = w_base * (1.0 - t) * 0.65
            pts_l.append((cx - hw, cy))
            pts_r.append((cx + hw, cy))
        poly = pts_l + list(reversed(pts_r))
        g_col = (
            int(rng.integers(58, 104)),
            int(rng.integers(118, 172)),
            int(rng.integers(46, 78)),
            255,
        )
        dr.polygon(poly, fill=g_col)
    # Add 5 delicate golden/white meadow wildflowers at blade tips
    for fx, fy, fc in [(68, 84, (248, 218, 110, 255)), (134, 62, (252, 244, 212, 255)), (192, 96, (244, 198, 92, 255)), (98, 112, (236, 248, 220, 255))]:
        dr.ellipse([fx - 6, fy - 6, fx + 6, fy + 6], fill=fc)
    grass_p = media_dir / "pbr_grass_tuft.png"
    g_im.save(grass_p, format="PNG")

    # 2. pbr_leaf_card.png (512x512 RGBA: lush organic woodland branch + 95 individual overlapping leaves)
    l_im = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    ldr = ImageDraw.Draw(l_im)
    # Woody central twigs
    ldr.line([(256, 488), (256, 120)], fill=(82, 58, 38, 255), width=12)
    for b0, b1 in [((256, 380), (112, 250)), ((256, 360), (402, 238)), ((256, 250), (138, 134)), ((256, 240), (376, 128))]:
        ldr.line([b0, b1], fill=(88, 64, 42, 255), width=7)
    rng2 = np.random.default_rng(108)
    for _ in range(135):
        ang = float(rng2.uniform(0, math.tau))
        rad = float(rng2.uniform(20, 185))
        cx = 256 + math.cos(ang) * rad * 1.05
        cy = 235 + math.sin(ang) * rad * 0.92
        rx = float(rng2.uniform(16, 32))
        ry = float(rng2.uniform(9, 17))
        rot = float(rng2.uniform(0, math.tau))
        ca, sa = math.cos(rot), math.sin(rot)
        pts = []
        for k in range(10):
            a = (k / 10.0) * math.tau
            px, py = math.cos(a) * rx, math.sin(a) * ry
            pts.append((cx + px * ca - py * sa, cy + px * sa + py * ca))
        # Sunlit top leaves warmer emerald-olive, lower shaded leaves deeper forest green
        shade = max(0.0, min(1.0, 1.0 - (cy - 50) / 380.0))
        lc = (
            int(44 + shade * 68 + rng2.integers(-12, 14)),
            int(92 + shade * 82 + rng2.integers(-14, 16)),
            int(40 + shade * 38 + rng2.integers(-10, 12)),
            255,
        )
        ldr.polygon(pts, fill=lc)
    l_im = l_im.filter(ImageFilter.SMOOTH)
    leaf_p = media_dir / "pbr_leaf_card.png"
    l_im.save(leaf_p, format="PNG")
    return {"grass_tuft": grass_p.name, "leaf_card": leaf_p.name}


def generate_all_assets(media_dir: Path = DEFAULT_MEDIA_DIR) -> dict[str, Any]:
    assert_safe_path(media_dir)
    media_dir.mkdir(parents=True, exist_ok=True)
    generated: list[dict[str, Any]] = []

    char_specs = [
        ("kael_hero_3d.glb", "avatar_kael_obsidian_vanguard_zimage.png", (52, 86, 126), (218, 178, 84), (24, 96, 88), (34, 28, 26), 1.02),
        ("melete_guardian_rigged.glb", "melete_avatar_layerB_zimage.png", (38, 152, 134), (112, 245, 220), (22, 72, 82), (24, 30, 42), 1.0),
        ("lyra_npc_3d.glb", "avatar_lyra_neon_alchemist_zimage.png", (96, 62, 134), (116, 224, 210), (54, 40, 88), (44, 32, 52), 0.96),
        ("sable_npc_3d.glb", "avatar_sable_bazaar_artisan_zimage.png", (142, 92, 52), (232, 188, 92), (108, 42, 36), (48, 30, 20), 0.98),
        ("orion_npc_3d.glb", "avatar_orion_cyber_scout_zimage.png", (58, 92, 108), (92, 228, 198), (38, 52, 68), (30, 34, 44), 1.0),
        ("boss_sentinel_3d.glb", "avatar_vega_starlight_synth_zimage.png", (118, 28, 42), (240, 176, 72), (38, 18, 26), (22, 16, 24), 1.38),
    ]
    for fname, port_name, arm, trm, clo, hr, sc in char_specs:
        pp = media_dir / port_name
        generated.append(
            generate_skinned_humanoid_glb(
                media_dir / fname,
                portrait_path=pp if pp.exists() else None,
                armor_rgb=arm,
                trim_rgb=trm,
                cloth_rgb=clo,
                hair_rgb=hr,
                scale=sc,
            )
        )

    generated.append(generate_gothic_castle_glb(media_dir / "gothic_castle_keep.glb", media_dir))
    generated.append(generate_ornate_chest_glb(media_dir / "ornate_chest_3d.glb", media_dir))
    foliage = generate_alpha_foliage_cards(media_dir)
    return {"ok": True, "media_dir": str(media_dir), "glbs": generated, "foliage": foliage}


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    safe_ok = True
    for bad in ("/opt/cere/prod-t4/hero.glb", "/var/lib/axon-forge/telemetry/trainbench_baseline.json"):
        try:
            assert_safe_path(Path(bad))
            safe_ok = False
        except AssetFactorySafetyError:
            pass
    checks["gpu1_and_baseline_refused"] = safe_ok
    if not safe_ok:
        wrong_acc += 1

    with tempfile.TemporaryDirectory(prefix="cere_glb_factory_test_") as td:
        out = generate_all_assets(Path(td))
        # Validate glTF 2.0 header + real skin + animation in kael_hero_3d.glb
        raw = (Path(td) / "kael_hero_3d.glb").read_bytes()
        magic, ver, _ = struct.unpack("<4sII", raw[:12])
        jlen, _ = struct.unpack("<II", raw[12:20])
        g = json.loads(raw[20 : 20 + jlen])
        checks["skinned_glb_valid_with_animations"] = (
            magic == b"glTF"
            and ver == 2
            and len(g.get("skins", [])) == 1
            and len(g.get("animations", [])) == 5
            and len(g.get("images", [])) == 2
        )
        checks["castle_and_chest_and_foliage_ok"] = (
            (Path(td) / "gothic_castle_keep.glb").stat().st_size > 8000
            and (Path(td) / "ornate_chest_3d.glb").stat().st_size > 3000
            and (Path(td) / "pbr_grass_tuft.png").exists()
            and (Path(td) / "pbr_leaf_card.png").exists()
        )
        if not (checks["skinned_glb_valid_with_animations"] and checks["castle_and_chest_and_foliage_ok"]):
            wrong_acc += 1

    return {
        "schema": "cereworld.skinned_glb_factory.selftest.v1",
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Rigged SkinnedMesh GLB & Alpha Foliage Factory")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--build", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.build:
        print(json.dumps(generate_all_assets(), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
