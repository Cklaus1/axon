#!/usr/bin/env python3
"""Phase C2: Hybrid Pure-WASM SIMD128 SDF -> glTF 2.0 (.glb) Sculptor for CereBuild / AxonGFX.

Uses `/mnt/nas/AI-Dev/research/claymation/skills/claymation/assets/lib/claywasm.js`
directly under Node.js v24 (zero npm/three/headless-gl dependencies!) to sculpt smooth-min
organic clay meshes via WASM SIMD128 Surface Nets + 4-tap tetrahedral normals + 5-tap AO,
and packs them into glTF 2.0 binary `.glb` assets ready for `axon_gfx_bridge` ingestion.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

SCHEMA = "cerebuild.clay_wasm_glb_sculptor.v1"
DEFAULT_CLAYWASM_PATH = "/mnt/nas/AI-Dev/research/claymation/skills/claymation/assets/lib/claywasm.js"
DEFAULT_OUT_DIR = "/var/lib/axon-forge/media/claymation_sculpted"

GLB_MAGIC = b"glTF"
GLB_VERSION = 2
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942


# ─── SDF AST Builders (exact claywasm.js inspectAst schema) ───────────────────

def sd_sphere(cx: float, cy: float, cz: float, r: float) -> dict[str, Any]:
    return {"t": "sphere", "cx": float(cx), "cy": float(cy), "cz": float(cz), "r": float(r)}


def sd_ellipsoid(
    cx: float, cy: float, cz: float, rx: float, ry: float, rz: float
) -> dict[str, Any]:
    rx_f, ry_f, rz_f = float(rx), float(ry), float(rz)
    return {
        "t": "ellipsoid",
        "cx": float(cx),
        "cy": float(cy),
        "cz": float(cz),
        "rx": rx_f,
        "ry": ry_f,
        "rz": rz_f,
        "rMin": min(rx_f, ry_f, rz_f),
    }


def sd_capsule(
    a: tuple[float, float, float] | list[float],
    b: tuple[float, float, float] | list[float],
    ra: float,
    rb: float | None = None,
) -> dict[str, Any]:
    ax, ay, az = float(a[0]), float(a[1]), float(a[2])
    bax, bay, baz = float(b[0]) - ax, float(b[1]) - ay, float(b[2]) - az
    bb2 = bax * bax + bay * bay + baz * baz
    ra_f = float(ra)
    rb_f = ra_f if rb is None else float(rb)
    return {
        "t": "capsule",
        "ax": ax,
        "ay": ay,
        "az": az,
        "bax": bax,
        "bay": bay,
        "baz": baz,
        "bb2": bb2,
        "ra": ra_f,
        "dr": rb_f - ra_f,
    }


def sd_box(
    cx: float,
    cy: float,
    cz: float,
    hx: float,
    hy: float,
    hz: float,
    r: float = 0.05,
) -> dict[str, Any]:
    return {
        "t": "box",
        "cx": float(cx),
        "cy": float(cy),
        "cz": float(cz),
        "hx": float(hx),
        "hy": float(hy),
        "hz": float(hz),
        "r": float(r),
    }


def sd_torus(cx: float, cy: float, cz: float, R: float, r: float) -> dict[str, Any]:
    return {
        "t": "torus",
        "cx": float(cx),
        "cy": float(cy),
        "cz": float(cz),
        "R": float(R),
        "r": float(r),
    }


def op_blend(k: float, *children: dict[str, Any]) -> dict[str, Any]:
    return {"t": "blend", "k": float(k), "ch": list(children)}


def op_union(*children: dict[str, Any]) -> dict[str, Any]:
    return {"t": "union", "ch": list(children)}


def op_carve(a: dict[str, Any], b: dict[str, Any], k: float = 0.05) -> dict[str, Any]:
    return {"t": "carve", "k": float(k), "a": a, "b": b}


def op_handmade(
    ch: dict[str, Any],
    amount: float = 0.014,
    seed: int = 42,
    scale: float = 4.2,
    dent_size: float = 0.22,
) -> dict[str, Any]:
    return {
        "t": "handmade",
        "ch": ch,
        "s": float(scale),
        "amount": float(amount),
        "seed": int(seed),
        "dentSize": float(dent_size),
        "cuts": [],
        "pres": [],
    }


# ─── Built-in CereBuild Clay Diorama Recipes ──────────────────────────────────

def _build_clay_totem_landmark() -> dict[str, Any]:
    body = op_blend(
        0.18,
        sd_box(0.0, 0.72, 0.0, 0.56, 0.68, 0.48, r=0.14),
        sd_ellipsoid(0.0, 1.56, 0.0, 0.88, 0.46, 0.82),
        sd_capsule((0.36, 1.68, -0.18), (0.40, 2.15, -0.18), 0.14, 0.11),
        sd_torus(0.0, 0.08, 0.0, 0.62, 0.12),
    )
    doorway = sd_capsule((0.0, 0.26, 0.44), (0.0, 0.66, 0.44), 0.21, 0.19)
    carved = op_carve(body, doorway, k=0.06)
    return {
        "name": "clay_totem_landmark",
        "ast": op_handmade(carved, amount=0.014, seed=101, scale=3.8, dent_size=0.26),
        "bounds": [-1.05, -0.10, -1.00, 1.05, 2.38, 1.00],
        "base_color_rgb": (0.86, 0.52, 0.34),
        "roughness": 0.82,
        "cell": 0.065,
    }


def _build_clay_hero_character() -> dict[str, Any]:
    torso = sd_capsule((0.0, 0.56, 0.0), (0.0, 1.08, 0.0), 0.28, 0.24)
    head = sd_ellipsoid(0.0, 1.48, 0.02, 0.28, 0.26, 0.26)
    cap = sd_ellipsoid(0.0, 1.72, -0.02, 0.31, 0.11, 0.30)
    leg_l = sd_capsule((-0.14, 0.12, 0.0), (-0.13, 0.54, 0.0), 0.11, 0.12)
    leg_r = sd_capsule((0.14, 0.12, 0.0), (0.13, 0.54, 0.0), 0.11, 0.12)
    arm_l = sd_capsule((-0.26, 1.02, 0.0), (-0.42, 0.68, 0.08), 0.095, 0.085)
    arm_r = sd_capsule((0.26, 1.02, 0.0), (0.42, 0.68, 0.08), 0.095, 0.085)
    figure = op_blend(0.11, torso, head, cap, leg_l, leg_r, arm_l, arm_r)
    return {
        "name": "clay_hero_character",
        "ast": op_handmade(figure, amount=0.011, seed=2026, scale=4.6, dent_size=0.20),
        "bounds": [-0.62, -0.04, -0.42, 0.62, 1.92, 0.42],
        "base_color_rgb": (0.89, 0.63, 0.46),
        "roughness": 0.82,
        "cell": 0.055,
    }


def _build_clay_pine_tree() -> dict[str, Any]:
    trunk = sd_capsule((0.0, 0.10, 0.0), (0.0, 0.82, 0.0), 0.17, 0.13)
    tier1 = sd_ellipsoid(0.0, 0.96, 0.0, 0.68, 0.34, 0.68)
    tier2 = sd_ellipsoid(0.0, 1.42, 0.0, 0.52, 0.30, 0.52)
    tier3 = sd_ellipsoid(0.0, 1.82, 0.0, 0.34, 0.28, 0.34)
    tip = sd_sphere(0.0, 2.12, 0.0, 0.14)
    tree = op_blend(0.14, trunk, tier1, tier2, tier3, tip)
    return {
        "name": "clay_pine_tree",
        "ast": op_handmade(tree, amount=0.015, seed=77, scale=4.0, dent_size=0.24),
        "bounds": [-0.82, -0.08, -0.82, 0.82, 2.34, 0.82],
        "base_color_rgb": (0.36, 0.58, 0.38),
        "roughness": 0.84,
        "cell": 0.06,
    }


CLAY_RECIPES: dict[str, dict[str, Any]] = {
    "clay_totem_landmark": _build_clay_totem_landmark(),
    "clay_hero_character": _build_clay_hero_character(),
    "clay_pine_tree": _build_clay_pine_tree(),
}


# ─── Node v24 Pure-WASM SIMD128 Driver ────────────────────────────────────────

_NODE_CARVE_SCRIPT = r"""
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';

const rawIn = fs.readFileSync(0, 'utf8');
const spec = JSON.parse(rawIn);
const modUrl = pathToFileURL(spec.claywasm_path).href;
const { carveWasm, killWasmPool } = await import(modUrl);

const t0 = performance.now();
const res = carveWasm(spec.ast, spec.bounds, spec.grid);
const wasmMs = performance.now() - t0;

try { killWasmPool(undefined, true); } catch {}

if (!res || !res.posArr || !res.nrmArr || !res.idxArr) {
  console.error('carveWasm returned null/empty mesh');
  process.exit(2);
}

const vCount = (res.posArr.length / 3) | 0;
const iCount = res.idxArr.length | 0;
const hasCol = res.colArr && res.colArr.length === vCount * 3 ? 1 : 0;
const idx32 = res.idxArr instanceof Uint32Array ? res.idxArr : Uint32Array.from(res.idxArr);

const header = Buffer.alloc(16);
header.writeUInt32LE(vCount >>> 0, 0);
header.writeUInt32LE(iCount >>> 0, 4);
header.writeUInt32LE(hasCol >>> 0, 8);
header.writeFloatLE(wasmMs, 12);

const parts = [
  header,
  Buffer.from(res.posArr.buffer, res.posArr.byteOffset, res.posArr.byteLength),
  Buffer.from(res.nrmArr.buffer, res.nrmArr.byteOffset, res.nrmArr.byteLength),
];
if (hasCol) {
  parts.push(Buffer.from(res.colArr.buffer, res.colArr.byteOffset, res.colArr.byteLength));
}
parts.push(Buffer.from(idx32.buffer, idx32.byteOffset, idx32.byteLength));
fs.writeFileSync(spec.out_bin, Buffer.concat(parts));
process.exit(0);
"""


def _compute_grid_params(
    bounds: list[float] | tuple[float, ...],
    cell: float,
    ao: float,
    ao_reach: float,
    floor_y: float | None,
) -> dict[str, Any]:
    if len(bounds) != 6:
        raise ValueError(f"bounds must have 6 floats [x0,y0,z0,x1,y1,z1], got {len(bounds)}")
    b0, b1, b2, b3, b4, b5 = (float(v) for v in bounds)
    c = float(cell)
    if c <= 0.0:
        raise ValueError("cell must be > 0")
    pad = c * 1.5
    x0, y0, z0 = b0 - pad, b1 - pad, b2 - pad
    x1, y1, z1 = b3 + pad, b4 + pad, b5 + pad
    nx = math.ceil((x1 - x0) / c) + 1
    ny = math.ceil((y1 - y0) / c) + 1
    nz = math.ceil((z1 - z0) / c) + 1
    stride = 4
    cx = math.ceil((nx - 1) / stride) + 1
    cy = math.ceil((ny - 1) / stride) + 1
    cz = math.ceil((nz - 1) / stride) + 1
    far = c * stride * 1.2
    return {
        "x0": x0,
        "y0": y0,
        "z0": z0,
        "cell": c,
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "cx": cx,
        "cy": cy,
        "cz": cz,
        "far": far,
        "ao": float(ao),
        "aoReach": float(ao_reach),
        "floor": None if floor_y is None else float(floor_y),
    }


def _pack_glb(
    pos_bytes: bytes,
    nrm_bytes: bytes,
    col_bytes: bytes,
    idx_bytes: bytes,
    v_count: int,
    i_count: int,
    pos_min: list[float],
    pos_max: list[float],
    base_color_rgb: tuple[float, float, float],
    roughness: float,
    mesh_name: str,
) -> bytes:
    bin_parts = [pos_bytes, nrm_bytes, col_bytes, idx_bytes]
    offsets: list[int] = []
    cur = 0
    for part in bin_parts:
        offsets.append(cur)
        cur += len(part)
    bin_blob = b"".join(bin_parts)
    bin_pad = (-len(bin_blob)) % 4
    if bin_pad:
        bin_blob += b"\x00" * bin_pad

    gltf_doc: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": SCHEMA},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": mesh_name}],
        "materials": [
            {
                "name": f"{mesh_name}_clay_matte",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [
                        round(float(base_color_rgb[0]), 4),
                        round(float(base_color_rgb[1]), 4),
                        round(float(base_color_rgb[2]), 4),
                        1.0,
                    ],
                    "metallicFactor": 0.0,
                    "roughnessFactor": float(roughness),
                },
                "doubleSided": False,
            }
        ],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": offsets[0], "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": offsets[1], "byteLength": len(nrm_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": offsets[2], "byteLength": len(col_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": offsets[3], "byteLength": len(idx_bytes), "target": 34963},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": v_count,
                "type": "VEC3",
                "min": [round(float(x), 6) for x in pos_min],
                "max": [round(float(x), 6) for x in pos_max],
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": v_count,
                "type": "VEC3",
            },
            {
                "bufferView": 2,
                "componentType": 5126,
                "count": v_count,
                "type": "VEC3",
            },
            {
                "bufferView": 3,
                "componentType": 5125,
                "count": i_count,
                "type": "SCALAR",
            },
        ],
        "meshes": [
            {
                "name": mesh_name,
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2},
                        "indices": 3,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
    }

    json_bytes = json.dumps(gltf_doc, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    json_pad = (-len(json_bytes)) % 4
    if json_pad:
        json_bytes += b" " * json_pad

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    header = struct.pack("<4sII", GLB_MAGIC, GLB_VERSION, total_len)
    json_hdr = struct.pack("<II", len(json_bytes), CHUNK_JSON)
    bin_hdr = struct.pack("<II", len(bin_blob), CHUNK_BIN)
    return header + json_hdr + json_bytes + bin_hdr + bin_blob


def sculpt_sdf_to_glb(
    ast: dict[str, Any],
    bounds: list[float] | tuple[float, ...],
    out_glb_path: str | Path,
    *,
    cell: float = 0.06,
    base_color_rgb: tuple[float, float, float] = (0.86, 0.52, 0.34),
    roughness: float = 0.82,
    ao: float = 0.45,
    ao_reach: float = 0.35,
    floor_y: float | None = None,
    claywasm_path: str = DEFAULT_CLAYWASM_PATH,
    mesh_name: str = "clay_sculpt",
) -> dict[str, Any]:
    """Sculpt a pure SDF AST via claywasm.js WASM SIMD128 and export a glTF 2.0 `.glb`."""
    t0 = time.perf_counter()
    cw_path = Path(claywasm_path)
    if not cw_path.is_file():
        raise FileNotFoundError(f"claywasm.js not found: {cw_path}")
    grid = _compute_grid_params(bounds, cell, ao, ao_reach, floor_y)
    out_path = Path(out_glb_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="clay_wasm_sculpt_") as td:
        bin_file = Path(td) / "mesh.bin"
        payload = {
            "claywasm_path": str(cw_path),
            "ast": ast,
            "bounds": [float(v) for v in bounds],
            "grid": grid,
            "out_bin": str(bin_file),
        }
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", _NODE_CARVE_SCRIPT],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=90,
            check=False,
        )
        if proc.returncode != 0 or not bin_file.is_file():
            raise RuntimeError(
                f"claywasm node sculpt failed (rc={proc.returncode}): {proc.stderr.strip()}"
            )
        raw = bin_file.read_bytes()

    if len(raw) < 16:
        raise RuntimeError("truncated wasm binary output")
    v_count, i_count, has_col, wasm_ms = struct.unpack_from("<IIIf", raw, 0)
    if v_count <= 0 or i_count <= 0 or i_count % 3 != 0:
        raise RuntimeError(f"invalid mesh counts from claywasm: v={v_count} i={i_count}")

    off = 16
    vec_bytes = v_count * 12
    pos_bytes = raw[off : off + vec_bytes]
    off += vec_bytes
    nrm_bytes = raw[off : off + vec_bytes]
    off += vec_bytes
    if has_col:
        ao_bytes = raw[off : off + vec_bytes]
        off += vec_bytes
    else:
        ao_bytes = b""
    idx_bytes = raw[off : off + i_count * 4]
    if len(pos_bytes) != vec_bytes or len(nrm_bytes) != vec_bytes or len(idx_bytes) != i_count * 4:
        raise RuntimeError("mismatched buffer slice sizes from claywasm")

    # Compute exact POSITION min/max and shade vertex COLOR_0 = base_color_rgb * ao_col
    pos_min = [math.inf, math.inf, math.inf]
    pos_max = [-math.inf, -math.inf, -math.inf]
    for x, y, z in struct.iter_unpack("<fff", pos_bytes):
        if x < pos_min[0]:
            pos_min[0] = x
        if y < pos_min[1]:
            pos_min[1] = y
        if z < pos_min[2]:
            pos_min[2] = z
        if x > pos_max[0]:
            pos_max[0] = x
        if y > pos_max[1]:
            pos_max[1] = y
        if z > pos_max[2]:
            pos_max[2] = z

    br, bg, bb = (float(base_color_rgb[0]), float(base_color_rgb[1]), float(base_color_rgb[2]))
    col_buf = bytearray(vec_bytes)
    if has_col and len(ao_bytes) == vec_bytes:
        c_off = 0
        for ar, ag, ab in struct.iter_unpack("<fff", ao_bytes):
            struct.pack_into(
                "<fff",
                col_buf,
                c_off,
                max(0.0, min(1.0, br * ar)),
                max(0.0, min(1.0, bg * ag)),
                max(0.0, min(1.0, bb * ab)),
            )
            c_off += 12
    else:
        one = struct.pack("<fff", br, bg, bb)
        col_buf[:] = one * v_count

    glb_bytes = _pack_glb(
        pos_bytes=pos_bytes,
        nrm_bytes=nrm_bytes,
        col_bytes=bytes(col_buf),
        idx_bytes=idx_bytes,
        v_count=v_count,
        i_count=i_count,
        pos_min=pos_min,
        pos_max=pos_max,
        base_color_rgb=(br, bg, bb),
        roughness=float(roughness),
        mesh_name=mesh_name,
    )
    out_path.write_bytes(glb_bytes)

    return {
        "schema": SCHEMA,
        "ok": True,
        "out_glb": str(out_path),
        "glb_bytes": len(glb_bytes),
        "vertices": int(v_count),
        "triangles": int(i_count // 3),
        "wasm_ms": round(float(wasm_ms), 2),
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "bounds": [round(float(v), 4) for v in bounds],
        "base_color_rgb": [round(br, 4), round(bg, 4), round(bb, 4)],
    }


def validate_glb_bytes(data: bytes) -> dict[str, Any]:
    """Validate glTF 2.0 `.glb` header, JSON/BIN chunks, attribute counts, and finite bounds."""
    if len(data) < 28:
        return {"ok": False, "error": "glb_too_small"}
    magic, version, total_len = struct.unpack_from("<4sII", data, 0)
    if magic != GLB_MAGIC or version != GLB_VERSION or total_len != len(data):
        return {
            "ok": False,
            "error": f"bad_header magic={magic!r} version={version} total_len={total_len} actual={len(data)}",
        }
    pos = 12
    json_chunk = b""
    bin_chunk = b""
    while pos + 8 <= len(data):
        clen, ctype = struct.unpack_from("<II", data, pos)
        start = pos + 8
        end = start + clen
        if end > len(data):
            return {"ok": False, "error": "chunk_out_of_bounds"}
        if ctype == CHUNK_JSON:
            json_chunk = data[start:end]
        elif ctype == CHUNK_BIN:
            bin_chunk = data[start:end]
        pos = end
    if not json_chunk or not bin_chunk:
        return {"ok": False, "error": "missing_json_or_bin_chunk"}
    doc = json.loads(json_chunk.decode("utf-8"))
    prim = doc["meshes"][0]["primitives"][0]
    attrs = prim["attributes"]
    acc = doc["accessors"]
    pos_acc = acc[attrs["POSITION"]]
    nrm_acc = acc[attrs["NORMAL"]]
    col_acc = acc[attrs["COLOR_0"]]
    idx_acc = acc[prim["indices"]]
    pmin = pos_acc.get("min") or []
    pmax = pos_acc.get("max") or []
    finite_bounds = (
        len(pmin) == 3
        and len(pmax) == 3
        and all(math.isfinite(float(x)) for x in pmin + pmax)
        and all(float(pmax[i]) > float(pmin[i]) for i in range(3))
    )
    ok = (
        pos_acc["count"] > 0
        and nrm_acc["count"] == pos_acc["count"]
        and col_acc["count"] == pos_acc["count"]
        and idx_acc["count"] > 0
        and idx_acc["count"] % 3 == 0
        and finite_bounds
    )
    return {
        "ok": bool(ok),
        "vertices": int(pos_acc["count"]),
        "triangles": int(idx_acc["count"] // 3),
        "finite_bounds": bool(finite_bounds),
        "pos_min": pmin,
        "pos_max": pmax,
        "glb_bytes": len(data),
    }


def sculpt_diorama_pack(
    out_dir: str | Path = DEFAULT_OUT_DIR,
    *,
    cell: float | None = None,
    claywasm_path: str = DEFAULT_CLAYWASM_PATH,
) -> dict[str, Any]:
    """Sculpt all built-in CereBuild clay diorama `.glb` presets into `out_dir`."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    for name, rec in CLAY_RECIPES.items():
        glb_path = out_p / f"{name}.glb"
        res = sculpt_sdf_to_glb(
            rec["ast"],
            rec["bounds"],
            glb_path,
            cell=float(cell) if cell is not None else float(rec["cell"]),
            base_color_rgb=tuple(rec["base_color_rgb"]),
            roughness=float(rec["roughness"]),
            claywasm_path=claywasm_path,
            mesh_name=name,
        )
        vchk = validate_glb_bytes(glb_path.read_bytes())
        res["validated"] = bool(vchk["ok"])
        results[name] = res
    return {
        "schema": SCHEMA,
        "ok": all(r["ok"] and r["validated"] for r in results.values()),
        "out_dir": str(out_p),
        "count": len(results),
        "assets": results,
    }


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    rec = CLAY_RECIPES["clay_hero_character"]
    with tempfile.TemporaryDirectory(prefix="clay_c2_selftest_") as td:
        glb_p = Path(td) / "clay_hero_character.glb"
        res = sculpt_sdf_to_glb(
            rec["ast"],
            rec["bounds"],
            glb_p,
            cell=0.06,
            base_color_rgb=tuple(rec["base_color_rgb"]),
            roughness=float(rec["roughness"]),
            mesh_name="clay_hero_character",
        )
        val = validate_glb_bytes(glb_p.read_bytes())
    checks = {
        "sculpt_ok": bool(res.get("ok")),
        "glb_valid": bool(val.get("ok")),
        "vertices_ge_100": int(val.get("vertices", 0)) >= 100,
        "triangles_ge_100": int(val.get("triangles", 0)) >= 100,
        "finite_bounds": bool(val.get("finite_bounds")),
        "all_3_recipes_present": len(CLAY_RECIPES) == 3,
    }
    for ok in checks.values():
        if not ok:
            wrong_acc += 1
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "sculpt_result": res,
        "validation": val,
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereBuild Phase C2 Pure-WASM SDF -> GLB Sculptor")
    ap.add_argument("--recipe", choices=sorted(CLAY_RECIPES.keys()), help="Sculpt a built-in recipe")
    ap.add_argument("--out", help="Output .glb path for --recipe")
    ap.add_argument("--cell", type=float, default=None, help="Voxel cell size override")
    ap.add_argument("--sculpt-pack", action="store_true", help="Sculpt all 3 diorama presets into --out-dir")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory for --sculpt-pack")
    ap.add_argument("--self-test", action="store_true", help="Run hermetic WASM SIMD128 + GLB validation self-test")
    args = ap.parse_args(argv)

    if args.self_test:
        rep = run_self_test()
        print(json.dumps(rep, indent=2, ensure_ascii=True))
        return 0 if rep["self_test_pass"] else 1
    if args.sculpt_pack:
        rep = sculpt_diorama_pack(args.out_dir, cell=args.cell)
        print(json.dumps(rep, indent=2, ensure_ascii=True))
        return 0 if rep["ok"] else 1
    if args.recipe:
        rec = CLAY_RECIPES[args.recipe]
        out_p = args.out or str(Path(args.out_dir) / f"{args.recipe}.glb")
        rep = sculpt_sdf_to_glb(
            rec["ast"],
            rec["bounds"],
            out_p,
            cell=float(args.cell) if args.cell is not None else float(rec["cell"]),
            base_color_rgb=tuple(rec["base_color_rgb"]),
            roughness=float(rec["roughness"]),
            mesh_name=args.recipe,
        )
        print(json.dumps(rep, indent=2, ensure_ascii=True))
        return 0 if rep["ok"] else 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
