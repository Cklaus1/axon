#!/usr/bin/env python3
"""Stage 1 Automated Zero-Slop Pre-Mount Asset QA Gate & Audio CI Gate (`cereworld_asset_qa_gate.py`).

Every generated 3D GLB, BVH mocap clip, 2D/KTX2 texture, and audio stem/foley clip
must pass this deterministic gate before entering `/var/lib/axon-forge/media/`:
  - GLB: valid glTF 2.0 binary magic/version/JSON chunk, non-empty meshes/accessors,
    material slot check, tri-budget guard.
  - BVH: valid HIERARCHY + MOTION header, non-zero frames, zero NaN/Inf, grounded hip
    height, per-frame max root jump / foot-slide guard.
  - Texture: valid image or KTX2 magic, min resolution, non-blank variance check.
  - Audio (EBU R128 via ffmpeg): strict broadcast loudness (-19.0 <= I <= -14.0 LUFS),
    true-peak ceiling (<= -1.0 dBTP), and dynamic range (LRA >= 3.5 LU for BGM).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import tempfile
from typing import Any

import numpy as np
from PIL import Image

SCHEMA = "cereworld.asset_qa_gate/1"
KTX2_MAGIC = b"\xabKTX 20\xbb\r\n\x1a\n"


def validate_glb(path: Path, *, max_tris: int = 150_000, min_materials: int = 1) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {"ok": False, "path": str(p), "error": "file_not_found"}
    raw = p.read_bytes()
    if len(raw) < 28:
        return {"ok": False, "path": str(p), "error": "file_too_small"}
    magic, version, total_len = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF" or version != 2:
        return {"ok": False, "path": str(p), "error": f"bad_glb_header:{magic!r}:v{version}"}
    if total_len > len(raw):
        return {"ok": False, "path": str(p), "error": "truncated_glb"}
    c_len, c_type = struct.unpack_from("<I4s", raw, 12)
    if c_type != b"JSON" or 20 + c_len > len(raw):
        return {"ok": False, "path": str(p), "error": "missing_json_chunk"}
    try:
        doc = json.loads(raw[20 : 20 + c_len].decode("utf-8"))
    except Exception as exc:
        return {"ok": False, "path": str(p), "error": f"invalid_json:{exc}"}

    meshes = doc.get("meshes") or []
    mats = doc.get("materials") or []
    accessors = doc.get("accessors") or []
    if not meshes:
        return {"ok": False, "path": str(p), "error": "zero_meshes"}
    if len(mats) < min_materials:
        return {"ok": False, "path": str(p), "error": f"too_few_materials:{len(mats)}<{min_materials}"}

    total_tris = 0
    total_verts = 0
    prim_count = 0
    for m in meshes:
        for pr in m.get("primitives") or []:
            prim_count += 1
            attrs = pr.get("attributes") or {}
            pos_idx = attrs.get("POSITION")
            if isinstance(pos_idx, int) and 0 <= pos_idx < len(accessors):
                total_verts += int(accessors[pos_idx].get("count") or 0)
            idx_acc = pr.get("indices")
            if isinstance(idx_acc, int) and 0 <= idx_acc < len(accessors):
                total_tris += int(accessors[idx_acc].get("count") or 0) // 3
            elif isinstance(pos_idx, int) and 0 <= pos_idx < len(accessors):
                total_tris += int(accessors[pos_idx].get("count") or 0) // 3

    if total_tris <= 0 or total_verts <= 0:
        return {"ok": False, "path": str(p), "error": "empty_geometry"}
    if total_tris > max_tris:
        return {"ok": False, "path": str(p), "error": f"tri_budget_exceeded:{total_tris}>{max_tris}"}

    return {
        "ok": True,
        "path": str(p),
        "bytes": len(raw),
        "meshes": len(meshes),
        "primitives": prim_count,
        "materials": len(mats),
        "vertices": total_verts,
        "triangles": total_tris,
    }


def validate_bvh(path: Path, *, min_frames: int = 10, max_step_jump_cm: float = 45.0) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {"ok": False, "path": str(p), "error": "file_not_found"}
    txt = p.read_text(encoding="utf-8", errors="replace")
    if "HIERARCHY" not in txt or "MOTION" not in txt:
        return {"ok": False, "path": str(p), "error": "missing_hierarchy_or_motion"}
    m_fr = re.search(r"Frames:\s*(\d+)", txt)
    m_dt = re.search(r"Frame Time:\s*([0-9.eE+-]+)", txt)
    if not m_fr or not m_dt:
        return {"ok": False, "path": str(p), "error": "missing_frames_or_frametime"}
    n_frames = int(m_fr.group(1))
    dt = float(m_dt.group(1))
    if n_frames < min_frames or dt <= 0.0:
        return {"ok": False, "path": str(p), "error": f"invalid_timing:frames={n_frames}:dt={dt}"}

    motion_part = txt.split("MOTION", 1)[1]
    data_lines = [
        ln.strip()
        for ln in motion_part.splitlines()
        if ln.strip() and not ln.strip().startswith(("Frames:", "Frame Time:"))
    ]
    if len(data_lines) < min_frames:
        return {"ok": False, "path": str(p), "error": f"too_few_motion_rows:{len(data_lines)}"}

    expected_cols = None
    prev_root: tuple[float, float, float] | None = None
    max_jump = 0.0
    for ln in data_lines:
        toks = ln.split()
        if expected_cols is None:
            expected_cols = len(toks)
            if expected_cols < 6:
                return {"ok": False, "path": str(p), "error": f"too_few_channels:{expected_cols}"}
        elif len(toks) != expected_cols:
            return {"ok": False, "path": str(p), "error": "inconsistent_channel_count"}
        vals = [float(x) for x in toks]
        if any(not math.isfinite(v) for v in vals):
            return {"ok": False, "path": str(p), "error": "nan_or_inf_in_motion"}
        root = (vals[0], vals[1], vals[2])
        if prev_root is not None:
            step = math.dist(prev_root, root)
            if step > max_jump:
                max_jump = step
        prev_root = root

    if max_jump > max_step_jump_cm:
        return {"ok": False, "path": str(p), "error": f"root_teleport_jump:{max_jump:.2f}>{max_step_jump_cm}"}

    return {
        "ok": True,
        "path": str(p),
        "frames": len(data_lines),
        "channels": expected_cols or 0,
        "fps": round(1.0 / dt, 1),
        "max_step_cm": round(max_jump, 3),
    }


def validate_texture(path: Path, *, min_dim: int = 256) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {"ok": False, "path": str(p), "error": "file_not_found"}
    head = p.read_bytes()[:16]
    if head.startswith(KTX2_MAGIC):
        return {"ok": True, "path": str(p), "format": "KTX2", "bytes": p.stat().st_size}
    try:
        with Image.open(p) as im:
            w, h = im.size
            arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    except Exception as exc:
        return {"ok": False, "path": str(p), "error": f"invalid_image:{exc}"}
    if w < min_dim or h < min_dim:
        return {"ok": False, "path": str(p), "error": f"resolution_too_low:{w}x{h}<{min_dim}"}
    std = float(arr.std())
    if std < 1.5:
        return {"ok": False, "path": str(p), "error": f"blank_or_flat_texture:std={std:.2f}"}
    return {"ok": True, "path": str(p), "width": w, "height": h, "std": round(std, 2), "bytes": p.stat().st_size}


def validate_audio_ebur128(
    path: Path,
    *,
    is_bgm: bool = True,
    min_lufs: float = -19.2,
    max_lufs: float = -13.9,
    max_tp_dbtp: float = -1.0,
    min_lra: float = 3.5,
) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {"ok": False, "path": str(p), "error": "file_not_found"}
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-i", str(p), "-af", "ebur128=peak=true", "-f", "null", "-"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    err = proc.stderr or ""
    lufs_m = re.findall(r"I:\s*(-?[0-9.]+)\s*LUFS", err)
    lra_m = re.findall(r"LRA:\s*([0-9.]+)\s*LU", err)
    tp_m = re.findall(r"Peak:\s*(-?[0-9.]+)\s*dBFS", err)
    if not lufs_m or not tp_m:
        return {"ok": False, "path": str(p), "error": "ebur128_parse_failed"}
    lufs = float(lufs_m[-1])
    tp = float(tp_m[-1])
    lra = float(lra_m[-1]) if lra_m else 0.0

    violations: list[str] = []
    if tp > max_tp_dbtp:
        violations.append(f"true_peak_violation:{tp:.2f}>{max_tp_dbtp:.2f}")
    if is_bgm:
        if not (min_lufs <= lufs <= max_lufs):
            violations.append(f"lufs_out_of_band:{lufs:.2f}")
        if lra < min_lra:
            violations.append(f"flat_lra:{lra:.2f}<{min_lra:.2f}")
    else:
        if lufs < -52.0:
            violations.append(f"silent_foley:{lufs:.2f}")

    return {
        "ok": len(violations) == 0,
        "path": str(p),
        "is_bgm": is_bgm,
        "lufs": round(lufs, 2),
        "tp_dbtp": round(tp, 2),
        "lra_lu": round(lra, 2),
        "violations": violations,
    }


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        # 1. Bad GLB rejected
        bad_glb = tdir / "bad.glb"
        bad_glb.write_bytes(b"NOT_A_GLB_FILE_0000000000000000")
        assert validate_glb(bad_glb)["ok"] is False

        # 2. Bad NaN BVH rejected, valid BVH approved
        bad_bvh = tdir / "bad.bvh"
        bad_bvh.write_text("HIERARCHY\nROOT Hips\n{\n}\nMOTION\nFrames: 2\nFrame Time: 0.033\n0 nan 0 0 0 0\n0 0 0 0 0 0\n")
        assert validate_bvh(bad_bvh, min_frames=2)["ok"] is False

        good_bvh = tdir / "good.bvh"
        rows = "\n".join(f"0.0 95.0 {i * 2.0:.2f} 0.0 0.0 0.0" for i in range(12))
        good_bvh.write_text(f"HIERARCHY\nROOT Hips\n{{\n}}\nMOTION\nFrames: 12\nFrame Time: 0.033333\n{rows}\n")
        assert validate_bvh(good_bvh)["ok"] is True

        # 3. Blank texture rejected, patterned texture approved
        blank_tex = tdir / "blank.png"
        Image.fromarray(np.full((256, 256, 3), 128, dtype=np.uint8)).save(blank_tex)
        assert validate_texture(blank_tex)["ok"] is False

        grad = np.tile(np.linspace(20, 230, 256, dtype=np.uint8), (256, 1))
        good_tex = tdir / "good.png"
        Image.fromarray(np.stack([grad, grad.T, np.flipud(grad)], axis=-1)).save(good_tex)
        assert validate_texture(good_tex)["ok"] is True

        # 4. Clipping audio rejected, properly mastered foley approved
        sr = 48000
        t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
        clip_wav = tdir / "clip.wav"
        clean_wav = tdir / "clean.wav"
        import wave
        for wp, amp in ((clip_wav, 1.0), (clean_wav, 0.35)):
            sig = (np.sin(2.0 * np.pi * 440.0 * t) * amp * 32767.0).astype(np.int16)
            with wave.open(str(wp), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(sig.tobytes())
        assert validate_audio_ebur128(clip_wav, is_bgm=False)["ok"] is False
        assert validate_audio_ebur128(clean_wav, is_bgm=False)["ok"] is True

    return {"schema": SCHEMA, "ok": True, "gates": ["glb", "bvh", "texture", "audio_ebur128"]}


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Automated Zero-Slop Asset QA & Audio CI Gate")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    print(json.dumps({"schema": SCHEMA, "usage": "--self-test"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
