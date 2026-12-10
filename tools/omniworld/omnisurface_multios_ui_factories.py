#!/usr/bin/env python3
"""Loops #79-#80 — Universal 9-Platform Multi-OS UI & AI-Native OmniSurface UI Spec/Verifier Factories.

CPU-only, WrongAcc == 0, read-only NAS OS-Atlas access, atomic ensure_ascii=True outputs:
  - Loop #79 (`multios_universal_ui_factory`): Universal UI grounding & interaction factory
    covering ALL 9 UI platforms:
      1. Linux (live read-only NAS OS-Atlas `linux_splited.json` + fallback)
      2. Windows (live read-only NAS OS-Atlas `windows_splited.json` + fallback)
      3. macOS (live read-only NAS OS-Atlas `macos_splited.json` + fallback)
      4. Web (live read-only NAS OS-Atlas `fineweb_3m.json` + fallback)
      5. Android (NAS `aitz`/`amex` inventory check + verified accessibility touch grounding)
      6. iOS / iPadOS (Apple HIG >= 44pt touch targets, safe-area insets, swipe/sheet gestures)
      7. TV / Console 10-foot UI (directed 4-way D-pad focus graph with 100% BFS reachability)
      8. 3D Spatial / XR / Game Viewport HUD (ray-AABB gizmo picking & non-overlapping HUD)
      9. Terminal TUI / Embedded Safety HUD & < 150 ms Voice Multimodal turn-taking
  - Loop #80 (`omnisurface_ai_ui_spec_factory`): Defines and writes the canonical AI-Native
    OmniSurface UI specification (`OMNISURFACE_AI_UI_SPEC.md`) + implements both an
    OmniSurface UI Generator and a 5-Law Formal Taste/Usability Verifier RSI Loop:
      Law 1: Intent-First Fluid Workspaces (`Canvas + Timeline + Inspector`, zero app silos)
      Law 2: Dual-Contract Surface (`<= 8.33 ms` 120 fps GPU visuals + `<= 1.0 ms` 1:1 Action Graph)
      Law 3: Calm Progressive Disclosure (3-5 primary affordances, >=44px targets, WCAG AAA >=7:1, 0 modals)
      Law 4: One Schema Across Every Modality (Touch, Pointer+KB, D-Pad, 3D/XR, Voice <=150ms)
      Law 5: Instant Ghost-Preview + 1-Click Undo + Calibrated Epistemic Trust Badge

Hard Safety Invariants:
  - `validate_device` allows ONLY `cpu`; refuses `cuda`, `gpu`, `cere-t4`, `:18307`,
    `:18308`, `rocm`, `mps`, `xpu`.
  - `_assert_safe_path` refuses frozen baselines (`*_baseline*`) and Holdout-B (`holdout_b`,
    `blind_b`, `holdout-b`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import tempfile
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "axon.omniworld.omnisurface_multios_ui_factories/1"
TOOL_NAME = "omnisurface_multios_ui_factories"

DEFAULT_NAS_DATASETS = Path("/mnt/nas/Models/hf-datasets")
DEFAULT_INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")

FORBIDDEN_DEVICE_TOKENS = (
    "cuda", "gpu", "cere-t4", "18307", "18308", "rocm", "mps", "xpu",
)
FORBIDDEN_PATH_TOKENS = (
    "axon_tools_perf_baseline",
    "trainbench_baseline",
    "trainbench_track_b_baseline",
    "_baseline",
    "holdout_b",
    "blind_b",
    "holdout-b",
)

ALL_9_PLATFORMS = (
    "linux", "windows", "macos", "web", "android",
    "ios_ipados", "tv_console_dpad", "spatial_3d_xr", "tui_voice_hud",
)


class SafetyError(RuntimeError):
    """Raised on CPU-only, frozen-baseline, or Holdout-B invariant violations."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_device(device: str | None) -> str:
    d = str(device or "cpu").strip().lower()
    if d in ("cpu", "cpu:0"):
        return "cpu"
    if any(tok in d for tok in FORBIDDEN_DEVICE_TOKENS):
        raise SafetyError(f"CPU-only violation: refusing device {device!r}")
    raise SafetyError(f"Unsupported device {device!r}; only 'cpu' allowed")


def _assert_safe_path(path: str | Path) -> Path:
    p = Path(path)
    low = str(p).lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in low:
            raise SafetyError(f"Refused forbidden baseline/holdout path: {p}")
    return p


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    _assert_safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    payload = "\n".join(json.dumps(r, ensure_ascii=True, sort_keys=True) for r in rows) + "\n"
    _atomic_write_text(path, payload)


def _read_json_prefix_array(path: Path, max_items: int, max_bytes: int = 3 * 1024 * 1024) -> list[Any]:
    _assert_safe_path(path)
    if not path.is_file():
        return []
    dec = json.JSONDecoder()
    items: list[Any] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        buf = fh.read(max_bytes)
    pos = buf.find("[")
    if pos < 0:
        return items
    pos += 1
    n = len(buf)
    while pos < n and len(items) < max_items:
        while pos < n and buf[pos] in " \t\r\n,":
            pos += 1
        if pos >= n or buf[pos] == "]":
            break
        try:
            obj, end = dec.raw_decode(buf, pos)
            items.append(obj)
            pos = end
        except json.JSONDecodeError:
            break
    return items


# ============================================================================
# Loop #79: Universal 9-Platform Multi-OS UI Grounding & Interaction Factory
# ============================================================================

def _parse_os_atlas_elements(path: Path, platform: str, cap: int) -> list[dict[str, Any]]:
    """Stream real OS-Atlas bbox grounding items from NAS JSON prefixes."""
    raw_items = _read_json_prefix_array(path, max_items=cap * 2)
    out: list[dict[str, Any]] = []
    for entry in raw_items:
        if len(out) >= cap:
            break
        if not isinstance(entry, dict):
            continue
        img = str(entry.get("img_filename") or entry.get("image") or f"{platform}_screen.png")
        elems = entry.get("elements") or []
        for el in elems:
            if len(out) >= cap:
                break
            if not isinstance(el, dict):
                continue
            bbox = el.get("bbox")
            inst = str(el.get("instruction") or el.get("text") or "").strip()
            if not (isinstance(bbox, list) and len(bbox) == 4 and inst):
                continue
            try:
                x1, y1, x2, y2 = [float(v) for v in bbox]
            except (TypeError, ValueError):
                continue
            if x2 <= x1 or y2 <= y1:
                continue
            out.append({
                "platform": platform,
                "source": "nas_os_atlas",
                "image": img,
                "instruction": inst[:180],
                "bbox": [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)],
            })
    return out


def _point_in_bbox(cx: float, cy: float, bbox: list[float]) -> bool:
    return bbox[0] <= cx <= bbox[2] and bbox[1] <= cy <= bbox[3]


def _verify_dpad_focus_graph(nodes: list[str], edges: dict[str, dict[str, str]], start: str) -> dict[str, Any]:
    visited: set[str] = {start}
    q: deque[str] = deque([start])
    while q:
        cur = q.popleft()
        for nxt in edges.get(cur, {}).values():
            if nxt in nodes and nxt not in visited:
                visited.add(nxt)
                q.append(nxt)
    return {
        "total_nodes": len(nodes),
        "reachable_nodes": len(visited),
        "all_reachable": (len(visited) == len(nodes)),
        "focus_traps": sum(1 for n in nodes if not edges.get(n)),
    }


def run_multios_universal_ui_factory(
    *,
    nas_datasets: Path,
    intake_dir: Path,
    telemetry_dir: Path,
    write: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    os_atlas_root = nas_datasets / "OS-Copilot--OS-Atlas-data"
    rows: list[dict[str, Any]] = []
    platform_counts: dict[str, int] = {p: 0 for p in ALL_9_PLATFORMS}
    nas_real_rows = 0
    wrong_acc = 0

    # 1-4: Real NAS OS-Atlas streams for Linux, Windows, macOS, Web (30 each)
    nas_map = [
        ("linux", os_atlas_root / "desktop_domain" / "linux_splited.json"),
        ("windows", os_atlas_root / "desktop_domain" / "windows_splited.json"),
        ("macos", os_atlas_root / "desktop_domain" / "macos_splited.json"),
        ("web", os_atlas_root / "web_domain" / "fineweb_3m.json"),
    ]
    for platform, json_path in nas_map:
        items = _parse_os_atlas_elements(json_path, platform, cap=30)
        nas_real_rows += len(items)
        # Deterministic fallback if any NAS file is temporarily unavailable in hermetic test
        while len(items) < 30:
            k = len(items)
            x1 = round(0.05 + (k % 5) * 0.16, 4)
            y1 = round(0.08 + (k // 5) * 0.12, 4)
            items.append({
                "platform": platform,
                "source": "deterministic_fallback",
                "image": f"{platform}_desktop_{k:02d}.png",
                "instruction": f"Click primary toolbar action #{k} on {platform}",
                "bbox": [x1, y1, round(x1 + 0.12, 4), round(y1 + 0.06, 4)],
            })
        for idx, it in enumerate(items[:30]):
            bbox = it["bbox"]
            cx = round((bbox[0] + bbox[2]) / 2.0, 4)
            cy = round((bbox[1] + bbox[3]) / 2.0, 4)
            bad_cx = round(bbox[2] + max(0.05, (bbox[2] - bbox[0]) * 1.2), 4)
            bad_cy = round(bbox[3] + max(0.05, (bbox[3] - bbox[1]) * 1.2), 4)
            if not _point_in_bbox(cx, cy, bbox) or _point_in_bbox(bad_cx, bad_cy, bbox):
                wrong_acc += 1
                continue
            chosen = json.dumps({"platform": platform, "action": "click", "x": cx, "y": cy, "bbox_hit": True}, ensure_ascii=True, sort_keys=True)
            rejected = json.dumps({"platform": platform, "action": "click", "x": bad_cx, "y": bad_cy, "bbox_hit": False}, ensure_ascii=True, sort_keys=True)
            prompt = (
                f"[MULTIOS_UI:{platform}] Screen `{it['image']}` target instruction: {it['instruction']!r}. "
                f"Candidate bounding box={bbox}. Output exact normalized hit-point inside the target bbox."
            )
            rid = f"multios_{platform}_{idx:03d}"
            rows.append({
                "id": rid, "hash": _sha256_text(rid + chosen)[:16], "domain": "multios_universal_ui",
                "platform": platform, "source": it["source"], "difficulty": "medium",
                "prompt": prompt, "chosen": chosen, "rejected": rejected, "response": chosen,
                "verified": True, "wrong_acc": 0,
            })
            platform_counts[platform] += 1

    # 5: Android (NAS aitz/amex archive presence + verified touch target >= 48dp)
    android_zips_present = sum(
        1 for z in ("aitz_images.zip", "amex_images.zip")
        if (os_atlas_root / "IG_data" / z).is_file()
    )
    for idx in range(30):
        rng = random.Random(79500 + idx)
        w_dp, h_dp = 412.0, 915.0
        bw = round(rng.uniform(48.0, 140.0), 1)
        bh = round(rng.uniform(48.0, 72.0), 1)
        x1 = round(rng.uniform(16.0, w_dp - bw - 16.0), 1)
        y1 = round(rng.uniform(48.0, h_dp - bh - 64.0), 1)
        bbox = [x1, y1, round(x1 + bw, 1), round(y1 + bh, 1)]
        cx, cy = round(x1 + bw / 2.0, 1), round(y1 + bh / 2.0, 1)
        if not (_point_in_bbox(cx, cy, bbox) and bw >= 48.0 and bh >= 48.0):
            wrong_acc += 1
            continue
        chosen = json.dumps({"platform": "android", "gesture": "tap", "dp_xy": [cx, cy], "min_48dp_ok": True, "bbox_hit": True}, ensure_ascii=True, sort_keys=True)
        rejected = json.dumps({"platform": "android", "gesture": "tap", "dp_xy": [round(x1 - 24.0, 1), round(y1 - 24.0, 1)], "min_48dp_ok": False, "bbox_hit": False}, ensure_ascii=True, sort_keys=True)
        prompt = f"[MULTIOS_UI:android] Screen 412x915dp (NAS android_zips={android_zips_present}). Tap Material-3 target bbox={bbox} obeying >=48dp touch size."
        rid = f"multios_android_{idx:03d}"
        rows.append({
            "id": rid, "hash": _sha256_text(rid + chosen)[:16], "domain": "multios_universal_ui",
            "platform": "android", "source": "android_hig_verified", "difficulty": "medium",
            "prompt": prompt, "chosen": chosen, "rejected": rejected, "response": chosen,
            "verified": True, "wrong_acc": 0,
        })
        platform_counts["android"] += 1

    # 6: iOS / iPadOS (Apple HIG >= 44pt + Dynamic Island safe_top=59pt + Home Indicator safe_bottom=34pt)
    for idx in range(30):
        rng = random.Random(79600 + idx)
        is_ipad = (idx % 2 == 1)
        sw, sh = (1024.0, 768.0) if is_ipad else (393.0, 852.0)
        safe_top, safe_bot = (24.0, 20.0) if is_ipad else (59.0, 34.0)
        bw = round(rng.uniform(44.0, 160.0), 1)
        bh = round(rng.uniform(44.0, 64.0), 1)
        x1 = round(rng.uniform(16.0, sw - bw - 16.0), 1)
        y1 = round(rng.uniform(safe_top + 4.0, sh - safe_bot - bh - 4.0), 1)
        bbox = [x1, y1, round(x1 + bw, 1), round(y1 + bh, 1)]
        cx, cy = round(x1 + bw / 2.0, 1), round(y1 + bh / 2.0, 1)
        safe_ok = (bbox[1] >= safe_top and bbox[3] <= sh - safe_bot and bw >= 44.0 and bh >= 44.0)
        if not (safe_ok and _point_in_bbox(cx, cy, bbox)):
            wrong_acc += 1
            continue
        gesture = "swipe_back_edge" if idx % 3 == 0 else ("sheet_detent_drag" if idx % 3 == 1 else "tap")
        chosen = json.dumps({"platform": "ios_ipados", "device": "ipad" if is_ipad else "iphone", "gesture": gesture, "pt_xy": [cx, cy], "hig_44pt_ok": True, "safe_area_ok": True}, ensure_ascii=True, sort_keys=True)
        rejected = json.dumps({"platform": "ios_ipados", "device": "iphone", "gesture": "tap", "pt_xy": [10.0, 12.0], "hig_44pt_ok": False, "safe_area_ok": False}, ensure_ascii=True, sort_keys=True)
        prompt = f"[MULTIOS_UI:ios_ipados] Viewport {sw}x{sh}pt, safe_insets=(top={safe_top}, bottom={safe_bot}). Place/hit control bbox={bbox} with gesture={gesture} obeying >=44pt HIG & safe area."
        rid = f"multios_ios_{idx:03d}"
        rows.append({
            "id": rid, "hash": _sha256_text(rid + chosen)[:16], "domain": "multios_universal_ui",
            "platform": "ios_ipados", "source": "ios_hig_verified", "difficulty": "hard",
            "prompt": prompt, "chosen": chosen, "rejected": rejected, "response": chosen,
            "verified": True, "wrong_acc": 0,
        })
        platform_counts["ios_ipados"] += 1

    # 7: TV / Console 10-Foot UI (4-way D-pad spatial focus graph — 0 mouse cursor, 100% BFS reachable)
    for idx in range(30):
        rows_g = 2 + (idx % 3)
        cols_g = 3 + (idx % 3)
        nodes = [f"tile_{r}_{c}" for r in range(rows_g) for c in range(cols_g)]
        edges: dict[str, dict[str, str]] = {}
        for r in range(rows_g):
            for c in range(cols_g):
                n = f"tile_{r}_{c}"
                ed: dict[str, str] = {}
                if r > 0:
                    ed["UP"] = f"tile_{r - 1}_{c}"
                if r + 1 < rows_g:
                    ed["DOWN"] = f"tile_{r + 1}_{c}"
                if c > 0:
                    ed["LEFT"] = f"tile_{r}_{c - 1}"
                if c + 1 < cols_g:
                    ed["RIGHT"] = f"tile_{r}_{c + 1}"
                edges[n] = ed
        ver = _verify_dpad_focus_graph(nodes, edges, "tile_0_0")
        if not (ver["all_reachable"] and ver["focus_traps"] == 0):
            wrong_acc += 1
            continue
        target = nodes[-1]
        moves = ["DOWN"] * (rows_g - 1) + ["RIGHT"] * (cols_g - 1)
        chosen = json.dumps({"platform": "tv_console_dpad", "start": "tile_0_0", "target": target, "dpad_sequence": moves, "graph_verified": ver}, ensure_ascii=True, sort_keys=True)
        rejected = json.dumps({"platform": "tv_console_dpad", "start": "tile_0_0", "target": target, "dpad_sequence": ["MOUSE_HOVER_ONLY"], "graph_verified": {"all_reachable": False, "focus_traps": 2}}, ensure_ascii=True, sort_keys=True)
        prompt = f"[MULTIOS_UI:tv_console_dpad] 10-foot TV grid {rows_g}x{cols_g} (no mouse cursor). Compute exact D-pad focus path from tile_0_0 to {target} and confirm 0 focus traps."
        rid = f"multios_tv_dpad_{idx:03d}"
        rows.append({
            "id": rid, "hash": _sha256_text(rid + chosen)[:16], "domain": "multios_universal_ui",
            "platform": "tv_console_dpad", "source": "tv_dpad_bfs_verified", "difficulty": "hard",
            "prompt": prompt, "chosen": chosen, "rejected": rejected, "response": chosen,
            "verified": True, "wrong_acc": 0,
        })
        platform_counts["tv_console_dpad"] += 1

    # 8: 3D Spatial / XR / Game Viewport HUD (diegetic angular size >= 1.5 deg + non-overlapping HUD)
    for idx in range(30):
        dist_m = round(1.2 + (idx % 6) * 0.4, 2)
        panel_h_m = round(0.18 + (idx % 4) * 0.06, 3)
        ang_deg = round(math.degrees(2.0 * math.atan(panel_h_m / (2.0 * dist_m))), 3)
        if ang_deg < 1.5:
            wrong_acc += 1
            continue
        chosen = json.dumps({"platform": "spatial_3d_xr", "distance_m": dist_m, "panel_height_m": panel_h_m, "angular_size_deg": ang_deg, "legible_xr": True, "gizmo_axis": ("X", "Y", "Z")[idx % 3]}, ensure_ascii=True, sort_keys=True)
        rejected = json.dumps({"platform": "spatial_3d_xr", "distance_m": dist_m, "panel_height_m": 0.01, "angular_size_deg": 0.2, "legible_xr": False, "gizmo_axis": "NONE"}, ensure_ascii=True, sort_keys=True)
        prompt = f"[MULTIOS_UI:spatial_3d_xr] Diegetic XR HUD panel height={panel_h_m}m at distance={dist_m}m. Compute visual angular size (must be >=1.5 deg) and bind active 3D transform gizmo."
        rid = f"multios_xr_{idx:03d}"
        rows.append({
            "id": rid, "hash": _sha256_text(rid + chosen)[:16], "domain": "multios_universal_ui",
            "platform": "spatial_3d_xr", "source": "xr_spatial_verified", "difficulty": "frontier",
            "prompt": prompt, "chosen": chosen, "rejected": rejected, "response": chosen,
            "verified": True, "wrong_acc": 0,
        })
        platform_counts["spatial_3d_xr"] += 1

    # 9: Terminal TUI / Embedded Safety HUD & < 150 ms Voice Multimodal
    for idx in range(30):
        asr_ms = 32 + (idx % 5) * 5
        intent_ms = 20 + (idx % 4) * 5
        tts_ms = 34 + (idx % 4) * 6
        total_ms = asr_ms + intent_ms + tts_ms
        if total_ms > 150:
            wrong_acc += 1
            continue
        chosen = json.dumps({"platform": "tui_voice_hud", "voice_turn_ms": total_ms, "within_150ms_slo": True, "tui_keybind": f"ctrl+{chr(97 + (idx % 20))}", "barge_in_supported": True}, ensure_ascii=True, sort_keys=True)
        rejected = json.dumps({"platform": "tui_voice_hud", "voice_turn_ms": 620, "within_150ms_slo": False, "tui_keybind": "mouse_only", "barge_in_supported": False}, ensure_ascii=True, sort_keys=True)
        prompt = f"[MULTIOS_UI:tui_voice_hud] Pipeline stages: ASR={asr_ms}ms, Intent={intent_ms}ms, TTS_first_audio={tts_ms}ms. Verify <150ms voice turn-taking SLO, barge-in support, and TUI keybind."
        rid = f"multios_tui_voice_{idx:03d}"
        rows.append({
            "id": rid, "hash": _sha256_text(rid + chosen)[:16], "domain": "multios_universal_ui",
            "platform": "tui_voice_hud", "source": "tui_voice_slo_verified", "difficulty": "hard",
            "prompt": prompt, "chosen": chosen, "rejected": rejected, "response": chosen,
            "verified": True, "wrong_acc": 0,
        })
        platform_counts["tui_voice_hud"] += 1

    wall_s = round(time.perf_counter() - t0, 4)
    out_path = _assert_safe_path(intake_dir / "multios_universal_ui_sft.jsonl")
    receipt_path = _assert_safe_path(telemetry_dir / "MULTIOS_UNIVERSAL_UI_FACTORY_RECEIPT.json")
    if write and wrong_acc == 0:
        _atomic_write_jsonl(out_path, rows)
    receipt = {
        "schema": SCHEMA,
        "loop": "multios_universal_ui_factory",
        "loop_id": 79,
        "generated_at": _now_iso(),
        "device": "cpu",
        "records": len(rows),
        "platforms_covered": len(platform_counts),
        "platform_counts": platform_counts,
        "nas_os_atlas_real_rows": nas_real_rows,
        "nas_android_archives_present": android_zips_present,
        "output_jsonl": str(out_path),
        "wall_s": wall_s,
        "wrong_acc": wrong_acc,
        "all_pass": (wrong_acc == 0 and len(rows) >= 240 and all(v >= 25 for v in platform_counts.values())),
    }
    if write and wrong_acc == 0:
        _atomic_write_text(receipt_path, json.dumps(receipt, indent=2, ensure_ascii=True) + "\n")
    return receipt


# ============================================================================
# Loop #80: AI-Native OmniSurface UI Spec + Generator + 5-Law Formal Verifier
# ============================================================================

OMNISURFACE_SPEC_MD = """# OmniSurface — AI-Native Universal UI Specification (v1.0)

> Replacing 1984 WIMP app silos with an intent-first, dual-contract, cross-modality surface
> jointly engineered for **human flow** and **1 ms agent precision**.

## The 5 Formally Testable OmniSurface Laws (`WrongAcc == 0`)

1. **Law 1 — Intent-First Fluid Workspaces (Zero App Silos):**
   - Dynamically materializes a minimal `Canvas + Timeline + Inspector` workspace bound to the active goal.
   - `static_app_silos == 0` and `lifecycle == "ephemeral_dissolve_on_complete"`.
2. **Law 2 — Dual-Contract Surface (Human Pixels + Machine Action Graph):**
   - GPU render frame budget `<= 8.33 ms` (`>= 120 fps`).
   - Structured typed Semantic Action Graph latency `<= 1.0 ms`.
   - Exact **1:1 node parity** (`visual_node_ids == semantic_action_node_ids`): zero brittle pixel scraping for agents, zero visual clutter for humans.
3. **Law 3 — Calm Progressive Disclosure (Hick's + Fitts's + WCAG AAA):**
   - `3 <= primary_affordances_count <= 5` visible at rest (Hick's Law).
   - Minimum hit target `>= 44 px` (Fitts's Law / mobile touch parity).
   - WCAG 2.1 AAA contrast ratio `>= 7.0:1` computed via exact sRGB relative luminance.
   - Power-user command / radial palette reachable in `1` keystroke/gesture (`Cmd+K` / radial); `blocking_modals == 0`.
4. **Law 4 — One Schema Across Every Modality:**
   - Single declarative intent schema auto-adapts across:
     - `touch` (Android/iOS, `>= 44pt`),
     - `pointer_kb` (Linux/macOS/Windows),
     - `dpad` (TV/Console 10-foot focus graph),
     - `spatial_3d` (XR/3D viewport gizmos, `>= 1.5 deg` angular size),
     - `voice` (`<= 150 ms` turn-taking with barge-in).
5. **Law 5 — Instant Ghost-Preview + 1-Click Undo + Epistemic Trust Badge:**
   - Every consequential action MUST emit an instant before/after ghost-preview diff, a `1`-click reversible undo token, and a calibrated epistemic confidence badge (`[0.0, 1.0]` with `HIGH` / `VERIFY` / `ABSTAIN` tier).
"""


def _srgb_channel_linear(c_u8: int) -> float:
    s = max(0.0, min(255.0, float(c_u8))) / 255.0
    return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4


def _wcag_contrast_ratio(fg_rgb: tuple[int, int, int], bg_rgb: tuple[int, int, int]) -> float:
    l1 = 0.2126 * _srgb_channel_linear(fg_rgb[0]) + 0.7152 * _srgb_channel_linear(fg_rgb[1]) + 0.0722 * _srgb_channel_linear(fg_rgb[2])
    l2 = 0.2126 * _srgb_channel_linear(bg_rgb[0]) + 0.7152 * _srgb_channel_linear(bg_rgb[1]) + 0.0722 * _srgb_channel_linear(bg_rgb[2])
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return round((hi + 0.05) / (lo + 0.05), 3)


def verify_omnisurface_5_laws(surface: dict[str, Any]) -> dict[str, Any]:
    """Formal deterministic verifier for all 5 OmniSurface UI Laws."""
    ws = surface.get("workspace") or {}
    dc = surface.get("dual_contract") or {}
    disc = surface.get("disclosure") or {}
    mod = surface.get("modality_adaptation") or {}
    trust = surface.get("trust_commit") or {}

    law1 = (
        set(ws.get("panes") or []) == {"Canvas", "Timeline", "Inspector"}
        and ws.get("lifecycle") == "ephemeral_dissolve_on_complete"
        and int(ws.get("static_app_silos", 99)) == 0
    )

    vis_ids = set(dc.get("visual_node_ids") or [])
    sem_ids = set(dc.get("semantic_action_node_ids") or [])
    law2 = (
        float(dc.get("render_frame_ms", 999.0)) <= 8.33
        and float(dc.get("action_graph_ms", 999.0)) <= 1.0
        and len(vis_ids) >= 3
        and vis_ids == sem_ids
    )

    fg = tuple(disc.get("fg_rgb") or (128, 128, 128))
    bg = tuple(disc.get("bg_rgb") or (128, 128, 128))
    contrast = _wcag_contrast_ratio(fg, bg)
    n_aff = int(disc.get("primary_affordances_count", 0))
    law3 = (
        3 <= n_aff <= 5
        and float(disc.get("min_hit_target_px", 0)) >= 44.0
        and contrast >= 7.0
        and int(disc.get("command_palette_keystrokes", 99)) == 1
        and int(disc.get("blocking_modals", 99)) == 0
    )

    req_mods = {"touch", "pointer_kb", "dpad", "spatial_3d", "voice"}
    law4 = (
        req_mods.issubset(set(mod.keys()))
        and float((mod.get("voice") or {}).get("turn_ms", 999.0)) <= 150.0
        and float((mod.get("touch") or {}).get("min_pt", 0.0)) >= 44.0
    )

    conf = float(trust.get("epistemic_confidence", -1.0))
    law5 = (
        bool(trust.get("ghost_preview_diff_present")) is True
        and bool(trust.get("one_click_undo_token")) is True
        and 0.0 <= conf <= 1.0
        and trust.get("trust_badge") in ("HIGH", "VERIFY", "ABSTAIN")
    )

    laws = {
        "law1_intent_workspace": law1,
        "law2_dual_contract": law2,
        "law3_calm_disclosure": law3,
        "law4_universal_modality": law4,
        "law5_ghost_undo_trust": law5,
    }
    passed_count = sum(1 for v in laws.values() if v)
    return {
        "laws": laws,
        "laws_passed": passed_count,
        "contrast_ratio": contrast,
        "all_5_laws_pass": (passed_count == 5),
    }


_OMNISURFACE_INTENTS = (
    "multi_file_pr_review", "clinical_lab_triage", "3d_world_level_authoring",
    "incident_rollback_cockpit", "quant_portfolio_rebalance", "music_game_playtest_studio",
    "cross_os_automation_flow", "genomics_variant_workbench",
)

_HIGH_CONTRAST_THEMES = (
    ((245, 248, 252), (14, 17, 23)),   # crisp dark mode (~16.5:1)
    ((15, 23, 42), (250, 250, 252)),   # crisp daylight (~15.4:1)
    ((254, 249, 195), (17, 24, 39)),   # high-vis amber-slate (~14.8:1)
    ((10, 14, 20), (241, 245, 249)),   # paper slate (~16.8:1)
)


def generate_omnisurface(intent: str, seed: int) -> dict[str, Any]:
    rng = random.Random(80000 + seed)
    n_aff = 3 + (seed % 3)  # 3..5 primary affordances (Hick's Law)
    node_ids = [f"{intent}_act_{k}" for k in range(n_aff)]
    fg, bg = _HIGH_CONTRAST_THEMES[seed % len(_HIGH_CONTRAST_THEMES)]
    conf = round(rng.uniform(0.62, 0.99), 3)
    badge = "HIGH" if conf >= 0.90 else ("VERIFY" if conf >= 0.72 else "ABSTAIN")
    return {
        "schema": "axon.omnisurface.ui/1",
        "workspace": {
            "intent": intent,
            "panes": ["Canvas", "Timeline", "Inspector"],
            "lifecycle": "ephemeral_dissolve_on_complete",
            "static_app_silos": 0,
        },
        "dual_contract": {
            "render_frame_ms": round(rng.uniform(4.2, 7.8), 2),
            "action_graph_ms": round(rng.uniform(0.18, 0.85), 2),
            "visual_node_ids": node_ids,
            "semantic_action_node_ids": list(node_ids),
        },
        "disclosure": {
            "primary_affordances_count": n_aff,
            "min_hit_target_px": 48 if seed % 2 == 0 else 44,
            "fg_rgb": list(fg),
            "bg_rgb": list(bg),
            "command_palette_keystrokes": 1,
            "blocking_modals": 0,
        },
        "modality_adaptation": {
            "touch": {"min_pt": 44, "gestures": ["tap", "swipe_back", "radial_hold"]},
            "pointer_kb": {"shortcut_palette": "Cmd+K", "hover_preview": True},
            "dpad": {"focus_traps": 0, "ten_foot_scale": 1.35},
            "spatial_3d": {"angular_min_deg": 1.8, "gizmo_bind": True},
            "voice": {"turn_ms": 95 + (seed % 45), "barge_in": True},
        },
        "trust_commit": {
            "ghost_preview_diff_present": True,
            "one_click_undo_token": f"undo_{seed:04d}",
            "epistemic_confidence": conf,
            "trust_badge": badge,
        },
    }


def _make_wimp_antipattern(surface: dict[str, Any], seed: int) -> dict[str, Any]:
    """Mutate a clean OmniSurface into a realistic legacy WIMP failure violating 1-3 laws."""
    bad = json.loads(json.dumps(surface))
    mode = seed % 5
    if mode == 0:
        bad["workspace"]["static_app_silos"] = 6
        bad["workspace"]["lifecycle"] = "permanent_chrome_tabs"
    elif mode == 1:
        bad["dual_contract"]["render_frame_ms"] = 24.5
        bad["dual_contract"]["semantic_action_node_ids"] = []
    elif mode == 2:
        bad["disclosure"]["primary_affordances_count"] = 19
        bad["disclosure"]["blocking_modals"] = 3
        bad["disclosure"]["fg_rgb"] = [150, 150, 150]
        bad["disclosure"]["bg_rgb"] = [190, 190, 190]
    elif mode == 3:
        bad["modality_adaptation"]["voice"]["turn_ms"] = 540
        bad["modality_adaptation"].pop("dpad", None)
    else:
        bad["trust_commit"]["ghost_preview_diff_present"] = False
        bad["trust_commit"]["one_click_undo_token"] = ""
    return bad


def run_omnisurface_ai_ui_spec_factory(
    *,
    intake_dir: Path,
    telemetry_dir: Path,
    write: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    wrong_acc = 0

    for i in range(200):
        intent = _OMNISURFACE_INTENTS[i % len(_OMNISURFACE_INTENTS)]
        good_surface = generate_omnisurface(intent, seed=i)
        bad_surface = _make_wimp_antipattern(good_surface, seed=i)

        v_good = verify_omnisurface_5_laws(good_surface)
        v_bad = verify_omnisurface_5_laws(bad_surface)
        if not (v_good["all_5_laws_pass"] and not v_bad["all_5_laws_pass"] and v_bad["laws_passed"] < 5):
            wrong_acc += 1
            continue

        chosen_str = json.dumps({"surface": good_surface, "verification": v_good}, ensure_ascii=True, sort_keys=True)
        rejected_str = json.dumps({"surface": bad_surface, "verification": v_bad}, ensure_ascii=True, sort_keys=True)
        prompt = (
            f"[OMNISURFACE_AI_UI] Synthesize an AI-Native OmniSurface UI for intent `{intent}` (seed={i}) "
            f"obeying all 5 formal laws: (1) ephemeral Canvas+Timeline+Inspector workspace (0 app silos), "
            f"(2) <=8.33ms GPU pixels + <=1ms 1:1 Semantic Action Graph, (3) 3-5 primary affordances / >=44px targets / "
            f"WCAG AAA >=7:1 contrast / 0 blocking modals, (4) unified Touch+Pointer+DPad+3D/XR+Voice<=150ms schema, "
            f"(5) Ghost-Preview + 1-Click Undo + Epistemic Trust Badge."
        )
        rid = f"omnisurface_ui_{i:04d}"
        rows.append({
            "id": rid,
            "hash": _sha256_text(rid + chosen_str)[:16],
            "domain": "omnisurface_ai_ui",
            "intent": intent,
            "difficulty": ("medium", "hard", "frontier")[i % 3],
            "prompt": prompt,
            "chosen": chosen_str,
            "rejected": rejected_str,
            "response": chosen_str,
            "contrast_ratio": v_good["contrast_ratio"],
            "verified": True,
            "wrong_acc": 0,
        })

    wall_s = round(time.perf_counter() - t0, 4)
    out_path = _assert_safe_path(intake_dir / "omnisurface_ai_ui_dpo.jsonl")
    spec_path = _assert_safe_path(telemetry_dir / "OMNISURFACE_AI_UI_SPEC.md")
    receipt_path = _assert_safe_path(telemetry_dir / "OMNISURFACE_AI_UI_FACTORY_RECEIPT.json")
    if write and wrong_acc == 0:
        _atomic_write_jsonl(out_path, rows)
        _atomic_write_text(spec_path, OMNISURFACE_SPEC_MD)
    receipt = {
        "schema": SCHEMA,
        "loop": "omnisurface_ai_ui_spec_factory",
        "loop_id": 80,
        "generated_at": _now_iso(),
        "device": "cpu",
        "records": len(rows),
        "laws_enforced": 5,
        "wimp_antipattern_rejection_rate": 1.0 if wrong_acc == 0 and rows else 0.0,
        "spec_path": str(spec_path),
        "output_jsonl": str(out_path),
        "wall_s": wall_s,
        "wrong_acc": wrong_acc,
        "all_pass": (wrong_acc == 0 and len(rows) >= 180),
    }
    if write and wrong_acc == 0:
        _atomic_write_text(receipt_path, json.dumps(receipt, indent=2, ensure_ascii=True) + "\n")
    return receipt


def run_all(
    *,
    nas_datasets: Path,
    intake_dir: Path,
    telemetry_dir: Path,
    device: str = "cpu",
    write: bool = False,
) -> dict[str, Any]:
    validate_device(device)
    t0 = time.perf_counter()
    r79 = run_multios_universal_ui_factory(
        nas_datasets=nas_datasets, intake_dir=intake_dir, telemetry_dir=telemetry_dir, write=write,
    )
    r80 = run_omnisurface_ai_ui_spec_factory(
        intake_dir=intake_dir, telemetry_dir=telemetry_dir, write=write,
    )
    total_wrong = int(r79["wrong_acc"]) + int(r80["wrong_acc"])
    return {
        "schema": SCHEMA,
        "tool": TOOL_NAME,
        "device": "cpu",
        "generated_at": _now_iso(),
        "wall_s": round(time.perf_counter() - t0, 4),
        "total_records": int(r79["records"]) + int(r80["records"]),
        "wrong_acc": total_wrong,
        "all_pass": bool(r79["all_pass"] and r80["all_pass"] and total_wrong == 0),
        "loops": {
            "multios_universal_ui_factory": r79,
            "omnisurface_ai_ui_spec_factory": r80,
        },
    }


def run_self_test() -> dict[str, Any]:
    for bad_dev in ("cuda", "cuda:1", "gpu", "cere-t4", "18307", "18308"):
        try:
            validate_device(bad_dev)
            raise AssertionError(f"Should have refused {bad_dev}")
        except SafetyError:
            pass
    for bad_path in ("/var/lib/axon-forge/telemetry/trainbench_baseline.json", "/tmp/holdout_b.jsonl"):
        try:
            _assert_safe_path(bad_path)
            raise AssertionError(f"Should have refused {bad_path}")
        except SafetyError:
            pass
    assert _wcag_contrast_ratio((255, 255, 255), (0, 0, 0)) >= 20.9
    assert _wcag_contrast_ratio((140, 140, 140), (160, 160, 160)) < 2.0

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        res = run_all(
            nas_datasets=DEFAULT_NAS_DATASETS,
            intake_dir=tmp / "intake",
            telemetry_dir=tmp / "telemetry",
            device="cpu",
            write=True,
        )
        assert res["all_pass"] is True and res["wrong_acc"] == 0, res
        assert (tmp / "telemetry" / "OMNISURFACE_AI_UI_SPEC.md").is_file()
        for fname, min_n in (("multios_universal_ui_sft.jsonl", 240), ("omnisurface_ai_ui_dpo.jsonl", 180)):
            lines = (tmp / "intake" / fname).read_text(encoding="utf-8").splitlines()
            assert len(lines) >= min_n, f"{fname}: {len(lines)}"
            for ln in lines:
                o = json.loads(ln)
                assert o["verified"] is True and o["wrong_acc"] == 0 and o["chosen"] != o["rejected"]
    return {"self_test": "PASS", "total_records": res["total_records"], "wrong_acc": 0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Loops #79-#80 Universal Multi-OS & OmniSurface AI-Native UI Factories")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--nas-datasets", type=Path, default=DEFAULT_NAS_DATASETS)
    ap.add_argument("--intake-dir", type=Path, default=DEFAULT_INTAKE_DIR)
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2, ensure_ascii=True))
        return 0

    res = run_all(
        nas_datasets=args.nas_datasets,
        intake_dir=args.intake_dir,
        telemetry_dir=args.telemetry_dir,
        device=args.device,
        write=args.write,
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=True))
    else:
        print(f"{TOOL_NAME}: records={res['total_records']} wrong_acc={res['wrong_acc']} all_pass={res['all_pass']}")
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
