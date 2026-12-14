#!/usr/bin/env python3
"""CereWorld 1000x Gauntlet Orchestrator — Fanned-Out Persistent MiCode Builder/Blind-Critic Loops.

Emulates the Matt Shumer "Claude of Duty" Gauntlet Loop across 6 isolated CereWorld
subcomponent lanes running in parallel:
  - lane_01_lighting_horizons   (Atmospheric fog, contact shadows, sculpted horizons, lighting mood)
  - lane_02_neon_harbor         (Cyberpunk 2077 megacity canyon, wet reflections, neon signage, traffic)
  - lane_03_zen_sanctuary       (Ghost of Tsushima / Ghibli misty mountains, petals, koi reflections)
  - lane_04_sunset_speedway     (Gran Turismo 7 / Forza clearcoat GT car framing, kerbs, drift & speedo)
  - lane_05_combat_kinesthetics (Zelda BotW / Dark Souls / Smash hitstop, slash trails, sparks, stagger)
  - lane_06_hud_taste_arena     (Genre-native minimal AAA HUDs, zero modal occlusion, clean diegetic UX)

Each lane runs TWO separate persistent `micode` sessions:
  1. Builder `micode` session  — edits ONLY its lane module (`staging/<lane>.js`), plays the live
     preview in headless Chrome via `cereworld_gauntlet_vision_tool.py play`, and iterates.
  2. Blind Critic `micode` session — fresh context window with ZERO builder code/reasoning; runs
     `cereworld_gauntlet_vision_tool.py blind-judge` comparing live captures double-blind against
     real curated NAS AAA gameplay frames, and loops until ours beats AAA!

Every verified improvement (0 console errors, 0% blocky, higher double-blind score) is atomically
promoted into `tools/omniworld/gauntlet_modules/<lane>.js`, going LIVE instantly on
`http://127.0.0.1:18496/v1/media/omni-viewer` with zero router restart.

Safety: Strictly CPU / GPU-0 (:18496, :18501, :18601-18606). NEVER touches GPU 1 (:18307/:18308/
cere-t4.service), Holdout-B, or frozen baselines.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.server
import json
import os
import re
import shutil
import socketserver
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402
from cereworld_gauntlet_vision_tool import (  # noqa: E402
    double_blind_judge,
    play_and_capture_world,
    resolve_aaa_refs_for_lane,
)

SCHEMA = "cereworld.gauntlet_orchestrator.v1"
REPO_ROOT = Path("/home/cklaus/projects/axon")
OMNI_DIR = REPO_ROOT / "tools" / "omniworld"
LIVE_MODULES_DIR = OMNI_DIR / "gauntlet_modules"
GAUNTLET_STATE_DIR = Path("/var/lib/axon-forge/gauntlet")
LEDGER_PATH = GAUNTLET_STATE_DIR / "live_ship_ledger.jsonl"
STATUS_MD_PATH = GAUNTLET_STATE_DIR / "GAUNTLET_LIVE_STATUS.md"
VISION_TOOL = OMNI_DIR / "cereworld_gauntlet_vision_tool.py"
MICODE_BIN = Path("/usr/local/bin/micode")
ROUTER_BASE = "http://127.0.0.1:18496"

LANES: dict[str, dict[str, Any]] = {
    "lane_01_lighting_horizons": {
        "world": "aethergate_frontier",
        "port": 18601,
        "aaa_bar": "Zelda: Breath of the Wild / Ghost of Tsushima / Cyberpunk 2077",
        "mission": (
            "Wave 3 visual craft targets for aethergate_frontier. "
            "Keep 0% blocky, 0 console errors, exposure ~1.00-1.06 (for >=9.0 360 squint readability), and NO uncached GLB fetches. "
            "Upgrade the sky dome to a vivid Zelda BotW cerulean-blue zenith (0x246ec0) fading to luminous pale-gold horizon (0xecd9b2) "
            "with soft drifting cumulus cloud wisps on the sky shader. "
            "Add subtle atmospheric aerial perspective over the castle keep, "
            "and rich stone cobblestone normal/specular contrast."
        ),
    },
    "lane_02_neon_harbor": {
        "world": "neon_harbor",
        "port": 18602,
        "aaa_bar": "Cyberpunk 2077 (Night City)",
        "mission": (
            "Wave 3 visual craft targets for neon_harbor. "
            "Keep 0% blocky, 0 console errors, and InstancedMesh batching (DO NOT clone 50 extra megatower GLBs!). "
            "CRITICAL VISUAL FIX: eliminate the bright dark-red/crimson floor cast by overriding reddish ground materials "
            "and reddish/orange ground point lights to deep Night City rain-slicked charcoal-slate asphalt (0x0c141d) "
            "with cool cyan (0x38bdf8) and violet (0x818cf8) wet puddle reflections. "
            "Upgrade gauntlet_sky_cyber_ring texture from blocky colored rectangles to high-density crisp Night City "
            "skyscraper silhouettes with fine micro-window grids and base horizon mist fade. "
            "Lift street/building illumination (Kuro Ramen warm amber, Cyber Clinic cool cyan) "
            "so mean luminance reaches ~55-68 (matching Cyberpunk 2077 ref ~70)."
        ),
    },
    "lane_03_zen_sanctuary": {
        "world": "zen_sanctuary",
        "port": 18603,
        "aaa_bar": "Ghost of Tsushima / Studio Ghibli",
        "mission": (
            "Wave 3 visual craft targets for zen_sanctuary. "
            "Keep 0% blocky, 0 console errors, and Ghost of Tsushima sunlit atmosphere. "
            "CRITICAL VISUAL FIX: find and tint the bright white circular koi-pond concrete rim "
            "(any light-colored ring/torus/cylinder border around the koi pond near x=-14, z=-4, y<1.5) "
            "to mossy weathered dark Kyoto basalt stone (0x3a4239, roughness 0.92). "
            "Tune exposure from 0.95 to ~0.78-0.84 for richer golden-hour shadow contrast "
            "and deeper emerald-gold hill tones closer to the Ghost of Tsushima ref luminance (~60-85), "
            "while preserving luminous blue-gold sky and drifting sakura petals."
        ),
    },
    "lane_04_sunset_speedway": {
        "world": "sunset_speedway",
        "port": 18604,
        "aaa_bar": "Gran Turismo 7 / Forza Horizon 5",
        "mission": (
            "Wave 3 visual craft targets for sunset_speedway. "
            "Keep 0% blocky, 0 console errors, and InstancedMesh curbs/dashes "
            "(with material color 0xffffff so red/white FIA kerbs stay crisp!). "
            "CRITICAL VISUAL FIXES: (1) recolor/blend the abrupt flat light-grey rectangular pit-apron strip "
            "in front of the hero car into matching dark textured racing tarmac (0x16181e, roughness 0.58) "
            "so there is no hard grey cutout seam; (2) dim/hide the harsh bright vertical yellow beacon beam "
            "in the center background; (3) upgrade the sunset sky dome from pitch-black zenith (0x060218) "
            "to a realistic Gran Turismo 7 golden-amber to twilight-indigo California sunset gradient "
            "(0x1c2848 zenith -> 0x9a4a38 mid -> 0xf2a65a horizon)."
        ),
    },
    "lane_05_combat_kinesthetics": {
        "world": "sunken_catacombs",
        "port": 18605,
        "aaa_bar": "Dark Souls / Elden Ring / Super Smash Bros. Ultimate",
        "mission": (
            "Wave 3 visual craft targets for sunken_catacombs. "
            "Keep 0% blocky, 0 console errors, and exposure >= 0.70 "
            "(so back_180 crushed_black_pct < 16% and 360 squint >= 9.0/10!). "
            "CRITICAL VISUAL FIX: replace the bright cyan swimming-pool-like tiled floor look "
            "by tinting/desaturating the floor/terrain material to dark weathered gothic crypt flagstones "
            "(charcoal-slate 0x2a3036, roughness 0.78, bump/cracked stone procedural detail) "
            "illuminated by warm amber torchlight pools from the iron braziers "
            "against cold moonlit blue-teal cathedral shadows (Elden Ring / Dark Souls bar). "
            "Preserve hitstop, camera micro-shake, and HDR spark hooks."
        ),
    },
    "lane_06_hud_taste_arena": {
        "world": "taste_arena",
        "port": 18606,
        "aaa_bar": "Ghost of Tsushima / Zelda BotW / Gran Turismo 7 Minimal Diegetic HUD",
        "mission": (
            "Wave 3 visual craft targets for taste_arena. "
            "Keep 0% blocky, 0 console errors, and <= 4.5% DOM UI occlusion. "
            "CRITICAL VISUAL FIXES: (1) eliminate the overlapping duplicate bottom pill "
            "(do NOT create a second .gauntlet-taste-toggle-pill if #taToggleBtn exists "
            "— cleanly restyle #taToggleBtn as the single sleek obsidian-gold pill and remove any duplicate); "
            "(2) upgrade the flat grey circular showcase platform on taste_arena with a rich procedural "
            "dark obsidian-marble & brushed-gold radial architectural inlay CanvasTexture + bump/roughness map, "
            "dramatic museum rim spotlights, and warm twilight studio backdrop."
        ),
    },
}

_SHIP_LOCK = threading.Lock()


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _check_js_syntax(js_path: Path) -> tuple[bool, str]:
    """Validate candidate JS module syntax inside `(function(G){ ... })` via node --check."""
    code = js_path.read_text(encoding="utf-8", errors="replace")
    wrapped = f"(function(G){{\n{code}\n}})(window.__cereGauntlet);\n"
    p = subprocess.run(["node", "--input-type=module", "--check"], input=wrapped.encode("utf-8"), capture_output=True, timeout=15)
    return (p.returncode == 0, p.stderr.decode("utf-8", errors="replace")[:400])


def _start_lane_preview_server(lane: str, port: int, staging_js: Path) -> tuple[socketserver.TCPServer, threading.Thread]:
    """Ephemeral local HTTP server serving omni-viewer with this lane's candidate JS injected, proxying all assets to :18496."""
    import importlib
    import cereworld_three_pbr_renderer as rmod
    import cereworld_unified_engine as umod

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/v1/media/omni-viewer" or self.path.startswith("/v1/media/omni-viewer?"):
                try:
                    # Override just this lane's module dynamically via env hook or string splice
                    os.environ[f"CEREWORLD_GAUNTLET_OVERRIDE_{lane}"] = str(staging_js)
                    html = umod.render_omni_browser_html()
                    if isinstance(html, str):
                        html_bytes = html.encode("utf-8")
                    else:
                        html_bytes = html
                    # Inject candidate module right before final closing module IIFE if override file exists
                    if staging_js.is_file():
                        cand_code = staging_js.read_text(encoding="utf-8", errors="replace")

                        # Strip any existing live module block for this lane to prevent double execution.
                        # Live modules are bracketed by explicit GAUNTLET_START/END markers emitted in the renderer.
                        _live_marker_re = re.compile(
                            rb"//\s*\[GAUNTLET_START:" + re.escape(lane.encode()) + rb"\][\s\S]*?"
                            rb"//\s*\[GAUNTLET_END:" + re.escape(lane.encode()) + rb"\]",
                            re.DOTALL,
                        )
                        html_bytes = _live_marker_re.sub(b"", html_bytes)

                        inject = (
                            f"\n// [GAUNTLET_PREVIEW:{lane}]\n"
                            f"try {{ (function(G){{\n{cand_code}\n}})(window.__cereGauntlet); "
                            f"if(window.__cereGauntlet) window.__cereGauntlet.loadedModules.push('{lane}_preview'); "
                            f"}} catch(e) {{ if(window.__cereGauntlet) window.__cereGauntlet.moduleErrors.push({{mod:'{lane}_preview',err:String(e)}}); }}\n"
                        ).encode("utf-8")
                        marker = b"\n})();\n</script>"
                        idx = html_bytes.rfind(marker)
                        if idx != -1:
                            html_bytes = html_bytes[:idx] + inject + html_bytes[idx:]
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html_bytes)))
                    self.end_headers()
                    self.wfile.write(html_bytes)
                except Exception as exc:
                    body = json.dumps({"error": str(exc)}).encode("utf-8")
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                return

            # Proxy everything else (/v1/media/files/*, /v1/rpg/*, etc.) to live :18496
            try:
                with urllib.request.urlopen(f"{ROUTER_BASE}{self.path}", timeout=15) as resp:
                    data = resp.read()
                    ct = resp.headers.get("Content-Type", "application/octet-stream")
                    self.send_response(resp.status)
                    self.send_header("Content-Type", ct)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
            except Exception as exc:
                self.send_response(502)
                self.end_headers()
                self.wfile.write(str(exc).encode("utf-8"))

        def do_POST(self) -> None:
            clen = int(self.headers.get("Content-Length", "0") or 0)
            body = self.rfile.read(clen) if clen > 0 else b""
            try:
                req = urllib.request.Request(
                    f"{ROUTER_BASE}{self.path}",
                    data=body,
                    headers={"Content-Type": self.headers.get("Content-Type", "application/json")},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = resp.read()
                    self.send_response(resp.status)
                    self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
                    self.end_headers()
                    self.wfile.write(data)
            except Exception as exc:
                self.send_response(502)
                self.end_headers()
                self.wfile.write(str(exc).encode("utf-8"))

    class ReusableTCP(socketserver.ThreadingTCPServer):
        allow_reuse_address = True

    srv = ReusableTCP(("127.0.0.1", port), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, th


def _run_persistent_micode(
    workdir: Path,
    prompt: str,
    *,
    session_id: str | None = None,
    timeout_s: int = 210,
    effort: str = "medium",
) -> tuple[bool, str, str | None]:
    """Run a persistent micode session (creating on round 1, resuming via `micode resume <sid>` on round 2+)."""
    workdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["MICODE_SESSION_LOG"] = "1"

    def _extract_sid(out: str, err: str) -> str | None:
        for txt in (out, err):
            m = re.search(r'"session_id"\s*:\s*"([^"]+)"', txt)
            if m:
                return m.group(1)
            m2 = re.search(r"sessions/([A-Za-z0-9_-]+)", txt)
            if m2:
                return m2.group(1)
        sdir = workdir / ".micode" / "sessions"
        if sdir.is_dir():
            cands = sorted(sdir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
            if cands:
                return cands[0].name
        return None

    # Try resuming persistent session first if we have a session_id
    if session_id:
        cmd = [
            str(MICODE_BIN),
            "--no-skills",
            "--no-mcp",
            "--model",
            "cereworld",
            "--effort",
            effort,
            "resume",
            session_id,
            prompt,
        ]
        try:
            p = subprocess.run(cmd, cwd=str(workdir), env=env, capture_output=True, text=True, timeout=timeout_s)
            if p.returncode == 0:
                return True, p.stdout[-4000:], session_id
        except subprocess.TimeoutExpired:
            return False, "timeout_on_resume", session_id

    # Fresh persistent session (or fallback if workspace drifted)
    cmd = [
        str(MICODE_BIN),
        "--no-skills",
        "--no-mcp",
        "--model",
        "cereworld",
        "--effort",
        effort,
        "exec",
        "--format",
        "jsonl",
        prompt,
    ]
    try:
        p = subprocess.run(cmd, cwd=str(workdir), env=env, capture_output=True, text=True, timeout=timeout_s)
        sid = _extract_sid(p.stdout, p.stderr)
        # Extract assistant text from JSONL
        last_text = p.stdout[-4000:]
        for line in reversed(p.stdout.splitlines()):
            try:
                ev = json.loads(line)
                if isinstance(ev, dict) and ev.get("text"):
                    last_text = str(ev["text"])[-4000:]
                    break
            except Exception:
                pass
        return (p.returncode == 0), last_text, sid
    except subprocess.TimeoutExpired:
        return False, "timeout", session_id


def _update_live_status_board() -> None:
    """Write human-readable live Gauntlet progress board."""
    lines = [
        "# CereWorld 1000x Gauntlet — Live Persistent MiCode Status",
        f"- Updated (UTC): `{_utc_now()}`",
        f"- Live 3D Viewer: `http://127.0.0.1:18496/v1/media/omni-viewer?world=<world>`",
        "",
        "| Lane | World | Round | Baseline | Best Score | Blind Win Rate | UI Occ % | Flare % | Ships | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for lane, cfg in LANES.items():
        st_p = GAUNTLET_STATE_DIR / "lanes" / lane / "state.json"
        if st_p.is_file():
            st = json.loads(st_p.read_text(encoding="utf-8"))
            lines.append(
                f"| `{lane}` | `{cfg['world']}` | {st.get('round', 0)} | "
                f"{st.get('baseline_score', 0.0):.1f} | **{st.get('best_score', 0.0):.1f}** | "
                f"{st.get('best_win_rate', 0.0)*100:.0f}% | {st.get('ui_occlusion_pct', 0.0):.1f}% | "
                f"{st.get('orange_flare_blob_pct', 0.0):.2f}% | {st.get('ships', 0)} | `{st.get('status', 'running')}` |"
            )
        else:
            lines.append(f"| `{lane}` | `{cfg['world']}` | 0 | - | - | - | - | - | 0 | `queued` |")
    STATUS_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATUS_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_gauntlet_lane(lane: str, *, max_rounds: int = 4, builder_timeout_s: int = 210) -> dict[str, Any]:
    """Run one complete persistent Builder <-> Blind Critic Gauntlet lane."""
    cfg = LANES[lane]
    world_id = str(cfg["world"])
    port = int(cfg["port"])
    lane_dir = GAUNTLET_STATE_DIR / "lanes" / lane
    builder_wd = lane_dir / "builder_session"
    critic_wd = lane_dir / "critic_session"
    captures_dir = lane_dir / "captures"
    staging_js = lane_dir / f"{lane}.js"
    live_js = LIVE_MODULES_DIR / f"{lane}.js"
    state_p = lane_dir / "state.json"

    for d in (lane_dir, builder_wd, critic_wd, captures_dir, LIVE_MODULES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # Seed staging from current live module if present, else clean header
    if live_js.is_file():
        shutil.copy2(live_js, staging_js)
    elif not staging_js.is_file():
        staging_js.write_text(
            f"// CereWorld 1000x Gauntlet Module: {lane} (target: {world_id})\n"
            f"// G = window.__cereGauntlet ({{ THREE, scene, camera, renderer, sunLight, hemiLight, TerrainMesh, starterCar, gltfLoader, worldId, groundHeightAt, registerTick }})\n"
            f"if (!G) return;\n",
            encoding="utf-8",
        )

    aaa_refs = resolve_aaa_refs_for_lane(lane, world_id=world_id, limit=3)
    primary_ref = aaa_refs[0] if aaa_refs else None

    # Start isolated preview server for this lane
    srv, _ = _start_lane_preview_server(lane, port, staging_js)
    preview_url = f"http://127.0.0.1:{port}"

    state: dict[str, Any] = {
        "lane": lane,
        "world": world_id,
        "status": "baselining",
        "round": 0,
        "baseline_score": 0.0,
        "best_score": 0.0,
        "best_win_rate": 0.0,
        "ui_occlusion_pct": 0.0,
        "orange_flare_blob_pct": 0.0,
        "ships": 0,
        "builder_session_id": None,
        "critic_session_id": None,
        "history": [],
    }
    if state_p.is_file():
        try:
            prev = json.loads(state_p.read_text(encoding="utf-8"))
            state.update(prev)
        except Exception:
            pass

    try:
        # Round 0 Baseline capture & double-blind judge
        base_play = play_and_capture_world(world_id, base_url=preview_url, out_dir=captures_dir / "round_00_base")
        base_judge = (
            double_blind_judge(
                Path(base_play["images"]["arrival"]),
                primary_ref,
                lane=lane,
                dom_ui_occlusion_pct=(base_play.get('telemetry') or {}).get('dom_ui_occlusion_pct'),
            )
            if primary_ref
            else {"ok": False, "gauntlet_score_100": 0.0, "exact_defects": [], "required_fixes": []}
        )
        base_score = float(base_judge.get("gauntlet_score_100") or 0.0)
        if state["round"] == 0:
            state["baseline_score"] = base_score
            state["best_score"] = base_score
            state["best_win_rate"] = float(base_judge.get("blind_win_rate") or 0.0)
        state["ui_occlusion_pct"] = float((base_judge.get("metrics") or {}).get("ui_occlusion_pct") or 0.0)
        state["orange_flare_blob_pct"] = float((base_judge.get("metrics") or {}).get("orange_flare_blob_pct") or 0.0)
        state["status"] = "looping"
        state_p.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        with _SHIP_LOCK:
            _update_live_status_board()

        last_critique = json.dumps(
            {
                "gauntlet_score_100": base_score,
                "blind_win_rate": base_judge.get("blind_win_rate", 0.0),
                "metrics": base_judge.get("metrics", {}),
                "exact_defects": base_judge.get("exact_defects", []),
                "required_fixes": base_judge.get("required_fixes", []),
            },
            indent=2,
        )

        for rnd in range(1, max_rounds + 1):
            state["round"] = rnd
            cand_backup = staging_js.read_text(encoding="utf-8", errors="replace")

            # 1. PERSISTENT BUILDER MICODE SESSION
            builder_prompt = (
                f"You are the Persistent AAA Builder Agent for CereWorld Gauntlet Lane `{lane}` "
                f"(world: `{world_id}`, AAA bar: {cfg['aaa_bar']}).\n\n"
                f"MISSION:\n{cfg['mission']}\n\n"
                f"RULES:\n"
                f"- Edit ONLY this file: `{staging_js}` (JavaScript body executed inside `(function(G){{ ... }})(window.__cereGauntlet)`).\n"
                f"- Available on `G`: THREE, scene, camera, renderer, sunLight, hemiLight, TerrainMesh, matGrass, matStone, starterCar, gltfLoader, worldId, groundHeightAt, fantasyBiomeRefs, registerTick(fn).\n"
                f"- Guard world-specific edits with `if (G.worldId === '{world_id}')` (except global lighting/horizon or HUD improvements).\n"
                f"- HARD ANTI-BLOCKY INVARIANT: NEVER add raw BoxGeometry/CylinderGeometry/ConeGeometry buildings or props! "
                f"Any utility visual (water, fog plane, sky dome, particle/Points, contact shadow disc, holo billboard, light shaft, lens/glow) MUST include a utility keyword in `.name` "
                f"(e.g. `gauntlet_sky_dome`, `gauntlet_fog_shaft`, `gauntlet_vfx_particles`, `gauntlet_contact_shadow`, `gauntlet_holo_billboard`, `gauntlet_water_ripple`) so blocky_asset_pct stays 0.0%!\n"
                f"- To add 3D buildings/trees/vehicles, clone existing sculpted GLBs via `G.gltfLoader.load('/v1/media/files/<name>.glb', ...)` (e.g., neon_megatower_3d.glb, zen_pagoda_shrine_3d.glb, fantasy_oak_tree_3d.glb, crimson_coupe_hero.glb, catacomb_gothic_pillar_3d.glb).\n"
                f"- You can play & visually inspect your changes by running:\n"
                f"  `python3 {VISION_TOOL} play --world {world_id} --base-url {preview_url} --out-dir {captures_dir}/builder_r{rnd:02d}`\n"
                f"  and compare against the NAS AAA reference frame `{primary_ref}` using:\n"
                f"  `python3 {VISION_TOOL} blind-judge --live {captures_dir}/builder_r{rnd:02d}/{world_id}_01_arrival.jpg --ref {primary_ref} --lane {lane}`\n\n"
                f"BLIND CRITIC FEEDBACK FROM PREVIOUS ROUND:\n{last_critique}\n\n"
                f"Make a focused, high-impact visual/craft improvement to `{staging_js}` now, verify JS syntax with node, and stop cleanly once ready for the Blind Critic."
            )
            b_ok, b_out, b_sid = _run_persistent_micode(
                builder_wd,
                builder_prompt,
                session_id=state.get("builder_session_id"),
                timeout_s=builder_timeout_s,
                effort="medium",
            )
            if b_sid:
                state["builder_session_id"] = b_sid

            # Hard syntax gate before browser playtest
            syn_ok, syn_err = _check_js_syntax(staging_js)
            if not syn_ok:
                staging_js.write_text(cand_backup, encoding="utf-8")
                last_critique = f"SYNTAX ERROR in {staging_js.name}: {syn_err}. Reverted to previous champion; fix JS syntax cleanly."
                state["history"].append({"round": rnd, "verdict": "REVERT_SYNTAX", "err": syn_err})
                state_p.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
                continue

            # Live Chrome playtest of candidate
            r_dir = captures_dir / f"round_{rnd:02d}"
            play_res = play_and_capture_world(world_id, base_url=preview_url, out_dir=r_dir)
            tel = play_res.get("telemetry") or {}
            if int(tel.get("console_error_count") or 0) > 0 or float(tel.get("blocky_asset_pct") or 0.0) > 0.0:
                staging_js.write_text(cand_backup, encoding="utf-8")
                last_critique = (
                    f"HARD GATE FAILURE — REVERTED! console_errors={tel.get('console_errors')}, "
                    f"blocky_asset_pct={tel.get('blocky_asset_pct')} (must be 0.0%!). "
                    f"Fix errors and ensure every non-GLB helper mesh has a utility name (sky/fog/vfx/particle/shadow/holo/billboard/ring/aura/water)."
                )
                state["history"].append({"round": rnd, "verdict": "REVERT_GATE", "telemetry": tel})
                state_p.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
                continue

            # 2. SEPARATE PERSISTENT BLIND CRITIC MICODE SESSION (ZERO BUILDER CODE/REASONING!)
            live_arrival = Path(play_res["images"]["arrival"])
            judge_res = (
                double_blind_judge(
                    live_arrival,
                    primary_ref,
                    lane=lane,
                    dom_ui_occlusion_pct=(play_res.get('telemetry') or {}).get('dom_ui_occlusion_pct'),
                )
                if primary_ref
                else {"ok": False, "gauntlet_score_100": 0.0}
            )

            critic_prompt = (
                f"You are an UNFORGIVING BLIND AAA CRITIC for CereWorld Gauntlet Lane `{lane}` "
                f"(AAA reference bar: {cfg['aaa_bar']}).\n"
                f"You have NEVER seen the builder's code or reasoning. You judge ONLY real visual evidence.\n\n"
                f"Live gameplay capture: `{live_arrival}` (4-shot play strip: `{play_res['images']['strip']}`)\n"
                f"Real NAS AAA reference frame: `{primary_ref}`\n"
                f"Double-blind GPU-0 Qwen3.5-VL + Multimodal Visual Encoder audit:\n"
                f"{json.dumps(judge_res, indent=2)}\n\n"
                f"You may also run `{VISION_TOOL} blind-judge` on `{play_res['images']['orbit']}` or `{play_res['images']['action']}` "
                f"against other frames in `{GAUNTLET_STATE_DIR}/aaa_refs/{lane}/`.\n"
                f"Output a concise, ruthless critique with:\n"
                f"1. Top 3 specific visual/craft defects where real {cfg['aaa_bar']} still beats our capture.\n"
                f"2. Top 3 concrete Three.js / PBR / lighting / shader / HUD fixes for the Builder's next round.\n"
                f"Never settle for 'good enough' — push until our game genuinely beats real {cfg['aaa_bar']} blind."
            )
            c_ok, c_out, c_sid = _run_persistent_micode(
                critic_wd,
                critic_prompt,
                session_id=state.get("critic_session_id"),
                timeout_s=90,
                effort="low",
            )
            if c_sid:
                state["critic_session_id"] = c_sid

            new_score = float(judge_res.get("gauntlet_score_100") or 0.0)
            new_win = float(judge_res.get("blind_win_rate") or 0.0)
            changed = staging_js.read_text(encoding="utf-8", errors="replace").strip() != cand_backup.strip()

            # SHIP FAST & OFTEN: Promote live immediately whenever candidate beats or matches champion with real craft improvement!
            improved = changed and (new_score >= state["best_score"]) and (
                new_score > state["best_score"]
                or float((judge_res.get("metrics") or {}).get("ui_occlusion_pct") or 99.0) < state["ui_occlusion_pct"] - 1.0
                or float((judge_res.get("metrics") or {}).get("orange_flare_blob_pct") or 99.0) < state["orange_flare_blob_pct"] - 0.2
                or rnd == 1
            )

            verdict = "SHIPPED_LIVE" if improved else "KEPT_CHAMPION"
            if improved:
                with _SHIP_LOCK:
                    tmp_live = live_js.with_suffix(f".tmp.{os.getpid()}")
                    shutil.copy2(staging_js, tmp_live)
                    os.replace(tmp_live, live_js)
                    state["best_score"] = max(state["best_score"], new_score)
                    state["best_win_rate"] = max(state["best_win_rate"], new_win)
                    state["ui_occlusion_pct"] = float((judge_res.get("metrics") or {}).get("ui_occlusion_pct") or 0.0)
                    state["orange_flare_blob_pct"] = float((judge_res.get("metrics") or {}).get("orange_flare_blob_pct") or 0.0)
                    state["ships"] = int(state.get("ships") or 0) + 1
                    receipt = {
                        "ts_utc": _utc_now(),
                        "lane": lane,
                        "world": world_id,
                        "round": rnd,
                        "gauntlet_score_100": new_score,
                        "blind_win_rate": new_win,
                        "ours_beat_aaa": bool(judge_res.get("ours_beat_aaa")),
                        "live_module": str(live_js),
                        "arrival_img": str(live_arrival),
                    }
                    with LEDGER_PATH.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(receipt) + "\n")
                    _update_live_status_board()
            else:
                staging_js.write_text(cand_backup, encoding="utf-8")

            last_critique = (
                f"ROUND {rnd} VERDICT: {verdict} | gauntlet_score={new_score}/100 (best={state['best_score']}) | "
                f"blind_win_rate={new_win} | ours_beat_aaa={judge_res.get('ours_beat_aaa')}\n"
                f"METRICS: {json.dumps(judge_res.get('metrics', {}))}\n"
                f"AUTO DEFECTS: {judge_res.get('exact_defects', [])}\n"
                f"BLIND CRITIC ASSESSMENT:\n{c_out[:1800]}"
            )
            state["history"].append({
                "round": rnd,
                "verdict": verdict,
                "gauntlet_score_100": new_score,
                "blind_win_rate": new_win,
                "ours_beat_aaa": bool(judge_res.get("ours_beat_aaa")),
                "arrival_img": str(live_arrival),
            })
            state_p.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
            with _SHIP_LOCK:
                _update_live_status_board()

            if judge_res.get("ours_beat_aaa"):
                state["status"] = "AAA_BEATEN"
                break

        if state["status"] != "AAA_BEATEN":
            state["status"] = "completed_wave"
        state_p.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        with _SHIP_LOCK:
            _update_live_status_board()
        return state
    finally:
        srv.shutdown()
        srv.server_close()


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld 1000x Fanned-Out Persistent MiCode Gauntlet Orchestrator")
    ap.add_argument("--lanes", nargs="+", default=list(LANES.keys()))
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--parallel", type=int, default=3, help="Number of parallel Gauntlet lanes to fan out simultaneously")
    ap.add_argument("--builder-timeout-s", type=int, default=180)
    args = ap.parse_args()

    GAUNTLET_STATE_DIR.mkdir(parents=True, exist_ok=True)
    LIVE_MODULES_DIR.mkdir(parents=True, exist_ok=True)

    selected = [l for l in args.lanes if l in LANES]
    if not selected:
        print("No valid lanes selected", file=sys.stderr)
        return 1

    results: dict[str, Any] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(args.parallel, len(selected)))) as ex:
        futs = {
            ex.submit(run_gauntlet_lane, lane, max_rounds=args.max_rounds, builder_timeout_s=args.builder_timeout_s): lane
            for lane in selected
        }
        for fut in concurrent.futures.as_completed(futs):
            lane = futs[fut]
            try:
                results[lane] = fut.result()
            except Exception as exc:
                results[lane] = {"lane": lane, "status": "error", "error": str(exc)}

    _update_live_status_board()
    print(json.dumps({"schema": SCHEMA, "ts_utc": _utc_now(), "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
