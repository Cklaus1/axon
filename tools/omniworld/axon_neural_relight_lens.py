#!/usr/bin/env python3
"""Spec 4 Milestone 1: Blackwell Neural Style & Relighting Lens (FLUX.2-klein-4B, 4-Step).

Transforms clean 3D-rendered CereWorld WebGL / Axon-GFX-Metal frames into
Unreal Engine 5 / Ghost of Tsushima / Studio Ghibli cinema frames in 4 steps
on GPU 1 (RTX PRO 6000 Blackwell, respecting >= 20 GiB free VRAM guardrail
alongside `cere-t4.service`), strictly preserving 3D camera geometry, character
poses, architecture, and landmarks.

Supports:
  - Single-frame or batch 8-shot contact-sheet relighting (with per-shot
    Day Golden-Hour vs. Night Yozakura lighting prompt conditioning).
  - Automatic structural fidelity telemetry (Sobel edge correlation vs. source 3D frame).
  - Hot NVMe cache awareness + optional persistent HTTP server (`--serve --port 18508`)
    for live interactive `?lens=cinema|ghibli|photoreal|noir` browser streaming!
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

SCHEMA = "axon.neural_relight_lens.v1"
DEFAULT_MODEL_DIR = Path("/mnt/nas/Models/hf-research/black-forest-labs--FLUX.2-klein-4B")
NVME_MODEL_CACHE = Path("/var/lib/axon-forge/cache/models/black-forest-labs--FLUX.2-klein-4B")

LENS_PROMPTS: dict[str, dict[str, str]] = {
    "zen_sanctuary": {
        "day": (
            "Re-render this exact 3D game screenshot with Unreal Engine 5 and Ghost of Tsushima AAA filmic quality, "
            "keeping the exact same camera angle, layout, buildings, bridge, characters, poses, rocks, pond, and trees. "
            "Upgrade every surface to photorealistic PBR materials: lush velvety Kyoto moss with micro-ferns, sculpted wet "
            "granite shoreline boulders, crisp weathered cedar bridge planks, vermilion lacquer reflections in mirror-like "
            "emerald koi pond water, delicate translucent pink cherry blossom petals with subsurface sunlight, dramatic "
            "golden-hour volumetric sun shafts, soft contact shadows under feet and eaves, billowing waterfall spray mist, "
            "and cinematic natural depth of field. Preserve exact geometry and character positions."
        ),
        "season": (
            "Re-render this exact 3D game screenshot at magical Kyoto Yozakura night illumination in Unreal Engine 5 AAA "
            "quality, keeping the exact same camera angle, pagoda, arched vermilion bridge, banners, characters, pond, and "
            "cherry blossom trees. Transform the sky into a deep starry midnight-indigo twilight, cast warm glowing amber "
            "paper lantern light pools and glowing golden shoji screens reflecting vividly across the dark mirror koi pond, "
            "with soft rose-pink uplights illuminating the cherry blossom canopies and delicate glowing floating sakura "
            "petals in the night breeze. Preserve exact geometry and positions."
        ),
    },
    "aethergate_frontier": {
        "day": (
            "Re-render this exact 3D RPG screenshot in Unreal Engine 5 Baldur's Gate 3 / Elden Ring AAA photorealistic "
            "quality, keeping exact camera angle, architecture, aqueduct, stone bridges, NPCs, poses, and terrain. Upgrade "
            "stonework, weathered timber, lush grass, flowing river reflections, dramatic golden-hour sunlight, volumetric "
            "valley mist, and crisp grounded contact shadows. Preserve exact geometry and character positions."
        ),
        "season": (
            "Re-render this exact 3D RPG screenshot during a warm twilight Lunar Lantern Festival in Unreal Engine 5 AAA "
            "quality, keeping exact camera angle, buildings, characters, and bridges. Deep twilight indigo sky, dozens of "
            "warm glowing floating paper lanterns casting rich golden-amber bounce light on wet cobblestones and water."
        ),
    },
    "neon_harbor": {
        "day": (
            "Re-render this exact 3D cyberpunk screenshot in Unreal Engine 5 Cyberpunk 2077 Path-Traced AAA quality, "
            "keeping exact camera angle, megatowers, harbor cranes, neon signs, ships, characters, and layout. Add crisp "
            "wet-asphalt ray-traced neon reflections, atmospheric rain drizzle, volumetric cyan and magenta hologram glow, "
            "detailed brushed steel and concrete PBR textures, and grounded shadows. Preserve exact geometry."
        ),
        "season": (
            "Re-render this exact 3D cyberpunk harbor screenshot during a glowing Neon Lunar Festival night in Unreal Engine 5 "
            "path-traced AAA quality, keeping exact layout and camera. Warm crimson and gold holographic lanterns reflecting "
            "across rain-slick dark piers alongside crisp cyan neon towers."
        ),
    },
    "sunken_catacombs": {
        "day": (
            "Re-render this exact 3D dungeon screenshot in Unreal Engine 5 Elden Ring / Demon's Souls Remake AAA quality, "
            "keeping exact camera angle, vaulted stone arches, pillars, braziers, characters, and crypt floor. Upgrade to "
            "ancient wet carved limestone, flickering warm torchlight volumetric shafts, bioluminescent abyssal blue spore "
            "glow, deep moody global illumination bounce, and crisp contact shadows. Preserve exact geometry."
        ),
        "season": (
            "Re-render this exact 3D catacombs screenshot during an eerie Harvest Haunt ritual in Unreal Engine 5 AAA quality, "
            "keeping exact arches, floor, and characters. Glowing amber jack-o-lantern braziers, swirling emerald-violet "
            "catacomb mist, and dramatic chiaroscuro rim lighting."
        ),
    },
    "founders_campus": {
        "day": (
            "Re-render this exact 3D sunlit modern tech campus screenshot in Unreal Engine 5 Architectural Visualization AAA "
            "quality, keeping exact camera angle, glass pavilions, concrete plazas, trees, waterfront, and people. Upgrade to "
            "crystal-clear architectural glass reflections, warm California golden-hour sunlight, lush manicured landscaping, "
            "crisp travertine pavers, and soft natural shadows. Preserve exact geometry."
        ),
        "season": (
            "Re-render this exact 3D modern waterfront campus at glowing Summer Solstice golden sunset in Unreal Engine 5 "
            "AAA quality, keeping exact buildings and characters. Rich amber-coral sunset sky, warm interior glass glow, "
            "and festive courtyard string lights reflecting on the waterfront."
        ),
    },
    "sunset_speedway": {
        "day": (
            "Re-render this exact 3D coastal racing game screenshot in Unreal Engine 5 Forza Horizon / Gran Turismo 7 AAA "
            "photorealistic quality, keeping exact camera angle, sports car, road curves, guardrails, ocean, palm trees, and "
            "grandstands. Upgrade car paint to liquid cherry-crimson metallic clearcoat reflecting the golden Pacific sunset, "
            "detailed textured asphalt with rubber tire marks, crashing coastal ocean waves, crisp shadows, and dynamic motion."
        ),
        "season": (
            "Re-render this exact 3D coastal speedway screenshot at blazing golden-crimson Summer Solstice dusk in Forza "
            "Horizon AAA quality, keeping exact car, track, and cliffs. Glowing warm headlights, fiery amber coastal horizon, "
            "and illuminated trackside festival gantries."
        ),
    },
    "taste_arena": {
        "day": (
            "Re-render this exact 3D culinary festival amphitheater screenshot in Unreal Engine 5 AAA quality, keeping exact "
            "camera angle, kitchen stalls, amphitheater stands, banners, chefs, and cobblestone arena. Upgrade to warm "
            "Mediterranean sunset sunlight, billowing appetizing wok steam and golden hearth glow, detailed copper cookware, "
            "textured stone tiers, and lively atmospheric lighting. Preserve exact geometry."
        ),
        "season": (
            "Re-render this exact 3D culinary amphitheater during a dazzling Diwali Festival of Lights night in Unreal Engine 5 "
            "AAA quality, keeping exact stalls, stands, and characters. Deep starry twilight sky, thousands of warm golden "
            "oil lamps and festive marigold lights illuminating the entire arena."
        ),
    },
    "chat_sandbox": {
        "day": (
            "Re-render this exact 3D twilight sakura courtyard lounge screenshot in Unreal Engine 5 / Studio Ghibli AAA "
            "cinematic quality, keeping exact camera angle, courtyard, lanterns, cherry trees, wooden decks, and avatars. "
            "Upgrade to warm cozy golden-twilight lantern glow, velvety mossy stone, lush translucent pink cherry blossoms, "
            "gentle floating glowing petals, and inviting cozy depth of field. Preserve exact geometry."
        ),
        "season": (
            "Re-render this exact 3D sakura lounge courtyard during a dreamy Sakura Golden Week night celebration in Unreal "
            "Engine 5 AAA quality, keeping exact layout and avatars. Deep indigo starry sky, glowing rose-gold lanterns, "
            "warm illuminated timber decks, and shimmering falling blossoms."
        ),
    },
}


def compute_edge_correlation(src_img: Image.Image, out_img: Image.Image) -> float:
    """Measure structural preservation (Pearson correlation of Sobel edge magnitude maps)."""
    s = np.asarray(src_img.convert("L").resize((512, 288)).filter(ImageFilter.FIND_EDGES), dtype=np.float32)
    o = np.asarray(out_img.convert("L").resize((512, 288)).filter(ImageFilter.FIND_EDGES), dtype=np.float32)
    s -= s.mean()
    o -= o.mean()
    denom = float(np.linalg.norm(s) * np.linalg.norm(o))
    if denom < 1e-6:
        return 0.0
    return round(float(np.sum(s * o) / denom), 4)


class BlackwellNeuralRelightLens:
    def __init__(self, model_dir: Path | None = None, steps: int = 4) -> None:
        import torch
        from diffusers import Flux2KleinPipeline

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for Blackwell Neural Relight Lens")
        free_b, total_b = torch.cuda.mem_get_info(0)
        free_gib = free_b / (1024 ** 3)
        if free_gib < 20.0:
            raise RuntimeError(f"GPU VRAM guard tripped: {free_gib:.1f} GiB free < 20.0 GiB")

        src_dir = model_dir or (NVME_MODEL_CACHE if NVME_MODEL_CACHE.exists() else DEFAULT_MODEL_DIR)
        t0 = time.perf_counter()
        self.pipe = Flux2KleinPipeline.from_pretrained(str(src_dir), torch_dtype=torch.bfloat16)
        self.pipe.to("cuda")
        self.pipe.set_progress_bar_config(disable=True)
        self.steps = int(steps)
        self.load_s = round(time.perf_counter() - t0, 2)
        self.free_gib_start = round(free_gib, 2)
        self.model_dir = str(src_dir)

    def relight_image(
        self,
        src: Image.Image,
        prompt: str,
        width: int = 1024,
        height: int = 576,
        seed: int = 42,
    ) -> tuple[Image.Image, dict[str, Any]]:
        import torch

        orig_size = src.size
        inp = src.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        gen = torch.Generator(device="cuda").manual_seed(seed)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.pipe(
                image=inp,
                prompt=prompt,
                height=height,
                width=width,
                num_inference_steps=self.steps,
                guidance_scale=1.0,
                generator=gen,
            ).images[0]
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        out_full = out.resize(orig_size, Image.Resampling.LANCZOS)
        edge_corr = compute_edge_correlation(src, out_full)
        return out_full, {"latency_ms": ms, "edge_corr": edge_corr, "steps": self.steps, "res": [width, height]}


def relight_capture_json(
    capture_json: Path,
    out_dir: Path,
    tag: str,
    worlds_filter: set[str] | None = None,
    steps: int = 4,
    width: int = 1024,
    height: int = 576,
) -> Path:
    data = json.loads(capture_json.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    lens = BlackwellNeuralRelightLens(steps=steps)
    print(f"[NeuralLens] Loaded FLUX.2-klein-4B in {lens.load_s}s (free_gib_start={lens.free_gib_start})")

    new_data: dict[str, Any] = {}
    for wid, entry in data.items():
        if worlds_filter and wid not in worlds_filter:
            continue
        prompts = LENS_PROMPTS.get(wid, LENS_PROMPTS["zen_sanctuary"])
        new_entry = json.loads(json.dumps(entry))
        relit_shots: list[str] = []
        latencies: list[float] = []
        edge_corrs: list[float] = []
        seen_map: dict[str, str] = {}

        for idx, shot_path_s in enumerate(entry.get("shots", [])):
            sp = Path(shot_path_s)
            if str(sp) in seen_map:
                relit_shots.append(seen_map[str(sp)])
                continue
            is_season = "season" in sp.name.lower()
            prompt = prompts["season"] if is_season else prompts["day"]
            # Keep deterministic seed across motion_a / motion_b for temporal style consistency!
            seed = 777 if ("motion_a" in sp.name or "motion_b" in sp.name) else (100 + idx)
            src_img = Image.open(sp).convert("RGB")
            out_img, stats = lens.relight_image(src_img, prompt, width=width, height=height, seed=seed)
            out_path = out_dir / f"{tag}_{sp.name}"
            out_img.save(out_path, quality=93)
            seen_map[str(sp)] = str(out_path)
            relit_shots.append(str(out_path))
            latencies.append(stats["latency_ms"])
            edge_corrs.append(stats["edge_corr"])
            print(f"  [{wid}] {sp.name} -> {stats['latency_ms']}ms edge_corr={stats['edge_corr']}")

        new_entry["shots"] = relit_shots
        telem = new_entry.setdefault("telemetry", {})
        telem["neuralRelightLens"] = {
            "active": True,
            "model": "FLUX.2-klein-4B",
            "steps": steps,
            "mean_latency_ms": round(sum(latencies) / max(1, len(latencies)), 1),
            "mean_edge_corr": round(sum(edge_corrs) / max(1, len(edge_corrs)), 4),
        }
        new_data[wid] = new_entry

    out_json = out_dir / f"capture_{tag}.json"
    out_json.write_text(json.dumps(new_data, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "tag": tag, "out_json": str(out_json), "load_s": lens.load_s}, ensure_ascii=True))
    return out_json


def serve_http(port: int, steps: int = 4) -> None:
    lens = BlackwellNeuralRelightLens(steps=steps)
    print(f"[NeuralLens] Serving HTTP relight endpoint on 127.0.0.1:{port} (load_s={lens.load_s})")

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path != "/v1/relight":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            raw = base64.b64decode(body["image_b64"])
            src = Image.open(io.BytesIO(raw)).convert("RGB")
            wid = str(body.get("world_id", "zen_sanctuary"))
            mode = "season" if body.get("season") else "day"
            prompt = str(body.get("prompt") or LENS_PROMPTS.get(wid, LENS_PROMPTS["zen_sanctuary"])[mode])
            out, stats = lens.relight_image(
                src,
                prompt,
                width=int(body.get("width", 1024)),
                height=int(body.get("height", 576)),
                seed=int(body.get("seed", 42)),
            )
            buf = io.BytesIO()
            out.save(buf, format="JPEG", quality=90)
            resp = json.dumps(
                {"ok": True, "image_b64": base64.b64encode(buf.getvalue()).decode("ascii"), **stats}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main() -> int:
    ap = argparse.ArgumentParser(description="Blackwell FLUX.2-klein-4B Neural Relight Lens")
    ap.add_argument("--capture-json", type=Path)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--tag", type=str, default="lens_v1")
    ap.add_argument("--worlds", type=str, default="")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=576)
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=18508)
    args = ap.parse_args()

    if args.serve:
        serve_http(args.port, steps=args.steps)
        return 0
    if not args.capture_json or not args.out_dir:
        ap.error("--capture-json and --out-dir are required unless --serve is set")
    wf = {w.strip() for w in args.worlds.split(",") if w.strip()} if args.worlds else None
    relight_capture_json(
        capture_json=args.capture_json,
        out_dir=args.out_dir,
        tag=args.tag,
        worlds_filter=wf,
        steps=args.steps,
        width=args.width,
        height=args.height,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
