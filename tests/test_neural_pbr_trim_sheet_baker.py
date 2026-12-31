"""Unit tests: Neural-Baked PBR Trim-Sheet Atlas baker (axon_neural_relight_lens)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "omniworld"))

from axon_neural_relight_lens import (  # noqa: E402
    CEREBUILD_TRIM_REGIONS,
    WORLD_TO_ARCH_STYLE,
    bake_neural_pbr_trim_sheet,
    derive_pbr_maps_from_albedo,
    generate_base_trim_sheet_template,
)


def test_regions_tile_unit_square_exactly():
    total = 0.0
    ids = set()
    for r in CEREBUILD_TRIM_REGIONS:
        u0, v0, u1, v1 = r["uv"]
        assert 0.0 <= u0 < u1 <= 1.0 and 0.0 <= v0 < v1 <= 1.0
        total += (u1 - u0) * (v1 - v0)
        ids.add(r["semantic_id"])
    assert total == pytest.approx(1.0)
    assert ids == {1, 2, 3, 4, 5, 6, 7, 8}


def test_world_mapping():
    assert WORLD_TO_ARCH_STYLE["zen_sanctuary"] == "kyoto_pagoda"
    assert WORLD_TO_ARCH_STYLE["neon_harbor"] == "cyber_megatower"


def test_template_full_coverage_and_determinism():
    a1, s1 = generate_base_trim_sheet_template("kyoto_pagoda", 64)
    a2, s2 = generate_base_trim_sheet_template("kyoto_pagoda", 64)
    assert a1.mode == "RGB" and s1.mode == "L"
    sem = np.asarray(s1)
    assert set(np.unique(sem).tolist()) == set(range(1, 9))
    assert np.isin(sem, np.arange(1, 9)).all()
    assert Image.eval(a1, lambda x: x).tobytes() == Image.eval(a2, lambda x: x).tobytes()


def test_pbr_maps_invariants():
    albedo, sem = generate_base_trim_sheet_template("kyoto_pagoda", 64)
    maps = derive_pbr_maps_from_albedo(albedo, sem, "kyoto_pagoda")
    n = np.asarray(maps["normal"], dtype=np.int64)
    assert (n[..., 2] > 128).all()
    sem_arr = np.asarray(sem)
    rough = np.asarray(maps["roughness"], dtype=np.float64) / 255.0
    water = sem_arr == 8
    if water.any():
        assert rough[water].mean() < 0.15
    emis = np.asarray(maps["emissive"])
    outside = ~np.isin(sem_arr, [4, 7])
    assert (emis[outside] == 0).all()


def test_bake_procedural_and_mock_relight(tmp_path: Path):
    def _relight(img: Image.Image, prompt: str) -> Image.Image:
        return img.copy()

    m1 = bake_neural_pbr_trim_sheet("neon_harbor", tmp_path, size=64, relight_fn=_relight)
    assert m1["neural_baked"] is True
    assert m1["arch_style"] == "cyber_megatower"
    assert m1["wrong_acc"] == 0
    for name in ("albedo.png", "normal.png", "roughness.png", "metallic.png", "emissive.png", "semantic_id.png"):
        assert (tmp_path / name).exists()
    man = json.loads((tmp_path / "trim_sheet_manifest.json").read_text())
    assert man["neural_baked"] is True

    d2 = tmp_path / "proc"
    m2 = bake_neural_pbr_trim_sheet("zen_sanctuary", d2, size=64)
    assert m2["neural_baked"] is False
    assert m2["arch_style"] == "kyoto_pagoda"
    assert (d2 / "albedo.png").exists()
import math
from axon_neural_relight_lens import (LENS_BACKENDS, DEFAULT_STREAMRENDER_H3_DIR, DEFAULT_SOL_H3_VAE_DIR, RawPassthroughLens, StreamRenderH3Lens, create_lens_backend, inspect_streamrender_h3_assets, compare_lens_backends, compute_temporal_flicker_l1)

def test_lens_backend_factory():
    assert LENS_BACKENDS == ("raw", "flux2", "streamrender_h3")
    assert isinstance(create_lens_backend("raw"), RawPassthroughLens)
    assert isinstance(create_lens_backend("streamrender_h3"), StreamRenderH3Lens)
    with pytest.raises(ValueError): create_lens_backend("nope")

def test_inspect_streamrender_assets(tmp_path: Path):
    assert inspect_streamrender_h3_assets(tmp_path, tmp_path)["ready"] is False
    for d in ("backbone","causal_decoder","tae","qwen_model"): (tmp_path/d).mkdir()
    (tmp_path/"assets.json").write_text("{}"); (tmp_path/"configs").mkdir(); (tmp_path/"configs/runtime.json").write_text("{}")
    (tmp_path/"sol_h3_vae.safetensors").write_bytes(b"x")
    r = inspect_streamrender_h3_assets(tmp_path, tmp_path)
    assert r["ready"] is True and r["sol_h3_vae_ready"] is True and r["cerepack_nvfp4_est_gib"] == 25.8

def test_raw_passthrough():
    out, stats = RawPassthroughLens().relight_image(Image.new("RGB",(10,10),(1,2,3)), "p", width=32, height=16)
    assert out.size == (32,16) and stats["sobel_edge_corr"] == 1.0 and stats["color_l1"] == 0.0

class _Jittery:
    backend="flux2"
    def relight_image(self, src, prompt, *, width=512, height=288, seed=42, strength=None):
        import numpy as np
        arr=np.asarray(src.convert("RGB").resize((width,height)),dtype=np.float32)
        arr=np.clip(arr + (30 if seed%2 else -30),0,255).astype(np.uint8)
        return Image.fromarray(arr), {"sobel_edge_corr":0.5,"color_l1":0.1}

def test_compare_backends_flicker():
    frames=[Image.new("RGB",(64,36),(100+i*5,120,140)) for i in range(4)]
    res=compare_lens_backends(frames,"p",backends=("raw","flux2","streamrender_h3"),backend_instances={"flux2":_Jittery(),"streamrender_h3":StreamRenderH3Lens(model_dir="/nonexistent",sol_vae_dir="/nonexistent")},width=64,height=36)
    assert res["ok"] and res["wrong_acc"]==0 and res["num_frames"]==4
    assert res["results"]["streamrender_h3"]["output_temporal_flicker_l1"] < res["results"]["flux2"]["output_temporal_flicker_l1"]
    for v in res["results"].values():
        for k in ("avg_ms_per_frame","fps","mean_sobel_edge_corr","mean_color_l1","output_temporal_flicker_l1","input_temporal_flicker_l1","flicker_excess_l1"): assert math.isfinite(v[k])
    assert compute_temporal_flicker_l1([])==0.0
