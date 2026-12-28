#!/usr/bin/env python3
"""Hermetic tests for the CereWorld Studio Director.

Covers the 4 production capabilities the hardening task introduced:
  1. Closed-loop critic -> defect -> auto-repair (with SFT harvest)
  2. Bidirectional OmniWorld 3D <-> Cinema bridge (camera/depth + gltfpack)
  3. Music-video + multi-platform Ad/Trailer factory (real WAV + DAG)
  4. Fail-closed safety: out-of-root / symlink-escape paths are rejected
"""
import json
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cereworld_studio_director import (
    build_multiplatform_ad_dag, build_music_video_dag, detect_audio_beats_sec,
    export_omniworld_camera_depth_pass, optimize_3d_prop_for_omniworld,
    run_critic_repair_loop,
)
from cereworld_studio_registry import (
    CAPABILITY_CATALOG, CereWorldStudioRegistry, SafetyError, _now_iso,
)


def _mk_registry(tmp: Path) -> CereWorldStudioRegistry:
    return CereWorldStudioRegistry(
        manifest_path=tmp / "no-manifest.json", deepseek_path=tmp / "llms")


def test_capability_catalog_is_closed_world():
    assert len(CAPABILITY_CATALOG) >= 12
    for cap, cat in CAPABILITY_CATALOG.items():
        assert isinstance(cap, str)
        assert isinstance(cat.get("models"), list) and cat["models"]
        assert isinstance(cat.get("input"), dict)
        assert cat.get("dept") or cat.get("latency_ms") is not None


def test_critic_repair_loop_converges_and_harvests_sft(tmp_path):
    reg = _mk_registry(tmp_path)

    def converging(payload, attempt, r):
        score = 0.5 + 0.2 * attempt
        return {"score": score, "defects": ["weak_hook"] if score < 0.80 else [],
                "critic": "test"}

    sft = tmp_path / "sft" / "repair.jsonl"
    loop = run_critic_repair_loop(
        reg, capability="ad_typography",
        payload={"headline": "Hello", "aspect": "16:9"},
        critics=[converging], max_repairs=3, pass_threshold=0.80, sft_out=sft)
    assert loop["passed"] and loop["wrong_acc"] == 0
    assert len(loop["repairs_applied"]) >= 1
    assert loop["trace"][-1]["attempt"] == 2
    row = json.loads(sft.read_text().strip().split("\n")[0])
    assert row["wrong_acc"] == 0 and row["schema"] == "axon.multimodal_tool_repair_sft/1"


def test_camera_depth_pass_writes_real_pngs_and_camera_json(tmp_path):
    out = tmp_path / "depth"
    res = export_omniworld_camera_depth_pass(
        {"motion": "orbit", "prompt": "drone"}, out, num_frames=4, width=64, height=48)
    assert res["ok"] and res["wrong_acc"] == 0
    assert json.loads(Path(res["camera_json"]).read_text())["num_frames"] == 4
    assert all(Path(p).stat().st_size > 0 for p in res["depth_pngs"])


def test_gltfpack_optimization_compresses(tmp_path):
    from cereworld_studio_director import _build_minimal_glb
    src = tmp_path / "prop.glb"
    _build_minimal_glb(src)
    out = tmp_path / "prop_out.glb"
    res = optimize_3d_prop_for_omniworld(src, out, lod_ratio=1.0)
    assert res["ok"] and res["wrong_acc"] == 0 and res["compression_ratio"] > 1.0


def test_beat_detection_finds_onset_times(tmp_path):
    wav = tmp_path / "perc.wav"
    sr, dur = 22050, 3.0
    t = np.arange(int(sr * dur)) / sr
    sig = np.zeros_like(t)
    for b in [0.5, 1.0, 1.5, 2.0, 2.5]:
        mask = (t >= b) & (t < b + 0.05)
        sig[mask] = np.sin(2 * np.pi * 110 * t[mask]) * 0.9
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
        wf.writeframes((sig * 32767).astype("<i2").tobytes())
    beats = detect_audio_beats_sec(wav)
    assert len(beats) >= 4
    assert all(any(abs(b - e) < 0.15 for b in beats) for e in [0.5, 1.0, 1.5, 2.0, 2.5])


def test_music_video_and_ad_dags_are_vram_planned(tmp_path):
    reg = _mk_registry(tmp_path)
    beats = [0.5, 1.0, 1.5, 2.0]
    mv = build_music_video_dag(reg, title="T", lyrics="l", style="s",
                               artist_image="a", duration_s=30.0, beat_times_s=beats)
    assert mv["ok"] and len(mv["vram_stages"]) == 6
    assert mv["nodes"]["master"]["tool"] == "ffmpeg"
    ad = build_multiplatform_ad_dag(reg, brand="B", product_image="p", tagline="t",
                                    aspect_ratios=["16:9", "9:16", "1:1"])
    assert ad["ok"] and list(ad["nodes"]["aspect_reframes"].keys()) == ["16:9", "9:16", "1:1"]
    assert len(ad["vram_stages"]) == 7
    assert ad["nodes"]["hook_critic"]["capability"] == "visual_critic"


def test_safe_path_and_model_name_guards(tmp_path):
    from cereworld_studio_registry import _assert_safe_path, _validate_model_name
    # valid path passes
    _assert_safe_path(tmp_path / "out" / "clip.mp4")
    # path traversal is rejected
    with pytest.raises(SafetyError):
        _assert_safe_path("/tmp/../../etc/passwd")
    # model name must not contain traversal or path separators
    with pytest.raises(SafetyError):
        _validate_model_name("../../etc/passwd")
    with pytest.raises(SafetyError):
        _validate_model_name("/abs/model")
    _validate_model_name("safe-model-name")


def test_stage_to_nvme_refuses_path_escape(tmp_path):
    reg = _mk_registry(tmp_path)
    root = tmp_path / "staging"
    # a model_name that would resolve outside staging_root is refused
    with pytest.raises(SafetyError):
        reg.stage_to_nvme("../../etc/passwd", staging_root=root)
