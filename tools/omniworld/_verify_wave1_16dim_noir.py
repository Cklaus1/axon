#!/usr/bin/env python3
"""Verify WAVE1: 16-dim scorecard, synth-noir BGM tracks, and neon_harbor noir config."""
import sys
sys.path.insert(0, "/home/cklaus/projects/axon/tools/omniworld")
import cereworld_worldbench_v2_gates as wb
import cereworld_audio_pack_builder as ab
import cereworld_world_studio_config as sc

wr = wb.run_self_test()
assert wr["self_test_pass"] and wr["WrongAcc"] == 0, wr
assert hasattr(wb, "HIGH_RANGE_SUBCATEGORY_QUOTAS") and hasattr(wb, "compute_aaa_16dim_world_scorecard")

for k in ("bgm_neon_noir", "bgm_neon_skybridge", "bgm_neon_pursuit", "bgm_neon_rooftop"):
    assert k in ab.ZONE_TRACK_PROMPTS, f"Missing key: {k}"

ar = ab.run_self_test()
assert ar["self_test_pass"] and ar["WrongAcc"] == 0, ar

cfg = sc._default_studio_config_for_world("neon_harbor")
assert len(cfg["missions"]) >= 4 and len(cfg["dialogue"]) >= 4 and len(cfg["economy"]["store_items"]) >= 10

sr = sc.run_self_test()
assert sr["self_test_pass"] and sr["WrongAcc"] == 0, sr

print("WAVE1_16DIM_NOIR_CONFIG_OK", len(cfg["missions"]), len(cfg["economy"]["store_items"]))