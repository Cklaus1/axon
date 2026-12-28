#!/usr/bin/env python3
"""cerebuild_rig_compiler.py: CereBuild deterministic animation rig compiler."""
from __future__ import annotations
import json, math, sys
from typing import Any

def compile_rig_animation(rig: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(rig, dict): raise ValueError("invalid rig")
    keyframes = rig.get("keyframes", [])
    if not isinstance(keyframes, list) or len(keyframes) < 2: raise ValueError("rig needs >=2 keyframes")
    total = 0.0; prev_t = float(keyframes[0].get("time", 0.0))
    for kf in keyframes[1:]:
        t = float(kf.get("time", 0.0))
        if t < prev_t: raise ValueError("keyframes must be monotonically increasing in time")
        total += t - prev_t
        prev_t = t
    return {"ok": True, "keyframe_count": len(keyframes), "duration_s": round(total, 6)}

def run_self_test() -> dict[str, Any]:
    r = compile_rig_animation({"keyframes": [{"time": 0.0}, {"time": 0.5}, {"time": 1.0}]})
    assert r["ok"] and abs(r["duration_s"] - 1.0) < 1e-9
    return {"self_test": "PASS", "passed": 1, "failed": 0}

def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--self-test" in argv: print(json.dumps(run_self_test())); return 0
    if len(argv) < 2: print("usage: cerebuild_rig_compiler.py <rig.json> [out.json]"); return 2
    with open(argv[1], "r", encoding="utf-8") as f: rig = json.load(f)
    out = json.dumps(compile_rig_animation(rig), ensure_ascii=False)
    if len(argv) >= 3:
        with open(argv[2], "w", encoding="utf-8") as f: f.write(out)
    else: print(out)
    return 0

if __name__ == "__main__": sys.exit(main())