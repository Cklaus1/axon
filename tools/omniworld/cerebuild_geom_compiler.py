#!/usr/bin/env python3
"""cerebuild_geom_compiler.py: CereBuild deterministic geometry compiler (CPU-only)."""
from __future__ import annotations
import json, math, sys
from typing import Any

def compile_geometry(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict): raise ValueError("invalid payload")
    w = float(payload.get("width", 0)); h = float(payload.get("height", 0))
    if w <= 0 or h <= 0: raise ValueError("invalid dimensions")
    x = round(float(payload.get("x", 0.0)), 3)
    y = round(float(payload.get("y", 0.0)), 3)
    bw = round(min(float(payload.get("bw", w)), w), 3)
    bh = round(min(float(payload.get("bh", h)), h), 3)
    x = max(0.0, min(x, w)); y = max(0.0, min(y, h))
    bw = min(bw, w - x); bh = min(bh, h - y)
    return {"width": int(w), "height": int(h), "x": x, "y": y, "bw": bw, "bh": bh}

def run_self_test() -> dict[str, Any]:
    r = compile_geometry({"width": 100, "height": 50, "x": -5, "y": 0, "bw": 200, "bh": 300})
    assert r["x"] == 0 and r["bw"] == 100 and r["bh"] == 50
    return {"self_test": "PASS", "passed": 1, "failed": 0}

def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--self-test" in argv: print(json.dumps(run_self_test())); return 0
    if len(argv) < 2: print("usage: cerebuild_geom_compiler.py <json> [out.json]"); return 2
    with open(argv[1], "r", encoding="utf-8") as f: payload = json.load(f)
    out = json.dumps(compile_geometry(payload), ensure_ascii=False)
    if len(argv) >= 3:
        with open(argv[2], "w", encoding="utf-8") as f: f.write(out)
    else: print(out)
    return 0

if __name__ == "__main__": sys.exit(main())