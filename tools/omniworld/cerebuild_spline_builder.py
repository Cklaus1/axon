#!/usr/bin/env python3
"""cerebuild_spline_builder.py: Deterministic cubic Hermite spline (Catmull-Rom) builder."""
from __future__ import annotations
import json, sys
from typing import Any

def build_spline(points: list[tuple[float, float]], subdivisions: int = 8) -> list[tuple[float, float]]:
    if len(points) < 2: return list(points)
    out: list[tuple[float, float]] = []
    padded = [points[0]] + list(points) + [points[-1]]
    for i in range(len(padded) - 3):
        p0, p1, p2, p3 = padded[i], padded[i+1], padded[i+2], padded[i+3]
        for j in range(subdivisions + 1):
            if i > 0 and j == 0: continue
            t = j / subdivisions
            t2 = t * t; t3 = t2 * t
            def herm(a: float, b: float) -> float:
                return (2*t3 - 3*t2 + 1)*a + (t3 - 2*t2 + t)*(b - a) + (-2*t3 + 3*t2)*b + (t3 - t2)*(0.0)
            out.append((herm(p0[0], p2[0]), herm(p0[1], p2[1])))
    return out

def run_self_test() -> dict[str, Any]:
    pts = [(0.0, 0.0), (1.0, 0.5), (2.0, 0.0)]
    curve = build_spline(pts, 4)
    assert len(curve) == 9 and curve[0] == (0.0, 0.0) and curve[-1] == (2.0, 0.0)
    return {"self_test": "PASS", "passed": 1, "failed": 0}

def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--self-test" in argv: print(json.dumps(run_self_test())); return 0
    if len(argv) < 2: print("usage: cerebuild_spline_builder.py <json> [out.json]"); return 2
    with open(argv[1], "r", encoding="utf-8") as f: data = json.load(f)
    pts = [(float(a), float(b)) for a, b in data.get("points", [])]
    out = json.dumps({"spline": build_spline(pts, int(data.get("subdiv", 8)))}, ensure_ascii=False)
    if len(argv) >= 3:
        with open(argv[2], "w", encoding="utf-8") as f: f.write(out)
    else: print(out)
    return 0

if __name__ == "__main__": sys.exit(main())