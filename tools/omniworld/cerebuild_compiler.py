#!/usr/bin/env python3
"""cerebuild_compiler.py: CereBuild 3D IR deterministic compiler (CPU-only, zero CUDA)."""
from __future__ import annotations
import json, math, sys
from typing import Any

def compile_cerebuild_3d_ir(ir: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(ir, dict): raise ValueError("invalid IR")
    verts = ir.get("vertices", []); tris = ir.get("triangles", [])
    if not isinstance(verts, list) or not isinstance(tris, list): raise ValueError("bad IR shape")
    area = 0.0; lat = 0.0
    for t in tris:
        if not isinstance(t, (list, tuple)) or len(t) != 3: continue
        a, b, c = (verts[i] for i in t)
        area += 0.5 * abs((b[0]-a[0])*(c[1]-a[1]) - (c[0]-a[0])*(b[1]-a[1]))
        d = math.dist(a, b) + math.dist(b, c) + math.dist(c, a)
        lat += math.floor(d)
    return {"ok": True, "vertex_count": len(verts), "triangle_count": len(tris),
            "projected_area": round(area, 4), "perimeter_lat": lat}

def run_self_test() -> dict[str, Any]:
    r = compile_cerebuild_3d_ir({"vertices": [[0,0],[1,0],[0,1]], "triangles": [[0,1,2]]})
    assert r["ok"] and abs(r["projected_area"] - 0.5) < 1e-9
    return {"self_test": "PASS", "passed": 1, "failed": 0}

def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--self-test" in argv: print(json.dumps(run_self_test())); return 0
    if len(argv) < 2: print("usage: cerebuild_compiler.py <input.json> [out.json]"); return 2
    with open(argv[1], "r", encoding="utf-8") as f: ir = json.load(f)
    out = json.dumps(compile_cerebuild_3d_ir(ir), ensure_ascii=False)
    if len(argv) >= 3:
        with open(argv[2], "w", encoding="utf-8") as f: f.write(out)
    else: print(out)
    return 0

if __name__ == "__main__": sys.exit(main())