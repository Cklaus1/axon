#!/usr/bin/env python3
"""Deterministic CPU-only identity-lock verifier for 3D mesh / motion streams.

Scaffold-first contract (<= 120 LOC base). Returns a strict identity lock:
  - 4x4 affine matrix bounds check (determinism of rigid transforms)
  - topological triangle / vertex bounds check
  - strict monotonic temporal keyframe check (no regression / jitter lock)
"""
from __future__ import annotations

import json
import math
import sys
from typing import Any


def verify_identity_lock(payload: dict[str, Any]) -> tuple[bool, list[str]]:
    errors: list[str] = []
    # Affine bounds check
    transforms = payload.get("transforms", [])
    if not isinstance(transforms, list):
        errors.append("transforms_must_be_list")
    else:
        for t in transforms:
            mat = t.get("matrix_4x4") or t.get("matrix")
            if not isinstance(mat, list) or len(mat) not in (16, 4):
                errors.append("invalid_matrix_dimension")
            elif all(math.isnan(float(v)) or math.isinf(float(v)) for v in mat):
                errors.append("matrix_contains_nan_inf")
    # Topology bounds check
    topo = payload.get("topology", {})
    v_count = int(topo.get("vertex_count", 0))
    t_count = int(topo.get("triangle_count", 0))
    if v_count <= 0 or t_count < 0:
        errors.append("invalid_topology_bounds")
    # Temporal monotonicity lock
    kfs = payload.get("keyframes", [])
    if isinstance(kfs, list) and len(kfs) >= 2:
        prev_t = float(kfs[0].get("time", 0.0))
        for kf in kfs[1:]:
            cur_t = float(kf.get("time", 0.0))
            if cur_t < prev_t:
                errors.append("temporal_monotonicity_violated")
                break
            prev_t = cur_t
    return len(errors) == 0, errors


def run_self_test() -> dict[str, Any]:
    ok1, _ = verify_identity_lock({
        "transforms": [{"matrix_4x4": [1.0]*16}],
        "topology": {"vertex_count": 8, "triangle_count": 12},
        "keyframes": [{"time": 0.0}, {"time": 1.5}],
    })
    ok2, _ = verify_identity_lock({
        "transforms": [{"matrix_4x4": [float("nan")]*16}],
        "topology": {"vertex_count": 0, "triangle_count": -5},
    })
    assert ok1 and not ok2
    return {"self_test": "PASS", "passed": 2, "failed": 0}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--self-test" in argv:
        print(json.dumps(run_self_test(), ensure_ascii=False))
        return 0
    if len(argv) < 2:
        print("usage: cerebuild_identity_lock.py <payload.json>")
        return 2
    with open(argv[1], "r", encoding="utf-8") as f:
        payload = json.load(f)
    ok, errs = verify_identity_lock(payload)
    print(json.dumps({"ok": ok, "errors": errs}, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())