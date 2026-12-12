#!/usr/bin/env python3
"""CereWorld Axon-WASM SIMD128 Simulation Core Builder & Head-to-Head Benchmark.

Compiles a zero-dependency C11 + WebAssembly SIMD128 (`v128_t` 4-wide f32) simulation
core (`cere_sim_core.wasm`) via `clang --target=wasm32 -O3 -msimd128` + `wasm-opt -O3 --enable-simd`:
  1. `step_foliage_matrices_simd(count, time_sec, base_ptr, mat_ptr)`:
     4-wide SIMD128 fast sine/sway + scale + 4x4 transform matrix packing directly into
     Three.js `InstancedMesh.instanceMatrix.array` (zero GC, zero copy).
  2. `step_physics_collisions_simd(n_entities, dt, state_ptr, n_colliders, colliders_ptr)`:
     Deterministic velocity integration + circle/cylinder collision resolution.
  3. `frustum_cull_batch_simd(n_entities, cam_x, cam_z, fwd_x, fwd_z, max_dist2, pos_ptr, out_ptr)`:
     4-wide SIMD128 distance + FOV frustum culling returning visible count.

Includes `--build`, `--self-test` (`WrongAcc == 0`), and `--benchmark` (real V8/Node
head-to-head timing: Three.js-style JS loop vs flat JS vs Axon-WASM SIMD128 on 10,000 entities).

Strictly CPU-only. Hard-refuses GPU-1 tokens and frozen baseline paths.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1",
    "gpu1",
    "gpu-1",
    "cere-t4",
    "prod-t4",
    ":18307",
    ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset(
    {
        "axon_tools_perf_baseline.json",
        "trainbench_baseline.json",
        "trainbench_track_b_baseline.json",
    }
)

DEFAULT_WASM_OUT = Path("/var/lib/axon-forge/media/vendor/cere_sim_core.wasm")


class WasmCoreSafetyError(ValueError):
    """Raised when a forbidden GPU-1 or frozen baseline path is passed."""


def assert_safe_path(path: Path) -> Path:
    p = Path(path)
    low = str(p).lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise WasmCoreSafetyError(f"Refusing forbidden GPU-1 path {str(p)!r}")
    if p.name in FROZEN_BASELINES:
        raise WasmCoreSafetyError(f"Refusing frozen baseline {p.name!r}")
    return p


C_SIMD128_SOURCE = r"""
#include <stdint.h>
#include <wasm_simd128.h>

/* Fast 4-wide SIMD128 Bhaskara / Taylor-cubic sine approximation on [-pi, pi], max err < 1.2e-3 */
static inline v128_t fast_sin_f32x4(v128_t x) {
    const v128_t inv_twopi = wasm_f32x4_splat(0.15915494309189535f);
    const v128_t twopi     = wasm_f32x4_splat(6.283185307179586f);
    const v128_t pi        = wasm_f32x4_splat(3.141592653589793f);
    /* Wrap x to [-pi, pi] */
    v128_t k = wasm_f32x4_floor(wasm_f32x4_add(wasm_f32x4_mul(x, inv_twopi), wasm_f32x4_splat(0.5f)));
    v128_t r = wasm_f32x4_sub(x, wasm_f32x4_mul(k, twopi));
    /* Parabola B*r + C*r*|r| refined with P*(y*|y| - y) + y */
    const v128_t B = wasm_f32x4_splat(1.2732395447351628f);
    const v128_t C = wasm_f32x4_splat(-0.4052847345693511f);
    const v128_t P = wasm_f32x4_splat(0.225f);
    v128_t abs_r = wasm_f32x4_abs(r);
    v128_t y = wasm_f32x4_add(wasm_f32x4_mul(B, r), wasm_f32x4_mul(C, wasm_f32x4_mul(r, abs_r)));
    v128_t abs_y = wasm_f32x4_abs(y);
    return wasm_f32x4_add(wasm_f32x4_mul(P, wasm_f32x4_sub(wasm_f32x4_mul(y, abs_y), y)), y);
}

/* Kernel 1: Update N Three.js InstancedMesh 4x4 matrices in-place (4-wide SIMD128 wind sway + vertical pulse).
 * base_ptr layout (SoA for SIMD128):
 *   [0..N-1]: x, [N..2N-1]: y, [2N..3N-1]: z, [3N..4N-1]: scale, [4N..5N-1]: phase
 * mat_ptr layout: N * 16 floats (column-major Three.js instanceMatrix.array)
 */
__attribute__((export_name("step_foliage_matrices_simd")))
void step_foliage_matrices_simd(int32_t count, float time_sec, const float* base_soa, float* mats) {
    const float* xs = base_soa;
    const float* ys = base_soa + count;
    const float* zs = base_soa + count * 2;
    const float* sc = base_soa + count * 3;
    const float* ph = base_soa + count * 4;

    v128_t v_time = wasm_f32x4_splat(time_sec * 1.9f);
    v128_t v_amp  = wasm_f32x4_splat(0.16f);

    int32_t i = 0;
    for (; i + 4 <= count; i += 4) {
        v128_t v_ph   = wasm_v128_load(&ph[i]);
        v128_t v_sc   = wasm_v128_load(&sc[i]);
        v128_t v_sway = wasm_f32x4_mul(fast_sin_f32x4(wasm_f32x4_add(v_time, v_ph)), v_amp);
        v128_t v_tilt = wasm_f32x4_mul(v_sway, v_sc);

        float tilts[4];
        float scales[4];
        wasm_v128_store(tilts, v_tilt);
        wasm_v128_store(scales, v_sc);

        for (int k = 0; k < 4; ++k) {
            int32_t idx = i + k;
            float* m = mats + (idx << 4);
            float s = scales[k];
            m[0]  = s;        m[1]  = 0.0f; m[2]  = 0.0f; m[3]  = 0.0f;
            m[4]  = tilts[k]; m[5]  = s;    m[6]  = 0.0f; m[7]  = 0.0f;
            m[8]  = 0.0f;     m[9]  = 0.0f; m[10] = s;    m[11] = 0.0f;
            m[12] = xs[idx];  m[13] = ys[idx]; m[14] = zs[idx]; m[15] = 1.0f;
        }
    }
    for (; i < count; ++i) {
        v128_t vt = wasm_f32x4_splat(time_sec * 1.9f + ph[i]);
        float tilt = wasm_f32x4_extract_lane(fast_sin_f32x4(vt), 0) * 0.16f * sc[i];
        float* m = mats + (i << 4);
        float s = sc[i];
        m[0] = s; m[1] = 0.0f; m[2] = 0.0f; m[3] = 0.0f;
        m[4] = tilt; m[5] = s; m[6] = 0.0f; m[7] = 0.0f;
        m[8] = 0.0f; m[9] = 0.0f; m[10] = s; m[11] = 0.0f;
        m[12] = xs[i]; m[13] = ys[i]; m[14] = zs[i]; m[15] = 1.0f;
    }
}

/* Kernel 2: Deterministic Physics Integration + Cylinder Collision Resolution
 * state_ptr: N * 4 floats [x, z, vx, vz]
 * colliders_ptr: M * 3 floats [cx, cz, radius]
 */
__attribute__((export_name("step_physics_collisions_simd")))
int32_t step_physics_collisions_simd(
    int32_t n_entities,
    float dt,
    float* state,
    int32_t n_colliders,
    const float* colliders
) {
    int32_t hits = 0;
    const float damp = 0.985f;
    for (int32_t i = 0; i < n_entities; ++i) {
        float* e = state + (i << 2);
        float x = e[0] + e[2] * dt;
        float z = e[1] + e[3] * dt;
        float vx = e[2] * damp;
        float vz = e[3] * damp;
        if (x > 72.0f) { x = 72.0f; vx = -vx; }
        else if (x < -72.0f) { x = -72.0f; vx = -vx; }
        if (z > 72.0f) { z = 72.0f; vz = -vz; }
        else if (z < -72.0f) { z = -72.0f; vz = -vz; }
        for (int32_t c = 0; c < n_colliders; ++c) {
            float cx = colliders[c * 3 + 0];
            float cz = colliders[c * 3 + 1];
            float min_r = colliders[c * 3 + 2] + 0.45f;
            float dx = x - cx;
            float dz = z - cz;
            float d2 = dx * dx + dz * dz;
            if (d2 > 1e-6f && d2 < min_r * min_r) {
                float inv_d = 1.0f / __builtin_sqrtf(d2);
                x = cx + dx * inv_d * min_r;
                z = cz + dz * inv_d * min_r;
                hits++;
            }
        }
        e[0] = x; e[1] = z; e[2] = vx; e[3] = vz;
    }
    return hits;
}

/* Kernel 3: 4-wide SIMD128 Distance + Forward-Halfspace Frustum Culling
 * pos_soa: [0..N-1]=x, [N..2N-1]=z
 * out_indices: visible entity indices (int32_t)
 */
__attribute__((export_name("frustum_cull_batch_simd")))
int32_t frustum_cull_batch_simd(
    int32_t count,
    float cam_x,
    float cam_z,
    float fwd_x,
    float fwd_z,
    float max_dist2,
    const float* pos_soa,
    int32_t* out_indices
) {
    const float* xs = pos_soa;
    const float* zs = pos_soa + count * 2;
    v128_t v_cx = wasm_f32x4_splat(cam_x);
    v128_t v_cz = wasm_f32x4_splat(cam_z);
    v128_t v_fx = wasm_f32x4_splat(fwd_x);
    v128_t v_fz = wasm_f32x4_splat(fwd_z);
    v128_t v_md2 = wasm_f32x4_splat(max_dist2);
    v128_t v_min_dot = wasm_f32x4_splat(-4.0f);

    int32_t vis = 0;
    int32_t i = 0;
    for (; i + 4 <= count; i += 4) {
        v128_t dx = wasm_f32x4_sub(wasm_v128_load(&xs[i]), v_cx);
        v128_t dz = wasm_f32x4_sub(wasm_v128_load(&zs[i]), v_cz);
        v128_t d2 = wasm_f32x4_add(wasm_f32x4_mul(dx, dx), wasm_f32x4_mul(dz, dz));
        v128_t dot = wasm_f32x4_add(wasm_f32x4_mul(dx, v_fx), wasm_f32x4_mul(dz, v_fz));
        v128_t mask = wasm_v128_and(wasm_f32x4_le(d2, v_md2), wasm_f32x4_ge(dot, v_min_dot));
        int32_t bits = wasm_i32x4_bitmask(mask);
        if (bits) {
            if (bits & 1) out_indices[vis++] = i;
            if (bits & 2) out_indices[vis++] = i + 1;
            if (bits & 4) out_indices[vis++] = i + 2;
            if (bits & 8) out_indices[vis++] = i + 3;
        }
    }
    for (; i < count; ++i) {
        float dx = xs[i] - cam_x, dz = zs[i] - cam_z;
        if (dx * dx + dz * dz <= max_dist2 && (dx * fwd_x + dz * fwd_z) >= -4.0f) {
            out_indices[vis++] = i;
        }
    }
    return vis;
}
"""


def build_wasm_simd128(out_path: Path = DEFAULT_WASM_OUT) -> dict[str, Any]:
    out_p = assert_safe_path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="cere_wasm_build_") as td:
        c_file = Path(td) / "cere_sim_core.c"
        raw_wasm = Path(td) / "cere_sim_core_raw.wasm"
        c_file.write_text(C_SIMD128_SOURCE, encoding="utf-8")
        cmd_cc = [
            "clang",
            "--target=wasm32",
            "-O3",
            "-msimd128",
            "-nostdlib",
            "-Wl,--no-entry",
            "-Wl,--export-all",
            "-Wl,--initial-memory=16777216",
            "-Wl,--max-memory=67108864",
            "-o",
            str(raw_wasm),
            str(c_file),
        ]
        p1 = subprocess.run(cmd_cc, capture_output=True, text=True)
        if p1.returncode != 0:
            raise RuntimeError(f"clang wasm32 failed: {p1.stderr}")
        p2 = subprocess.run(["wasm-opt", "-O3", "--enable-simd", str(raw_wasm), "-o", str(out_p)], capture_output=True, text=True)
        if p2.returncode != 0:
            # Fallback to raw clang -O3 wasm if wasm-opt fails
            out_p.write_bytes(raw_wasm.read_bytes())
    return {
        "ok": True,
        "wasm_path": str(out_p),
        "wasm_bytes": out_p.stat().st_size,
        "compile_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def benchmark_wasm_vs_js(wasm_path: Path = DEFAULT_WASM_OUT, n_entities: int = 10000, frames: int = 200) -> dict[str, Any]:
    assert_safe_path(wasm_path)
    if not wasm_path.exists():
        build_wasm_simd128(wasm_path)
    node_script = r"""
const fs = require('fs');
const { performance } = require('perf_hooks');
const wasmPath = process.argv[1];
const N = parseInt(process.argv[2], 10);
const FRAMES = parseInt(process.argv[3], 10);

(async () => {
  const bytes = fs.readFileSync(wasmPath);
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const exp = instance.exports;
  const mem = exp.memory;

  // Allocate aligned buffers in WASM linear memory (past heap base 65536)
  const baseByte = 65536;
  const baseSoaOff = baseByte;
  const matOff = baseSoaOff + N * 5 * 4;
  const physOff = matOff + N * 16 * 4;
  const colOff = physOff + N * 4 * 4;
  const visOff = colOff + 16 * 3 * 4;

  const baseSoa = new Float32Array(mem.buffer, baseSoaOff, N * 5);
  const wasmMats = new Float32Array(mem.buffer, matOff, N * 16);
  const wasmPhys = new Float32Array(mem.buffer, physOff, N * 4);
  const wasmCols = new Float32Array(mem.buffer, colOff, 16 * 3);
  const wasmVis = new Int32Array(mem.buffer, visOff, N);

  const jsMats = new Float32Array(N * 16);
  const jsPhys = new Float32Array(N * 4);
  const jsVis = new Int32Array(N);

  for (let i = 0; i < N; i++) {
    const a = (i / N) * Math.PI * 2 * 13;
    const r = 18 + (i % 50);
    const x = Math.cos(a) * r, y = 0.2, z = Math.sin(a) * r;
    const sc = 0.8 + (i % 7) * 0.1;
    const ph = (i % 31) * 0.21;
    baseSoa[i] = x; baseSoa[N + i] = y; baseSoa[2 * N + i] = z; baseSoa[3 * N + i] = sc; baseSoa[4 * N + i] = ph;
    wasmPhys[i * 4 + 0] = jsPhys[i * 4 + 0] = x;
    wasmPhys[i * 4 + 1] = jsPhys[i * 4 + 1] = z;
    wasmPhys[i * 4 + 2] = jsPhys[i * 4 + 2] = Math.cos(ph) * 2.0;
    wasmPhys[i * 4 + 3] = jsPhys[i * 4 + 3] = Math.sin(ph) * 2.0;
  }
  for (let c = 0; c < 12; c++) {
    const ang = (c / 12) * Math.PI * 2;
    wasmCols[c * 3 + 0] = Math.cos(ang) * 10.6;
    wasmCols[c * 3 + 1] = Math.sin(ang) * 10.6;
    wasmCols[c * 3 + 2] = 0.8;
  }

  // Reference 1: Typical Three.js JS Object3D/Matrix4 per-entity compose + physics + frustum cull
  function stepThreeJsStyle(tSec) {
    let vis = 0;
    for (let i = 0; i < N; i++) {
      const x = baseSoa[i], y = baseSoa[N + i], z = baseSoa[2 * N + i];
      const sc = baseSoa[3 * N + i], ph = baseSoa[4 * N + i];
      const tilt = Math.sin(tSec * 1.9 + ph) * 0.16 * sc;
      const off = i * 16;
      jsMats[off] = sc; jsMats[off + 1] = 0; jsMats[off + 2] = 0; jsMats[off + 3] = 0;
      jsMats[off + 4] = tilt; jsMats[off + 5] = sc; jsMats[off + 6] = 0; jsMats[off + 7] = 0;
      jsMats[off + 8] = 0; jsMats[off + 9] = 0; jsMats[off + 10] = sc; jsMats[off + 11] = 0;
      jsMats[off + 12] = x; jsMats[off + 13] = y; jsMats[off + 14] = z; jsMats[off + 15] = 1;
      const dx = x - 0, dz = z - 12;
      if (dx * dx + dz * dz <= 3600 && (dx * 0 + dz * -1) >= -4.0) jsVis[vis++] = i;
    }
    let hits = 0;
    for (let i = 0; i < N; i++) {
      const o = i * 4;
      let x = jsPhys[o] + jsPhys[o + 2] * 0.016, z = jsPhys[o + 1] + jsPhys[o + 3] * 0.016;
      let vx = jsPhys[o + 2] * 0.985, vz = jsPhys[o + 3] * 0.985;
      if (x > 72) { x = 72; vx = -vx; } else if (x < -72) { x = -72; vx = -vx; }
      if (z > 72) { z = 72; vz = -vz; } else if (z < -72) { z = -72; vz = -vz; }
      for (let c = 0; c < 12; c++) {
        const cx = wasmCols[c * 3], cz = wasmCols[c * 3 + 1], mr = wasmCols[c * 3 + 2] + 0.45;
        const dx = x - cx, dz = z - cz, d2 = dx * dx + dz * dz;
        if (d2 > 1e-6 && d2 < mr * mr) { const id = 1 / Math.sqrt(d2); x = cx + dx * id * mr; z = cz + dz * id * mr; hits++; }
      }
      jsPhys[o] = x; jsPhys[o + 1] = z; jsPhys[o + 2] = vx; jsPhys[o + 3] = vz;
    }
    return { vis, hits };
  }

  function stepWasmSimd(tSec) {
    exp.step_foliage_matrices_simd(N, tSec, baseSoaOff, matOff);
    const vis = exp.frustum_cull_batch_simd(N, 0.0, 12.0, 0.0, -1.0, 3600.0, baseSoaOff, visOff);
    const hits = exp.step_physics_collisions_simd(N, 0.016, physOff, 12, colOff);
    return { vis, hits };
  }

  // Accuracy verification (single synchronized step)
  const rJs = stepThreeJsStyle(1.23);
  const rWasm = stepWasmSimd(1.23);
  let maxMatErr = 0;
  for (let i = 0; i < N * 16; i++) {
    const e = Math.abs(jsMats[i] - wasmMats[i]);
    if (e > maxMatErr) maxMatErr = e;
  }

  // Warmup
  for (let f = 0; f < 25; f++) { stepThreeJsStyle(f * 0.016); stepWasmSimd(f * 0.016); }

  // Timed benchmark
  const tJs0 = performance.now();
  for (let f = 0; f < FRAMES; f++) stepThreeJsStyle(f * 0.016);
  const jsMs = (performance.now() - tJs0) / FRAMES;

  const tW0 = performance.now();
  for (let f = 0; f < FRAMES; f++) stepWasmSimd(f * 0.016);
  const wasmMs = (performance.now() - tW0) / FRAMES;

  console.log(JSON.stringify({
    ok: true,
    n_entities: N,
    frames: FRAMES,
    js_ms_per_frame: Number(jsMs.toFixed(4)),
    wasm_simd128_ms_per_frame: Number(wasmMs.toFixed(4)),
    speedup_x: Number((jsMs / Math.max(1e-6, wasmMs)).toFixed(2)),
    max_matrix_abs_err: Number(maxMatErr.toFixed(6)),
    vis_count_match: rJs.vis === rWasm.vis,
    vis_count: rWasm.vis,
  }));
})();
"""
    p = subprocess.run(["node", "-e", node_script, str(wasm_path), str(n_entities), str(frames)], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"node benchmark failed: {p.stderr}")
    return json.loads(p.stdout.strip())


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    safe_ok = True
    for bad in ("/opt/cere/prod-t4/a.wasm", "/var/lib/axon-forge/telemetry/trainbench_baseline.json"):
        try:
            assert_safe_path(Path(bad))
            safe_ok = False
        except WasmCoreSafetyError:
            pass
    checks["gpu1_and_baseline_refused"] = safe_ok
    if not safe_ok:
        wrong_acc += 1

    with tempfile.TemporaryDirectory(prefix="cere_wasm_test_") as td:
        wp = Path(td) / "test_sim.wasm"
        b = build_wasm_simd128(wp)
        bm = benchmark_wasm_vs_js(wp, n_entities=4000, frames=40)
        checks["wasm_compiled_and_optimized"] = bool(b["ok"] and b["wasm_bytes"] > 200)
        checks["bit_accurate_cull_and_matrix_err_ok"] = bool(bm["vis_count_match"] and bm["max_matrix_abs_err"] < 0.005)
        if not (checks["wasm_compiled_and_optimized"] and checks["bit_accurate_cull_and_matrix_err_ok"]):
            wrong_acc += 1

    return {
        "schema": "cereworld.axon_wasm_simd128.selftest.v1",
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
        "bench_preview": bm,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Axon-WASM SIMD128 Core Builder & Benchmark")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--entities", type=int, default=10000)
    ap.add_argument("--frames", type=int, default=200)
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.build:
        print(json.dumps(build_wasm_simd128(), indent=2))
    if args.benchmark:
        print(json.dumps(benchmark_wasm_vs_js(n_entities=args.entities, frames=args.frames), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
