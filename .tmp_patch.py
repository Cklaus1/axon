import re

f = "crates/axon-metal/src/world_kernels.rs"
src = open(f).read()

# --- RK4: replace div-based loop with inv_ml2 approach + 2x unroll ---
rk4_old = '''    let n = theta.len();
    let ml2 = m * l * l;
    let v_mgl: __m512 = _mm512_set1_ps(m * g * l);
    let v_ml2: __m512 = _mm512_set1_ps(ml2);
    let v_b: __m512 = _mm512_set1_ps(b);
    let v_dt: __m512 = _mm512_set1_ps(dt);
    let v_half_dt: __m512 = _mm512_set1_ps(0.5 * dt);
    let v_dt6: __m512 = _mm512_set1_ps(dt / 6.0);
    let v_two: __m512 = _mm512_set1_ps(2.0);
    let v_wrap_2pi: __m512 = _mm512_set1_ps(2.0 * std::f32::consts::PI);
    let v_inv2pi: __m512 = _mm512_set1_ps(1.0 / (2.0 * std::f32::consts::PI));
    let mut i = 0usize;
    while i + 16 <= n {'''

rk4_new = '''    let n = theta.len();
    let ml2 = m * l * l;
    let inv_ml2 = 1.0f32 / ml2;
    let v_inv_ml2: __m512 = _mm512_set1_ps(inv_ml2);
    let v_g_over_l: __m512 = _mm512_set1_ps(g / l);
    let v_b_over_ml2: __m512 = _mm512_set1_ps(b * inv_ml2);
    let v_mgl_over_ml2: __m512 = _mm512_set1_ps(m * g * l * inv_ml2);
    let v_dt: __m512 = _mm512_set1_ps(dt);
    let v_half_dt: __m512 = _mm512_set1_ps(0.5 * dt);
    let v_dt6: __m512 = _mm512_set1_ps(dt / 6.0);
    let v_two: __m512 = _mm512_set1_ps(2.0);
    let v_wrap_2pi: __m512 = _mm512_set1_ps(2.0 * std::f32::consts::PI);
    let v_inv2pi: __m512 = _mm512_set1_ps(1.0 / (2.0 * std::f32::consts::PI));
    let v_pi: __m512 = _mm512_set1_ps(std::f32::consts::PI);
    let mut i = 0usize;
    // 2x-unrolled 32-lane main loop
    while i + 32 <= n {'''

src = src.replace(rk4_old, rk4_new, 1)
open(f, "w").write(src)
print("Phase 1 done: preamble replaced")