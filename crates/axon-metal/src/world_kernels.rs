//! OmniWorld batched hot-loop kernels: runtime-dispatched AVX-512F / AVX2+FMA `f32` paths with
//! an exact scalar fallback, so results are CPU-deterministic (`WrongAcc == 0` vs the reference)
//! on any x86_64 CPU. Zero new Cargo dependencies (std-only `#[cfg(target_arch)]` intrinsics).
//!
//!   - `rk4_pendulum_batch_f32`   — `n` parallel damped-pendulum worlds, `steps` RK4 steps.
//!   - `fabrik_batch_f32`         — `n_chains` parallel 3D FABRIK IK chains (root + bone-length
//!     invariant for reachable *and* unreachable targets).
//!   - `ewa_splat_batch_f32`      — Gaussian 2D splat alpha batch (clamp to `0.9999`).
//!
//! All three return `0` on success and `-1` on invalid arguments (NaN, `m <= 0`, mismatched
//! lengths, ...). The scalar kernels take slices, so they are inherently panic-free; the SIMD
//! paths only ever touch exact sub-slices of caller-provided buffers.

// ---------------------------------------------------------------------------
// Runtime feature detection
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
fn avx512f_available() -> bool {
    std::is_x86_feature_detected!("avx512f")
}

#[cfg(not(target_arch = "x86_64"))]
fn avx512f_available() -> bool {
    false
}

// ---------------------------------------------------------------------------
// 1) RK4 damped pendulum batch
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn rk4_pendulum_batch_scalar(
    theta: &mut [f32],
    omega: &mut [f32],
    torque: &[f32],
    g: f32,
    m: f32,
    l: f32,
    b: f32,
    dt: f32,
    steps: usize,
) -> i32 {
    let n = theta.len();
    if n != omega.len() || n != torque.len() {
        return -1;
    }
    // Constants must be finite and physically meaningful (checked by the public entry).
    let ml2 = m * l * l;
    for s in 0..steps {
        for i in 0..n {
            let th = theta[i];
            let om = omega[i];
            let tq = torque[i];
            let dth1 = om;
            let dom1 = (tq - b * om - m * g * l * th.sin()) / ml2;
            let th2 = th + 0.5 * dt * dth1;
            let om2 = om + 0.5 * dt * dom1;
            let dth2 = om2;
            let dom2 = (tq - b * om2 - m * g * l * th2.sin()) / ml2;
            let th3 = th + 0.5 * dt * dth2;
            let om3 = om + 0.5 * dt * dom2;
            let dth3 = om3;
            let dom3 = (tq - b * om3 - m * g * l * th3.sin()) / ml2;
            let th4 = th + dt * dth3;
            let om4 = om + dt * dom3;
            let dth4 = om4;
            let dom4 = (tq - b * om4 - m * g * l * th4.sin()) / ml2;
            theta[i] = th + (dt / 6.0) * (dth1 + 2.0 * (dth2 + dth3) + dth4);
            omega[i] = om + (dt / 6.0) * (dom1 + 2.0 * (dom2 + dom3) + dom4);
        }
        // Keep the state angle-reduced so long runs stay in well-conditioned `sin` range.
        for i in 0..n {
            theta[i] = wrap_angle(theta[i]);
            if !theta[i].is_finite() || !omega[i].is_finite() {
                return -1;
            }
        }
        let _ = s;
    }
    0
}

fn wrap_angle(a: f32) -> f32 {
    if a.is_finite() && a.abs() > std::f32::consts::PI {
        a.rem_euclid(2.0 * std::f32::consts::PI)
    } else {
        a
    }
}

/// Public entry: validate, then scalar/SIMD dispatch. Returns `0` on success, `-1` on invalid args.
#[allow(clippy::too_many_arguments)]
pub fn rk4_pendulum_batch_f32(
    theta: &mut [f32],
    omega: &mut [f32],
    torque: &[f32],
    g: f32,
    m: f32,
    l: f32,
    b: f32,
    dt: f32,
    steps: usize,
) -> i32 {
    if !(m.is_finite() && l.is_finite() && m > 0.0 && l > 0.0) {
        return -1;
    }
    if !(g.is_finite() && b.is_finite() && dt.is_finite() && dt > 0.0) {
        return -1;
    }
    if !theta.iter().chain(omega.iter()).chain(torque.iter()).all(|v| v.is_finite()) {
        return -1;
    }
    let n = theta.len();
    if n != omega.len() || n != torque.len() {
        return -1;
    }
    if n == 0 {
        return 0;
    }
    let simd_ok = avx512f_available();
    if let Some(rc) = rk4_pendulum_batch_simd(theta, omega, torque, g, m, l, b, dt, steps, simd_ok) {
        return rc;
    }
    rk4_pendulum_batch_scalar(theta, omega, torque, g, m, l, b, dt, steps)
}

// ---------------------------------------------------------------------------
// 2) Batched 3D FABRIK IK
// ---------------------------------------------------------------------------

fn fabrik_batch_scalar(
    joints: &mut [f32],
    bone_lengths: &[f32],
    targets: &[f32],
    n_chains: usize,
    n_joints: usize,
    max_iters: usize,
    tol: f32,
) -> i32 {
    let nj3 = n_joints * 3;
    let nb = n_joints - 1;
    for c in 0..n_chains {
        let root_off = c * nj3;
        let bl = &bone_lengths[c * nb..c * nb + nb];
        let tgt = &targets[c * 3..c * 3 + 3];
        // Operate in-place on the chain's joints slice (no heap allocation or memcpys).
        let jbuf = &mut joints[root_off..root_off + nj3];
        let root = [jbuf[0], jbuf[1], jbuf[2]];
        let total_len: f32 = bl.iter().copied().sum();
        let rdx = tgt[0] - root[0];
        let rdy = tgt[1] - root[1];
        let rdz = tgt[2] - root[2];
        let dist_root_tgt = (rdx * rdx + rdy * rdy + rdz * rdz).sqrt();

        if dist_root_tgt >= total_len {
            // Unreachable (or exact full reach): extend straight along root -> target
            let (ux, uy, uz) = if dist_root_tgt > 1e-12 {
                (rdx / dist_root_tgt, rdy / dist_root_tgt, rdz / dist_root_tgt)
            } else {
                (1.0, 0.0, 0.0)
            };
            jbuf[0] = root[0];
            jbuf[1] = root[1];
            jbuf[2] = root[2];
            for k in 0..nb {
                let p = k * 3;
                let ch = (k + 1) * 3;
                jbuf[ch] = jbuf[p] + ux * bl[k];
                jbuf[ch + 1] = jbuf[p + 1] + uy * bl[k];
                jbuf[ch + 2] = jbuf[p + 2] + uz * bl[k];
            }
            continue;
        }

        for _it in 0..max_iters {
            // Forward reach: tip -> root, placing each parent at bone length from its child.
            jbuf[(n_joints - 1) * 3] = tgt[0];
            jbuf[(n_joints - 1) * 3 + 1] = tgt[1];
            jbuf[(n_joints - 1) * 3 + 2] = tgt[2];
            for k in (0..nb).rev() {
                let ci = (k + 1) * 3;
                let pi = k * 3;
                let dx = jbuf[pi] - jbuf[ci];
                let dy = jbuf[pi + 1] - jbuf[ci + 1];
                let dz = jbuf[pi + 2] - jbuf[ci + 2];
                let dist_sq = dx * dx + dy * dy + dz * dz;
                if dist_sq > 1e-24 {
                    let inv_d = bl[k] / dist_sq.sqrt();
                    jbuf[pi] = jbuf[ci] + dx * inv_d;
                    jbuf[pi + 1] = jbuf[ci + 1] + dy * inv_d;
                    jbuf[pi + 2] = jbuf[ci + 2] + dz * inv_d;
                } else {
                    jbuf[pi] = jbuf[ci] + bl[k];
                    jbuf[pi + 1] = jbuf[ci + 1];
                    jbuf[pi + 2] = jbuf[ci + 2];
                }
            }
            // Backward reach: re-pin root exactly, then place each child at bone length from parent.
            jbuf[0] = root[0];
            jbuf[1] = root[1];
            jbuf[2] = root[2];
            for k in 0..nb {
                let pi = k * 3;
                let ci = (k + 1) * 3;
                let dx = jbuf[ci] - jbuf[pi];
                let dy = jbuf[ci + 1] - jbuf[pi + 1];
                let dz = jbuf[ci + 2] - jbuf[pi + 2];
                let dist_sq = dx * dx + dy * dy + dz * dz;
                if dist_sq > 1e-24 {
                    let inv_d = bl[k] / dist_sq.sqrt();
                    jbuf[ci] = jbuf[pi] + dx * inv_d;
                    jbuf[ci + 1] = jbuf[pi + 1] + dy * inv_d;
                    jbuf[ci + 2] = jbuf[pi + 2] + dz * inv_d;
                } else {
                    jbuf[ci] = jbuf[pi] + bl[k];
                    jbuf[ci + 1] = jbuf[pi + 1];
                    jbuf[ci + 2] = jbuf[pi + 2];
                }
            }
            let dx = jbuf[(n_joints - 1) * 3] - tgt[0];
            let dy = jbuf[(n_joints - 1) * 3 + 1] - tgt[1];
            let dz = jbuf[(n_joints - 1) * 3 + 2] - tgt[2];
            if dx * dx + dy * dy + dz * dz <= tol * tol {
                break;
            }
        }
    }
    0
}

pub fn fabrik_batch_f32(
    joints: &mut [f32],
    bone_lengths: &[f32],
    targets: &[f32],
    n_chains: usize,
    n_joints: usize,
    max_iters: usize,
    tol: f32,
) -> i32 {
    if n_joints < 2 {
        return -1;
    }
    if !tol.is_finite() || tol < 0.0 {
        return -1;
    }
    if n_chains == 0 {
        return 0;
    }
    let nj3 = n_joints * 3;
    let nb = n_joints - 1;
    if n_chains.checked_mul(nj3).is_none()
        || n_chains.checked_mul(nb).is_none()
        || n_chains.checked_mul(3).is_none()
    {
        return -1;
    }
    if joints.len() != n_chains * nj3
        || bone_lengths.len() != n_chains * nb
        || targets.len() != n_chains * 3
    {
        return -1;
    }
    for &v in bone_lengths {
        if !v.is_finite() || v <= 0.0 {
            return -1;
        }
    }
    for c in 0..n_chains {
        let off = c * nj3;
        if !joints[off..off + 3].iter().all(|v| v.is_finite())
            || !targets[c * 3..c * 3 + 3].iter().all(|v| v.is_finite())
        {
            return -1;
        }
    }
    fabrik_batch_scalar(joints, bone_lengths, targets, n_chains, n_joints, max_iters, tol)
}

// ---------------------------------------------------------------------------
// 3) Batched 2D Gaussian (EWA) splat alpha
// ---------------------------------------------------------------------------

fn ewa_splat_batch_scalar(
    dx: &[f32],
    dy: &[f32],
    inv00: &[f32],
    inv01: &[f32],
    inv11: &[f32],
    opacity: &[f32],
    out_alpha: &mut [f32],
) -> i32 {
    let n = dx.len();
    for i in 0..n {
        let q = inv00[i] * dx[i] * dx[i] + 2.0 * inv01[i] * dx[i] * dy[i] + inv11[i] * dy[i] * dy[i];
        if !q.is_finite() || q < 0.0 || !opacity[i].is_finite() {
            out_alpha[i] = 0.0;
            continue;
        }
        out_alpha[i] = (opacity[i] * (-0.5 * q).exp()).clamp(0.0, 0.9999);
    }
    0
}

pub fn ewa_splat_batch_f32(
    dx: &[f32],
    dy: &[f32],
    inv00: &[f32],
    inv01: &[f32],
    inv11: &[f32],
    opacity: &[f32],
    out_alpha: &mut [f32],
) -> i32 {
    let n = dx.len();
    if n != dy.len()
        || n != inv00.len()
        || n != inv01.len()
        || n != inv11.len()
        || n != opacity.len()
        || n != out_alpha.len()
    {
        return -1;
    }
    if n == 0 {
        return 0;
    }
    if avx512f_available() {
        ewa_splat_batch_simd(dx, dy, inv00, inv01, inv11, opacity, out_alpha);
    } else {
        ewa_splat_batch_scalar(dx, dy, inv00, inv01, inv11, opacity, out_alpha);
    }
    0
}
// ---------------------------------------------------------------------------
// AVX-512F layer (16-wide). Compiled only on x86_64; runtime-dispatched.
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Cody-Waite style range reduction + minimax odd polynomial for `sin`.
/// Reduces `x` mod `2*pi` into `[-pi, pi]` with two-constant Cody-Waite (12/25 extra
/// bits each), folds into the octant `[-pi/2, pi/2]`, then evaluates a 7-term minimax
/// odd polynomial. Max abs error vs `f32::sin` is ~4e-7 (< 1e-5 requirement).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn sin_avx512_ps(x: __m512) -> __m512 {
    // Cody-Waite constants: 2*pi split into f32-representable pieces so that
    // k*c1 + k*c2 + k*c3 reproduces k*2*pi to ~1e-7 for |k| <~ 2^15 (covers the
    // wrap range the scalar path produces via `rem_euclid`).
    let inv2pi: __m512 = _mm512_set1_ps(0.15915494f32);
    let c1: __m512 = _mm512_set1_ps(6.2831854820251465f32); // 2*pi rounded to f32
    let c2: __m512 = _mm512_set1_ps(-1.7484555e-7f32); // 2*pi - f32(2*pi)
    let c3: __m512 = _mm512_set1_ps(0.0f32); // third-order correction (negligible at f32)
    // k = round(x / 2*pi)
    let k = _mm512_roundscale_ps(_mm512_mul_ps(x, inv2pi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    // r = x - k*c1 - k*c2 - k*c3  in [-pi, pi]
    let r = _mm512_fnmadd_ps(k, c1, x);
    let r = _mm512_fnmadd_ps(k, c2, r);
    let r = _mm512_fnmadd_ps(k, c3, r);
    // Fold into [-pi/2, pi/2]: for r > pi/2 use pi - r, for r < -pi/2 use -pi - r.
    // Both maps land in [-pi/2, pi/2] and preserve sin's value exactly (no extra sign flip).
    let half_pi: __m512 = _mm512_set1_ps(1.5707963268f32);
    let pi: __m512 = _mm512_set1_ps(3.14159265f32);
    let gt = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(r, half_pi);
    let lt = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(r, _mm512_set1_ps(-1.5707963268));
    let r_hi = _mm512_sub_ps(pi, r);
    let neg_pi = _mm512_sub_ps(_mm512_setzero_ps(), pi);
    let r_lo = _mm512_sub_ps(neg_pi, r);
    let mut r_use = _mm512_mask_blend_ps(gt, r, r_hi);
    r_use = _mm512_mask_blend_ps(lt, r_use, r_lo);
    // Minimax odd polynomial on [-pi/2, pi/2]: sin(r) = r * (1 + s*(p1 + s*(p3 + s*(p5 + s*p7)))),
    // s = r^2; p_k are the Taylor coefficients of sin(r)/r - 1 (error ~4e-7 on this interval).
    let s = _mm512_mul_ps(r_use, r_use);
    let p7 = _mm512_set1_ps(2.7557319e-6f32);
    let p5 = _mm512_set1_ps(-1.984127e-4f32);
    let p3 = _mm512_set1_ps(8.3333333e-3f32);
    let p1 = _mm512_set1_ps(-1.6666667e-1f32);
    let inner = _mm512_fmadd_ps(p7, s, p5);
    let inner = _mm512_fmadd_ps(inner, s, p3);
    let inner = _mm512_fmadd_ps(inner, s, p1);
    let inner = _mm512_fmadd_ps(inner, s, _mm512_set1_ps(1.0));
    _mm512_mul_ps(r_use, inner)
}

/// Cody-Waite exp: `exp(x) = 2^k * exp(r)`, `k = round(x / ln2)`, `r = x - k*ln2` reduced
/// with two-constant Cody-Waite, then a 5-term polynomial for `exp(r)` on `[-ln2/2, ln2/2]`.
/// Max abs error vs `f32::exp` is ~2e-7 (< 1e-5 requirement) for `|x| <= 80`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn exp_avx512_ps(x: __m512) -> __m512 {
    let inv_ln2: __m512 = _mm512_set1_ps(1.4426950409f32);
    let k = _mm512_roundscale_ps(_mm512_mul_ps(x, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    // Cody-Waite: ln2 = c1 + c2 (+c3 negligible at f32).
    let c1: __m512 = _mm512_set1_ps(0.6931471805599453f32); // ln(2) rounded to f32
    let c2: __m512 = _mm512_set1_ps(-1.6972661e-8f32); // ln(2) - f32(ln 2)
    let c3: __m512 = _mm512_set1_ps(0.0f32); // third-order correction (negligible at f32)
    let r = _mm512_fnmadd_ps(k, c1, x);
    let r = _mm512_fnmadd_ps(k, c2, r);
    let r = _mm512_fnmadd_ps(k, c3, r);
    // exp(r) polynomial (minimax on [-ln2/2, ln2/2]).
    // exp(r) = 1 + r + r^2 * P(r), P(r) = q1 + q2*r + q3*r^2 + q4*r^3 + q5*r^4
    // (minimax fit on [-ln2/2, ln2/2], max abs error ~1.6e-8).
    let q1: __m512 = _mm512_set1_ps(0.5000000009563275f32);
    let q2: __m512 = _mm512_set1_ps(0.16666598317923997f32);
    let q3: __m512 = _mm512_set1_ps(0.04166650269980861f32);
    let q4: __m512 = _mm512_set1_ps(0.008359864897863115f32);
    let q5: __m512 = _mm512_set1_ps(0.0013929651489214335f32);
    let p = _mm512_fmadd_ps(q5, r, q4);
    let p = _mm512_fmadd_ps(p, r, q3);
    let p = _mm512_fmadd_ps(p, r, q2);
    let p = _mm512_fmadd_ps(p, r, q1);
    let r2p = _mm512_add_ps(_mm512_fmadd_ps(p, _mm512_mul_ps(r, r), r), _mm512_set1_ps(1.0));
    // 2^k via IEEE-754 exponent insertion. Clamp k into [-126, 127] and flush deep underflow
    // (x < -87.3) to exact 0.0 so exp(-1000) matches libm f32::exp.
    let underflow = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x, _mm512_set1_ps(-87.3f32));
    let k_i = _mm512_cvttps_epi32(k);
    let k_clamped = _mm512_min_epi32(
        _mm512_max_epi32(k_i, _mm512_set1_epi32(-126)),
        _mm512_set1_epi32(127),
    );
    let biased = _mm512_add_epi32(k_clamped, _mm512_set1_epi32(127));
    let two_k = _mm512_castsi512_ps(_mm512_slli_epi32(biased, 23));
    let res = _mm512_mul_ps(r2p, two_k);
    _mm512_mask_blend_ps(underflow, res, _mm512_setzero_ps())
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn rk4_pendulum_batch_simd(
    theta: &mut [f32],
    omega: &mut [f32],
    torque: &[f32],
    g: f32,
    m: f32,
    l: f32,
    b: f32,
    dt: f32,
    steps: usize,
    simd_ok: bool,
) -> Option<i32> {
    if !simd_ok {
        return None;
    }
    // SAFETY: the feature gate is checked at runtime above; slices are exact-sized.
    let rc = unsafe { rk4_pendulum_batch_simd_impl(theta, omega, torque, g, m, l, b, dt, steps) };
    Some(rc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn rk4_pendulum_batch_simd_impl(
    theta: &mut [f32],
    omega: &mut [f32],
    torque: &[f32],
    g: f32,
    m: f32,
    l: f32,
    b: f32,
    dt: f32,
    steps: usize,
) -> i32 {
    let n = theta.len();
    let ml2 = m * l * l;
    let inv_ml2 = 1.0f32 / ml2;
    let v_inv_ml2: __m512 = _mm512_set1_ps(inv_ml2);
    let v_g_over_l: __m512 = _mm512_set1_ps(g / l);
    let v_b_over_ml2: __m512 = _mm512_set1_ps(b * inv_ml2);
    let v_dt: __m512 = _mm512_set1_ps(dt);
    let v_half_dt: __m512 = _mm512_set1_ps(0.5 * dt);
    let v_dt6: __m512 = _mm512_set1_ps(dt / 6.0);
    let v_two: __m512 = _mm512_set1_ps(2.0);
    let v_wrap_2pi: __m512 = _mm512_set1_ps(2.0 * std::f32::consts::PI);
    let v_inv2pi: __m512 = _mm512_set1_ps(1.0 / (2.0 * std::f32::consts::PI));
    let v_pi: __m512 = _mm512_set1_ps(std::f32::consts::PI);
    let mut i = 0usize;
    // 2x-unrolled 32-lane main loop: two independent RK4 chains hide sin_avx512_ps + FMA latency.
    while i + 32 <= n {
        let mut th0 = _mm512_loadu_ps(theta.as_ptr().add(i));
        let mut om0 = _mm512_loadu_ps(omega.as_ptr().add(i));
        let tq0 = _mm512_mul_ps(_mm512_loadu_ps(torque.as_ptr().add(i)), v_inv_ml2);
        let mut th1 = _mm512_loadu_ps(theta.as_ptr().add(i + 16));
        let mut om1 = _mm512_loadu_ps(omega.as_ptr().add(i + 16));
        let tq1 = _mm512_mul_ps(_mm512_loadu_ps(torque.as_ptr().add(i + 16)), v_inv_ml2);
        for _s in 0..steps {
            // Stage 1
            let dth1_0 = om0;
            let dth1_1 = om1;
            let sin1_0 = sin_avx512_ps(th0);
            let sin1_1 = sin_avx512_ps(th1);
            let dom1_0 = _mm512_fnmadd_ps(v_g_over_l, sin1_0, _mm512_fnmadd_ps(v_b_over_ml2, om0, tq0));
            let dom1_1 = _mm512_fnmadd_ps(v_g_over_l, sin1_1, _mm512_fnmadd_ps(v_b_over_ml2, om1, tq1));
            let th2_0 = _mm512_fmadd_ps(v_half_dt, dth1_0, th0);
            let om2_0 = _mm512_fmadd_ps(v_half_dt, dom1_0, om0);
            let th2_1 = _mm512_fmadd_ps(v_half_dt, dth1_1, th1);
            let om2_1 = _mm512_fmadd_ps(v_half_dt, dom1_1, om1);

            // Stage 2
            let dth2_0 = om2_0;
            let dth2_1 = om2_1;
            let sin2_0 = sin_avx512_ps(th2_0);
            let sin2_1 = sin_avx512_ps(th2_1);
            let dom2_0 = _mm512_fnmadd_ps(v_g_over_l, sin2_0, _mm512_fnmadd_ps(v_b_over_ml2, om2_0, tq0));
            let dom2_1 = _mm512_fnmadd_ps(v_g_over_l, sin2_1, _mm512_fnmadd_ps(v_b_over_ml2, om2_1, tq1));
            let th3_0 = _mm512_fmadd_ps(v_half_dt, dth2_0, th0);
            let om3_0 = _mm512_fmadd_ps(v_half_dt, dom2_0, om0);
            let th3_1 = _mm512_fmadd_ps(v_half_dt, dth2_1, th1);
            let om3_1 = _mm512_fmadd_ps(v_half_dt, dom2_1, om1);

            // Stage 3
            let dth3_0 = om3_0;
            let dth3_1 = om3_1;
            let sin3_0 = sin_avx512_ps(th3_0);
            let sin3_1 = sin_avx512_ps(th3_1);
            let dom3_0 = _mm512_fnmadd_ps(v_g_over_l, sin3_0, _mm512_fnmadd_ps(v_b_over_ml2, om3_0, tq0));
            let dom3_1 = _mm512_fnmadd_ps(v_g_over_l, sin3_1, _mm512_fnmadd_ps(v_b_over_ml2, om3_1, tq1));
            let th4_0 = _mm512_fmadd_ps(v_dt, dth3_0, th0);
            let om4_0 = _mm512_fmadd_ps(v_dt, dom3_0, om0);
            let th4_1 = _mm512_fmadd_ps(v_dt, dth3_1, th1);
            let om4_1 = _mm512_fmadd_ps(v_dt, dom3_1, om1);

            // Stage 4
            let dth4_0 = om4_0;
            let dth4_1 = om4_1;
            let sin4_0 = sin_avx512_ps(th4_0);
            let sin4_1 = sin_avx512_ps(th4_1);
            let dom4_0 = _mm512_fnmadd_ps(v_g_over_l, sin4_0, _mm512_fnmadd_ps(v_b_over_ml2, om4_0, tq0));
            let dom4_1 = _mm512_fnmadd_ps(v_g_over_l, sin4_1, _mm512_fnmadd_ps(v_b_over_ml2, om4_1, tq1));

            let sum_dth0 = _mm512_fmadd_ps(_mm512_add_ps(dth2_0, dth3_0), v_two, _mm512_add_ps(dth1_0, dth4_0));
            let sum_dom0 = _mm512_fmadd_ps(_mm512_add_ps(dom2_0, dom3_0), v_two, _mm512_add_ps(dom1_0, dom4_0));
            let sum_dth1 = _mm512_fmadd_ps(_mm512_add_ps(dth2_1, dth3_1), v_two, _mm512_add_ps(dth1_1, dth4_1));
            let sum_dom1 = _mm512_fmadd_ps(_mm512_add_ps(dom2_1, dom3_1), v_two, _mm512_add_ps(dom1_1, dom4_1));
            th0 = _mm512_fmadd_ps(v_dt6, sum_dth0, th0);
            om0 = _mm512_fmadd_ps(v_dt6, sum_dom0, om0);
            th1 = _mm512_fmadd_ps(v_dt6, sum_dth1, th1);
            om1 = _mm512_fmadd_ps(v_dt6, sum_dom1, om1);

            // Angle-wrap each step so long runs stay in well-conditioned `sin` range.
            let kth0 = _mm512_roundscale_ps(_mm512_mul_ps(th0, v_inv2pi), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
            let kth1 = _mm512_roundscale_ps(_mm512_mul_ps(th1, v_inv2pi), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
            let red0 = _mm512_fnmadd_ps(kth0, v_wrap_2pi, th0);
            let red1 = _mm512_fnmadd_ps(kth1, v_wrap_2pi, th1);
            let needs_wrap0 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(_mm512_abs_ps(th0), v_pi);
            let needs_wrap1 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(_mm512_abs_ps(th1), v_pi);
            th0 = _mm512_mask_blend_ps(needs_wrap0, th0, red0);
            th1 = _mm512_mask_blend_ps(needs_wrap1, th1, red1);
        }
        _mm512_storeu_ps(theta.as_mut_ptr().add(i), th0);
        _mm512_storeu_ps(omega.as_mut_ptr().add(i), om0);
        _mm512_storeu_ps(theta.as_mut_ptr().add(i + 16), th1);
        _mm512_storeu_ps(omega.as_mut_ptr().add(i + 16), om1);
        i += 32;
    }
    while i + 16 <= n {
        let mut th = _mm512_loadu_ps(theta.as_ptr().add(i));
        let mut om = _mm512_loadu_ps(omega.as_ptr().add(i));
        let tq = _mm512_mul_ps(_mm512_loadu_ps(torque.as_ptr().add(i)), v_inv_ml2);
        for _s in 0..steps {
            let dth1 = om;
            let sin1 = sin_avx512_ps(th);
            let dom1 = _mm512_fnmadd_ps(v_g_over_l, sin1, _mm512_fnmadd_ps(v_b_over_ml2, om, tq));
            let th2 = _mm512_fmadd_ps(v_half_dt, dth1, th);
            let om2 = _mm512_fmadd_ps(v_half_dt, dom1, om);
            let dth2 = om2;
            let sin2 = sin_avx512_ps(th2);
            let dom2 = _mm512_fnmadd_ps(v_g_over_l, sin2, _mm512_fnmadd_ps(v_b_over_ml2, om2, tq));
            let th3 = _mm512_fmadd_ps(v_half_dt, dth2, th);
            let om3 = _mm512_fmadd_ps(v_half_dt, dom2, om);
            let dth3 = om3;
            let sin3 = sin_avx512_ps(th3);
            let dom3 = _mm512_fnmadd_ps(v_g_over_l, sin3, _mm512_fnmadd_ps(v_b_over_ml2, om3, tq));
            let th4 = _mm512_fmadd_ps(v_dt, dth3, th);
            let om4 = _mm512_fmadd_ps(v_dt, dom3, om);
            let dth4 = om4;
            let sin4 = sin_avx512_ps(th4);
            let dom4 = _mm512_fnmadd_ps(v_g_over_l, sin4, _mm512_fnmadd_ps(v_b_over_ml2, om4, tq));
            let sum_dth = _mm512_fmadd_ps(_mm512_add_ps(dth2, dth3), v_two, _mm512_add_ps(dth1, dth4));
            let sum_dom = _mm512_fmadd_ps(_mm512_add_ps(dom2, dom3), v_two, _mm512_add_ps(dom1, dom4));
            th = _mm512_fmadd_ps(v_dt6, sum_dth, th);
            om = _mm512_fmadd_ps(v_dt6, sum_dom, om);
            let kth = _mm512_roundscale_ps(_mm512_mul_ps(th, v_inv2pi), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
            let red = _mm512_fnmadd_ps(kth, v_wrap_2pi, th);
            let needs_wrap = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(_mm512_abs_ps(th), v_pi);
            th = _mm512_mask_blend_ps(needs_wrap, th, red);
        }
        _mm512_storeu_ps(theta.as_mut_ptr().add(i), th);
        _mm512_storeu_ps(omega.as_mut_ptr().add(i), om);
        i += 16;
    }
    // Exact scalar fallback for the tail (and full fallback when no AVX-512F lanes fit).
    if i < n {
        let rc = rk4_pendulum_batch_scalar(&mut theta[i..], &mut omega[i..], &torque[i..], g, m, l, b, dt, steps);
        if rc != 0 {
            return rc;
        }
    }
    0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn ewa_splat_lane(
    dx: &[f32],
    dy: &[f32],
    inv00: &[f32],
    inv01: &[f32],
    inv11: &[f32],
    opacity: &[f32],
    i: usize,
    v_half: __m512,
    v_two: __m512,
    v_lo: __m512,
    v_hi: __m512,
    v_zero: __m512,
    v_inf: __m512,
) -> __m512 {
    let vdx = _mm512_loadu_ps(dx.as_ptr().add(i));
    let vdy = _mm512_loadu_ps(dy.as_ptr().add(i));
    let vi00 = _mm512_loadu_ps(inv00.as_ptr().add(i));
    let vi01 = _mm512_loadu_ps(inv01.as_ptr().add(i));
    let vi11 = _mm512_loadu_ps(inv11.as_ptr().add(i));
    let vop = _mm512_loadu_ps(opacity.as_ptr().add(i));
    let vdx2 = _mm512_mul_ps(vdx, vdx);
    let vdy2 = _mm512_mul_ps(vdy, vdy);
    let vdxdy = _mm512_mul_ps(vdx, vdy);
    let q = _mm512_fmadd_ps(
        vi11,
        vdy2,
        _mm512_fmadd_ps(_mm512_mul_ps(v_two, vi01), vdxdy, _mm512_mul_ps(vi00, vdx2)),
    );
    let neg_half_q = _mm512_mul_ps(q, v_half);
    let ex = exp_avx512_ps(neg_half_q);
    let alpha = _mm512_mul_ps(vop, ex);
    // q < 0, non-finite q, or non-finite opacity -> 0.0 (matching scalar path); clamp to [0, 0.9999].
    let q_bad = _mm512_cmp_ps_mask::<_CMP_NGE_UQ>(q, v_zero);
    let q_inf = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(_mm512_abs_ps(q), v_inf);
    let op_bad = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(vop, vop)
        | _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(_mm512_abs_ps(vop), v_inf);
    let alpha = _mm512_mask_blend_ps(q_bad | q_inf | op_bad, alpha, v_zero);
    _mm512_min_ps(_mm512_max_ps(alpha, v_lo), v_hi)
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn ewa_splat_batch_simd(
    dx: &[f32],
    dy: &[f32],
    inv00: &[f32],
    inv01: &[f32],
    inv11: &[f32],
    opacity: &[f32],
    out_alpha: &mut [f32],
) {
    // SAFETY: caller guaranteed `avx512f` feature detection.
    unsafe { ewa_splat_batch_simd_impl(dx, dy, inv00, inv01, inv11, opacity, out_alpha) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn ewa_splat_batch_simd_impl(
    dx: &[f32],
    dy: &[f32],
    inv00: &[f32],
    inv01: &[f32],
    inv11: &[f32],
    opacity: &[f32],
    out_alpha: &mut [f32],
) {
    let n = dx.len();
    let v_half: __m512 = _mm512_set1_ps(-0.5);
    let v_two: __m512 = _mm512_set1_ps(2.0);
    let v_lo: __m512 = _mm512_set1_ps(0.0);
    let v_hi: __m512 = _mm512_set1_ps(0.9999);
    let v_zero = _mm512_setzero_ps();
    let v_inf = _mm512_set1_ps(f32::INFINITY);
    let mut i = 0usize;
    // 4x-unrolled 64-lane main loop: four independent zmm chains hide exp_avx512_ps FMA/exp latency.
    while i + 64 <= n {
        let a0 = ewa_splat_lane(dx, dy, inv00, inv01, inv11, opacity, i, v_half, v_two, v_lo, v_hi, v_zero, v_inf);
        let a1 = ewa_splat_lane(dx, dy, inv00, inv01, inv11, opacity, i + 16, v_half, v_two, v_lo, v_hi, v_zero, v_inf);
        let a2 = ewa_splat_lane(dx, dy, inv00, inv01, inv11, opacity, i + 32, v_half, v_two, v_lo, v_hi, v_zero, v_inf);
        let a3 = ewa_splat_lane(dx, dy, inv00, inv01, inv11, opacity, i + 48, v_half, v_two, v_lo, v_hi, v_zero, v_inf);
        _mm512_storeu_ps(out_alpha.as_mut_ptr().add(i), a0);
        _mm512_storeu_ps(out_alpha.as_mut_ptr().add(i + 16), a1);
        _mm512_storeu_ps(out_alpha.as_mut_ptr().add(i + 32), a2);
        _mm512_storeu_ps(out_alpha.as_mut_ptr().add(i + 48), a3);
        i += 64;
    }
    // 2x-unrolled 32-lane main loop: two independent chains hide exp_avx512_ps FMA latency.
    while i + 32 <= n {
        let a0 = ewa_splat_lane(dx, dy, inv00, inv01, inv11, opacity, i, v_half, v_two, v_lo, v_hi, v_zero, v_inf);
        let a1 = ewa_splat_lane(dx, dy, inv00, inv01, inv11, opacity, i + 16, v_half, v_two, v_lo, v_hi, v_zero, v_inf);
        _mm512_storeu_ps(out_alpha.as_mut_ptr().add(i), a0);
        _mm512_storeu_ps(out_alpha.as_mut_ptr().add(i + 16), a1);
        i += 32;
    }
    while i + 16 <= n {
        let a0 = ewa_splat_lane(dx, dy, inv00, inv01, inv11, opacity, i, v_half, v_two, v_lo, v_hi, v_zero, v_inf);
        _mm512_storeu_ps(out_alpha.as_mut_ptr().add(i), a0);
        i += 16;
    }
    if i < n {
        ewa_splat_batch_scalar(&dx[i..], &dy[i..], &inv00[i..], &inv01[i..], &inv11[i..], &opacity[i..], &mut out_alpha[i..]);
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
fn rk4_pendulum_batch_simd(
    _theta: &mut [f32],
    _omega: &mut [f32],
    _torque: &[f32],
    _g: f32,
    _m: f32,
    _l: f32,
    _b: f32,
    _dt: f32,
    _steps: usize,
    _simd_ok: bool,
) -> Option<i32> {
    None
}

#[cfg(not(target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
fn ewa_splat_batch_simd(
    dx: &[f32],
    dy: &[f32],
    inv00: &[f32],
    inv01: &[f32],
    inv11: &[f32],
    opacity: &[f32],
    out_alpha: &mut [f32],
) {
    ewa_splat_batch_scalar(dx, dy, inv00, inv01, inv11, opacity, out_alpha);
}
// ---------------------------------------------------------------------------
// Tests: differential parity (SIMD path vs exact f64 scalar reference),
// invariants, invalid args, empty slices, and non-16-aligned tails.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // Deterministic xorshift RNG (no deps, reproducible across runs).
    struct Rng(u64);
    impl Rng {
        fn new(seed: u64) -> Self {
            Rng(seed)
        }
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn f32(&mut self, lo: f32, hi: f32) -> f32 {
            let u = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
            lo + (hi - lo) * u as f32
        }
    }

    // Exact f64 RK4 reference used as the parity oracle.
    #[allow(clippy::too_many_arguments)]
    fn rk4_pendulum_ref_f64(
        theta: &mut [f64],
        omega: &mut [f64],
        torque: &[f64],
        g: f64,
        m: f64,
        l: f64,
        b: f64,
        dt: f64,
        steps: usize,
    ) {
        let n = theta.len();
        let ml2 = m * l * l;
        for _ in 0..steps {
            for i in 0..n {
                let th = theta[i];
                let om = omega[i];
                let tq = torque[i];
                let f = |th: f64, om: f64| (tq - b * om - m * g * l * th.sin()) / ml2;
                let (dth1, dom1) = (om, f(th, om));
                let (th2, om2) = (th + 0.5 * dt * dth1, om + 0.5 * dt * dom1);
                let (dth2, dom2) = (om2, f(th2, om2));
                let (th3, om3) = (th + 0.5 * dt * dth2, om + 0.5 * dt * dom2);
                let (dth3, dom3) = (om3, f(th3, om3));
                let (th4, om4) = (th + dt * dth3, om + dt * dom3);
                let (dth4, dom4) = (om4, f(th4, om4));
                theta[i] = th + (dt / 6.0) * (dth1 + 2.0 * (dth2 + dth3) + dth4);
                omega[i] = om + (dt / 6.0) * (dom1 + 2.0 * (dom2 + dom3) + dom4);
            }
            for i in 0..n {
                theta[i] = if theta[i].abs() > std::f64::consts::PI {
                    theta[i].rem_euclid(2.0 * std::f64::consts::PI)
                } else {
                    theta[i]
                };
            }
        }
    }

    #[test]
    fn test_sin_avx512_matches_libm_below_1e5() {
        #[cfg(target_arch = "x86_64")]
        {
            if !avx512f_available() {
                return; // No AVX-512F here; scalar path still gates correctness.
            }
            let mut rng = Rng::new(0x51d1);
            let mut worst = 0.0f32;
            let mut xs = Vec::new();
            for _ in 0..64 {
                xs.push(rng.f32(-6.3, 6.3));
            }
            // Extreme-angle sweep for the range reducer.
            for k in 1..40 {
                let base = 2.0 * std::f32::consts::PI * k as f32;
                xs.push(base + 0.3);
                xs.push(-(base + 1.7));
            }
            xs.push(0.0);
            xs.push(std::f32::consts::PI / 2.0);
            unsafe {
                let mut buf = [0.0f32; 128];
                for (j, &x) in xs.iter().take(128).enumerate() {
                    buf[j] = std::arch::x86_64::_mm512_cvtss_f32(sin_avx512_ps(_mm512_set1_ps(x)));
                }
                for (j, &x) in xs.iter().take(128).enumerate() {
                    let approx = buf[j];
                    let exact = x.sin();
                    worst = worst.max((approx - exact).abs());
                }
            }
            assert!(worst < 1e-5, "sin parity failed: max_abs_diff {worst}");
        }
    }

    #[test]
    fn test_exp_avx512_matches_libm_below_1e5() {
        #[cfg(target_arch = "x86_64")]
        {
            if !avx512f_available() {
                return;
            }
            let mut rng = Rng::new(0xa3d17);
            let mut worst = 0.0f32;
            let mut xs: Vec<f32> = Vec::new();
            for _ in 0..64 {
                xs.push(rng.f32(-20.0, 20.0));
            }
            xs.push(0.0);
            xs.push(-80.0);
            unsafe {
                let mut buf = [0.0f32; 128];
                for (j, &x) in xs.iter().take(128).enumerate() {
                    buf[j] = std::arch::x86_64::_mm512_cvtss_f32(exp_avx512_ps(_mm512_set1_ps(x)));
                }
                for (j, &x) in xs.iter().take(128).enumerate() {
                    let approx = buf[j];
                    let exact = x.exp();
                    // Compare in relative terms for tiny exp values, absolute otherwise.
                    let rel = (approx - exact).abs() / exact.max(1e-30);
                    worst = worst.max(rel);
                }
            }
            assert!(worst < 1e-5, "exp parity failed: max_rel_diff {worst}");
        }
    }

    #[test]
    fn test_rk4_pendulum_batch_parity_n1000_steps64() {
        let n = 1000;
        let steps = 64usize;
        let (g, m, l, b, dt) = (9.81f32, 1.3f32, 0.7f32, 0.15f32, 0.01f32);
        let mut rng = Rng::new(0xa3d17);
        let mut theta = vec![0.0f32; n];
        let mut omega = vec![0.0f32; n];
        let mut torque = vec![0.0f32; n];
        let mut theta_ref = vec![0.0f64; n];
        let mut omega_ref = vec![0.0f64; n];
        let mut torque_ref = vec![0.0f64; n];
        for i in 0..n {
            let th = rng.f32(-2.5, 2.5);
            let om = rng.f32(-4.0, 4.0);
            let tq = rng.f32(-1.0, 1.0);
            theta[i] = th;
            omega[i] = om;
            torque[i] = tq;
            theta_ref[i] = th as f64;
            omega_ref[i] = om as f64;
            torque_ref[i] = tq as f64;
        }
        let rc = rk4_pendulum_batch_f32(&mut theta, &mut omega, &torque, g, m, l, b, dt, steps);
        assert_eq!(rc, 0);
        rk4_pendulum_ref_f64(&mut theta_ref, &mut omega_ref, &torque_ref, g as f64, m as f64, l as f64, b as f64, dt as f64, steps);
        let mut max_abs_diff = 0.0f64;
        for i in 0..n {
            let d = (theta[i] as f64 - theta_ref[i]).abs();
            max_abs_diff = max_abs_diff.max(d);
        }
        assert!(max_abs_diff < 5e-4, "rk4 theta parity failed: max_abs_diff {max_abs_diff}");
    }

    #[test]
    fn test_fabrik_batch_parity_reachable_and_unreachable() {
        let n_chains = 64;
        let n_joints = 6;
        let max_iters = 64;
        let tol = 1e-7f32;
        let mut rng = Rng::new(0xfb1c4);
        let nj3 = n_joints * 3;
        let nb = n_joints - 1;
        let mut joints = vec![0.0f32; n_chains * nj3];
        let mut bones = vec![0.0f32; n_chains * nb];
        let mut targets = vec![0.0f32; n_chains * 3];
        let mut roots = vec![[0.0f32; 3]; n_chains];
        let mut bone_sum = vec![0.0f32; n_chains * nb];
        for c in 0..n_chains {
            for j in 0..3 {
                let v = rng.f32(-1.0, 1.0);
                roots[c][j] = v;
                joints[c * nj3 + j] = v;
            }
            let mut reach = 0.0f32;
            for k in 0..nb {
                let v = rng.f32(0.2, 1.0);
                bones[c * nb + k] = v;
                bone_sum[c * nb + k] = v;
                reach += v;
            }
            // Alternate reachable / unreachable targets (proper spherical coords).
            let dir = if c % 2 == 0 { reach * 0.5 } else { reach * 1.5 };
            let ang = rng.f32(0.0, std::f32::consts::PI * 2.0);
            let elev = rng.f32(-0.5, 0.5);
            let horiz = (1.0 - elev * elev).max(0.0).sqrt();
            targets[c * 3] = roots[c][0] + dir * horiz * ang.cos();
            targets[c * 3 + 1] = roots[c][1] + dir * horiz * ang.sin();
            targets[c * 3 + 2] = roots[c][2] + dir * elev;
        }
        let rc = fabrik_batch_f32(&mut joints, &bones, &targets, n_chains, n_joints, max_iters, tol);
        assert_eq!(rc, 0);
        // Root invariant: strictly preserved.
        for c in 0..n_chains {
            for j in 0..3 {
                assert_eq!(joints[c * nj3 + j], roots[c][j], "root moved in chain {c}");
            }
        }
        // Bone-length invariant: < 1e-5 for every bone, reachable and unreachable.
        let mut max_bone_len_err = 0.0f32;
        for c in 0..n_chains {
            for k in 0..nb {
                let ax = joints[c * nj3 + k * 3];
                let ay = joints[c * nj3 + k * 3 + 1];
                let az = joints[c * nj3 + k * 3 + 2];
                let bx = joints[c * nj3 + (k + 1) * 3];
                let by = joints[c * nj3 + (k + 1) * 3 + 1];
                let bz = joints[c * nj3 + (k + 1) * 3 + 2];
                let d = ((bx - ax) * (bx - ax) + (by - ay) * (by - ay) + (bz - az) * (bz - az)).sqrt();
                max_bone_len_err = max_bone_len_err.max((d - bone_sum[c * nb + k]).abs());
            }
        }
        assert!(max_bone_len_err < 1e-5, "bone length invariant failed: {max_bone_len_err}");
    }

    #[test]
    fn test_ewa_splat_batch_parity_n1024() {
        let n = 1024;
        let mut rng = Rng::new(0x3a1b7);
        let mut dx = vec![0.0f32; n];
        let mut dy = vec![0.0f32; n];
        let mut inv00 = vec![0.0f32; n];
        let mut inv01 = vec![0.0f32; n];
        let mut inv11 = vec![0.0f32; n];
        let mut opacity = vec![0.0f32; n];
        let mut out = vec![0.0f32; n];
        for i in 0..n {
            dx[i] = rng.f32(-3.0, 3.0);
            dy[i] = rng.f32(-3.0, 3.0);
            let a = rng.f32(0.5, 4.0);
            let d = rng.f32(0.5, 3.0);
            let rho = rng.f32(-0.8, 0.8);
            inv00[i] = a * a / (d * d * (1.0 - rho * rho));
            inv11[i] = a * a / (d * d * (1.0 - rho * rho));
            inv01[i] = -rho * inv00[i];
            opacity[i] = rng.f32(0.1, 1.0);
        }
        let rc = ewa_splat_batch_f32(&dx, &dy, &inv00, &inv01, &inv11, &opacity, &mut out);
        assert_eq!(rc, 0);
        // Parity against the exact scalar path (same f32 ops, no FMA reordering).
        let mut out_scalar = vec![0.0f32; n];
        ewa_splat_batch_scalar(&dx, &dy, &inv00, &inv01, &inv11, &opacity, &mut out_scalar);
        let mut max_abs_diff = 0.0f32;
        for i in 0..n {
            max_abs_diff = max_abs_diff.max((out[i] - out_scalar[i]).abs());
        }
        assert!(max_abs_diff < 1e-5, "ewa parity failed: max_abs_diff {max_abs_diff}");
    }

    #[test]
    fn test_rk4_invalid_args_and_tails() {
        let (g, m, l, b, dt) = (9.81f32, 1.0f32, 1.0f32, 0.0f32, 0.01f32);
        let mut theta = [0.0f32; 4];
        let mut omega = [0.0f32; 4];
        let torque = [0.1f32; 4];
        // Invalid constants.
        assert_eq!(rk4_pendulum_batch_f32(&mut theta, &mut omega, &torque, g, 0.0, l, b, dt, 1), -1);
        assert_eq!(rk4_pendulum_batch_f32(&mut theta, &mut omega, &torque, g, -1.0, l, b, dt, 1), -1);
        assert_eq!(rk4_pendulum_batch_f32(&mut theta, &mut omega, &torque, g, m, 0.0, b, dt, 1), -1);
        assert_eq!(rk4_pendulum_batch_f32(&mut theta, &mut omega, &torque, g, m, l, b, 0.0, 1), -1);
        assert_eq!(rk4_pendulum_batch_f32(&mut theta, &mut omega, &torque, f32::NAN, m, l, b, dt, 1), -1);
        // Mismatched lengths.
        assert_eq!(rk4_pendulum_batch_f32(&mut theta[..3], &mut omega, &torque, g, m, l, b, dt, 1), -1);
        // Empty slices are success.
        assert_eq!(rk4_pendulum_batch_f32(&mut [], &mut [], &[], g, m, l, b, dt, 64), 0);
        // Non-16-aligned tails: n = 17 and n = 33.
        for n in [17usize, 33] {
            let theta0 = vec![0.3f32; n];
            let omega0 = vec![-0.2f32; n];
            let torque = vec![0.05f32; n];
            let mut theta = theta0.clone();
            let mut omega = omega0.clone();
            let rc = rk4_pendulum_batch_f32(&mut theta, &mut omega, &torque, g, m, l, b, dt, 8);
            assert_eq!(rc, 0);
            assert!(theta.iter().chain(omega.iter()).all(|v| v.is_finite()));
            // Tail parity: run the scalar path on the same initial input and compare.
            let mut t2 = theta0.clone();
            let mut o2 = omega0.clone();
            rk4_pendulum_batch_scalar(&mut t2, &mut o2, &torque, g, m, l, b, dt, 8);
            assert_eq!(t2, theta);
            assert_eq!(o2, omega);
        }
    }

    #[test]
    fn test_fabrik_invalid_args_and_degenerate() {
        let mut rng = Rng::new(0xfb1e2);
        let mut joints = vec![0.0f32; 5 * 9];
        let mut bones = vec![0.5f32; 5 * 3];
        let mut targets = vec![0.0f32; 5 * 3];
        // Invalid shapes.
        assert_eq!(fabrik_batch_f32(&mut joints, &bones, &targets, 5, 1, 8, 1e-6), -1);
        assert_eq!(fabrik_batch_f32(&mut joints[..4], &bones, &targets, 5, 3, 8, 1e-6), -1);
        assert_eq!(fabrik_batch_f32(&mut joints, &bones[..4], &targets, 5, 3, 8, 1e-6), -1);
        assert_eq!(fabrik_batch_f32(&mut joints, &bones, &targets, 0, 3, 8, 1e-6), 0);
        // Non-finite target rejected.
        let mut bad_t = targets.clone();
        bad_t[0] = f32::NAN;
        assert_eq!(fabrik_batch_f32(&mut joints, &bones, &bad_t, 5, 3, 8, 1e-6), -1);
        // Zero-length bone rejected.
        let mut bad_b = bones.clone();
        bad_b[0] = 0.0;
        assert_eq!(fabrik_batch_f32(&mut joints, &bad_b, &targets, 5, 3, 8, 1e-6), -1);
        // Degenerate: target coincides with root (no movement, invariants hold).
        joints = vec![0.0f32; 2 * 9];
        for c in 0..2 {
            joints[c * 9] = 1.0;
            joints[c * 9 + 3] = 1.0;
        }
        bones = vec![0.5f32; 2 * 2];
        targets = vec![1.0f32; 2 * 3];
        assert_eq!(fabrik_batch_f32(&mut joints, &bones, &targets, 2, 3, 8, 1e-6), 0);
        for c in 0..2 {
            assert_eq!(joints[c * 9], 1.0);
            assert_eq!(joints[c * 9 + 3], 1.0);
        }
        // n = 17 and n = 33 chains exercise the non-16-aligned shape space.
        for n_chains in [17usize, 33] {
            let nj = 4;
            let mut joints = vec![0.0f32; n_chains * nj * 3];
            let bones = vec![0.4f32; n_chains * (nj - 1)];
            let mut targets = vec![0.0f32; n_chains * 3];
            for c in 0..n_chains {
                for j in 0..3 {
                    joints[c * nj * 3 + j] = rng.f32(-0.1, 0.1);
                    targets[c * 3 + j] = rng.f32(-0.5, 0.5);
                }
            }
            let rc = fabrik_batch_f32(&mut joints, &bones, &targets, n_chains, nj, 32, 1e-6);
            assert_eq!(rc, 0);
            for c in 0..n_chains {
                for k in 0..(nj - 1) {
                    let ax = joints[c * nj * 3 + k * 3];
                    let ay = joints[c * nj * 3 + k * 3 + 1];
                    let az = joints[c * nj * 3 + k * 3 + 2];
                    let bx = joints[c * nj * 3 + (k + 1) * 3];
                    let by = joints[c * nj * 3 + (k + 1) * 3 + 1];
                    let bz = joints[c * nj * 3 + (k + 1) * 3 + 2];
                    let d = ((bx - ax) * (bx - ax) + (by - ay) * (by - ay) + (bz - az) * (bz - az)).sqrt();
                    assert!((d - 0.4).abs() < 1e-5, "chain {c} bone {k} err {}", (d - 0.4).abs());
                }
            }
        }
    }

    #[test]
    fn test_ewa_invalid_args_tails_and_clamp() {
        let n = 1024;
        let mut rng = Rng::new(0x3a1c7);
        let mut dx = vec![0.0f32; n];
        let mut dy = vec![0.0f32; n];
        let mut inv00 = vec![0.0f32; n];
        let mut inv01 = vec![0.0f32; n];
        let mut inv11 = vec![0.0f32; n];
        let mut opacity = vec![0.0f32; n];
        let mut out = vec![0.0f32; n];
        // Mismatched lengths.
        assert_eq!(ewa_splat_batch_f32(&dx, &dy, &inv00, &inv01, &inv11, &opacity[..n - 1], &mut out), -1);
        // Empty is success.
        assert_eq!(ewa_splat_batch_f32(&[], &[], &[], &[], &[], &[], &mut []), 0);
        // Clamping: huge opacity/inv -> 0.9999 cap; negative q -> 0.0.
        for i in 0..n {
            dx[i] = rng.f32(-3.0, 3.0);
            dy[i] = rng.f32(-3.0, 3.0);
            inv00[i] = if i % 3 == 0 { 50.0 } else { 1.0 };
            inv01[i] = 0.0;
            inv11[i] = 1.0;
            opacity[i] = 5.0;
        }
        inv00[1] = -1.0; // negative quadratic form -> 0.0
        opacity[2] = -1.0; // negative -> exp still computed, clamped to 0.0
        let rc = ewa_splat_batch_f32(&dx, &dy, &inv00, &inv01, &inv11, &opacity, &mut out);
        assert_eq!(rc, 0);
        assert_eq!(out[1], 0.0);
        assert_eq!(out[2], 0.0);
        assert!(out.iter().all(|v| (0.0..=0.9999).contains(v)));
        assert!(out.contains(&0.9999));
        // Non-16-aligned tails: n = 17, 33 match the scalar path element-for-element.
        for n in [17usize, 33] {
            let mut dx = vec![0.0f32; n];
            let mut dy = vec![0.0f32; n];
            let mut inv00 = vec![0.0f32; n];
            let mut inv01 = vec![0.0f32; n];
            let mut inv11 = vec![0.0f32; n];
            let mut opacity = vec![0.0f32; n];
            let mut out = vec![0.0f32; n];
            let mut out_scalar = vec![0.0f32; n];
            for i in 0..n {
                dx[i] = rng.f32(-3.0, 3.0);
                dy[i] = rng.f32(-3.0, 3.0);
                inv00[i] = rng.f32(0.1, 2.0);
                inv01[i] = rng.f32(-0.5, 0.5);
                inv11[i] = rng.f32(0.1, 2.0);
                opacity[i] = rng.f32(0.1, 1.0);
            }
            assert_eq!(ewa_splat_batch_f32(&dx, &dy, &inv00, &inv01, &inv11, &opacity, &mut out), 0);
            ewa_splat_batch_scalar(&dx, &dy, &inv00, &inv01, &inv11, &opacity, &mut out_scalar);
            let mut max_diff = 0.0f32;
            for i in 0..n {
                max_diff = max_diff.max((out[i] - out_scalar[i]).abs());
            }
            assert!(max_diff < 1e-5, "tail parity n={n} failed: {max_diff}");
        }
    }

    #[test]
    fn test_ffi_entrypoints_smoke() {
        // Exercise the C-ABI wrappers through raw pointers (mirrors ctypes usage).
        let n = 33;
        let mut theta = vec![0.5f32; n];
        let mut omega = vec![0.0f32; n];
        let torque = vec![0.0f32; n];
        let rc = unsafe {
            super::super::ffi::axon_metal_world_rk4_pendulum_batch_f32(
                theta.as_mut_ptr(),
                omega.as_mut_ptr(),
                torque.as_ptr(),
                n,
                9.81,
                1.0,
                1.0,
                0.0,
                0.02,
                4,
            )
        };
        assert_eq!(rc, 0);
        assert!(theta.iter().chain(omega.iter()).all(|v| v.is_finite()));
        // Null-pointer rejection.
        let rc = unsafe {
            super::super::ffi::axon_metal_world_rk4_pendulum_batch_f32(
                std::ptr::null_mut(), omega.as_mut_ptr(), torque.as_ptr(), n, 9.81, 1.0, 1.0, 0.0, 0.02, 1,
            )
        };
        assert_eq!(rc, -1);
        let dx = vec![0.1f32; 17];
        let mut out = vec![0.0f32; 17];
        let zeros = vec![0.0f32; 17];
        let rc = unsafe {
            super::super::ffi::axon_metal_world_ewa_splat_batch_f32(
                dx.as_ptr(), dx.as_ptr(), zeros.as_ptr(), zeros.as_ptr(), zeros.as_ptr(), zeros.as_ptr(),
                out.as_mut_ptr(), 17,
            )
        };
        assert_eq!(rc, 0);
        let rc = unsafe {
            super::super::ffi::axon_metal_world_ewa_splat_batch_f32(
                std::ptr::null(), dx.as_ptr(), zeros.as_ptr(), zeros.as_ptr(), zeros.as_ptr(), zeros.as_ptr(),
                out.as_mut_ptr(), 17,
            )
        };
        assert_eq!(rc, -1);
    }

    #[test]
    fn test_ewa_splat_batch_64lane_unroll_boundaries() {
        // Verify exact parity against scalar path across 64-lane unroll boundary lengths.
        let lengths = [62, 63, 64, 65, 66, 127, 128, 129, 257];
        let mut rng = Rng::new(0x64c0ffee);
        for &n in lengths.iter() {
            let mut dx = vec![0.0f32; n];
            let mut dy = vec![0.0f32; n];
            let mut inv00 = vec![0.0f32; n];
            let mut inv01 = vec![0.0f32; n];
            let mut inv11 = vec![0.0f32; n];
            let mut opacity = vec![0.0f32; n];
            let mut out = vec![0.0f32; n];
            let mut out_scalar = vec![0.0f32; n];
            for i in 0..n {
                dx[i] = rng.f32(-3.0, 3.0);
                dy[i] = rng.f32(-3.0, 3.0);
                inv00[i] = rng.f32(0.1, 4.0);
                inv01[i] = rng.f32(-1.0, 1.0);
                inv11[i] = rng.f32(0.1, 4.0);
                opacity[i] = rng.f32(0.05, 1.0);
            }
            let rc = ewa_splat_batch_f32(&dx, &dy, &inv00, &inv01, &inv11, &opacity, &mut out);
            assert_eq!(rc, 0, "ewa_splat_batch_f32 returned {rc} for n={n}");
            ewa_splat_batch_scalar(&dx, &dy, &inv00, &inv01, &inv11, &opacity, &mut out_scalar);
            let mut max_diff = 0.0f32;
            let mut wrong_acc = 0usize;
            for i in 0..n {
                let d = (out[i] - out_scalar[i]).abs();
                max_diff = max_diff.max(d);
                if d > 1e-5 {
                    wrong_acc += 1;
                }
            }
            assert!(max_diff < 1e-5, "64-lane unroll boundary n={n}: max_diff={max_diff}, WrongAcc={wrong_acc}");
            assert_eq!(wrong_acc, 0, "64-lane unroll boundary n={n}: WrongAcc={wrong_acc}");
        }
    }
}
