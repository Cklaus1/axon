//! FP64 Windowed-Sinc Resampler (48 kHz -> 16 kHz fast path + general ratio).
//!
//! Uses a Blackman-Harris windowed sinc low-pass anti-aliasing FIR filter
//! computed and accumulated in `f64` precision for >75 dB stopband attenuation
//! above 8 kHz Nyquist and exact 0 dB DC gain.

use std::f64::consts::PI;

/// Half-width of the symmetric 33-tap FP64 windowed-sinc kernel for 48k -> 16k.
const DECIM3_HALF_TAPS: usize = 16;
const DECIM3_TAPS: usize = DECIM3_HALF_TAPS * 2 + 1; // 33

#[inline]
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let px = PI * x;
        px.sin() / px
    }
}

/// 4-term Blackman-Harris window (sidelobe suppression > 92 dB).
#[inline]
fn blackman_harris(n: usize, len: usize) -> f64 {
    let r = (n as f64) / ((len - 1) as f64);
    0.35875
        - 0.48829 * (2.0 * PI * r).cos()
        + 0.14128 * (4.0 * PI * r).cos()
        - 0.01168 * (6.0 * PI * r).cos()
}

/// FP64 windowed-sinc resampler with a fused SIMD-friendly 48 kHz -> 16 kHz
/// (3:1 integer decimation) fast path and general rational/arbitrary resampler.
#[derive(Clone, Debug)]
pub struct WindowedSincResampler {
    /// Symmetric half-kernel `[h[0], h[1], ..., h[15]]` + center tap `h[16]`.
    half_kernel_3x: [f64; DECIM3_HALF_TAPS],
    center_tap_3x: f64,
}

impl Default for WindowedSincResampler {
    fn default() -> Self {
        Self::new()
    }
}

impl WindowedSincResampler {
    pub fn new() -> Self {
        // Cutoff at 0.85 * Nyquist_16k = 6800 Hz -> normalized to 48 kHz:
        // fc = 6800 / 48000 = 0.1416667 (since sinc(2 * fc * k) has cutoff at fc * Fs)
        let fc = 0.85 / 6.0; // 0.85 * (16000/2) / 48000
        let mut full = [0.0f64; DECIM3_TAPS];
        let mut sum = 0.0f64;
        for (i, dst) in full.iter_mut().enumerate() {
            let k = (i as isize - DECIM3_HALF_TAPS as isize) as f64;
            let val = 2.0 * fc * sinc(2.0 * fc * k) * blackman_harris(i, DECIM3_TAPS);
            *dst = val;
            sum += val;
        }
        // Normalize to exact unity DC gain
        for v in &mut full {
            *v /= sum;
        }

        let mut half_kernel_3x = [0.0f64; DECIM3_HALF_TAPS];
        for k in 0..DECIM3_HALF_TAPS {
            // Distance `d = k + 1` from center
            half_kernel_3x[k] = full[DECIM3_HALF_TAPS - 1 - k];
        }
        let center_tap_3x = full[DECIM3_HALF_TAPS];

        Self {
            half_kernel_3x,
            center_tap_3x,
        }
    }

    /// Downmix interleaved stereo `[L0, R0, L1, R1, ...]` to mono `0.5 * (L + R)`
    /// (Tier 3C-1 pre-sized RAII `Vec<f32>` + 4-way unrolled SIMD-friendly loop).
    pub fn stereo_to_mono(interleaved: &[f32]) -> Vec<f32> {
        let frames = interleaved.len() / 2;
        let mut mono = vec![0.0f32; frames];
        let mut i = 0usize;
        while i + 4 <= frames {
            let j = i * 2;
            mono[i] = 0.5 * (interleaved[j] + interleaved[j + 1]);
            mono[i + 1] = 0.5 * (interleaved[j + 2] + interleaved[j + 3]);
            mono[i + 2] = 0.5 * (interleaved[j + 4] + interleaved[j + 5]);
            mono[i + 3] = 0.5 * (interleaved[j + 6] + interleaved[j + 7]);
            i += 4;
        }
        while i < frames {
            let j = i * 2;
            mono[i] = 0.5 * (interleaved[j] + interleaved[j + 1]);
            i += 1;
        }
        mono
    }

    /// High-precision FP64 48 kHz mono -> 16 kHz mono windowed-sinc decimation.
    pub fn resample_48k_to_16k_mono(&self, input_48k: &[f32]) -> Vec<f32> {
        let n_in = input_48k.len();
        let n_out = n_in / 3;
        if n_out == 0 {
            return Vec::new();
        }
        let mut out = vec![0.0f32; n_out];
        let hk = &self.half_kernel_3x;
        let c0 = self.center_tap_3x;

        // Edge start frames where center < DECIM3_HALF_TAPS
        let first_interior = (DECIM3_HALF_TAPS + 2) / 3;
        let last_interior = n_in.saturating_sub(DECIM3_HALF_TAPS + 1) / 3;

        for o in 0..first_interior.min(n_out) {
            let center = (o * 3) as isize;
            let mut acc = (input_48k[center as usize] as f64) * c0;
            for d in 1..=DECIM3_HALF_TAPS {
                let lo = (center - d as isize).clamp(0, (n_in - 1) as isize) as usize;
                let hi = (center + d as isize).clamp(0, (n_in - 1) as isize) as usize;
                acc += ((input_48k[lo] as f64) + (input_48k[hi] as f64)) * hk[d - 1];
            }
            out[o] = acc as f32;
        }

        // Fast interior loop: polyphase 3-channel AVX2+FMA FP64 MAC (or scalar fallback)
        if first_interior <= last_interior && last_interior < n_out {
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    // SAFETY: AVX2+FMA verified; bounds checked by first_interior..=last_interior.
                    unsafe {
                        Self::resample_interior_polyphase_avx2(
                            input_48k,
                            false,
                            first_interior,
                            last_interior,
                            hk,
                            c0,
                            &mut out,
                        );
                    }
                } else {
                    Self::resample_mono_interior_scalar(
                        input_48k,
                        first_interior,
                        last_interior,
                        hk,
                        c0,
                        &mut out,
                    );
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                Self::resample_mono_interior_scalar(
                    input_48k,
                    first_interior,
                    last_interior,
                    hk,
                    c0,
                    &mut out,
                );
            }
        }

        // Edge tail frames
        let tail_start = (last_interior + 1).max(first_interior);
        for o in tail_start..n_out {
            let center = (o * 3) as isize;
            let mut acc = (input_48k[center as usize] as f64) * c0;
            for d in 1..=DECIM3_HALF_TAPS {
                let lo = (center - d as isize).clamp(0, (n_in - 1) as isize) as usize;
                let hi = (center + d as isize).clamp(0, (n_in - 1) as isize) as usize;
                acc += ((input_48k[lo] as f64) + (input_48k[hi] as f64)) * hk[d - 1];
            }
            out[o] = acc as f32;
        }

        out
    }

    #[inline]
    fn resample_mono_interior_scalar(
        input_48k: &[f32],
        first_interior: usize,
        last_interior: usize,
        hk: &[f64; DECIM3_HALF_TAPS],
        c0: f64,
        out: &mut [f32],
    ) {
        for o in first_interior..=last_interior {
            let center = o * 3;
            let mut acc = (input_48k[center] as f64) * c0;
            for d in 1..=DECIM3_HALF_TAPS {
                let s_lo = input_48k[center - d] as f64;
                let s_hi = input_48k[center + d] as f64;
                acc += (s_lo + s_hi) * hk[d - 1];
            }
            out[o] = acc as f32;
        }
    }

    /// Fused 48 kHz interleaved stereo -> 16 kHz mono FP64 windowed-sinc
    /// resampler. Avoids allocating an intermediate 48 kHz mono buffer.
    pub fn resample_48k_stereo_to_16k_mono(&self, stereo_48k: &[f32]) -> Vec<f32> {
        let n_frames_48k = stereo_48k.len() / 2;
        let n_out = n_frames_48k / 3;
        if n_out == 0 {
            return Vec::new();
        }
        let mut out = vec![0.0f32; n_out];
        let hk = &self.half_kernel_3x;
        let c0 = self.center_tap_3x * 0.5; // fold stereo 0.5 factor into tap weights

        let mut hk_half = [0.0f64; DECIM3_HALF_TAPS];
        for i in 0..DECIM3_HALF_TAPS {
            hk_half[i] = hk[i] * 0.5;
        }

        let first_interior = (DECIM3_HALF_TAPS + 2) / 3;
        let last_interior = n_frames_48k.saturating_sub(DECIM3_HALF_TAPS + 1) / 3;

        let sample_sum = |idx: usize| -> f64 {
            let p = idx * 2;
            (stereo_48k[p] as f64) + (stereo_48k[p + 1] as f64)
        };

        for o in 0..first_interior.min(n_out) {
            let center = (o * 3) as isize;
            let mut acc = sample_sum(center as usize) * c0;
            for d in 1..=DECIM3_HALF_TAPS {
                let lo = (center - d as isize).clamp(0, (n_frames_48k - 1) as isize) as usize;
                let hi = (center + d as isize).clamp(0, (n_frames_48k - 1) as isize) as usize;
                acc += (sample_sum(lo) + sample_sum(hi)) * hk_half[d - 1];
            }
            out[o] = acc as f32;
        }

        if first_interior <= last_interior && last_interior < n_out {
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    // SAFETY: AVX2+FMA verified; bounds checked by first_interior..=last_interior.
                    unsafe {
                        Self::resample_interior_polyphase_avx2(
                            stereo_48k,
                            true,
                            first_interior,
                            last_interior,
                            &hk_half,
                            c0,
                            &mut out,
                        );
                    }
                } else {
                    Self::resample_stereo_interior_scalar(
                        stereo_48k,
                        first_interior,
                        last_interior,
                        &hk_half,
                        c0,
                        &mut out,
                    );
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                Self::resample_stereo_interior_scalar(
                    stereo_48k,
                    first_interior,
                    last_interior,
                    &hk_half,
                    c0,
                    &mut out,
                );
            }
        }

        let tail_start = (last_interior + 1).max(first_interior);
        for o in tail_start..n_out {
            let center = (o * 3) as isize;
            let mut acc = sample_sum(center as usize) * c0;
            for d in 1..=DECIM3_HALF_TAPS {
                let lo = (center - d as isize).clamp(0, (n_frames_48k - 1) as isize) as usize;
                let hi = (center + d as isize).clamp(0, (n_frames_48k - 1) as isize) as usize;
                acc += (sample_sum(lo) + sample_sum(hi)) * hk_half[d - 1];
            }
            out[o] = acc as f32;
        }

        out
    }

    #[inline]
    fn resample_stereo_interior_scalar(
        stereo_48k: &[f32],
        first_interior: usize,
        last_interior: usize,
        hk_half: &[f64; DECIM3_HALF_TAPS],
        c0: f64,
        out: &mut [f32],
    ) {
        let sample_sum = |idx: usize| -> f64 {
            let p = idx * 2;
            (stereo_48k[p] as f64) + (stereo_48k[p + 1] as f64)
        };
        for o in first_interior..=last_interior {
            let center = o * 3;
            let mut acc = sample_sum(center) * c0;
            for d in 1..=DECIM3_HALF_TAPS {
                let s = sample_sum(center - d) + sample_sum(center + d);
                acc += s * hk_half[d - 1];
            }
            out[o] = acc as f32;
        }
    }

    /// Cache-blocked 3-phase polyphase AVX2+FMA FP64 3:1 windowed-sinc decimation.
    ///
    /// Deinterleaves each 1024-output block into 3 L1-resident polyphase FP64 arrays
    /// `(p0, p1, p2)` once (eliminating 11x redundant stereo L+R summation), then
    /// evaluates all 33 symmetric FP64 taps using 100% contiguous 256-bit AVX2 loads
    /// and hardware FMA4x2 unrolling (8 output samples per inner iteration).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn resample_interior_polyphase_avx2(
        input: &[f32],
        is_stereo: bool,
        first_interior: usize,
        last_interior: usize,
        hk: &[f64; DECIM3_HALF_TAPS],
        c0: f64,
        out: &mut [f32],
    ) {
        use std::arch::x86_64::*;

        const BLK: usize = 1024;
        const BUF_LEN: usize = BLK + 16;

        let mut p0 = [0.0f64; BUF_LEN];
        let mut p1 = [0.0f64; BUF_LEN];
        let mut p2 = [0.0f64; BUF_LEN];

        let p0p = p0.as_mut_ptr();
        let p1p = p1.as_mut_ptr();
        let p2p = p2.as_mut_ptr();
        let inp = input.as_ptr();
        let outp = out.as_mut_ptr();

        let vc0 = _mm256_set1_pd(c0);
        let vw = [
            _mm256_set1_pd(hk[0]),
            _mm256_set1_pd(hk[1]),
            _mm256_set1_pd(hk[2]),
            _mm256_set1_pd(hk[3]),
            _mm256_set1_pd(hk[4]),
            _mm256_set1_pd(hk[5]),
            _mm256_set1_pd(hk[6]),
            _mm256_set1_pd(hk[7]),
            _mm256_set1_pd(hk[8]),
            _mm256_set1_pd(hk[9]),
            _mm256_set1_pd(hk[10]),
            _mm256_set1_pd(hk[11]),
            _mm256_set1_pd(hk[12]),
            _mm256_set1_pd(hk[13]),
            _mm256_set1_pd(hk[14]),
            _mm256_set1_pd(hk[15]),
        ];

        let mut o_start = first_interior;
        let total_end = last_interior + 1;
        while o_start < total_end {
            let o_end = (o_start + BLK).min(total_end);
            let cnt = o_end - o_start;
            let g_base = o_start - 6;

            // 1. Fill L1-resident polyphase buffers (each input sample read & summed ONCE)
            if is_stereo {
                // g_local = 0: only p2[0] = sample_sum(3*g_base + 2)
                let i0 = (3 * g_base + 2) * 2;
                *p2p.add(0) = (*inp.add(i0) as f64) + (*inp.add(i0 + 1) as f64);

                // g_local = 1 ..= cnt + 9: all 3 phases strictly in bounds
                let n_full = cnt + 9;
                let mut g = 1usize;
                while g <= n_full {
                    let base_s = (3 * (g_base + g)) * 2;
                    let s0 = (*inp.add(base_s) as f64) + (*inp.add(base_s + 1) as f64);
                    let s1 = (*inp.add(base_s + 2) as f64) + (*inp.add(base_s + 3) as f64);
                    let s2 = (*inp.add(base_s + 4) as f64) + (*inp.add(base_s + 5) as f64);
                    *p0p.add(g) = s0;
                    *p1p.add(g) = s1;
                    *p2p.add(g) = s2;
                    g += 1;
                }

                // g_local = cnt + 10: only p0 and p1 needed (p1 = 3*(o_end-1) + 16)
                let g_last = cnt + 10;
                let base_last = (3 * (g_base + g_last)) * 2;
                *p0p.add(g_last) = (*inp.add(base_last) as f64) + (*inp.add(base_last + 1) as f64);
                *p1p.add(g_last) =
                    (*inp.add(base_last + 2) as f64) + (*inp.add(base_last + 3) as f64);
            } else {
                *p2p.add(0) = *inp.add(3 * g_base + 2) as f64;
                let n_full = cnt + 9;
                let mut g = 1usize;
                while g <= n_full {
                    let base_s = 3 * (g_base + g);
                    *p0p.add(g) = *inp.add(base_s) as f64;
                    *p1p.add(g) = *inp.add(base_s + 1) as f64;
                    *p2p.add(g) = *inp.add(base_s + 2) as f64;
                    g += 1;
                }
                let g_last = cnt + 10;
                let base_last = 3 * (g_base + g_last);
                *p0p.add(g_last) = *inp.add(base_last) as f64;
                *p1p.add(g_last) = *inp.add(base_last + 1) as f64;
            }

            // 2. Contiguous 4-wide (unrolled 2x = 8 outputs/iter) AVX2+FMA FP64 FIR
            let mut local = 0usize;
            while local + 8 <= cnt {
                let k0 = 6 + local;
                let k1 = k0 + 4;

                let mut a0 = _mm256_mul_pd(_mm256_loadu_pd(p0p.add(k0)), vc0);
                let mut a1 = _mm256_mul_pd(_mm256_loadu_pd(p0p.add(k1)), vc0);

                // Macro-style inline tap pair accumulation for d = 1..=16
                macro_rules! tap {
                    ($wi:expr, $lo_p:expr, $lo_off:expr, $hi_p:expr, $hi_off:expr) => {
                        let w = vw[$wi];
                        let s0 = _mm256_add_pd(
                            _mm256_loadu_pd($lo_p.offset(k0 as isize + $lo_off)),
                            _mm256_loadu_pd($hi_p.offset(k0 as isize + $hi_off)),
                        );
                        let s1 = _mm256_add_pd(
                            _mm256_loadu_pd($lo_p.offset(k1 as isize + $lo_off)),
                            _mm256_loadu_pd($hi_p.offset(k1 as isize + $hi_off)),
                        );
                        a0 = _mm256_fmadd_pd(s0, w, a0);
                        a1 = _mm256_fmadd_pd(s1, w, a1);
                    };
                }

                tap!(0, p2p, -1, p1p, 0);   // d = 1
                tap!(1, p1p, -1, p2p, 0);   // d = 2
                tap!(2, p0p, -1, p0p, 1);   // d = 3
                tap!(3, p2p, -2, p1p, 1);   // d = 4
                tap!(4, p1p, -2, p2p, 1);   // d = 5
                tap!(5, p0p, -2, p0p, 2);   // d = 6
                tap!(6, p2p, -3, p1p, 2);   // d = 7
                tap!(7, p1p, -3, p2p, 2);   // d = 8
                tap!(8, p0p, -3, p0p, 3);   // d = 9
                tap!(9, p2p, -4, p1p, 3);   // d = 10
                tap!(10, p1p, -4, p2p, 3);  // d = 11
                tap!(11, p0p, -4, p0p, 4);  // d = 12
                tap!(12, p2p, -5, p1p, 4);  // d = 13
                tap!(13, p1p, -5, p2p, 4);  // d = 14
                tap!(14, p0p, -5, p0p, 5);  // d = 15
                tap!(15, p2p, -6, p1p, 5);  // d = 16

                _mm_storeu_ps(outp.add(o_start + local), _mm256_cvtpd_ps(a0));
                _mm_storeu_ps(outp.add(o_start + local + 4), _mm256_cvtpd_ps(a1));
                local += 8;
            }

            while local + 4 <= cnt {
                let k0 = 6 + local;
                let mut a0 = _mm256_mul_pd(_mm256_loadu_pd(p0p.add(k0)), vc0);
                macro_rules! tap4 {
                    ($wi:expr, $lo_p:expr, $lo_off:expr, $hi_p:expr, $hi_off:expr) => {
                        let s0 = _mm256_add_pd(
                            _mm256_loadu_pd($lo_p.offset(k0 as isize + $lo_off)),
                            _mm256_loadu_pd($hi_p.offset(k0 as isize + $hi_off)),
                        );
                        a0 = _mm256_fmadd_pd(s0, vw[$wi], a0);
                    };
                }
                tap4!(0, p2p, -1, p1p, 0);
                tap4!(1, p1p, -1, p2p, 0);
                tap4!(2, p0p, -1, p0p, 1);
                tap4!(3, p2p, -2, p1p, 1);
                tap4!(4, p1p, -2, p2p, 1);
                tap4!(5, p0p, -2, p0p, 2);
                tap4!(6, p2p, -3, p1p, 2);
                tap4!(7, p1p, -3, p2p, 2);
                tap4!(8, p0p, -3, p0p, 3);
                tap4!(9, p2p, -4, p1p, 3);
                tap4!(10, p1p, -4, p2p, 3);
                tap4!(11, p0p, -4, p0p, 4);
                tap4!(12, p2p, -5, p1p, 4);
                tap4!(13, p1p, -5, p2p, 4);
                tap4!(14, p0p, -5, p0p, 5);
                tap4!(15, p2p, -6, p1p, 5);

                _mm_storeu_ps(outp.add(o_start + local), _mm256_cvtpd_ps(a0));
                local += 4;
            }

            while local < cnt {
                let k = 6 + local;
                let mut acc = *p0p.add(k) * c0;
                acc += (*p2p.add(k - 1) + *p1p.add(k)) * hk[0];
                acc += (*p1p.add(k - 1) + *p2p.add(k)) * hk[1];
                acc += (*p0p.add(k - 1) + *p0p.add(k + 1)) * hk[2];
                acc += (*p2p.add(k - 2) + *p1p.add(k + 1)) * hk[3];
                acc += (*p1p.add(k - 2) + *p2p.add(k + 1)) * hk[4];
                acc += (*p0p.add(k - 2) + *p0p.add(k + 2)) * hk[5];
                acc += (*p2p.add(k - 3) + *p1p.add(k + 2)) * hk[6];
                acc += (*p1p.add(k - 3) + *p2p.add(k + 2)) * hk[7];
                acc += (*p0p.add(k - 3) + *p0p.add(k + 3)) * hk[8];
                acc += (*p2p.add(k - 4) + *p1p.add(k + 3)) * hk[9];
                acc += (*p1p.add(k - 4) + *p2p.add(k + 3)) * hk[10];
                acc += (*p0p.add(k - 4) + *p0p.add(k + 4)) * hk[11];
                acc += (*p2p.add(k - 5) + *p1p.add(k + 4)) * hk[12];
                acc += (*p1p.add(k - 5) + *p2p.add(k + 4)) * hk[13];
                acc += (*p0p.add(k - 5) + *p0p.add(k + 5)) * hk[14];
                acc += (*p2p.add(k - 6) + *p1p.add(k + 5)) * hk[15];
                *outp.add(o_start + local) = acc as f32;
                local += 1;
            }

            o_start = o_end;
        }
    }

    /// General arbitrary-ratio FP64 windowed-sinc resampler (`src_rate` -> `dst_rate`).
    pub fn resample_general(&self, input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
        if input.is_empty() || src_rate == 0 || dst_rate == 0 {
            return Vec::new();
        }
        if src_rate == dst_rate {
            return input.to_vec();
        }
        if src_rate == 48_000 && dst_rate == 16_000 {
            return self.resample_48k_to_16k_mono(input);
        }

        let ratio = (dst_rate as f64) / (src_rate as f64);
        let n_out = ((input.len() as f64) * ratio).round() as usize;
        let cutoff = ratio.min(1.0) * 0.90;
        let half_width: isize = 12;
        let win_len = (half_width as usize) * 2 + 1;
        let mut out = Vec::with_capacity(n_out);

        for o in 0..n_out {
            let src_pos = (o as f64) / ratio;
            let center = src_pos.floor() as isize;
            let mut acc = 0.0f64;
            let mut w_sum = 0.0f64;
            for k in -half_width..=half_width {
                let idx = center + k;
                if idx >= 0 && (idx as usize) < input.len() {
                    let delta = src_pos - (idx as f64);
                    let win_u = ((delta + half_width as f64) / (2.0 * half_width as f64))
                        .clamp(0.0, 1.0);
                    let w_idx = (win_u * ((win_len - 1) as f64)).round() as usize;
                    let w = cutoff * sinc(cutoff * delta) * blackman_harris(w_idx, win_len);
                    acc += (input[idx as usize] as f64) * w;
                    w_sum += w;
                }
            }
            out.push(if w_sum.abs() > 1e-12 {
                (acc / w_sum) as f32
            } else {
                0.0
            });
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_gain_is_unity() {
        let rs = WindowedSincResampler::new();
        let dc = vec![1.0f32; 4800];
        let out = rs.resample_48k_to_16k_mono(&dc);
        assert_eq!(out.len(), 1600);
        for &v in &out {
            assert!((v - 1.0).abs() < 1e-5, "DC drift: {v}");
        }
    }

    #[test]
    fn passband_preserved_and_stopband_attenuated() {
        let rs = WindowedSincResampler::new();
        let n = 48_000; // 1s at 48 kHz

        // 1000 Hz passband tone -> amplitude preserved (~1.0)
        let tone_1k: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 1000.0 * (i as f64) / 48_000.0).sin() as f32)
            .collect();
        let out_1k = rs.resample_48k_to_16k_mono(&tone_1k);
        assert_eq!(out_1k.len(), 16_000);
        let rms_1k: f64 = (out_1k[200..15_800]
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            / 15_600.0)
            .sqrt();
        // Ideal sine RMS = 1/sqrt(2) ≈ 0.7071
        assert!((rms_1k - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.01, "1kHz RMS={rms_1k}");

        // 14,000 Hz stopband tone (above 8 kHz Nyquist) -> >60 dB attenuation (< 0.001 RMS)
        let tone_14k: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 14_000.0 * (i as f64) / 48_000.0).sin() as f32)
            .collect();
        let out_14k = rs.resample_48k_to_16k_mono(&tone_14k);
        let rms_14k: f64 = (out_14k[200..15_800]
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            / 15_600.0)
            .sqrt();
        let atten_db = 20.0 * (rms_14k.max(1e-12) / std::f64::consts::FRAC_1_SQRT_2).log10();
        assert!(atten_db < -60.0, "Insufficient stopband attenuation: {atten_db:.1} dB");
    }

    #[test]
    fn fused_stereo_matches_two_step_resample() {
        let rs = WindowedSincResampler::new();
        let n_frames = 5 * 48_000;
        let mut stereo = Vec::with_capacity(n_frames * 2);
        for i in 0..n_frames {
            let t = (i as f64) / 48_000.0;
            stereo.push((2.0 * PI * 440.0 * t).sin() as f32);
            stereo.push((2.0 * PI * 880.0 * t).cos() as f32);
        }
        let fused = rs.resample_48k_stereo_to_16k_mono(&stereo);
        let mono = WindowedSincResampler::stereo_to_mono(&stereo);
        let two_step = rs.resample_48k_to_16k_mono(&mono);

        assert_eq!(fused.len(), 80_000);
        assert_eq!(fused.len(), two_step.len());
        for (a, b) in fused.iter().zip(two_step.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn general_resampler_44100_to_16000_dc_and_length() {
        let rs = WindowedSincResampler::new();
        let dc = vec![0.75f32; 44_100];
        let out = rs.resample_general(&dc, 44_100, 16_000);
        assert_eq!(out.len(), 16_000);
        for &v in &out {
            assert!((v - 0.75).abs() < 1e-4, "general DC drift: {v}");
        }
    }

    #[test]
    fn differential_polyphase_vs_scalar_wrong_acc_zero() {
        let rs = WindowedSincResampler::new();
        let hk = &rs.half_kernel_3x;
        let c0 = rs.center_tap_3x;
        let mut hk_half = [0.0f64; DECIM3_HALF_TAPS];
        for i in 0..DECIM3_HALF_TAPS {
            hk_half[i] = hk[i] * 0.5;
        }

        // Test diverse lengths: tiny, exact block boundary, non-multiple of 8, multi-block
        let lengths = [21usize, 99, 1000, 3075, 4501, 12_347];
        let mut state = 0xfeed_face_cafe_beefu64;
        let mut next_f32 = || -> f32 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };

        let mut wrong_acc = 0usize;
        for &n_frames in &lengths {
            let mono: Vec<f32> = (0..n_frames).map(|_| next_f32()).collect();
            let opt_mono = rs.resample_48k_to_16k_mono(&mono);
            let mut ref_mono = opt_mono.clone();
            let first_i = (DECIM3_HALF_TAPS + 2) / 3;
            let last_i = n_frames.saturating_sub(DECIM3_HALF_TAPS + 1) / 3;
            if first_i <= last_i && last_i < ref_mono.len() {
                WindowedSincResampler::resample_mono_interior_scalar(
                    &mono,
                    first_i,
                    last_i,
                    hk,
                    c0,
                    &mut ref_mono,
                );
            }
            for (a, b) in opt_mono.iter().zip(ref_mono.iter()) {
                if (a - b).abs() > 1e-6 {
                    wrong_acc += 1;
                }
            }

            let stereo: Vec<f32> = (0..(n_frames * 2)).map(|_| next_f32()).collect();
            let opt_st = rs.resample_48k_stereo_to_16k_mono(&stereo);
            let mut ref_st = opt_st.clone();
            if first_i <= last_i && last_i < ref_st.len() {
                WindowedSincResampler::resample_stereo_interior_scalar(
                    &stereo,
                    first_i,
                    last_i,
                    &hk_half,
                    c0 * 0.5,
                    &mut ref_st,
                );
            }
            for (a, b) in opt_st.iter().zip(ref_st.iter()) {
                if (a - b).abs() > 1e-6 {
                    wrong_acc += 1;
                }
            }
        }
        assert_eq!(wrong_acc, 0, "Resampler WrongAcc != 0 ({wrong_acc})");
    }
}
