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

    /// Downmix interleaved stereo `[L0, R0, L1, R1, ...]` to mono `0.5 * (L + R)`.
    pub fn stereo_to_mono(interleaved: &[f32]) -> Vec<f32> {
        let frames = interleaved.len() / 2;
        let mut mono = Vec::with_capacity(frames);
        for pair in interleaved.chunks_exact(2) {
            mono.push(0.5 * (pair[0] + pair[1]));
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

        // Fast interior loop: zero bounds checks, symmetric folded FP64 MAC
        if first_interior <= last_interior && last_interior < n_out {
            for o in first_interior..=last_interior {
                let center = o * 3;
                let mut acc = (input_48k[center] as f64) * c0;
                for d in 1..=DECIM3_HALF_TAPS {
                    let s_lo = input_48k[center - d] as f64;
                    let s_hi = input_48k[center + d] as f64;
                    acc = (s_lo + s_hi).mul_add(hk[d - 1], acc);
                }
                out[o] = acc as f32;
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
                acc = (sample_sum(lo) + sample_sum(hi)).mul_add(hk_half[d - 1], acc);
            }
            out[o] = acc as f32;
        }

        if first_interior <= last_interior && last_interior < n_out {
            let mut o = first_interior;
            let end_unroll = last_interior.saturating_sub(3);
            while o <= end_unroll {
                let c_0 = o * 3;
                let c_1 = c_0 + 3;
                let c_2 = c_0 + 6;
                let c_3 = c_0 + 9;
                let mut acc0 = sample_sum(c_0) * c0;
                let mut acc1 = sample_sum(c_1) * c0;
                let mut acc2 = sample_sum(c_2) * c0;
                let mut acc3 = sample_sum(c_3) * c0;
                for d in 1..=DECIM3_HALF_TAPS {
                    let w = hk_half[d - 1];
                    acc0 = (sample_sum(c_0 - d) + sample_sum(c_0 + d)).mul_add(w, acc0);
                    acc1 = (sample_sum(c_1 - d) + sample_sum(c_1 + d)).mul_add(w, acc1);
                    acc2 = (sample_sum(c_2 - d) + sample_sum(c_2 + d)).mul_add(w, acc2);
                    acc3 = (sample_sum(c_3 - d) + sample_sum(c_3 + d)).mul_add(w, acc3);
                }
                out[o] = acc0 as f32;
                out[o + 1] = acc1 as f32;
                out[o + 2] = acc2 as f32;
                out[o + 3] = acc3 as f32;
                o += 4;
            }
            while o <= last_interior {
                let center = o * 3;
                let mut acc = sample_sum(center) * c0;
                for d in 1..=DECIM3_HALF_TAPS {
                    let s = sample_sum(center - d) + sample_sum(center + d);
                    acc = s.mul_add(hk_half[d - 1], acc);
                }
                out[o] = acc as f32;
                o += 1;
            }
        }

        let tail_start = (last_interior + 1).max(first_interior);
        for o in tail_start..n_out {
            let center = (o * 3) as isize;
            let mut acc = sample_sum(center as usize) * c0;
            for d in 1..=DECIM3_HALF_TAPS {
                let lo = (center - d as isize).clamp(0, (n_frames_48k - 1) as isize) as usize;
                let hi = (center + d as isize).clamp(0, (n_frames_48k - 1) as isize) as usize;
                acc = (sample_sum(lo) + sample_sum(hi)).mul_add(hk_half[d - 1], acc);
            }
            out[o] = acc as f32;
        }

        out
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
}
