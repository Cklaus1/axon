//! Pure Rust SIMD-friendly Cooley-Tukey Radix-2 FFT.
//!
//! Uses split real/imaginary contiguous arrays and precomputed stage twiddle
//! tables so LLVM auto-vectorizes butterflies cleanly across AVX2 / AVX-512.
//! Also provides a dual-frame real-FFT packer that computes two 512-point real
//! power spectra in a single complex 512-point radix-2 FFT via conjugate
//! symmetry (exact mathematical equivalence, ~2x throughput).

use std::f64::consts::PI;

pub const N_FFT_512: usize = 512;
pub const N_BINS_512: usize = N_FFT_512 / 2 + 1; // 257

/// General power-of-2 Cooley-Tukey radix-2 FFT planner (zero external crates).
#[derive(Clone, Debug)]
pub struct Radix2Fft {
    n: usize,
    /// Swap pairs `(i, rev[i])` with `i < rev[i]` for in-place bit reversal.
    bitrev_pairs: Vec<(usize, usize)>,
    /// Stage-by-stage twiddle cosines and sines (packed flat per stage).
    stage_tw_re: Vec<Vec<f32>>,
    stage_tw_im: Vec<Vec<f32>>,
}

impl Radix2Fft {
    /// Construct a planner for size `n` (must be a power of 2 and >= 2).
    pub fn new(n: usize) -> Self {
        assert!(n >= 2 && n.is_power_of_two(), "FFT size must be a power of 2 >= 2");
        let bits = n.trailing_zeros();

        let mut bitrev_pairs = Vec::with_capacity(n / 2);
        for i in 0..n {
            let j = (i.reverse_bits()) >> (usize::BITS - bits);
            if i < j {
                bitrev_pairs.push((i, j));
            }
        }

        let mut stage_tw_re = Vec::with_capacity(bits as usize);
        let mut stage_tw_im = Vec::with_capacity(bits as usize);
        let mut half = 1usize;
        while half < n {
            let step = half * 2;
            let mut tw_r = Vec::with_capacity(half);
            let mut tw_i = Vec::with_capacity(half);
            let angle_step = -2.0 * PI / (step as f64);
            for k in 0..half {
                let ang = angle_step * (k as f64);
                tw_r.push(ang.cos() as f32);
                tw_i.push(ang.sin() as f32);
            }
            stage_tw_re.push(tw_r);
            stage_tw_im.push(tw_i);
            half = step;
        }

        Self {
            n,
            bitrev_pairs,
            stage_tw_re,
            stage_tw_im,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.n
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// In-place forward complex Cooley-Tukey radix-2 FFT on split `(re, im)` buffers.
    #[inline]
    pub fn fft_inplace(&self, re: &mut [f32], im: &mut [f32]) {
        let n = self.n;
        debug_assert_eq!(re.len(), n);
        debug_assert_eq!(im.len(), n);

        // 1. Bit-reversal permutation
        for &(i, j) in &self.bitrev_pairs {
            re.swap(i, j);
            im.swap(i, j);
        }

        // 2. Stage 0 (half = 1, twiddle = 1 + 0i): simple add/sub pairs
        {
            let mut i = 0;
            while i < n {
                let r0 = re[i];
                let i0 = im[i];
                let r1 = re[i + 1];
                let i1 = im[i + 1];
                re[i] = r0 + r1;
                im[i] = i0 + i1;
                re[i + 1] = r0 - r1;
                im[i + 1] = i0 - i1;
                i += 2;
            }
        }

        // 3. Stage 1 (half = 2, twiddles = {1, -i})
        if n >= 4 {
            let mut i = 0;
            while i < n {
                // k = 0: tw = 1
                let ar0 = re[i];
                let ai0 = im[i];
                let br0 = re[i + 2];
                let bi0 = im[i + 2];
                re[i] = ar0 + br0;
                im[i] = ai0 + bi0;
                re[i + 2] = ar0 - br0;
                im[i + 2] = ai0 - bi0;

                // k = 1: tw = -i => (br + i*bi)*(-i) = bi - i*br
                let ar1 = re[i + 1];
                let ai1 = im[i + 1];
                let br1 = re[i + 3];
                let bi1 = im[i + 3];
                re[i + 1] = ar1 + bi1;
                im[i + 1] = ai1 - br1;
                re[i + 3] = ar1 - bi1;
                im[i + 3] = ai1 + br1;
                i += 4;
            }
        }

        // 4. Remaining stages (half >= 4): tight contiguous SIMD-friendly inner loops
        let mut half = 4usize;
        let mut stage_idx = 2usize;
        while half < n {
            let step = half * 2;
            let tw_r = &self.stage_tw_re[stage_idx];
            let tw_i = &self.stage_tw_im[stage_idx];

            let mut base = 0;
            while base < n {
                let (lo_r, hi_r) = re[base..base + step].split_at_mut(half);
                let (lo_i, hi_i) = im[base..base + step].split_at_mut(half);

                // Contiguous slices of identical length `half` enable clean LLVM vectorization
                for k in 0..half {
                    let wr = tw_r[k];
                    let wi = tw_i[k];
                    let br = hi_r[k];
                    let bi = hi_i[k];
                    let tr = wr * br - wi * bi;
                    let ti = wr * bi + wi * br;

                    let ar = lo_r[k];
                    let ai = lo_i[k];
                    lo_r[k] = ar + tr;
                    lo_i[k] = ai + ti;
                    hi_r[k] = ar - tr;
                    hi_i[k] = ai - ti;
                }
                base += step;
            }
            half = step;
            stage_idx += 1;
        }
    }

    /// Compute the one-sided power spectrum `|X[k]|^2` (`k = 0..=N/2`) of a single
    /// 512-point real frame.
    #[inline]
    pub fn real_power_spectrum_512(
        &self,
        frame: &[f32; N_FFT_512],
        power: &mut [f32; N_BINS_512],
    ) {
        debug_assert_eq!(self.n, N_FFT_512);
        let mut re = *frame;
        let mut im = [0.0f32; N_FFT_512];
        self.fft_inplace(&mut re, &mut im);
        for k in 0..N_BINS_512 {
            let r = re[k];
            let i = im[k];
            power[k] = r * r + i * i;
        }
    }

    /// Compute exact one-sided power spectra `|X[k]|^2` and `|Y[k]|^2` for TWO
    /// 512-point real frames simultaneously using a single complex 512-point FFT.
    ///
    /// Let `z[n] = x[n] + i*y[n]`, `Z = FFT(z)`. By conjugate symmetry:
    ///   `X[k] = 0.5 * (Z[k] + conj(Z[N-k]))`
    ///   `Y[k] = -0.5i * (Z[k] - conj(Z[N-k]))`
    #[inline]
    pub fn dual_real_power_spectrum_512(
        &self,
        frame_a: &[f32; N_FFT_512],
        frame_b: &[f32; N_FFT_512],
        power_a: &mut [f32; N_BINS_512],
        power_b: &mut [f32; N_BINS_512],
    ) {
        debug_assert_eq!(self.n, N_FFT_512);
        let mut re = *frame_a;
        let mut im = *frame_b;
        self.fft_inplace(&mut re, &mut im);

        // DC (k = 0) and Nyquist (k = N/2) are purely real for both X and Y
        power_a[0] = re[0] * re[0];
        power_b[0] = im[0] * im[0];

        let nyq = N_FFT_512 / 2;
        power_a[nyq] = re[nyq] * re[nyq];
        power_b[nyq] = im[nyq] * im[nyq];

        for k in 1..nyq {
            let nk = N_FFT_512 - k;
            let a = re[k];
            let b = im[k];
            let c = re[nk];
            let d = im[nk];

            let xr = a + c;
            let xi = b - d;
            power_a[k] = 0.25 * (xr * xr + xi * xi);

            let yr = b + d;
            let yi = c - a;
            power_b[k] = 0.25 * (yr * yr + yi * yi);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_dft(re_in: &[f32], im_in: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let n = re_in.len();
        let mut out_r = vec![0.0f32; n];
        let mut out_i = vec![0.0f32; n];
        for k in 0..n {
            let mut sr = 0.0f64;
            let mut si = 0.0f64;
            for j in 0..n {
                let ang = -2.0 * PI * (k * j) as f64 / (n as f64);
                let (s, c) = ang.sin_cos();
                let xr = re_in[j] as f64;
                let xi = im_in[j] as f64;
                sr += xr * c - xi * s;
                si += xr * s + xi * c;
            }
            out_r[k] = sr as f32;
            out_i[k] = si as f32;
        }
        (out_r, out_i)
    }

    #[test]
    fn radix2_matches_naive_dft() {
        let n = 64;
        let fft = Radix2Fft::new(n);
        let mut re: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.37).sin()).collect();
        let mut im: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.19).cos() * 0.5).collect();
        let (ref_r, ref_i) = naive_dft(&re, &im);

        fft.fft_inplace(&mut re, &mut im);
        for k in 0..n {
            assert!((re[k] - ref_r[k]).abs() < 1e-4, "re mismatch at bin {k}");
            assert!((im[k] - ref_i[k]).abs() < 1e-4, "im mismatch at bin {k}");
        }
    }

    #[test]
    fn dual_real_fft_matches_single_real_ffts_and_parseval() {
        let fft = Radix2Fft::new(N_FFT_512);
        let mut a = [0.0f32; N_FFT_512];
        let mut b = [0.0f32; N_FFT_512];
        for i in 0..N_FFT_512 {
            a[i] = (2.0 * std::f32::consts::PI * 7.0 * i as f32 / 512.0).sin()
                + 0.3 * (2.0 * std::f32::consts::PI * 43.0 * i as f32 / 512.0).cos();
            b[i] = (2.0 * std::f32::consts::PI * 19.0 * i as f32 / 512.0).cos()
                - 0.4 * (2.0 * std::f32::consts::PI * 101.0 * i as f32 / 512.0).sin();
        }

        let mut pa_ref = [0.0f32; N_BINS_512];
        let mut pb_ref = [0.0f32; N_BINS_512];
        fft.real_power_spectrum_512(&a, &mut pa_ref);
        fft.real_power_spectrum_512(&b, &mut pb_ref);

        let mut pa_dual = [0.0f32; N_BINS_512];
        let mut pb_dual = [0.0f32; N_BINS_512];
        fft.dual_real_power_spectrum_512(&a, &b, &mut pa_dual, &mut pb_dual);

        for k in 0..N_BINS_512 {
            let tol_a = 1e-5 * pa_ref[k].abs().max(1.0);
            let tol_b = 1e-5 * pb_ref[k].abs().max(1.0);
            assert!(
                (pa_dual[k] - pa_ref[k]).abs() <= tol_a,
                "pa mismatch at bin {k}: {} vs {} (tol {tol_a})",
                pa_dual[k],
                pa_ref[k]
            );
            assert!(
                (pb_dual[k] - pb_ref[k]).abs() <= tol_b,
                "pb mismatch at bin {k}: {} vs {} (tol {tol_b})",
                pb_dual[k],
                pb_ref[k]
            );
        }

        // Parseval's theorem check on frame A
        let time_energy: f64 = a.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let freq_energy: f64 = (pa_dual[0] as f64
            + pa_dual[N_BINS_512 - 1] as f64
            + 2.0 * pa_dual[1..N_BINS_512 - 1].iter().map(|&v| v as f64).sum::<f64>())
            / (N_FFT_512 as f64);
        assert!(
            (time_energy - freq_energy).abs() < 1e-2,
            "Parseval mismatch: time={time_energy}, freq={freq_energy}"
        );
    }
}
