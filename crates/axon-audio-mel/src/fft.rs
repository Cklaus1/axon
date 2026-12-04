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
    /// Full bit-reversal lookup table (`bitrev[i] = rev(i)`).
    bitrev: Vec<usize>,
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

        let mut bitrev = Vec::with_capacity(n);
        let mut bitrev_pairs = Vec::with_capacity(n / 2);
        for i in 0..n {
            let j = (i.reverse_bits()) >> (usize::BITS - bits);
            bitrev.push(j);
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
            bitrev,
            bitrev_pairs,
            stage_tw_re,
            stage_tw_im,
        }
    }

    #[inline]
    pub(crate) fn bitrev_table(&self) -> &[usize] {
        &self.bitrev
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
        assert_eq!(re.len(), n);
        assert_eq!(im.len(), n);

        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                // SAFETY: AVX2 + FMA runtime-verified and lengths asserted == self.n.
                unsafe {
                    self.fft_inplace_avx2(re, im);
                }
                return;
            }
        }
        self.fft_inplace_scalar(re, im);
    }

    #[inline]
    fn fft_inplace_scalar(&self, re: &mut [f32], im: &mut [f32]) {
        let n = self.n;

        // 1. Bit-reversal permutation
        for &(i, j) in &self.bitrev_pairs {
            re.swap(i, j);
            im.swap(i, j);
        }

        // 2. Stage 0 (half = 1, twiddle = 1 + 0i): bounds-check-free chunk pairs
        for (rc, ic) in re.chunks_exact_mut(2).zip(im.chunks_exact_mut(2)) {
            let r0 = rc[0];
            let r1 = rc[1];
            let i0 = ic[0];
            let i1 = ic[1];
            rc[0] = r0 + r1;
            rc[1] = r0 - r1;
            ic[0] = i0 + i1;
            ic[1] = i0 - i1;
        }

        // 3. Stage 1 (half = 2, twiddles = {1, -i})
        if n >= 4 {
            for (rc, ic) in re.chunks_exact_mut(4).zip(im.chunks_exact_mut(4)) {
                let ar0 = rc[0];
                let ai0 = ic[0];
                let br0 = rc[2];
                let bi0 = ic[2];
                rc[0] = ar0 + br0;
                ic[0] = ai0 + bi0;
                rc[2] = ar0 - br0;
                ic[2] = ai0 - bi0;

                let ar1 = rc[1];
                let ai1 = ic[1];
                let br1 = rc[3];
                let bi1 = ic[3];
                rc[1] = ar1 + bi1;
                ic[1] = ai1 - br1;
                rc[3] = ar1 - bi1;
                ic[3] = ai1 + br1;
            }
        }

        // 4. Remaining stages (half >= 4): tight contiguous SIMD-friendly inner loops
        let mut half = 4usize;
        let mut stage_idx = 2usize;
        while half < n {
            let step = half * 2;
            let tw_r = &self.stage_tw_re[stage_idx][..half];
            let tw_i = &self.stage_tw_im[stage_idx][..half];

            for (rc, ic) in re.chunks_exact_mut(step).zip(im.chunks_exact_mut(step)) {
                let (lo_r, hi_r) = rc.split_at_mut(half);
                let (lo_i, hi_i) = ic.split_at_mut(half);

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
            }
            half = step;
            stage_idx += 1;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn fft_inplace_avx2(&self, re: &mut [f32], im: &mut [f32]) {
        use std::arch::x86_64::*;

        let n = self.n;
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();

        // 1. Bit-reversal permutation
        for &(i, j) in &self.bitrev_pairs {
            let tr = *rp.add(i);
            *rp.add(i) = *rp.add(j);
            *rp.add(j) = tr;
            let ti = *ip.add(i);
            *ip.add(i) = *ip.add(j);
            *ip.add(j) = ti;
        }

        // 2. Stage 0 (half = 1, tw = 1)
        let mut i = 0usize;
        while i < n {
            let r0 = *rp.add(i);
            let r1 = *rp.add(i + 1);
            let i0 = *ip.add(i);
            let i1 = *ip.add(i + 1);
            *rp.add(i) = r0 + r1;
            *rp.add(i + 1) = r0 - r1;
            *ip.add(i) = i0 + i1;
            *ip.add(i + 1) = i0 - i1;
            i += 2;
        }

        // 3. Stage 1 (half = 2, tw = {1, -i})
        if n >= 4 {
            let mut i = 0usize;
            while i < n {
                let ar0 = *rp.add(i);
                let ai0 = *ip.add(i);
                let br0 = *rp.add(i + 2);
                let bi0 = *ip.add(i + 2);
                *rp.add(i) = ar0 + br0;
                *ip.add(i) = ai0 + bi0;
                *rp.add(i + 2) = ar0 - br0;
                *ip.add(i + 2) = ai0 - bi0;

                let ar1 = *rp.add(i + 1);
                let ai1 = *ip.add(i + 1);
                let br1 = *rp.add(i + 3);
                let bi1 = *ip.add(i + 3);
                *rp.add(i + 1) = ar1 + bi1;
                *ip.add(i + 1) = ai1 - br1;
                *rp.add(i + 3) = ar1 - bi1;
                *ip.add(i + 3) = ai1 + br1;
                i += 4;
            }
        }

        // 4. Stage 2 (half = 4, 4-wide SSE/AVX butterfly)
        if n >= 8 {
            let tw_r = _mm_loadu_ps(self.stage_tw_re[2].as_ptr());
            let tw_i = _mm_loadu_ps(self.stage_tw_im[2].as_ptr());
            let mut base = 0usize;
            while base < n {
                let ar = _mm_loadu_ps(rp.add(base));
                let ai = _mm_loadu_ps(ip.add(base));
                let br = _mm_loadu_ps(rp.add(base + 4));
                let bi = _mm_loadu_ps(ip.add(base + 4));
                let tr = _mm_fmsub_ps(tw_r, br, _mm_mul_ps(tw_i, bi));
                let ti = _mm_fmadd_ps(tw_r, bi, _mm_mul_ps(tw_i, br));
                _mm_storeu_ps(rp.add(base), _mm_add_ps(ar, tr));
                _mm_storeu_ps(ip.add(base), _mm_add_ps(ai, ti));
                _mm_storeu_ps(rp.add(base + 4), _mm_sub_ps(ar, tr));
                _mm_storeu_ps(ip.add(base + 4), _mm_sub_ps(ai, ti));
                base += 8;
            }
        }

        // 5. Remaining stages (half >= 8): full 256-bit AVX2+FMA butterflies
        let mut half = 8usize;
        let mut stage_idx = 3usize;
        while half < n {
            let step = half * 2;
            let tw_rp = self.stage_tw_re[stage_idx].as_ptr();
            let tw_ip = self.stage_tw_im[stage_idx].as_ptr();

            let mut base = 0usize;
            while base < n {
                let lo_r = rp.add(base);
                let hi_r = lo_r.add(half);
                let lo_i = ip.add(base);
                let hi_i = lo_i.add(half);
                let mut k = 0usize;
                while k < half {
                    let wr = _mm256_loadu_ps(tw_rp.add(k));
                    let wi = _mm256_loadu_ps(tw_ip.add(k));
                    let br = _mm256_loadu_ps(hi_r.add(k));
                    let bi = _mm256_loadu_ps(hi_i.add(k));
                    let tr = _mm256_fmsub_ps(wr, br, _mm256_mul_ps(wi, bi));
                    let ti = _mm256_fmadd_ps(wr, bi, _mm256_mul_ps(wi, br));
                    let ar = _mm256_loadu_ps(lo_r.add(k));
                    let ai = _mm256_loadu_ps(lo_i.add(k));
                    _mm256_storeu_ps(lo_r.add(k), _mm256_add_ps(ar, tr));
                    _mm256_storeu_ps(lo_i.add(k), _mm256_add_ps(ai, ti));
                    _mm256_storeu_ps(hi_r.add(k), _mm256_sub_ps(ar, tr));
                    _mm256_storeu_ps(hi_i.add(k), _mm256_sub_ps(ai, ti));
                    k += 8;
                }
                base += step;
            }
            half = step;
            stage_idx += 1;
        }
    }

    /// Batched 8-lane SoA 512-point dual-real power spectrum in AVX2+FMA.
    ///
    /// Computes 16 real 512-point power spectra simultaneously:
    ///   - `re[k]` holds 8 frames' bit-reversed input samples for the "A" half
    ///   - `im[k]` holds 8 frames' bit-reversed input samples for the "B" half
    ///
    /// Every FFT stage `0..9` executes at full 8-wide SIMD width with zero shuffles,
    /// zero bounds checks, and hoisted scalar-broadcast twiddles.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn dual_real_power_spectrum_512_x8_avx2(
        &self,
        re: &mut [std::arch::x86_64::__m256; N_FFT_512],
        im: &mut [std::arch::x86_64::__m256; N_FFT_512],
        power_a: &mut [std::arch::x86_64::__m256; N_BINS_512],
        power_b: &mut [std::arch::x86_64::__m256; N_BINS_512],
    ) {
        use std::arch::x86_64::*;

        debug_assert_eq!(self.n, N_FFT_512);
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();

        // Stage 0: half = 1, tw = 1 + 0i (pure add/sub, zero multiplies)
        let mut i = 0usize;
        while i < N_FFT_512 {
            let r0 = *rp.add(i);
            let r1 = *rp.add(i + 1);
            let i0 = *ip.add(i);
            let i1 = *ip.add(i + 1);
            *rp.add(i) = _mm256_add_ps(r0, r1);
            *rp.add(i + 1) = _mm256_sub_ps(r0, r1);
            *ip.add(i) = _mm256_add_ps(i0, i1);
            *ip.add(i + 1) = _mm256_sub_ps(i0, i1);
            i += 2;
        }

        // Stage 1: half = 2, tw = {1, -i} (zero multiplies)
        let mut i = 0usize;
        while i < N_FFT_512 {
            let ar0 = *rp.add(i);
            let ai0 = *ip.add(i);
            let br0 = *rp.add(i + 2);
            let bi0 = *ip.add(i + 2);
            *rp.add(i) = _mm256_add_ps(ar0, br0);
            *ip.add(i) = _mm256_add_ps(ai0, bi0);
            *rp.add(i + 2) = _mm256_sub_ps(ar0, br0);
            *ip.add(i + 2) = _mm256_sub_ps(ai0, bi0);

            let ar1 = *rp.add(i + 1);
            let ai1 = *ip.add(i + 1);
            let br1 = *rp.add(i + 3);
            let bi1 = *ip.add(i + 3);
            *rp.add(i + 1) = _mm256_add_ps(ar1, bi1);
            *ip.add(i + 1) = _mm256_sub_ps(ai1, br1);
            *rp.add(i + 3) = _mm256_sub_ps(ar1, bi1);
            *ip.add(i + 3) = _mm256_add_ps(ai1, br1);
            i += 4;
        }

        // Stage 2: half = 4, tw = {1, (1-i)/sqrt2, -i, (-1-i)/sqrt2}
        let tw2_r1 = _mm256_set1_ps(self.stage_tw_re[2][1]);
        let tw2_i1 = _mm256_set1_ps(self.stage_tw_im[2][1]);
        let tw2_r3 = _mm256_set1_ps(self.stage_tw_re[2][3]);
        let tw2_i3 = _mm256_set1_ps(self.stage_tw_im[2][3]);
        let mut i = 0usize;
        while i < N_FFT_512 {
            // k = 0: tw = 1
            let ar0 = *rp.add(i);
            let ai0 = *ip.add(i);
            let br0 = *rp.add(i + 4);
            let bi0 = *ip.add(i + 4);
            *rp.add(i) = _mm256_add_ps(ar0, br0);
            *ip.add(i) = _mm256_add_ps(ai0, bi0);
            *rp.add(i + 4) = _mm256_sub_ps(ar0, br0);
            *ip.add(i + 4) = _mm256_sub_ps(ai0, bi0);

            // k = 1: tw = (tw2_r1, tw2_i1) using exact FMA matching fft_inplace_avx2
            let ar1 = *rp.add(i + 1);
            let ai1 = *ip.add(i + 1);
            let br1 = *rp.add(i + 5);
            let bi1 = *ip.add(i + 5);
            let tr1 = _mm256_fmsub_ps(tw2_r1, br1, _mm256_mul_ps(tw2_i1, bi1));
            let ti1 = _mm256_fmadd_ps(tw2_r1, bi1, _mm256_mul_ps(tw2_i1, br1));
            *rp.add(i + 1) = _mm256_add_ps(ar1, tr1);
            *ip.add(i + 1) = _mm256_add_ps(ai1, ti1);
            *rp.add(i + 5) = _mm256_sub_ps(ar1, tr1);
            *ip.add(i + 5) = _mm256_sub_ps(ai1, ti1);

            // k = 2: tw = -i => tr = bi, ti = -br
            let ar2 = *rp.add(i + 2);
            let ai2 = *ip.add(i + 2);
            let br2 = *rp.add(i + 6);
            let bi2 = *ip.add(i + 6);
            *rp.add(i + 2) = _mm256_add_ps(ar2, bi2);
            *ip.add(i + 2) = _mm256_sub_ps(ai2, br2);
            *rp.add(i + 6) = _mm256_sub_ps(ar2, bi2);
            *ip.add(i + 6) = _mm256_add_ps(ai2, br2);

            // k = 3: tw = (tw2_r3, tw2_i3) using exact FMA matching fft_inplace_avx2
            let ar3 = *rp.add(i + 3);
            let ai3 = *ip.add(i + 3);
            let br3 = *rp.add(i + 7);
            let bi3 = *ip.add(i + 7);
            let tr3 = _mm256_fmsub_ps(tw2_r3, br3, _mm256_mul_ps(tw2_i3, bi3));
            let ti3 = _mm256_fmadd_ps(tw2_r3, bi3, _mm256_mul_ps(tw2_i3, br3));
            *rp.add(i + 3) = _mm256_add_ps(ar3, tr3);
            *ip.add(i + 3) = _mm256_add_ps(ai3, ti3);
            *rp.add(i + 7) = _mm256_sub_ps(ar3, tr3);
            *ip.add(i + 7) = _mm256_sub_ps(ai3, ti3);

            i += 8;
        }

        // Stages 3..8: half = 8, 16, 32, 64, 128, 256
        let mut half = 8usize;
        let mut stage_idx = 3usize;
        while half < N_FFT_512 {
            let step = half * 2;
            let quarter = half / 2;
            let tw_r = &self.stage_tw_re[stage_idx];
            let tw_i = &self.stage_tw_im[stage_idx];

            // k = 0: tw = 1
            let mut base = 0usize;
            while base < N_FFT_512 {
                let ar = *rp.add(base);
                let ai = *ip.add(base);
                let br = *rp.add(base + half);
                let bi = *ip.add(base + half);
                *rp.add(base) = _mm256_add_ps(ar, br);
                *ip.add(base) = _mm256_add_ps(ai, bi);
                *rp.add(base + half) = _mm256_sub_ps(ar, br);
                *ip.add(base + half) = _mm256_sub_ps(ai, bi);
                base += step;
            }

            // k = quarter: tw = -i
            let mut base = 0usize;
            while base < N_FFT_512 {
                let i0 = base + quarter;
                let i1 = i0 + half;
                let ar = *rp.add(i0);
                let ai = *ip.add(i0);
                let br = *rp.add(i1);
                let bi = *ip.add(i1);
                *rp.add(i0) = _mm256_add_ps(ar, bi);
                *ip.add(i0) = _mm256_sub_ps(ai, br);
                *rp.add(i1) = _mm256_sub_ps(ar, bi);
                *ip.add(i1) = _mm256_add_ps(ai, br);
                base += step;
            }

            // General k != 0, k != quarter: hoist scalar twiddle broadcast outside base loop
            for k in 1..half {
                if k == quarter {
                    continue;
                }
                let wr = _mm256_set1_ps(*tw_r.get_unchecked(k));
                let wi = _mm256_set1_ps(*tw_i.get_unchecked(k));
                let mut base = 0usize;
                while base < N_FFT_512 {
                    let i0 = base + k;
                    let i1 = i0 + half;
                    let br = *rp.add(i1);
                    let bi = *ip.add(i1);
                    let tr = _mm256_fmsub_ps(wr, br, _mm256_mul_ps(wi, bi));
                    let ti = _mm256_fmadd_ps(wr, bi, _mm256_mul_ps(wi, br));
                    let ar = *rp.add(i0);
                    let ai = *ip.add(i0);
                    *rp.add(i0) = _mm256_add_ps(ar, tr);
                    *ip.add(i0) = _mm256_add_ps(ai, ti);
                    *rp.add(i1) = _mm256_sub_ps(ar, tr);
                    *ip.add(i1) = _mm256_sub_ps(ai, ti);
                    base += step;
                }
            }

            half = step;
            stage_idx += 1;
        }

        // Unpack dual-real power spectra |X[k]|^2 and |Y[k]|^2
        let pap = power_a.as_mut_ptr();
        let pbp = power_b.as_mut_ptr();

        let r0 = *rp.add(0);
        let i0 = *ip.add(0);
        *pap.add(0) = _mm256_mul_ps(r0, r0);
        *pbp.add(0) = _mm256_mul_ps(i0, i0);

        let nyq = N_FFT_512 / 2;
        let rn = *rp.add(nyq);
        let inyq = *ip.add(nyq);
        *pap.add(nyq) = _mm256_mul_ps(rn, rn);
        *pbp.add(nyq) = _mm256_mul_ps(inyq, inyq);

        let quarter_v = _mm256_set1_ps(0.25f32);
        for k in 1..nyq {
            let nk = N_FFT_512 - k;
            let a = *rp.add(k);
            let b = *ip.add(k);
            let c = *rp.add(nk);
            let d = *ip.add(nk);

            let xr = _mm256_add_ps(a, c);
            let xi = _mm256_sub_ps(b, d);
            let pa_k = _mm256_mul_ps(quarter_v, _mm256_fmadd_ps(xr, xr, _mm256_mul_ps(xi, xi)));
            *pap.add(k) = pa_k;

            let yr = _mm256_add_ps(b, d);
            let yi = _mm256_sub_ps(c, a);
            let pb_k = _mm256_mul_ps(quarter_v, _mm256_fmadd_ps(yr, yr, _mm256_mul_ps(yi, yi)));
            *pbp.add(k) = pb_k;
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
