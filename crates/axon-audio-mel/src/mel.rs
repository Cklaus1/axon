//! 128-bin Slaney / Whisper Log-Mel Spectrogram Engine.
//!
//! Parameters match Whisper / Realtime-Venus audio frontend:
//!   - sample_rate = 16,000 Hz
//!   - win_length  = 400 samples (25 ms periodic Hann window)
//!   - n_fft       = 512 (zero-padded radix-2 Cooley-Tukey FFT)
//!   - hop_length  = 160 samples (10 ms -> 5s = 500 frames, 30s = 3000 frames)
//!   - n_mels      = 128 Slaney-normalized triangular mel bands (0..8000 Hz)
//!   - Whisper log10 dynamic-range clamp (80 dB) + `(x + 4.0) / 4.0` scaling

use crate::fft::{Radix2Fft, N_BINS_512, N_FFT_512};
use std::f64::consts::PI;

pub const WHISPER_SAMPLE_RATE: u32 = 16_000;
pub const WHISPER_WIN_LENGTH: usize = 400;
pub const WHISPER_HOP_LENGTH: usize = 160;
pub const WHISPER_N_MELS: usize = 128;

/// Row-major `[n_mels, n_frames]` log-mel spectrogram tensor.
#[derive(Clone, Debug)]
pub struct MelSpectrogram {
    pub n_mels: usize,
    pub n_frames: usize,
    /// Flattened `[mel_bin * n_frames + frame_idx]`.
    pub data: Vec<f32>,
}

impl MelSpectrogram {
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.n_mels, self.n_frames)
    }

    #[inline]
    pub fn get(&self, mel_bin: usize, frame: usize) -> f32 {
        self.data[mel_bin * self.n_frames + frame]
    }
}

/// Slaney mel scale (matches `librosa.hz_to_mel(..., htk=False)` & Whisper).
#[inline]
pub fn hz_to_mel_slaney(freq_hz: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP; // 15.0
    if freq_hz >= MIN_LOG_HZ {
        let logstep = (6.4_f64).ln() / 27.0;
        MIN_LOG_MEL + (freq_hz / MIN_LOG_HZ).ln() / logstep
    } else {
        freq_hz / F_SP
    }
}

/// Inverse Slaney mel scale (matches `librosa.mel_to_hz(..., htk=False)`).
#[inline]
pub fn mel_to_hz_slaney(mel: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP; // 15.0
    if mel >= MIN_LOG_MEL {
        let logstep = (6.4_f64).ln() / 27.0;
        MIN_LOG_HZ * (logstep * (mel - MIN_LOG_MEL)).exp()
    } else {
        mel * F_SP
    }
}

/// Sparse L1-resident triangular mel filterbank (only nonzero FFT bins stored).
#[derive(Clone, Debug)]
struct SparseMelFilterbank {
    n_mels: usize,
    /// Start FFT bin index for each mel band `m`.
    band_start_bin: Vec<usize>,
    /// Start/end offsets into `weights` for each mel band (`len == n_mels + 1`).
    band_offsets: Vec<usize>,
    /// Contiguous nonzero filter weights across all 128 bands.
    weights: Vec<f32>,
}

impl SparseMelFilterbank {
    fn build_slaney(n_mels: usize, n_fft: usize, sample_rate: u32, f_min: f64, f_max: f64) -> Self {
        let n_bins = n_fft / 2 + 1;
        let fft_freqs: Vec<f64> = (0..n_bins)
            .map(|k| (k as f64) * (sample_rate as f64) / (n_fft as f64))
            .collect();

        let mel_min = hz_to_mel_slaney(f_min);
        let mel_max = hz_to_mel_slaney(f_max);
        let mel_points: Vec<f64> = (0..=(n_mels + 1))
            .map(|i| mel_min + (mel_max - mel_min) * (i as f64) / ((n_mels + 1) as f64))
            .collect();
        let hz_points: Vec<f64> = mel_points.into_iter().map(mel_to_hz_slaney).collect();

        let mut band_start_bin = Vec::with_capacity(n_mels);
        let mut band_offsets = Vec::with_capacity(n_mels + 1);
        let mut weights = Vec::with_capacity(n_bins * 3);
        band_offsets.push(0);

        for m in 0..n_mels {
            let f_left = hz_points[m];
            let f_center = hz_points[m + 1];
            let f_right = hz_points[m + 2];
            // Slaney area normalization: 2 / (f_right - f_left)
            let enorm = 2.0 / (f_right - f_left).max(1e-12);

            let mut first_nz: Option<usize> = None;
            let mut last_nz: usize = 0;
            let mut dense = vec![0.0f32; n_bins];

            for (k, &f) in fft_freqs.iter().enumerate() {
                let w = if f > f_left && f < f_center {
                    (f - f_left) / (f_center - f_left)
                } else if f >= f_center && f < f_right {
                    (f_right - f) / (f_right - f_center)
                } else {
                    0.0
                };
                if w > 0.0 {
                    dense[k] = (w * enorm) as f32;
                    if first_nz.is_none() {
                        first_nz = Some(k);
                    }
                    last_nz = k;
                }
            }

            if let Some(start) = first_nz {
                band_start_bin.push(start);
                weights.extend_from_slice(&dense[start..=last_nz]);
            } else {
                // Fallback if a very narrow band falls strictly between two bins:
                // assign nearest FFT bin so no mel row is identically dead.
                let nearest = ((f_center * n_fft as f64) / sample_rate as f64)
                    .round()
                    .clamp(0.0, (n_bins - 1) as f64) as usize;
                band_start_bin.push(nearest);
                weights.push(enorm as f32);
            }
            band_offsets.push(weights.len());
        }

        Self {
            n_mels,
            band_start_bin,
            band_offsets,
            weights,
        }
    }

    #[inline]
    fn apply_frame(&self, power: &[f32; N_BINS_512], out_mel: &mut [f32; WHISPER_N_MELS]) {
        for m in 0..self.n_mels {
            let start = self.band_start_bin[m];
            let off0 = self.band_offsets[m];
            let off1 = self.band_offsets[m + 1];
            let w_slice = &self.weights[off0..off1];
            let p_slice = &power[start..start + w_slice.len()];

            let mut acc = 0.0f32;
            for (p, w) in p_slice.iter().zip(w_slice.iter()) {
                acc += *p * *w;
            }
            out_mel[m] = acc;
        }
    }

    /// Vectorized 16-frame sparse mel filterbank + minimax `log10f` written directly
    /// into row-major `[128, n_frames]` output (zero transpose, zero intermediate buffer).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn apply_16frames_log10_avx2(
        &self,
        power_a: &[std::arch::x86_64::__m256; N_BINS_512],
        power_b: &[std::arch::x86_64::__m256; N_BINS_512],
        out_data: *mut f32,
        n_frames: usize,
        t_base: usize,
        max_log_v: &mut std::arch::x86_64::__m256,
    ) {
        use std::arch::x86_64::*;

        let eps = _mm256_set1_ps(1e-10f32);
        let start_ptr = self.band_start_bin.as_ptr();
        let off_ptr = self.band_offsets.as_ptr();
        let w_ptr = self.weights.as_ptr();
        let pa_ptr = power_a.as_ptr();
        let pb_ptr = power_b.as_ptr();

        let mut cur_max = *max_log_v;
        for m in 0..WHISPER_N_MELS {
            let start = *start_ptr.add(m);
            let off0 = *off_ptr.add(m);
            let off1 = *off_ptr.add(m + 1);
            let count = off1 - off0;

            let mut acc_a = _mm256_setzero_ps();
            let mut acc_b = _mm256_setzero_ps();
            for j in 0..count {
                let w = _mm256_set1_ps(*w_ptr.add(off0 + j));
                let bin = start + j;
                acc_a = _mm256_fmadd_ps(*pa_ptr.add(bin), w, acc_a);
                acc_b = _mm256_fmadd_ps(*pb_ptr.add(bin), w, acc_b);
            }

            let lg_a = fast_log10_ps_avx2(_mm256_max_ps(acc_a, eps));
            let lg_b = fast_log10_ps_avx2(_mm256_max_ps(acc_b, eps));
            cur_max = _mm256_max_ps(cur_max, _mm256_max_ps(lg_a, lg_b));

            // Interleave even frames `lg_a = [0,2,4,6,8,10,12,14]` and odd frames
            // `lg_b = [1,3,5,7,9,11,13,15]` into contiguous `[0..8]` and `[8..16]`.
            let lo = _mm256_unpacklo_ps(lg_a, lg_b);
            let hi = _mm256_unpackhi_ps(lg_a, lg_b);
            let out0 = _mm256_permute2f128_ps::<0x20>(lo, hi);
            let out1 = _mm256_permute2f128_ps::<0x31>(lo, hi);

            let dst = out_data.add(m * n_frames + t_base);
            _mm256_storeu_ps(dst, out0);
            _mm256_storeu_ps(dst.add(8), out1);
        }
        *max_log_v = cur_max;
    }
}

/// High-accuracy 8-wide AVX2+FMA `log10f(x)` for positive normal `x >= 1e-10`.
///
/// Range-reduces `x = m * 2^e` with `m in [sqrt(0.5), sqrt(2)]` and evaluates
/// the rapidly convergent `atanh` series `u = (m - 1) / (m + 1)` (`|u| <= 0.1716`)
/// to degree 9 (`< 3e-7` max error across `[1e-10, 1e30]`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fast_log10_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;

    const SQRTHF_BITS: i32 = 0x3f35_04f3; // sqrt(0.5)
    const ADJ_BITS: i32 = 0x3f80_0000 - SQRTHF_BITS; // 0x004a_fb0d
    const LOG10_2: f32 = std::f32::consts::LOG10_2;
    const TWO_LOG10_E: f32 = 2.0 * std::f32::consts::LOG10_E;

    let xi = _mm256_castps_si256(x);
    let adj = _mm256_add_epi32(xi, _mm256_set1_epi32(ADJ_BITS));
    let e_i32 = _mm256_sub_epi32(_mm256_srli_epi32::<23>(adj), _mm256_set1_epi32(127));
    let ef = _mm256_cvtepi32_ps(e_i32);

    let m_bits = _mm256_add_epi32(
        _mm256_and_si256(adj, _mm256_set1_epi32(0x007f_ffff)),
        _mm256_set1_epi32(SQRTHF_BITS),
    );
    let m = _mm256_castsi256_ps(m_bits);

    let one = _mm256_set1_ps(1.0f32);
    let u = _mm256_div_ps(_mm256_sub_ps(m, one), _mm256_add_ps(m, one));
    let u2 = _mm256_mul_ps(u, u);

    let mut p = _mm256_fmadd_ps(
        u2,
        _mm256_set1_ps(TWO_LOG10_E / 9.0),
        _mm256_set1_ps(TWO_LOG10_E / 7.0),
    );
    p = _mm256_fmadd_ps(u2, p, _mm256_set1_ps(TWO_LOG10_E / 5.0));
    p = _mm256_fmadd_ps(u2, p, _mm256_set1_ps(TWO_LOG10_E / 3.0));
    p = _mm256_fmadd_ps(u2, p, _mm256_set1_ps(TWO_LOG10_E));

    _mm256_fmadd_ps(ef, _mm256_set1_ps(LOG10_2), _mm256_mul_ps(u, p))
}

/// In-register 8x8 `f32` matrix transpose in AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn transpose_8x8_ps_avx2(r: &mut [std::arch::x86_64::__m256; 8]) {
    use std::arch::x86_64::*;

    let t0 = _mm256_unpacklo_ps(r[0], r[1]);
    let t1 = _mm256_unpackhi_ps(r[0], r[1]);
    let t2 = _mm256_unpacklo_ps(r[2], r[3]);
    let t3 = _mm256_unpackhi_ps(r[2], r[3]);
    let t4 = _mm256_unpacklo_ps(r[4], r[5]);
    let t5 = _mm256_unpackhi_ps(r[4], r[5]);
    let t6 = _mm256_unpacklo_ps(r[6], r[7]);
    let t7 = _mm256_unpackhi_ps(r[6], r[7]);

    let s0 = _mm256_shuffle_ps::<0x44>(t0, t2);
    let s1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
    let s2 = _mm256_shuffle_ps::<0x44>(t1, t3);
    let s3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
    let s4 = _mm256_shuffle_ps::<0x44>(t4, t6);
    let s5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
    let s6 = _mm256_shuffle_ps::<0x44>(t5, t7);
    let s7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

    r[0] = _mm256_permute2f128_ps::<0x20>(s0, s4);
    r[1] = _mm256_permute2f128_ps::<0x20>(s1, s5);
    r[2] = _mm256_permute2f128_ps::<0x20>(s2, s6);
    r[3] = _mm256_permute2f128_ps::<0x20>(s3, s7);
    r[4] = _mm256_permute2f128_ps::<0x31>(s0, s4);
    r[5] = _mm256_permute2f128_ps::<0x31>(s1, s5);
    r[6] = _mm256_permute2f128_ps::<0x31>(s2, s6);
    r[7] = _mm256_permute2f128_ps::<0x31>(s3, s7);
}

/// Reusable zero-allocation-per-frame Whisper/Slaney 128-bin log-mel extractor.
#[derive(Clone, Debug)]
pub struct WhisperMelExtractor {
    fft: Radix2Fft,
    window: [f32; WHISPER_WIN_LENGTH],
    filterbank: SparseMelFilterbank,
}

impl Default for WhisperMelExtractor {
    fn default() -> Self {
        Self::new()
    }
}

impl WhisperMelExtractor {
    pub fn new() -> Self {
        let fft = Radix2Fft::new(N_FFT_512);
        // Periodic Hann window of length 400 (matches torch.hann_window(400, periodic=True))
        let mut window = [0.0f32; WHISPER_WIN_LENGTH];
        for (n, dst) in window.iter_mut().enumerate() {
            let ang = 2.0 * PI * (n as f64) / (WHISPER_WIN_LENGTH as f64);
            *dst = (0.5 * (1.0 - ang.cos())) as f32;
        }
        let filterbank = SparseMelFilterbank::build_slaney(
            WHISPER_N_MELS,
            N_FFT_512,
            WHISPER_SAMPLE_RATE,
            0.0,
            (WHISPER_SAMPLE_RATE as f64) * 0.5,
        );
        Self {
            fft,
            window,
            filterbank,
        }
    }

    /// Reflect-index helper matching PyTorch `F.pad(..., mode='reflect')`.
    #[inline]
    fn reflect_index(idx: isize, len: usize) -> usize {
        if len <= 1 {
            return 0;
        }
        let max_i = (len - 1) as isize;
        let mut i = idx;
        while i < 0 || i > max_i {
            if i < 0 {
                i = -i;
            }
            if i > max_i {
                i = 2 * max_i - i;
            }
        }
        i as usize
    }

    /// Fill a zero-padded 512-sample FFT input frame with Hann-windowed PCM.
    #[inline]
    fn fill_windowed_frame(&self, pcm: &[f32], frame_idx: usize, out: &mut [f32; N_FFT_512]) {
        let len = pcm.len();
        let half_win = (WHISPER_WIN_LENGTH / 2) as isize; // 200
        let start = (frame_idx * WHISPER_HOP_LENGTH) as isize - half_win;

        if start >= 0 && (start as usize) + WHISPER_WIN_LENGTH <= len {
            // Fast interior path: zero bounds checks, auto-vectorized mul
            let s = start as usize;
            let src = &pcm[s..s + WHISPER_WIN_LENGTH];
            let win = &self.window;
            for i in 0..WHISPER_WIN_LENGTH {
                out[i] = src[i] * win[i];
            }
        } else {
            // Boundary reflection-padded path (first 2 & last 2 frames only)
            let win = &self.window;
            for i in 0..WHISPER_WIN_LENGTH {
                let ridx = Self::reflect_index(start + i as isize, len);
                out[i] = pcm[ridx] * win[i];
            }
        }
        // Zero-pad tail [400..512]
        out[WHISPER_WIN_LENGTH..N_FFT_512].fill(0.0);
    }

    /// Compute `[128, n_frames]` Whisper-normalized log-mel spectrogram from
    /// 16 kHz mono float32 PCM (`[-1.0, 1.0]`).
    ///
    /// For exact Whisper framing (`n_frames = pcm.len() / 160`):
    ///   - 5s  (80,000 samples)  -> `[128, 500]`
    ///   - 30s (480,000 samples) -> `[128, 3000]`
    pub fn compute_log_mel_16k(&self, pcm: &[f32]) -> MelSpectrogram {
        let n_frames = pcm.len() / WHISPER_HOP_LENGTH;
        if n_frames == 0 {
            return MelSpectrogram {
                n_mels: WHISPER_N_MELS,
                n_frames: 0,
                data: Vec::new(),
            };
        }

        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                // SAFETY: AVX2 + FMA runtime-verified.
                return unsafe { self.compute_log_mel_16k_avx2(pcm, n_frames) };
            }
        }

        self.compute_log_mel_16k_scalar(pcm, n_frames)
    }

    /// Reference scalar implementation (also used as non-AVX2 fallback & differential oracle).
    pub(crate) fn compute_log_mel_16k_scalar(&self, pcm: &[f32], n_frames: usize) -> MelSpectrogram {
        let mut frame_major = vec![0.0f32; n_frames * WHISPER_N_MELS];
        let mut frame_a = [0.0f32; N_FFT_512];
        let mut frame_b = [0.0f32; N_FFT_512];
        let mut power_a = [0.0f32; N_BINS_512];
        let mut power_b = [0.0f32; N_BINS_512];
        let mut mel_a = [0.0f32; WHISPER_N_MELS];
        let mut mel_b = [0.0f32; WHISPER_N_MELS];

        let mut max_log = f32::NEG_INFINITY;
        let pairs = n_frames / 2;

        for p in 0..pairs {
            let t0 = p * 2;
            let t1 = t0 + 1;
            self.fill_windowed_frame(pcm, t0, &mut frame_a);
            self.fill_windowed_frame(pcm, t1, &mut frame_b);

            self.fft
                .dual_real_power_spectrum_512(&frame_a, &frame_b, &mut power_a, &mut power_b);
            self.filterbank.apply_frame(&power_a, &mut mel_a);
            self.filterbank.apply_frame(&power_b, &mut mel_b);

            let dst0 = &mut frame_major[t0 * WHISPER_N_MELS..(t0 + 1) * WHISPER_N_MELS];
            for m in 0..WHISPER_N_MELS {
                let lg = mel_a[m].max(1e-10).log10();
                dst0[m] = lg;
                if lg > max_log {
                    max_log = lg;
                }
            }

            let dst1 = &mut frame_major[t1 * WHISPER_N_MELS..(t1 + 1) * WHISPER_N_MELS];
            for m in 0..WHISPER_N_MELS {
                let lg = mel_b[m].max(1e-10).log10();
                dst1[m] = lg;
                if lg > max_log {
                    max_log = lg;
                }
            }
        }

        if n_frames % 2 == 1 {
            let t = n_frames - 1;
            self.fill_windowed_frame(pcm, t, &mut frame_a);
            self.fft.real_power_spectrum_512(&frame_a, &mut power_a);
            self.filterbank.apply_frame(&power_a, &mut mel_a);
            let dst = &mut frame_major[t * WHISPER_N_MELS..(t + 1) * WHISPER_N_MELS];
            for m in 0..WHISPER_N_MELS {
                let lg = mel_a[m].max(1e-10).log10();
                dst[m] = lg;
                if lg > max_log {
                    max_log = lg;
                }
            }
        }

        let floor = max_log - 8.0;
        let mut data = vec![0.0f32; WHISPER_N_MELS * n_frames];
        for t in 0..n_frames {
            let src = &frame_major[t * WHISPER_N_MELS..(t + 1) * WHISPER_N_MELS];
            for m in 0..WHISPER_N_MELS {
                let clamped = src[m].max(floor);
                data[m * n_frames + t] = (clamped + 4.0) * 0.25;
            }
        }

        MelSpectrogram {
            n_mels: WHISPER_N_MELS,
            n_frames,
            data,
        }
    }

    /// 16-frame batched SoA AVX2+FMA log-mel pipeline:
    ///   - Fused Hann window + 8x8 in-register transpose + bit-reversed scatter
    ///   - 8-wide SoA dual-real 512-pt FFT (16 real frames per FFT)
    ///   - Fused sparse mel filterbank + minimax AVX2 `log10f` written directly to `[128, n_frames]`
    ///   - Contiguous AVX2 Whisper clamp+scale pass (zero intermediate buffer, zero transpose)
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn compute_log_mel_16k_avx2(&self, pcm: &[f32], n_frames: usize) -> MelSpectrogram {
        use std::arch::x86_64::*;

        let mut data = vec![0.0f32; WHISPER_N_MELS * n_frames];
        let out_ptr = data.as_mut_ptr();
        let mut max_log = f32::NEG_INFINITY;

        let mut frame_a = [0.0f32; N_FFT_512];
        let mut frame_b = [0.0f32; N_FFT_512];
        let mut power_a_s = [0.0f32; N_BINS_512];
        let mut power_b_s = [0.0f32; N_BINS_512];
        let mut mel_a = [0.0f32; WHISPER_N_MELS];
        let mut mel_b = [0.0f32; WHISPER_N_MELS];

        let mut write_range_scalar = |t_start: usize, t_end: usize, max_l: &mut f32| {
            let mut t = t_start;
            while t + 1 < t_end {
                self.fill_windowed_frame(pcm, t, &mut frame_a);
                self.fill_windowed_frame(pcm, t + 1, &mut frame_b);
                self.fft.dual_real_power_spectrum_512(
                    &frame_a,
                    &frame_b,
                    &mut power_a_s,
                    &mut power_b_s,
                );
                self.filterbank.apply_frame(&power_a_s, &mut mel_a);
                self.filterbank.apply_frame(&power_b_s, &mut mel_b);
                for m in 0..WHISPER_N_MELS {
                    let lg0 = mel_a[m].max(1e-10).log10();
                    let lg1 = mel_b[m].max(1e-10).log10();
                    *out_ptr.add(m * n_frames + t) = lg0;
                    *out_ptr.add(m * n_frames + t + 1) = lg1;
                    if lg0 > *max_l {
                        *max_l = lg0;
                    }
                    if lg1 > *max_l {
                        *max_l = lg1;
                    }
                }
                t += 2;
            }
            if t < t_end {
                self.fill_windowed_frame(pcm, t, &mut frame_a);
                self.fft.real_power_spectrum_512(&frame_a, &mut power_a_s);
                self.filterbank.apply_frame(&power_a_s, &mut mel_a);
                for m in 0..WHISPER_N_MELS {
                    let lg = mel_a[m].max(1e-10).log10();
                    *out_ptr.add(m * n_frames + t) = lg;
                    if lg > *max_l {
                        *max_l = lg;
                    }
                }
            }
        };

        // Determine strictly interior frame range `[interior_start, interior_end)`
        // Frame t needs `[t * 160 - 200, t * 160 + 200) <= pcm.len()`.
        let interior_start = 2usize;
        let interior_end = if pcm.len() >= WHISPER_WIN_LENGTH / 2 {
            (((pcm.len() - WHISPER_WIN_LENGTH / 2) / WHISPER_HOP_LENGTH) + 1).min(n_frames)
        } else {
            0
        };

        if interior_end >= interior_start + 16 {
            // Leading boundary frames `0..2`
            write_range_scalar(0, interior_start, &mut max_log);

            let zero = _mm256_setzero_ps();
            let mut re_soa = [zero; N_FFT_512];
            let mut im_soa = [zero; N_FFT_512];
            let mut pa_soa = [zero; N_BINS_512];
            let mut pb_soa = [zero; N_BINS_512];
            let mut max_log_v = _mm256_set1_ps(max_log);

            let bitrev = self.fft.bitrev_table();
            let bitrev_ptr = bitrev.as_ptr();
            let pcm_ptr = pcm.as_ptr();
            let win_ptr = self.window.as_ptr();
            let re_ptr = re_soa.as_mut_ptr();
            let im_ptr = im_soa.as_mut_ptr();

            let mut t = interior_start;
            while t + 16 <= interior_end {
                // Zero the 112 zero-padded tail indices in bit-reversed positions
                for s in WHISPER_WIN_LENGTH..N_FFT_512 {
                    let dst = *bitrev_ptr.add(s);
                    *re_ptr.add(dst) = zero;
                    *im_ptr.add(dst) = zero;
                }

                // Compute base offsets in `pcm` for the 8 even frames (A) and 8 odd frames (B)
                // so each complex FFT pairs `(t + 2*r, t + 2*r + 1)` identically to the scalar oracle.
                let base_a0 = t * WHISPER_HOP_LENGTH - (WHISPER_WIN_LENGTH / 2);
                let base_b0 = base_a0 + WHISPER_HOP_LENGTH;
                const HOP2: usize = WHISPER_HOP_LENGTH * 2;

                // Fused Hann window + 8x8 AVX2 transpose + bit-reversed scatter
                let mut s = 0usize;
                while s < WHISPER_WIN_LENGTH {
                    let w = _mm256_loadu_ps(win_ptr.add(s));

                    let mut blk_a = [
                        _mm256_mul_ps(_mm256_loadu_ps(pcm_ptr.add(base_a0 + s)), w),
                        _mm256_mul_ps(_mm256_loadu_ps(pcm_ptr.add(base_a0 + HOP2 + s)), w),
                        _mm256_mul_ps(_mm256_loadu_ps(pcm_ptr.add(base_a0 + 2 * HOP2 + s)), w),
                        _mm256_mul_ps(_mm256_loadu_ps(pcm_ptr.add(base_a0 + 3 * HOP2 + s)), w),
                        _mm256_mul_ps(_mm256_loadu_ps(pcm_ptr.add(base_a0 + 4 * HOP2 + s)), w),
                        _mm256_mul_ps(_mm256_loadu_ps(pcm_ptr.add(base_a0 + 5 * HOP2 + s)), w),
                        _mm256_mul_ps(_mm256_loadu_ps(pcm_ptr.add(base_a0 + 6 * HOP2 + s)), w),
                        _mm256_mul_ps(_mm256_loadu_ps(pcm_ptr.add(base_a0 + 7 * HOP2 + s)), w),
                    ];
                    transpose_8x8_ps_avx2(&mut blk_a);

                    let mut blk_b = [
                        _mm256_mul_ps(_mm256_loadu_ps(pcm_ptr.add(base_b0 + s)), w),
                        _mm256_mul_ps(_mm256_loadu_ps(pcm_ptr.add(base_b0 + HOP2 + s)), w),
                        _mm256_mul_ps(_mm256_loadu_ps(pcm_ptr.add(base_b0 + 2 * HOP2 + s)), w),
                        _mm256_mul_ps(_mm256_loadu_ps(pcm_ptr.add(base_b0 + 3 * HOP2 + s)), w),
                        _mm256_mul_ps(_mm256_loadu_ps(pcm_ptr.add(base_b0 + 4 * HOP2 + s)), w),
                        _mm256_mul_ps(_mm256_loadu_ps(pcm_ptr.add(base_b0 + 5 * HOP2 + s)), w),
                        _mm256_mul_ps(_mm256_loadu_ps(pcm_ptr.add(base_b0 + 6 * HOP2 + s)), w),
                        _mm256_mul_ps(_mm256_loadu_ps(pcm_ptr.add(base_b0 + 7 * HOP2 + s)), w),
                    ];
                    transpose_8x8_ps_avx2(&mut blk_b);

                    for j in 0..8 {
                        let dst = *bitrev_ptr.add(s + j);
                        *re_ptr.add(dst) = blk_a[j];
                        *im_ptr.add(dst) = blk_b[j];
                    }
                    s += 8;
                }

                // 8-wide SoA dual-real 512-pt FFT -> 16 power spectra
                self.fft.dual_real_power_spectrum_512_x8_avx2(
                    &mut re_soa,
                    &mut im_soa,
                    &mut pa_soa,
                    &mut pb_soa,
                );

                // Fused sparse mel + AVX2 log10f written directly to `[128, n_frames]`
                self.filterbank.apply_16frames_log10_avx2(
                    &pa_soa,
                    &pb_soa,
                    out_ptr,
                    n_frames,
                    t,
                    &mut max_log_v,
                );

                t += 16;
            }

            // Horizontal max reduction of `max_log_v`
            let mut tmp_max = [0.0f32; 8];
            _mm256_storeu_ps(tmp_max.as_mut_ptr(), max_log_v);
            for &v in &tmp_max {
                if v > max_log {
                    max_log = v;
                }
            }

            // Trailing remainder & boundary frames `t..n_frames`
            write_range_scalar(t, n_frames, &mut max_log);
        } else {
            write_range_scalar(0, n_frames, &mut max_log);
        }

        // Single contiguous AVX2 Whisper dynamic-range clamp + scaling pass
        let floor = max_log - 8.0;
        let total = data.len();
        let floor_v = _mm256_set1_ps(floor);
        let four_v = _mm256_set1_ps(4.0f32);
        let quarter_v = _mm256_set1_ps(0.25f32);
        let mut idx = 0usize;
        while idx + 8 <= total {
            let p = out_ptr.add(idx);
            let v = _mm256_loadu_ps(p);
            let clamped = _mm256_max_ps(v, floor_v);
            let scaled = _mm256_mul_ps(_mm256_add_ps(clamped, four_v), quarter_v);
            _mm256_storeu_ps(p, scaled);
            idx += 8;
        }
        while idx < total {
            let clamped = (*out_ptr.add(idx)).max(floor);
            *out_ptr.add(idx) = (clamped + 4.0) * 0.25;
            idx += 1;
        }

        MelSpectrogram {
            n_mels: WHISPER_N_MELS,
            n_frames,
            data,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slaney_mel_roundtrip() {
        for &hz in &[0.0, 200.0, 500.0, 1000.0, 2500.0, 4000.0, 8000.0] {
            let m = hz_to_mel_slaney(hz);
            let back = mel_to_hz_slaney(m);
            assert!((hz - back).abs() < 1e-6, "roundtrip failed for {hz} Hz");
        }
    }

    #[test]
    fn exact_shapes_5s_and_30s() {
        let ext = WhisperMelExtractor::new();
        let pcm_5s = vec![0.0f32; 5 * 16_000];
        let mel_5s = ext.compute_log_mel_16k(&pcm_5s);
        assert_eq!(mel_5s.shape(), (128, 500));
        assert!(mel_5s.data.iter().all(|v| v.is_finite()));

        let pcm_30s = vec![0.0f32; 30 * 16_000];
        let mel_30s = ext.compute_log_mel_16k(&pcm_30s);
        assert_eq!(mel_30s.shape(), (128, 3000));
        assert!(mel_30s.data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn pure_1khz_tone_peaks_at_expected_mel_bin() {
        let ext = WhisperMelExtractor::new();
        let n = 16_000; // 1s
        let pcm: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 1000.0 * (i as f64) / 16_000.0).sin() as f32)
            .collect();
        let mel = ext.compute_log_mel_16k(&pcm);
        assert_eq!(mel.shape(), (128, 100));

        // Check mid-frame (t = 50)
        let mut best_bin = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for m in 0..128 {
            let v = mel.get(m, 50);
            if v > best_val {
                best_val = v;
                best_bin = m;
            }
        }
        // Expected Slaney bin for 1000 Hz out of [0..8000] Hz
        let m_1k = hz_to_mel_slaney(1000.0);
        let m_max = hz_to_mel_slaney(8000.0);
        let expected_bin = ((m_1k / m_max) * 129.0) - 1.0;
        assert!(
            ((best_bin as f64) - expected_bin).abs() <= 2.0,
            "1kHz tone peaked at mel bin {best_bin}, expected ~{expected_bin:.1}"
        );
    }

    #[test]
    fn odd_frame_count_and_dynamic_range_clamp() {
        let ext = WhisperMelExtractor::new();
        // 17 frames = 2720 samples (odd count exercises single-frame tail path)
        let pcm: Vec<f32> = (0..(17 * 160))
            .map(|i| (2.0 * PI * 440.0 * (i as f64) / 16_000.0).sin() as f32)
            .collect();
        let mel = ext.compute_log_mel_16k(&pcm);
        assert_eq!(mel.shape(), (128, 17));
        let min_v = mel.data.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = mel.data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(min_v.is_finite() && max_v.is_finite());
        // 80 dB clamp means max - min <= 8.0 / 4.0 = 2.0
        assert!((max_v - min_v) <= 2.0001, "dynamic range exceeded 80 dB: min={min_v}, max={max_v}");
    }

    #[test]
    fn differential_equivalence_wrong_acc_zero() {
        let ext = WhisperMelExtractor::new();
        let mut cases: Vec<(&str, Vec<f32>)> = Vec::new();

        // 1. Silence (5s)
        cases.push(("silence_5s", vec![0.0f32; 5 * 16_000]));
        // 2. Multi-tone sine wave (5s)
        cases.push((
            "multitone_5s",
            (0..(5 * 16_000))
                .map(|i| {
                    let t = (i as f64) / 16_000.0;
                    (0.45 * (2.0 * PI * 220.0 * t).sin()
                        + 0.30 * (2.0 * PI * 660.0 * t).sin()
                        + 0.15 * (2.0 * PI * 1760.0 * t).cos()) as f32
                })
                .collect(),
        ));
        // 3. Impulse train (odd length: 37 frames + 73 extra samples)
        let mut imp = vec![0.0f32; 37 * 160 + 73];
        for k in (0..imp.len()).step_by(257) {
            imp[k] = if k % 2 == 0 { 0.95 } else { -0.85 };
        }
        cases.push(("impulse_odd", imp));
        // 4. Deterministic pseudo-random noise (101 frames)
        let mut state = 0x1234_5678_9abc_def0u64;
        let noise: Vec<f32> = (0..(101 * 160 + 17))
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
            })
            .collect();
        cases.push(("prng_noise_101f", noise));
        // 5. Short odd clip (19 frames — just above 16-frame batch threshold)
        cases.push((
            "short_19f",
            (0..(19 * 160))
                .map(|i| (2.0 * PI * 1234.5 * (i as f64) / 16_000.0).sin() as f32 * 0.7)
                .collect(),
        ));
        // 6. Very short clip (3 frames — strictly below batch threshold)
        cases.push((
            "tiny_3f",
            (0..(3 * 160))
                .map(|i| (2.0 * PI * 500.0 * (i as f64) / 16_000.0).cos() as f32)
                .collect(),
        ));

        let mut wrong_acc = 0usize;
        let mut max_abs_err = 0.0f32;
        for (name, pcm) in &cases {
            let n_frames = pcm.len() / WHISPER_HOP_LENGTH;
            let opt = ext.compute_log_mel_16k(pcm);
            let ref_mel = ext.compute_log_mel_16k_scalar(pcm, n_frames);
            assert_eq!(opt.shape(), ref_mel.shape(), "shape mismatch on {name}");
            for (idx, (&a, &b)) in opt.data.iter().zip(ref_mel.data.iter()).enumerate() {
                let err = (a - b).abs();
                if err > max_abs_err {
                    max_abs_err = err;
                }
                if !a.is_finite() || err > 1e-5 {
                    wrong_acc += 1;
                    if wrong_acc <= 5 {
                        eprintln!("mismatch on {name}[{idx}]: opt={a}, ref={b}, err={err}");
                    }
                }
            }
        }
        assert_eq!(
            wrong_acc, 0,
            "WrongAcc != 0 ({wrong_acc} mismatches, max_abs_err={max_abs_err})"
        );
    }
}
