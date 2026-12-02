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
                acc = p.mul_add(*w, acc);
            }
            out_mel[m] = acc;
        }
    }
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

        // Compute frame-major `[n_frames, 128]` during STFT for hot L1 writes,
        // then transpose + normalize into `[128, n_frames]` row-major output.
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

        // Handle odd trailing frame if n_frames is odd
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

        // Whisper normalization + transpose `[n_frames, 128]` -> `[128, n_frames]`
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
}
