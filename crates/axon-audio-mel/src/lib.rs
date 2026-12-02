//! #189 Native Rust SIMD-Friendly Mel-Spectrogram Audio Sidecar (`axon-audio-mel`).
//!
//! Zero-dependency pure Rust audio preprocessing sidecar for Realtime-Venus /
//! Whisper-Medium:
//!   - Cooley-Tukey radix-2 FFT (`fft.rs`) with dual-frame real packing
//!   - Periodic Hann window + 128-bin Slaney/Whisper sparse log-mel filterbank (`mel.rs`)
//!   - FP64 Blackman-Harris windowed-sinc 48 kHz -> 16 kHz resampler (`resample.rs`)
//!   - FIPS 180-4 SHA-256 + O(1) LRU content-addressed spectrogram cache (`sha256.rs`, `cache.rs`)

pub mod cache;
pub mod fft;
pub mod mel;
pub mod resample;
pub mod sha256;

use cache::MelLruCache;
use mel::{MelSpectrogram, WhisperMelExtractor, WHISPER_SAMPLE_RATE};
use resample::WindowedSincResampler;
use std::sync::Arc;

/// Unified high-level sidecar processor combining FP64 resampling, 128-bin
/// log-mel extraction, and SHA-256 LRU caching.
#[derive(Debug)]
pub struct AudioMelSidecar {
    extractor: WhisperMelExtractor,
    resampler: WindowedSincResampler,
    cache: MelLruCache,
}

impl AudioMelSidecar {
    pub fn new(cache_capacity: usize) -> Self {
        Self {
            extractor: WhisperMelExtractor::new(),
            resampler: WindowedSincResampler::new(),
            cache: MelLruCache::new(cache_capacity),
        }
    }

    /// Direct uncached 16 kHz mono -> `[128, n_frames]` log-mel spectrogram.
    pub fn extract_16k_mono(&self, pcm_16k: &[f32]) -> MelSpectrogram {
        self.extractor.compute_log_mel_16k(pcm_16k)
    }

    /// Direct uncached 48 kHz interleaved stereo -> 16 kHz mono FP64 windowed-sinc
    /// resample + `[128, n_frames]` log-mel spectrogram.
    pub fn extract_48k_stereo(&self, pcm_48k_stereo: &[f32]) -> MelSpectrogram {
        let mono_16k = self.resampler.resample_48k_stereo_to_16k_mono(pcm_48k_stereo);
        self.extractor.compute_log_mel_16k(&mono_16k)
    }

    /// Cached extraction keyed by SHA-256 of `(sample_rate, channels, pcm)`.
    /// Returns `(Arc<MelSpectrogram>, was_cache_hit)`.
    pub fn extract_cached(
        &mut self,
        sample_rate: u32,
        channels: u16,
        pcm: &[f32],
    ) -> (Arc<MelSpectrogram>, bool) {
        let key = MelLruCache::audio_key(sample_rate, channels, pcm);
        if let Some(hit) = self.cache.get(&key) {
            return (hit, true);
        }

        let mel = match (sample_rate, channels) {
            (WHISPER_SAMPLE_RATE, 1) => self.extractor.compute_log_mel_16k(pcm),
            (WHISPER_SAMPLE_RATE, 2) => {
                let mono = WindowedSincResampler::stereo_to_mono(pcm);
                self.extractor.compute_log_mel_16k(&mono)
            }
            (48_000, 2) => self.extract_48k_stereo(pcm),
            (48_000, 1) => {
                let mono_16k = self.resampler.resample_48k_to_16k_mono(pcm);
                self.extractor.compute_log_mel_16k(&mono_16k)
            }
            (sr, 2) => {
                let mono = WindowedSincResampler::stereo_to_mono(pcm);
                let resampled = self.resampler.resample_general(&mono, sr, WHISPER_SAMPLE_RATE);
                self.extractor.compute_log_mel_16k(&resampled)
            }
            (sr, _) => {
                let resampled = self.resampler.resample_general(pcm, sr, WHISPER_SAMPLE_RATE);
                self.extractor.compute_log_mel_16k(&resampled)
            }
        };

        let arc = Arc::new(mel);
        self.cache.put(key, Arc::clone(&arc));
        (arc, false)
    }

    pub fn cache(&self) -> &MelLruCache {
        &self.cache
    }

    pub fn cache_mut(&mut self) -> &mut MelLruCache {
        &mut self.cache
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn sidecar_end_to_end_48k_stereo_and_cache() {
        let mut sidecar = AudioMelSidecar::new(16);
        let n_frames = 5 * 48_000;
        let mut stereo = Vec::with_capacity(n_frames * 2);
        for i in 0..n_frames {
            let t = (i as f64) / 48_000.0;
            let s = (2.0 * PI * 440.0 * t).sin() as f32 * 0.5;
            stereo.push(s);
            stereo.push(s);
        }

        let (m1, hit1) = sidecar.extract_cached(48_000, 2, &stereo);
        assert!(!hit1);
        assert_eq!(m1.shape(), (128, 500));
        assert!(m1.data.iter().all(|v| v.is_finite()));

        let (m2, hit2) = sidecar.extract_cached(48_000, 2, &stereo);
        assert!(hit2);
        assert!(Arc::ptr_eq(&m1, &m2));
        assert_eq!(sidecar.cache().hits, 1);
        assert_eq!(sidecar.cache().misses, 1);
    }

    #[test]
    fn sidecar_30s_16k_mono_shape() {
        let sidecar = AudioMelSidecar::new(4);
        let pcm: Vec<f32> = (0..(30 * 16_000))
            .map(|i| (2.0 * PI * 300.0 * (i as f64) / 16_000.0).sin() as f32)
            .collect();
        let mel = sidecar.extract_16k_mono(&pcm);
        assert_eq!(mel.shape(), (128, 3000));
        assert!(mel.data.iter().all(|v| v.is_finite()));
    }
}
