//! Zero-dependency FIPS 180-4 SHA-256 implementation in pure Rust.

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const H0: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

#[derive(Clone, Debug)]
pub struct Sha256 {
    state: [u32; 8],
    block: [u8; 64],
    block_len: usize,
    total_bits: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    #[inline]
    pub fn new() -> Self {
        Self {
            state: H0,
            block: [0u8; 64],
            block_len: 0,
            total_bits: 0,
        }
    }

    #[inline(always)]
    fn compress_words(state: &mut [u32; 8], mut w: [u32; 64]) {
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;

        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    #[inline(always)]
    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let p = i * 4;
            w[i] = u32::from_be_bytes([block[p], block[p + 1], block[p + 2], block[p + 3]]);
        }
        Self::compress_words(state, w);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sha,ssse3,sse4.1")]
    unsafe fn compress_blocks_shani(state: &mut [u32; 8], mut data: &[u8]) {
        use std::arch::x86_64::*;

        let shuf = _mm_set_epi8(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);
        let s0 = _mm_shuffle_epi32::<0x1B>(_mm_loadu_si128(state.as_ptr() as *const __m128i));
        let s1 =
            _mm_shuffle_epi32::<0x1B>(_mm_loadu_si128(state.as_ptr().add(4) as *const __m128i));
        let mut abef = _mm_unpackhi_epi64(s1, s0);
        let mut cdgh = _mm_unpacklo_epi64(s1, s0);

        let kp = K.as_ptr() as *const __m128i;

        while data.len() >= 64 {
            let dp = data.as_ptr() as *const __m128i;
            let abef_save = abef;
            let cdgh_save = cdgh;

            let mut msg0 = _mm_shuffle_epi8(_mm_loadu_si128(dp), shuf);
            let mut msg1 = _mm_shuffle_epi8(_mm_loadu_si128(dp.add(1)), shuf);
            let mut msg2 = _mm_shuffle_epi8(_mm_loadu_si128(dp.add(2)), shuf);
            let mut msg3 = _mm_shuffle_epi8(_mm_loadu_si128(dp.add(3)), shuf);

            macro_rules! round4 {
                ($m:expr, $ki:expr) => {
                    let msg = _mm_add_epi32($m, _mm_loadu_si128(kp.add($ki)));
                    cdgh = _mm_sha256rnds2_epu32(cdgh, abef, msg);
                    let msg = _mm_shuffle_epi32::<0x0E>(msg);
                    abef = _mm_sha256rnds2_epu32(abef, cdgh, msg);
                };
            }
            macro_rules! schedule {
                ($m0:expr, $m1:expr, $m2:expr, $m3:expr) => {
                    $m0 = _mm_sha256msg1_epu32($m0, $m1);
                    let tmp = _mm_alignr_epi8::<4>($m3, $m2);
                    $m0 = _mm_add_epi32($m0, tmp);
                    $m0 = _mm_sha256msg2_epu32($m0, $m3);
                };
            }

            // Rounds 0..15
            round4!(msg0, 0);
            round4!(msg1, 1);
            round4!(msg2, 2);
            round4!(msg3, 3);

            // Rounds 16..31
            schedule!(msg0, msg1, msg2, msg3);
            round4!(msg0, 4);
            schedule!(msg1, msg2, msg3, msg0);
            round4!(msg1, 5);
            schedule!(msg2, msg3, msg0, msg1);
            round4!(msg2, 6);
            schedule!(msg3, msg0, msg1, msg2);
            round4!(msg3, 7);

            // Rounds 32..47
            schedule!(msg0, msg1, msg2, msg3);
            round4!(msg0, 8);
            schedule!(msg1, msg2, msg3, msg0);
            round4!(msg1, 9);
            schedule!(msg2, msg3, msg0, msg1);
            round4!(msg2, 10);
            schedule!(msg3, msg0, msg1, msg2);
            round4!(msg3, 11);

            // Rounds 48..63
            schedule!(msg0, msg1, msg2, msg3);
            round4!(msg0, 12);
            schedule!(msg1, msg2, msg3, msg0);
            round4!(msg1, 13);
            schedule!(msg2, msg3, msg0, msg1);
            round4!(msg2, 14);
            schedule!(msg3, msg0, msg1, msg2);
            round4!(msg3, 15);

            abef = _mm_add_epi32(abef, abef_save);
            cdgh = _mm_add_epi32(cdgh, cdgh_save);
            data = &data[64..];
        }

        let out0 = _mm_shuffle_epi32::<0x1B>(_mm_unpackhi_epi64(cdgh, abef));
        let out1 = _mm_shuffle_epi32::<0x1B>(_mm_unpacklo_epi64(cdgh, abef));
        _mm_storeu_si128(state.as_mut_ptr() as *mut __m128i, out0);
        _mm_storeu_si128(state.as_mut_ptr().add(4) as *mut __m128i, out1);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);

        if self.block_len > 0 {
            let take = (64 - self.block_len).min(data.len());
            self.block[self.block_len..self.block_len + take].copy_from_slice(&data[..take]);
            self.block_len += take;
            data = &data[take..];
            if self.block_len == 64 {
                let blk = self.block;
                Self::compress(&mut self.state, &blk);
                self.block_len = 0;
            }
        }

        if data.len() >= 64 {
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("sha")
                    && is_x86_feature_detected!("ssse3")
                    && is_x86_feature_detected!("sse4.1")
                {
                    let aligned_len = data.len() & !63usize;
                    // SAFETY: SHA-NI + SSSE3 + SSE4.1 runtime-verified.
                    unsafe {
                        Self::compress_blocks_shani(&mut self.state, &data[..aligned_len]);
                    }
                    data = &data[aligned_len..];
                }
            }
            while data.len() >= 64 {
                let blk: &[u8; 64] = data[..64].try_into().unwrap();
                Self::compress(&mut self.state, blk);
                data = &data[64..];
            }
        }

        if !data.is_empty() {
            self.block[..data.len()].copy_from_slice(data);
            self.block_len = data.len();
        }
    }

    /// Hash an `f32` PCM slice efficiently without heap copies.
    /// Uses hardware SHA-NI directly over little-endian bytes when available.
    pub fn update_f32_slice(&mut self, samples: &[f32]) {
        #[cfg(target_endian = "little")]
        {
            // SAFETY: Every `f32` is 4 bytes of initialized memory; on little-endian targets
            // its raw byte representation is identical to `f32::to_le_bytes()`.
            let bytes = unsafe {
                std::slice::from_raw_parts(samples.as_ptr() as *const u8, samples.len() * 4)
            };
            self.update(bytes);
            return;
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut buf = [0u8; 64];
            let mut chunks = samples.chunks_exact(16);
            for ch in &mut chunks {
                for (i, &s) in ch.iter().enumerate() {
                    buf[i * 4..i * 4 + 4].copy_from_slice(&s.to_le_bytes());
                }
                self.update(&buf);
            }
            let rem = chunks.remainder();
            if !rem.is_empty() {
                for (i, &s) in rem.iter().enumerate() {
                    buf[i * 4..i * 4 + 4].copy_from_slice(&s.to_le_bytes());
                }
                self.update(&buf[..rem.len() * 4]);
            }
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        self.block[self.block_len] = 0x80;
        self.block_len += 1;

        if self.block_len > 56 {
            self.block[self.block_len..64].fill(0);
            let blk = self.block;
            Self::compress(&mut self.state, &blk);
            self.block_len = 0;
        }
        self.block[self.block_len..56].fill(0);
        self.block[56..64].copy_from_slice(&self.total_bits.to_be_bytes());
        let blk = self.block;
        Self::compress(&mut self.state, &blk);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    pub fn digest(data: &[u8]) -> [u8; 32] {
        let mut h = Self::new();
        h.update(data);
        h.finalize()
    }

    pub fn to_hex(digest: &[u8; 32]) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut s = String::with_capacity(64);
        for &b in digest {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0x0f) as usize] as char);
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nist_sha256_test_vectors() {
        assert_eq!(
            Sha256::to_hex(&Sha256::digest(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            Sha256::to_hex(&Sha256::digest(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            Sha256::to_hex(&Sha256::digest(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // NIST vector: 1,000,000 repetitions of 'a'
        let million_a = vec![b'a'; 1_000_000];
        assert_eq!(
            Sha256::to_hex(&Sha256::digest(&million_a)),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn f32_slice_hash_matches_le_bytes() {
        let samples: Vec<f32> = (0..137).map(|i| (i as f32) * 0.123 - 5.5).collect();
        let mut raw = Vec::with_capacity(samples.len() * 4);
        for &s in &samples {
            raw.extend_from_slice(&s.to_le_bytes());
        }
        let expected = Sha256::digest(&raw);

        let mut h = Sha256::new();
        h.update_f32_slice(&samples);
        assert_eq!(h.finalize(), expected);
    }
}
