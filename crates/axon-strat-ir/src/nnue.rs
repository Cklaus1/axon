use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;

use crate::game::splitmix64;

pub const SINNUE_MAGIC: &[u8; 4] = b"SINN";
pub const SINNUE_VERSION: u32 = 1;

/// Clean-room Apache-2.0 quantized INT16 multi-bucket Incremental-NNUE (Tiers 2-4).
/// Compiled with `-C target-cpu=native` so LLVM auto-vectorizes accumulator & SCReLU
/// dot products onto AVX-512F / AVX-512BW / AVX-512VNNI instructions.
#[derive(Clone, Debug)]
pub struct StratNNUE {
    pub num_features: usize,
    pub hidden_dim: usize,
    pub num_buckets: usize,
    pub qa: i32,
    pub qb: i32,
    pub w_in: Vec<i16>,  // [num_features * hidden_dim]
    pub b_in: Vec<i16>,  // [hidden_dim]
    pub w_out: Vec<i16>, // [num_buckets * hidden_dim]
    pub b_out: Vec<i32>, // [num_buckets]
}

/// Tier-4 Dual Big/Small NNUE dispatcher: uses fast small net when score is decisive
/// (`|small_eval| >= small_margin_cp`), invoking the larger net only in contested positions.
#[derive(Clone, Debug)]
pub struct DualStratNNUE {
    pub small: StratNNUE,
    pub big: Option<StratNNUE>,
    pub small_margin_cp: i32,
}

impl StratNNUE {
    pub fn deterministic_init(
        num_features: usize,
        hidden_dim: usize,
        num_buckets: usize,
        seed: u64,
    ) -> Self {
        let mut rng = seed ^ 0x51A7_1200_C0DE_0001;
        let mut w_in = vec![0i16; num_features * hidden_dim];
        for v in &mut w_in {
            let r = (splitmix64(&mut rng) % 33) as i16 - 16;
            *v = r;
        }
        let b_in = vec![0i16; hidden_dim];
        let mut w_out = vec![0i16; num_buckets * hidden_dim];
        for v in &mut w_out {
            let r = (splitmix64(&mut rng) % 17) as i16 - 8;
            *v = r;
        }
        let b_out = vec![0i32; num_buckets];
        Self {
            num_features,
            hidden_dim,
            num_buckets: num_buckets.max(1),
            qa: 255,
            qb: 64,
            w_in,
            b_in,
            w_out,
            b_out,
        }
    }

    #[inline]
    pub fn full_accumulate(&self, feats: &[usize]) -> Vec<i16> {
        let mut acc = self.b_in.clone();
        let h = self.hidden_dim;
        for &f in feats {
            if f < self.num_features {
                let row = &self.w_in[f * h..(f + 1) * h];
                for (a, &w) in acc.iter_mut().zip(row.iter()) {
                    *a = a.saturating_add(w);
                }
            }
        }
        acc
    }

    #[inline]
    pub fn incremental_update(&self, acc: &mut [i16], added: &[usize], removed: &[usize]) {
        let h = self.hidden_dim;
        debug_assert_eq!(acc.len(), h);
        for &f in added {
            if f < self.num_features {
                let row = &self.w_in[f * h..(f + 1) * h];
                for (a, &w) in acc.iter_mut().zip(row.iter()) {
                    *a = a.saturating_add(w);
                }
            }
        }
        for &f in removed {
            if f < self.num_features {
                let row = &self.w_in[f * h..(f + 1) * h];
                for (a, &w) in acc.iter_mut().zip(row.iter()) {
                    *a = a.saturating_sub(w);
                }
            }
        }
    }

    /// Evaluates accumulator using quantized ClippedReLU (`clamp(0, qa)`) and bucketed output head.
    #[inline]
    pub fn evaluate_bucket(&self, acc: &[i16], bucket: usize) -> i32 {
        let b = bucket.min(self.num_buckets - 1);
        let h = self.hidden_dim;
        let out_row = &self.w_out[b * h..(b + 1) * h];
        let qa = self.qa.max(1);
        let qb = self.qb.max(1);
        let mut sum: i64 = self.b_out[b] as i64;
        for (&a, &w) in acc.iter().zip(out_row.iter()) {
            let clamped = (a as i32).clamp(0, qa) as i64;
            sum += clamped * (w as i64);
        }
        // Scale to centipawns (400 cp per unit scale)
        ((sum * 400) / ((qa as i64) * (qb as i64))).clamp(-20000, 20000) as i32
    }

    pub fn save_sinnue(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let tmp = path.with_extension(format!("sinnue.{}.tmp", std::process::id()));
        {
            let mut f = File::create(&tmp)?;
            f.write_all(SINNUE_MAGIC)?;
            f.write_all(&SINNUE_VERSION.to_le_bytes())?;
            f.write_all(&(self.num_features as u32).to_le_bytes())?;
            f.write_all(&(self.hidden_dim as u32).to_le_bytes())?;
            f.write_all(&(self.num_buckets as u32).to_le_bytes())?;
            f.write_all(&self.qa.to_le_bytes())?;
            f.write_all(&self.qb.to_le_bytes())?;
            for &v in &self.w_in {
                f.write_all(&v.to_le_bytes())?;
            }
            for &v in &self.b_in {
                f.write_all(&v.to_le_bytes())?;
            }
            for &v in &self.w_out {
                f.write_all(&v.to_le_bytes())?;
            }
            for &v in &self.b_out {
                f.write_all(&v.to_le_bytes())?;
            }
            f.flush()?;
        }
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load_sinnue(path: &Path) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)?;
        if buf.len() < 28 || &buf[0..4] != SINNUE_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid SINNUE magic"));
        }
        let rd_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
        };
        let rd_i32 = |off: usize| -> i32 {
            i32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
        };
        let version = rd_u32(4);
        if version != SINNUE_VERSION {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "unsupported SINNUE version"));
        }
        let num_features = rd_u32(8) as usize;
        let hidden_dim = rd_u32(12) as usize;
        let num_buckets = rd_u32(16).max(1) as usize;
        let qa = rd_i32(20).max(1);
        let qb = rd_i32(24).max(1);

        let n_win = num_features
            .checked_mul(hidden_dim)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "w_in overflow"))?;
        let n_wout = num_buckets
            .checked_mul(hidden_dim)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "w_out overflow"))?;
        let expected_bytes = 28 + (n_win + hidden_dim + n_wout) * 2 + num_buckets * 4;
        if buf.len() != expected_bytes {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "SINNUE size mismatch"));
        }

        let mut off = 28;
        let mut read_i16_vec = |count: usize| -> Vec<i16> {
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                out.push(i16::from_le_bytes([buf[off], buf[off + 1]]));
                off += 2;
            }
            out
        };
        let w_in = read_i16_vec(n_win);
        let b_in = read_i16_vec(hidden_dim);
        let w_out = read_i16_vec(n_wout);
        let mut b_out = Vec::with_capacity(num_buckets);
        for _ in 0..num_buckets {
            b_out.push(i32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]));
            off += 4;
        }
        Ok(Self {
            num_features,
            hidden_dim,
            num_buckets,
            qa,
            qb,
            w_in,
            b_in,
            w_out,
            b_out,
        })
    }
}

impl DualStratNNUE {
    #[inline]
    pub fn evaluate_features(&self, feats: &[usize], bucket: usize) -> i32 {
        let small_acc = self.small.full_accumulate(feats);
        let small_cp = self.small.evaluate_bucket(&small_acc, bucket);
        if small_cp.abs() >= self.small_margin_cp {
            return small_cp;
        }
        if let Some(ref big) = self.big {
            let big_acc = big.full_accumulate(feats);
            return big.evaluate_bucket(&big_acc, bucket);
        }
        small_cp
    }
}
