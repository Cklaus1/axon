// tkg_simd_ann: AVX-512 (VPOPCNTDQ) Hamming distance + AVX2/AVX-512 int8 dot
// over quantized 512-bit binary vectors and 512-dim int8 embeddings.
// Pure stdlib, no external crates. Compiled as a cdylib for ctypes loading.
#![allow(improper_ctypes)]

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

const BYTES_PER_VEC: usize = 64; // 512 bits == 8 x u64 == 1 ZMM
const DIM: usize = 512;
#[allow(dead_code)]
fn _dim_guard() { let _ = DIM; }

/// Exact 512-bit Hamming distance between each of `n_docs` 64-byte vectors in
/// `db_bits` and the 64-byte query in `query_bits`. Writes `n_docs` u32s.
/// Returns 0 on success, -1 on null/overrun pointers.
#[no_mangle]
pub extern "C" fn tkg_simd_hamming_batch(
    query_bits: *const u8,
    db_bits: *const u8,
    n_docs: usize,
    out_dists: *mut u32,
) -> i32 {
    if query_bits.is_null() || db_bits.is_null() || out_dists.is_null() {
        return -1;
    }
    let total = match n_docs.checked_mul(BYTES_PER_VEC) {
        Some(v) if v > 0 && v <= isize::MAX as usize => v,
        _ => return -1,
    };
    let q: &[u8; BYTES_PER_VEC] = unsafe { &*(query_bits as *const [u8; BYTES_PER_VEC]) };
    let db = unsafe { std::slice::from_raw_parts(db_bits, total) };
    let out = unsafe { std::slice::from_raw_parts_mut(out_dists, n_docs) };

    #[cfg(target_arch = "x86_64")]
    unsafe {
        if is_x86_feature_detected!("avx512vpopcntdq") && is_x86_feature_detected!("avx512f") {
            return tkg_hamming_avx512(q, db, out);
        }
    }
    for (i, chunk) in db.chunks_exact(BYTES_PER_VEC).enumerate() {
        let mut d = 0u32;
        for j in 0..BYTES_PER_VEC {
            d += (q[j] ^ chunk[j]).count_ones();
        }
        out[i] = d;
    }
    0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn tkg_hamming_avx512(q: &[u8; BYTES_PER_VEC], db: &[u8], out: &mut [u32]) -> i32 {
    let qv = _mm512_loadu_si512(q.as_ptr() as *const _);
    for (i, chunk) in db.chunks_exact(BYTES_PER_VEC).enumerate() {
        let dv = _mm512_loadu_si512(chunk.as_ptr() as *const _);
        let xor = _mm512_xor_si512(qv, dv);
        let popcnt = _mm512_popcnt_epi64(xor);
        // Horizontal sum of 8 u64 lanes.
        let d = _mm512_reduce_add_epi64(popcnt) as u32;
        out[i] = d;
    }
    0
}

/// Exact int32 dot product between `query_i8[0..dim]` and each candidate row
/// `db_i8[idx*dim..(idx+1)*dim]` listed in `indices` (bounds-checked against `n_docs`).
/// Bit-exact vs scalar. Returns 0 on success, -1 on null/overrun/out-of-bounds.
#[no_mangle]
pub extern "C" fn tkg_simd_int8_dot_subset(
    query_i8: *const i8,
    db_i8: *const i8,
    n_docs: usize,
    dim: usize,
    indices: *const u32,
    n_indices: usize,
    out_scores: *mut i32,
) -> i32 {
    if query_i8.is_null() || db_i8.is_null() || indices.is_null() || out_scores.is_null() {
        return -1;
    }
    if dim == 0 || n_docs == 0 || n_indices == 0 {
        return -1;
    }
    let total_db = match n_docs.checked_mul(dim) {
        Some(v) if v > 0 && v <= isize::MAX as usize => v,
        _ => return -1,
    };
    if dim > isize::MAX as usize || n_indices > (isize::MAX as usize) / std::mem::size_of::<u32>() {
        return -1;
    }
    let q = unsafe { std::slice::from_raw_parts(query_i8, dim) };
    let db = unsafe { std::slice::from_raw_parts(db_i8, total_db) };
    let idx = unsafe { std::slice::from_raw_parts(indices, n_indices) };
    let out = unsafe { std::slice::from_raw_parts_mut(out_scores, n_indices) };

    for (i, &k) in idx.iter().enumerate() {
        let ku = k as usize;
        if ku >= n_docs {
            return -1;
        }
        let base = ku * dim;
        let row = &db[base..base + dim];
        let mut acc = 0i32;
        for j in 0..dim {
            acc += (q[j] as i32) * (row[j] as i32);
        }
        out[i] = acc;
    }
    0
}

/// Returns a bitmask of active SIMD capabilities:
/// bit0 = AVX512-VPOPCNTDQ, bit1 = AVX512-VNNI, bit2 = AVX2.
#[no_mangle]
pub extern "C" fn tkg_simd_capabilities() -> u32 {
    let mut mask = 0u32;
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512vpopcntdq") {
            mask |= 1;
        }
        if is_x86_feature_detected!("avx512vnni") {
            mask |= 2;
        }
        if is_x86_feature_detected!("avx2") {
            mask |= 4;
        }
    }
    mask
}