//! Layer-2 `std::metal::tile` Standard Library (built strictly on Layer-1 Layout Algebra
//! and residency types — NOT core grammar!).
//!
//! Provides ThunderKittens-inspired warp-tile descriptors and TileLang-inspired
//! `alloc_shared` / `alloc_fragment` convenience constructors across `gfx1151`, `sm_120`, and `sm_100a`.

use crate::ir::{AddrSpace, MetalType, Residency, ScalarType};
use crate::layout::{LayoutSpec, Swizzle};

/// Bank-conflict-free 16×16 FP16 warp-tile layout for AMD RDNA 3.5 `gfx1151` WMMA (`LDS`).
pub fn warp_tile_16x16_f16_wmma() -> LayoutSpec {
    // B=3, M=2, S=3 (|S|=3 >= B=3 -> bijective!)
    LayoutSpec::row_major(16, 16, Some(Swizzle::new(3, 2, 3)))
}

/// Bank-conflict-free 16×16 FP16/BF16 warp-tile layout for workstation Blackwell `sm_120` `mma.sync` (`shared`).
pub fn warp_tile_16x16_sm120_mma() -> LayoutSpec {
    LayoutSpec::row_major(16, 16, Some(Swizzle::new(3, 3, 3)))
}

/// Datacenter Blackwell `sm_100a` 128×256 `tcgen05` Tensor Memory (`tmem`) accumulator tile.
/// Statically rejected on `sm_120` by `V13`!
pub fn tmem_tile_128x256_sm100a(elem: ScalarType) -> MetalType {
    MetalType::Ptr {
        space: AddrSpace::Tmem,
        elem,
        layout: Some(LayoutSpec::row_major(128, 256, None)),
        residency: Some(Residency::Tmem),
        noalias: true,
    }
}

/// TileLang-style sugar over `@residency(smem | lds)` + CuTe `LayoutSpec`.
pub fn alloc_shared(space: AddrSpace, elem: ScalarType, rows: u64, cols: u64, swizzle: Option<Swizzle>) -> MetalType {
    let residency = match space {
        AddrSpace::Lds => Some(Residency::Lds),
        AddrSpace::Shared => Some(Residency::Smem),
        AddrSpace::Tmem => Some(Residency::Tmem),
        _ => None,
    };
    MetalType::Ptr {
        space,
        elem,
        layout: Some(LayoutSpec::row_major(rows, cols, swizzle)),
        residency,
        noalias: true,
    }
}

/// TileLang-style shared memory allocation with per-tile `cap_bytes` V14 bounds check.
pub fn alloc_shared_capped(
    space: AddrSpace,
    elem: ScalarType,
    rows: u64,
    cols: u64,
    swizzle: Option<Swizzle>,
    cap_bytes: u64,
) -> MetalType {
    let residency = match space {
        AddrSpace::Lds => Some(Residency::Lds),
        AddrSpace::Shared => Some(Residency::Smem),
        AddrSpace::Tmem => Some(Residency::Tmem),
        _ => None,
    };
    MetalType::Ptr {
        space,
        elem,
        layout: Some(LayoutSpec::row_major(rows, cols, swizzle).with_cap_bytes(cap_bytes)),
        residency,
        noalias: true,
    }
}

/// TileLang-style accumulator register fragment (`tile<M, N, T>`).
pub fn alloc_fragment(m: u16, n: u16, elem: ScalarType) -> MetalType {
    MetalType::Tile { m, n, elem }
}
