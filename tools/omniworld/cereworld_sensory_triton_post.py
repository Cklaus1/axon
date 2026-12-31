#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CereWorld: Wave 2B single-pass Triton 3.9.0 fused GPU post-processing kernel.

Replaces ~25 eager PyTorch kernels in Stage 2 (Filmic Grade + Material-ID Relight-Lock)
and Stage 3 (Motion-Vector Temporal Reprojection + Scene-Cut Reset) with ONE VRAM pass:
  - In-kernel bilinear GI upsampling directly from compact (3, H_gi, W_gi) bfloat16 in L2 cache
  - Exact v9 filmic grade + exposure/lens gain + ACES tone curve + contrast + day/winter/night tint
  - 4-neighbor high-pass edge lock + hero/water/verbatim 0.0-error signage lock
  - Bilinear motion-vector temporal warp + disocclusion + GPU scene-cut reset
  - Writes HWC uint8 RGB24 directly for pinned D2H DMA
"""
from __future__ import annotations

import sys
import threading
import time
from typing import Any

import numpy as np
import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


_SCRATCH_LOCAL = threading.local()


def _get_scratch(device: torch.device, h: int, w: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cache: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = getattr(_SCRATCH_LOCAL, "cache", None)
    if cache is None:
        cache = {}
        _SCRATCH_LOCAL.cache = cache
    key = (int(device.index or 0), h, w)
    entry = cache.get(key)
    if entry is None:
        if len(cache) >= 4:
            cache.pop(next(iter(cache)))
        out_rgb = torch.empty((h, w, 3), dtype=torch.uint8, device=device)
        out_depth = torch.empty((h, w), dtype=torch.uint8, device=device)
        stats_i32 = torch.zeros((5,), dtype=torch.int32, device=device)
        entry = (out_rgb, out_depth, stats_i32)
        cache[key] = entry
    else:
        entry[2].zero_()
    return entry


if HAS_TRITON:
    @triton.jit
    def _relight_temporal_kernel(
        p_gpu, gi_chw, prev_rgb, prev_depth, out_rgb, out_depth, stats_i32,
        H, W, H_gi, W_gi,
        gain_r, gain_g, gain_b, contrast, hp_w,
        is_v9: tl.constexpr,
        bloom_on: tl.constexpr,
        season_code: tl.constexpr,
        has_prev: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        pidx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        n_pix = H * W
        mask = pidx < n_pix
        y = pidx // W
        x = pidx % W
        off_base = pidx * 12

        # 1. Decode 12-ch packed layout: [R,G,B, Nx,Ny,Nz, Depth,Vx,Vy, Mr,Mg,Mb]
        r_u8 = tl.load(p_gpu + off_base + 0, mask=mask, other=0)
        g_u8 = tl.load(p_gpu + off_base + 1, mask=mask, other=0)
        b_u8 = tl.load(p_gpu + off_base + 2, mask=mask, other=0)
        ny_u8 = tl.load(p_gpu + off_base + 4, mask=mask, other=128)
        d_u8 = tl.load(p_gpu + off_base + 6, mask=mask, other=0)
        mr = tl.load(p_gpu + off_base + 9, mask=mask, other=0)
        mg = tl.load(p_gpu + off_base + 10, mask=mask, other=0)
        mb = tl.load(p_gpu + off_base + 11, mask=mask, other=0)

        r = r_u8.to(tl.float32)
        g = g_u8.to(tl.float32)
        b = b_u8.to(tl.float32)
        inv255 = 1.0 / 255.0

        # 2. Material masks (exact parity with cereworld_sensory_temporal_lock.py)
        sig_b = (mr == 220) | ((mr >= 238) & (mg >= 205) & (mg <= 229) & (mb >= 19) & (mb <= 43))
        hero_b = (
            (mr == 200)
            | ((mr >= 218) & (mr <= 242) & (mg >= 52) & (mg <= 76) & (mb >= 26) & (mb <= 50))
            | ((mr >= 233) & (mg >= 180) & (mg <= 204) & (mb >= 150) & (mb <= 174))
            | ((mr >= 168) & (mr <= 192) & (mg >= 116) & (mg <= 140) & (mb >= 228))
        )
        water_b = (
            (mr == 160)
            | ((mr >= 1) & (mr <= 25) & (mg >= 172) & (mg <= 196) & (mb >= 238))
            | ((mr >= 14) & (mr <= 38) & (mg >= 103) & (mg <= 127) & (mb >= 230))
        )
        vista_b = (mr == 240) | ((mr >= 128) & (mr <= 152) & (mg >= 39) & (mg <= 63) & (mb >= 218) & (mb <= 242))

        # 3. Bilinear GI sample directly from compact (3, H_gi, W_gi) bfloat16 in L2 cache
        gy = (y.to(tl.float32) + 0.5) * (H_gi.to(tl.float32) / H.to(tl.float32)) - 0.5
        gx = (x.to(tl.float32) + 0.5) * (W_gi.to(tl.float32) / W.to(tl.float32)) - 0.5
        gy = tl.clamp(gy, 0.0, (H_gi - 1).to(tl.float32))
        gx = tl.clamp(gx, 0.0, (W_gi - 1).to(tl.float32))
        y0 = tl.math.floor(gy).to(tl.int32)
        x0 = tl.math.floor(gx).to(tl.int32)
        y1 = tl.minimum(y0 + 1, H_gi - 1)
        x1 = tl.minimum(x0 + 1, W_gi - 1)
        fy = gy - y0.to(tl.float32)
        fx = gx - x0.to(tl.float32)
        w00 = (1.0 - fy) * (1.0 - fx)
        w01 = (1.0 - fy) * fx
        w10 = fy * (1.0 - fx)
        w11 = fy * fx
        gi_plane = H_gi * W_gi
        i00 = y0 * W_gi + x0
        i01 = y0 * W_gi + x1
        i10 = y1 * W_gi + x0
        i11 = y1 * W_gi + x1

        gi_r = (
            w00 * tl.load(gi_chw + i00, mask=mask, other=0).to(tl.float32)
            + w01 * tl.load(gi_chw + i01, mask=mask, other=0).to(tl.float32)
            + w10 * tl.load(gi_chw + i10, mask=mask, other=0).to(tl.float32)
            + w11 * tl.load(gi_chw + i11, mask=mask, other=0).to(tl.float32)
        )
        gi_g = (
            w00 * tl.load(gi_chw + gi_plane + i00, mask=mask, other=0).to(tl.float32)
            + w01 * tl.load(gi_chw + gi_plane + i01, mask=mask, other=0).to(tl.float32)
            + w10 * tl.load(gi_chw + gi_plane + i10, mask=mask, other=0).to(tl.float32)
            + w11 * tl.load(gi_chw + gi_plane + i11, mask=mask, other=0).to(tl.float32)
        )
        gi_b = (
            w00 * tl.load(gi_chw + 2 * gi_plane + i00, mask=mask, other=0).to(tl.float32)
            + w01 * tl.load(gi_chw + 2 * gi_plane + i01, mask=mask, other=0).to(tl.float32)
            + w10 * tl.load(gi_chw + 2 * gi_plane + i10, mask=mask, other=0).to(tl.float32)
            + w11 * tl.load(gi_chw + 2 * gi_plane + i11, mask=mask, other=0).to(tl.float32)
        )

        # 4. Filmic grading + ACES bloom + lens contrast + seasonal relight
        alb_r = r * inv255
        alb_g = g * inv255
        alb_b = b * inv255
        if is_v9 == 1:
            base_r = 0.62 * gi_r + 0.38 * alb_r
            base_g = 0.62 * gi_g + 0.38 * alb_g
            base_b = 0.62 * gi_b + 0.38 * alb_b
            base_r = tl.clamp((base_r - 0.05) / 0.95, 0.0, 1.0)
            base_g = tl.clamp((base_g - 0.05) / 0.95, 0.0, 1.0)
            base_b = tl.clamp((base_b - 0.05) / 0.95, 0.0, 1.0)
            base_r = tl.clamp(0.5 + (base_r - 0.5) * 1.12, 0.0, 1.0)
            base_g = tl.clamp(0.5 + (base_g - 0.5) * 1.12, 0.0, 1.0)
            base_b = tl.clamp(0.5 + (base_b - 0.5) * 1.12, 0.0, 1.0)
            luma = base_r * 0.299 + base_g * 0.587 + base_b * 0.114
            base_r = tl.clamp(luma + (base_r - luma) * 1.18, 0.0, 1.0)
            base_g = tl.clamp(luma + (base_g - luma) * 1.18, 0.0, 1.0)
            base_b = tl.clamp(luma + (base_b - luma) * 1.18, 0.0, 1.0)
        else:
            base_r = tl.clamp(gi_r, 0.0, 1.0)
            base_g = tl.clamp(gi_g, 0.0, 1.0)
            base_b = tl.clamp(gi_b, 0.0, 1.0)

        base_r = tl.clamp(base_r * gain_r, 0.0, 2.0)
        base_g = tl.clamp(base_g * gain_g, 0.0, 2.0)
        base_b = tl.clamp(base_b * gain_b, 0.0, 2.0)
        if bloom_on == 1:
            base_r = (base_r * (2.51 * base_r + 0.03)) / (base_r * (2.43 * base_r + 0.59) + 0.14)
            base_g = (base_g * (2.51 * base_g + 0.03)) / (base_g * (2.43 * base_g + 0.59) + 0.14)
            base_b = (base_b * (2.51 * base_b + 0.03)) / (base_b * (2.43 * base_b + 0.59) + 0.14)

        base_r = tl.clamp(0.5 + (base_r - 0.5) * contrast, 0.0, 1.0)
        base_g = tl.clamp(0.5 + (base_g - 0.5) * contrast, 0.0, 1.0)
        base_b = tl.clamp(0.5 + (base_b - 0.5) * contrast, 0.0, 1.0)

        if season_code == 1:  # winter
            rim = tl.where(ny_u8.to(tl.float32) * inv255 > 0.55, 0.08, 0.0)
            base_r = tl.clamp(base_r * 0.92 + rim, 0.0, 1.0)
            base_g = tl.clamp(base_g * 0.99 + rim, 0.0, 1.0)
            base_b = tl.clamp(base_b * 1.08 + rim, 0.0, 1.0)
        elif season_code == 2:  # night
            base_r = tl.clamp(tl.clamp((base_r - 0.5) * 1.12 + 0.42, 0.0, 1.0) * 1.06, 0.0, 1.0)
            base_g = tl.clamp(tl.clamp((base_g - 0.5) * 1.12 + 0.42, 0.0, 1.0) * 0.98, 0.0, 1.0)
            base_b = tl.clamp(tl.clamp((base_b - 0.5) * 1.12 + 0.42, 0.0, 1.0) * 0.88, 0.0, 1.0)

        enh_r = base_r * 255.0
        enh_g = base_g * 255.0
        enh_b = base_b * 255.0

        # 5. In-register 4-neighbor high-pass edge lock + material-ID protection
        yu = tl.maximum(y - 1, 0)
        yd = tl.minimum(y + 1, H - 1)
        xl = tl.maximum(x - 1, 0)
        xr = tl.minimum(x + 1, W - 1)
        ou = (yu * W + x) * 12
        od = (yd * W + x) * 12
        ol = (y * W + xl) * 12
        or_ = (y * W + xr) * 12

        blur_r = 0.25 * (
            tl.load(p_gpu + ou + 0, mask=mask, other=0).to(tl.float32)
            + tl.load(p_gpu + od + 0, mask=mask, other=0).to(tl.float32)
            + tl.load(p_gpu + ol + 0, mask=mask, other=0).to(tl.float32)
            + tl.load(p_gpu + or_ + 0, mask=mask, other=0).to(tl.float32)
        )
        blur_g = 0.25 * (
            tl.load(p_gpu + ou + 1, mask=mask, other=0).to(tl.float32)
            + tl.load(p_gpu + od + 1, mask=mask, other=0).to(tl.float32)
            + tl.load(p_gpu + ol + 1, mask=mask, other=0).to(tl.float32)
            + tl.load(p_gpu + or_ + 1, mask=mask, other=0).to(tl.float32)
        )
        blur_b = 0.25 * (
            tl.load(p_gpu + ou + 2, mask=mask, other=0).to(tl.float32)
            + tl.load(p_gpu + od + 2, mask=mask, other=0).to(tl.float32)
            + tl.load(p_gpu + ol + 2, mask=mask, other=0).to(tl.float32)
            + tl.load(p_gpu + or_ + 2, mask=mask, other=0).to(tl.float32)
        )
        hp_r = r - blur_r
        hp_g = g - blur_g
        hp_b = b - blur_b

        locked_r = tl.clamp(enh_r + hp_r * hp_w, 0.0, 255.0)
        locked_g = tl.clamp(enh_g + hp_g * hp_w, 0.0, 255.0)
        locked_b = tl.clamp(enh_b + hp_b * hp_w, 0.0, 255.0)

        hero_r = tl.clamp(r * 0.45 + enh_r * 0.55 + hp_r * 0.78, 0.0, 255.0)
        hero_g = tl.clamp(g * 0.45 + enh_g * 0.55 + hp_g * 0.78, 0.0, 255.0)
        hero_bl = tl.clamp(b * 0.45 + enh_b * 0.55 + hp_b * 0.78, 0.0, 255.0)

        water_r = tl.clamp(enh_r * 0.85 + r * 0.15 + hp_r * 0.52, 0.0, 255.0)
        water_g = tl.clamp(enh_g * 0.85 + g * 0.15 + hp_g * 0.52, 0.0, 255.0)
        water_bl = tl.clamp(enh_b * 0.85 + b * 0.15 + hp_b * 0.52, 0.0, 255.0)

        locked_r = tl.where(hero_b, hero_r, tl.where(water_b, water_r, locked_r))
        locked_g = tl.where(hero_b, hero_g, tl.where(water_b, water_g, locked_g))
        locked_b = tl.where(hero_b, hero_bl, tl.where(water_b, water_bl, locked_b))

        locked_r = tl.where(sig_b, r, locked_r)
        locked_g = tl.where(sig_b, g, locked_g)
        locked_b = tl.where(sig_b, b, locked_b)

        out_r = locked_r
        out_g = locked_g
        out_b = locked_b

        # 6. Bilinear motion-vector temporal reprojection + disocclusion count
        if has_prev == 1:
            vx_u8 = tl.load(p_gpu + off_base + 7, mask=mask, other=128).to(tl.float32)
            vy_u8 = tl.load(p_gpu + off_base + 8, mask=mask, other=128).to(tl.float32)
            vx = (vx_u8 * inv255 * 2.0 - 1.0) * 24.0
            vy = (vy_u8 * inv255 * 2.0 - 1.0) * 24.0
            sx_f = x.to(tl.float32) - vx
            sy_f = y.to(tl.float32) - vy
            oob = (sx_f < 0.0) | (sx_f > (W - 1).to(tl.float32)) | (sy_f < 0.0) | (sy_f > (H - 1).to(tl.float32))
            sx_c = tl.clamp(sx_f, 0.0, (W - 1).to(tl.float32))
            sy_c = tl.clamp(sy_f, 0.0, (H - 1).to(tl.float32))
            px0 = tl.math.floor(sx_c).to(tl.int32)
            py0 = tl.math.floor(sy_c).to(tl.int32)
            px1 = tl.minimum(px0 + 1, W - 1)
            py1 = tl.minimum(py0 + 1, H - 1)
            pfx = sx_c - px0.to(tl.float32)
            pfy = sy_c - py0.to(tl.float32)
            pw00 = (1.0 - pfy) * (1.0 - pfx)
            pw01 = (1.0 - pfy) * pfx
            pw10 = pfy * (1.0 - pfx)
            pw11 = pfy * pfx

            pi00 = py0 * W + px0
            pi01 = py0 * W + px1
            pi10 = py1 * W + px0
            pi11 = py1 * W + px1

            pr = (
                pw00 * tl.load(prev_rgb + pi00 * 3 + 0, mask=mask, other=0).to(tl.float32)
                + pw01 * tl.load(prev_rgb + pi01 * 3 + 0, mask=mask, other=0).to(tl.float32)
                + pw10 * tl.load(prev_rgb + pi10 * 3 + 0, mask=mask, other=0).to(tl.float32)
                + pw11 * tl.load(prev_rgb + pi11 * 3 + 0, mask=mask, other=0).to(tl.float32)
            )
            pg = (
                pw00 * tl.load(prev_rgb + pi00 * 3 + 1, mask=mask, other=0).to(tl.float32)
                + pw01 * tl.load(prev_rgb + pi01 * 3 + 1, mask=mask, other=0).to(tl.float32)
                + pw10 * tl.load(prev_rgb + pi10 * 3 + 1, mask=mask, other=0).to(tl.float32)
                + pw11 * tl.load(prev_rgb + pi11 * 3 + 1, mask=mask, other=0).to(tl.float32)
            )
            pb = (
                pw00 * tl.load(prev_rgb + pi00 * 3 + 2, mask=mask, other=0).to(tl.float32)
                + pw01 * tl.load(prev_rgb + pi01 * 3 + 2, mask=mask, other=0).to(tl.float32)
                + pw10 * tl.load(prev_rgb + pi10 * 3 + 2, mask=mask, other=0).to(tl.float32)
                + pw11 * tl.load(prev_rgb + pi11 * 3 + 2, mask=mask, other=0).to(tl.float32)
            )
            pd = (
                pw00 * tl.load(prev_depth + pi00, mask=mask, other=0).to(tl.float32)
                + pw01 * tl.load(prev_depth + pi01, mask=mask, other=0).to(tl.float32)
                + pw10 * tl.load(prev_depth + pi10, mask=mask, other=0).to(tl.float32)
                + pw11 * tl.load(prev_depth + pi11, mask=mask, other=0).to(tl.float32)
            ) * inv255

            d_now = d_u8.to(tl.float32) * inv255
            rgb_diff = (tl.abs(locked_r - pr) + tl.abs(locked_g - pg) + tl.abs(locked_b - pb)) * (inv255 / 3.0)
            disocc = oob | (tl.abs(d_now - pd) > 0.04) | (rgb_diff > 0.14)

            alpha = tl.where(hero_b, 0.42, 0.28)
            alpha = tl.where(sig_b, 0.18, alpha)
            alpha = tl.where(disocc, 0.92, alpha)
            out_r = tl.clamp(pr * (1.0 - alpha) + locked_r * alpha, 0.0, 255.0)
            out_g = tl.clamp(pg * (1.0 - alpha) + locked_g * alpha, 0.0, 255.0)
            out_b = tl.clamp(pb * (1.0 - alpha) + locked_b * alpha, 0.0, 255.0)

            disocc_cnt = tl.sum(tl.where(disocc & mask, 1, 0), axis=0)
            tl.atomic_add(stats_i32 + 0, disocc_cnt.to(tl.int32))

        # 7. Verbatim signage lock LAST: guarantees signage_max_abs_err == 0.0 exactly
        final_r = tl.where(sig_b, r_u8, tl.clamp(out_r + 0.5, 0.0, 255.0).to(tl.uint8))
        final_g = tl.where(sig_b, g_u8, tl.clamp(out_g + 0.5, 0.0, 255.0).to(tl.uint8))
        final_b = tl.where(sig_b, b_u8, tl.clamp(out_b + 0.5, 0.0, 255.0).to(tl.uint8))

        o_rgb = pidx * 3
        tl.store(out_rgb + o_rgb + 0, final_r, mask=mask)
        tl.store(out_rgb + o_rgb + 1, final_g, mask=mask)
        tl.store(out_rgb + o_rgb + 2, final_b, mask=mask)
        tl.store(out_depth + pidx, d_u8, mask=mask)

        tl.atomic_add(stats_i32 + 1, tl.sum(tl.where(sig_b & mask, 1, 0), axis=0).to(tl.int32))
        tl.atomic_add(stats_i32 + 2, tl.sum(tl.where(hero_b & mask, 1, 0), axis=0).to(tl.int32))
        tl.atomic_add(stats_i32 + 3, tl.sum(tl.where(water_b & mask, 1, 0), axis=0).to(tl.int32))
        tl.atomic_add(stats_i32 + 4, tl.sum(tl.where(vista_b & mask, 1, 0), axis=0).to(tl.int32))


def fused_relight_temporal_triton(
    p_gpu: torch.Tensor,
    gi_chw: torch.Tensor,
    prev_rgb: torch.Tensor | None,
    prev_depth: torch.Tensor | None,
    has_prev: bool,
    *,
    is_v9: bool = True,
    gain_r: float = 1.0,
    gain_g: float = 1.0,
    gain_b: float = 1.0,
    contrast: float = 1.0,
    bloom_on: bool = True,
    season_code: int = 0,
    hp_w: float = 0.68,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int], bool]:
    """Run single-pass Triton fused relight + temporal reprojection with automatic scene-cut reset."""
    if not HAS_TRITON:
        raise RuntimeError("triton not installed")
    h, w = int(p_gpu.shape[0]), int(p_gpu.shape[1])
    h_gi, w_gi = int(gi_chw.shape[1]), int(gi_chw.shape[2])
    dev = p_gpu.device
    p_c = p_gpu.contiguous()
    gi_c = gi_chw.to(torch.bfloat16).contiguous()
    out_rgb, out_depth, stats_i32 = _get_scratch(dev, h, w)
    block_size = 256
    grid = (triton.cdiv(h * w, block_size),)

    use_prev = bool(
        has_prev
        and prev_rgb is not None
        and prev_depth is not None
        and tuple(prev_rgb.shape) == (h, w, 3)
        and tuple(prev_depth.shape) == (h, w)
    )
    pr_arg = prev_rgb.contiguous() if use_prev else out_rgb
    pd_arg = prev_depth.contiguous() if use_prev else out_depth

    _relight_temporal_kernel[grid](
        p_c, gi_c, pr_arg, pd_arg, out_rgb, out_depth, stats_i32,
        h, w, h_gi, w_gi,
        float(gain_r), float(gain_g), float(gain_b), float(contrast), float(hp_w),
        is_v9=1 if is_v9 else 0,
        bloom_on=1 if bloom_on else 0,
        season_code=int(season_code),
        has_prev=1 if use_prev else 0,
        BLOCK_SIZE=block_size,
    )
    s = stats_i32.cpu().tolist()
    disocc_cnt = int(s[0])
    scene_cut = bool(use_prev and (disocc_cnt > int(0.18 * h * w)))
    if scene_cut:
        stats_i32.zero_()
        _relight_temporal_kernel[grid](
            p_c, gi_c, out_rgb, out_depth, out_rgb, out_depth, stats_i32,
            h, w, h_gi, w_gi,
            float(gain_r), float(gain_g), float(gain_b), float(contrast), float(hp_w),
            is_v9=1 if is_v9 else 0,
            bloom_on=1 if bloom_on else 0,
            season_code=int(season_code),
            has_prev=0,
            BLOCK_SIZE=block_size,
        )
        s = stats_i32.cpu().tolist()
        disocc_cnt = h * w

    stats = {
        "disocc_cnt": disocc_cnt,
        "sig_cnt": int(s[1]),
        "hero_cnt": int(s[2]),
        "water_cnt": int(s[3]),
        "vista_cnt": int(s[4]),
    }
    return out_rgb, out_depth, stats, scene_cut


def _sobel_ec_gpu(raw_hwc_u8: torch.Tensor, out_hwc_u8: torch.Tensor) -> float:
    raw_f = raw_hwc_u8.permute(2, 0, 1).float()
    out_f = out_hwc_u8.permute(2, 0, 1).float()
    ga = 0.299 * raw_f[0] + 0.587 * raw_f[1] + 0.114 * raw_f[2]
    gb = 0.299 * out_f[0] + 0.587 * out_f[1] + 0.114 * out_f[2]
    def _mag(g: torch.Tensor) -> torch.Tensor:
        gx = (g[:-2, 2:] + 2.0 * g[1:-1, 2:] + g[2:, 2:]) - (g[:-2, :-2] + 2.0 * g[1:-1, :-2] + g[2:, :-2])
        gy = (g[2:, :-2] + 2.0 * g[2:, 1:-1] + g[2:, 2:]) - (g[:-2, :-2] + 2.0 * g[:-2, 1:-1] + g[:-2, 2:])
        return torch.sqrt(gx * gx + gy * gy + 1e-12).reshape(-1)
    ma = _mag(ga); mb = _mag(gb)
    ma_c = ma - ma.mean(); mb_c = mb - mb.mean()
    denom = torch.sqrt((ma_c * ma_c).sum() * (mb_c * mb_c).sum()).clamp(min=1e-6)
    return float(((ma_c * mb_c).sum() / denom).clamp(-1.0, 1.0).item())


_NV12_PINNED_LOCAL = threading.local()

def rgb_hwc_u8_to_nv12_pinned(rgb_hwc_u8: torch.Tensor) -> np.ndarray:
    """GPU BT.601 limited-range RGB(HWC u8) -> NV12, pinned D2H (50% less traffic)."""
    if rgb_hwc_u8.dim() != 3 or rgb_hwc_u8.shape[2] != 3:
        raise ValueError(f"expected (H,W,3), got {tuple(rgb_hwc_u8.shape)}")
    h, w = int(rgb_hwc_u8.shape[0]), int(rgb_hwc_u8.shape[1])
    if h % 2 or w % 2:
        raise ValueError(f"NV12 requires even H,W, got {h}x{w}")
    rgb = rgb_hwc_u8.contiguous()
    r = rgb[:, :, 0].float(); g = rgb[:, :, 1].float(); b = rgb[:, :, 2].float()
    y = (0.257 * r + 0.504 * g + 0.098 * b + 16.0).round().clamp(16.0, 235.0).to(torch.uint8)
    r2 = 0.25 * (r[0::2, 0::2] + r[0::2, 1::2] + r[1::2, 0::2] + r[1::2, 1::2])
    g2 = 0.25 * (g[0::2, 0::2] + g[0::2, 1::2] + g[1::2, 0::2] + g[1::2, 1::2])
    b2 = 0.25 * (b[0::2, 0::2] + b[0::2, 1::2] + b[1::2, 0::2] + b[1::2, 1::2])
    u = (-0.148 * r2 - 0.291 * g2 + 0.439 * b2 + 128.0).round().clamp(16.0, 240.0).to(torch.uint8)
    v = (0.439 * r2 - 0.368 * g2 - 0.071 * b2 + 128.0).round().clamp(16.0, 240.0).to(torch.uint8)
    nv12_gpu = torch.empty((h * 3 // 2, w), dtype=torch.uint8, device=rgb.device)
    nv12_gpu[:h, :] = y
    nv12_gpu[h:, 0::2] = u
    nv12_gpu[h:, 1::2] = v
    cache: dict[tuple[int, int, int], torch.Tensor] | None = getattr(_NV12_PINNED_LOCAL, "cache", None)
    if cache is None:
        cache = {}; _NV12_PINNED_LOCAL.cache = cache
    key = (int(rgb.device.index or 0), h, w)
    pinned = cache.get(key)
    if pinned is None:
        if len(cache) >= 4:
            cache.pop(next(iter(cache)))
        pinned = torch.empty((h * 3 // 2, w), dtype=torch.uint8, pin_memory=True)
        cache[key] = pinned
    pinned.copy_(nv12_gpu, non_blocking=False)
    return pinned.numpy().copy()


def _self_test() -> int:
    if not HAS_TRITON or not torch.cuda.is_available():
        print("Triton/CUDA not available; skipping self-test")
        return 0
    # Use least-busy GPU if multiple exist
    dev = torch.device("cuda", torch.cuda.device_count() - 1)
    with torch.cuda.device(dev):
        torch.manual_seed(42)
        for h, w in ((720, 1280), (1080, 1920)):
            yy = torch.linspace(0, 255, h, device=dev).view(h, 1).expand(h, w)
            xx = torch.linspace(0, 255, w, device=dev).view(1, w).expand(h, w)
            p = torch.zeros((h, w, 12), dtype=torch.uint8, device=dev)
            p[:, :, 0] = ((xx + yy * 0.5) % 255).to(torch.uint8)
            p[:, :, 1] = ((yy * 1.2 + 30) % 255).to(torch.uint8)
            p[:, :, 2] = ((xx * 0.7 + 80) % 255).to(torch.uint8)
            p[:, :, 4] = 180
            p[:, :, 6] = 120
            p[:, :, 7] = 128
            p[:, :, 8] = 128
            p[40:90, 40:140, 9] = 220  # MAT_SIGNAGE
            gi = torch.nn.functional.interpolate(
                p[:, :, :3].permute(2, 0, 1).unsqueeze(0).float() / 255.0,
                size=(270, 480), mode="bilinear", align_corners=False,
            )[0].to(torch.bfloat16)

            # Frame 1 (cold + compile)
            out1, d1, st1, cut1 = fused_relight_temporal_triton(p, gi, None, None, False, is_v9=True, hp_w=0.68)
            prev_r = out1.clone(); prev_d = d1.clone()
            # Frame 2 (steady temporal reuse)
            out2, d2, st2, cut2 = fused_relight_temporal_triton(p, gi, prev_r, prev_d, True, is_v9=True, hp_w=0.68)
            assert not cut2, f"unexpected scene cut on static frame: {st2}"
            # Signage verbatim exact check
            sig = p[:, :, 9] == 220
            sig_err = int((out2[sig].to(torch.int32) - p[:, :, :3][sig].to(torch.int32)).abs().max().item())
            assert sig_err == 0, f"signage_max_abs_err={sig_err}"
            ec = _sobel_ec_gpu(p[:, :, :3], out2)
            assert ec >= 0.90, f"edge_corr too low: {ec}"
            nv12 = rgb_hwc_u8_to_nv12_pinned(out2)
            assert nv12.shape == (h * 3 // 2, w) and nv12.dtype == np.uint8, f"nv12 shape/dtype {nv12.shape} {nv12.dtype}"
            # Frame 3 (sudden scene cut: invert frame)
            p_cut = p.clone()
            p_cut[:, :, :3] = 255 - p[:, :, :3]
            p_cut[:, :, 6] = 220
            out3, d3, st3, cut3 = fused_relight_temporal_triton(p_cut, gi, prev_r, prev_d, True, is_v9=True, hp_w=0.68)
            assert cut3 is True, f"scene cut not detected: {st3}"
            # Warm timing
            torch.cuda.synchronize(dev)
            ts = []
            for _ in range(30):
                t0 = time.perf_counter()
                fused_relight_temporal_triton(p, gi, prev_r, prev_d, True, is_v9=True, hp_w=0.68)
                torch.cuda.synchronize(dev)
                ts.append((time.perf_counter() - t0) * 1000.0)
            med_ms = sorted(ts)[len(ts) // 2]
            print(f"[triton self-test] {w}x{h}: {med_ms:.3f} ms | EC={ec:.4f} | sig_err={sig_err} | cut_ok={cut3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_test())
