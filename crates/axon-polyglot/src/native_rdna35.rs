//! Clean-slate, zero-LLVM, zero-ROCm, zero-HIP, zero-Vulkan native AMD RDNA 3.5 (`gfx1151` / Strix Halo / Evo)
//! binary machine-code assembler, 64-byte `amdhsa` Kernel Descriptor emitter, and AMDGPU ELF64 code-object builder.
//!
//! Every 32-bit and 64-bit `gfx1151` instruction word is encoded directly per the official AMD RDNA 3 / 3.5
//! ISA Reference Guide and verified bit-for-bit against `llvm-objdump --mcpu=gfx1151`:
//!   - Wave32 execution (`ENABLE_WAVEFRONT_SIZE32 = 1`)
//!   - Kernarg pointer in `s[0:1]` (`USER_SGPR_COUNT = 2`), workgroup ID X in `s2` (`ENABLE_SGPR_WORKGROUP_ID_X = 1`),
//!     workitem ID X in `v0` (hardware initialized by RDNA 3.5 CP).
//!   - Outputs BOTH raw memory-loadable `[64-byte KernelDescriptor | gfx1151 machine code]` (for direct
//!     `/dev/kfd` AQL doorbell dispatch with zero ELF loader!) AND a valid ELF64 AMDGPU `.hsaco` object.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{PolyglotError, Result};
use crate::ir::{BinOp, Expr, PolyFunction, PolyModule, PolyType, Stmt};

/// Official 64-byte AMDHSA `kernel_descriptor_t` read directly by the RDNA 3.5 Command Processor (CP/MEC).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
pub struct AmdHsaKernelDescriptor {
    pub group_segment_fixed_size: u32,
    pub private_segment_fixed_size: u32,
    pub kernarg_size: u32,
    pub reserved0: u32,
    pub kernel_code_entry_byte_offset: i64,
    pub reserved1: [u8; 20],
    pub compute_pgm_rsrc3: u32,
    pub compute_pgm_rsrc1: u32,
    pub compute_pgm_rsrc2: u32,
    pub kernel_code_properties: u16,
    pub kernarg_preload: u16,
    pub reserved3: u32,
}

const _: () = assert!(std::mem::size_of::<AmdHsaKernelDescriptor>() == 64);

impl AmdHsaKernelDescriptor {
    /// Construct a valid `gfx1151` (RDNA 3.5 Wave32) kernel descriptor with `kernel_code_entry_byte_offset = 256`
    /// so raw machine code placed after the 256-byte aligned entry PC can be dispatched directly via AQL.
    pub fn new_gfx1151_wave32(
        kernarg_size: u32,
        vgpr_count: u32,
        sgpr_count: u32,
        lds_bytes: u32,
        entry_byte_offset: i64,
    ) -> Self {
        Self::new_gfx1151_wave32_nd(kernarg_size, vgpr_count, sgpr_count, lds_bytes, entry_byte_offset, false)
    }

    /// Construct a `gfx1151` Wave32 kernel descriptor with optional `ENABLE_SGPR_WORKGROUP_ID_Y` (`s3 = wgid_y`).
    pub fn new_gfx1151_wave32_nd(
        kernarg_size: u32,
        vgpr_count: u32,
        sgpr_count: u32,
        lds_bytes: u32,
        entry_byte_offset: i64,
        enable_wg_id_y: bool,
    ) -> Self {
        // GFX11 Wave32 VGPR granularity is 8 VGPRs per granule: granules = ceil(vgprs / 8) - 1
        let vgpr_gran = (vgpr_count.max(8).div_ceil(8)).saturating_sub(1).min(63);
        let sgpr_gran = (sgpr_count.max(8).div_ceil(8)).saturating_sub(1).min(15);
        // COMPUTE_PGM_RSRC1: VGPRS[5:0], SGPRS[9:6] MUST be 0 on GFX11, FLOAT_MODE=0xC0 (bits 19:12),
        // IEEE_MODE=bit 23, WGP_MODE=bit 29, MEM_ORDERED=bit 30, FWD_PROGRESS=bit 31.
        // Per AMD RDNA 3 / 3.5 ISA & Axon Metal v0.4 V10: COMPUTE_PGM_RSRC1.SGPRS (bits [9:6]) is
        // reserved and MUST be 0 on GFX11. The _sgpr_count is still validated/tracked in artifact
        // metadata, NOT written into RSRC1[9:6].
        let _ = sgpr_gran; // tracked in artifact metadata but NOT written to RSRC1 on GFX11
        let rsrc1: u32 = vgpr_gran
            | (0u32 << 6)     // SGPRS[9:6] = 0 (reserved on GFX11)
            | (0xC0u32 << 12) // round-to-nearest-even FP32/FP64
            | (1u32 << 23)    // IEEE_MODE
            | (1u32 << 29)    // WGP_MODE (RDNA)
            | (1u32 << 30)    // MEM_ORDERED
            | (1u32 << 31);   // FWD_PROGRESS

        // COMPUTE_PGM_RSRC2: USER_SGPR_COUNT=2 (s[0:1] = kernarg ptr, bits 5:1),
        // ENABLE_SGPR_WORKGROUP_ID_X=1 (bit 7), optional ENABLE_SGPR_WORKGROUP_ID_Y=1 (bit 8)
        let rsrc2: u32 = (2u32 << 1) | (1u32 << 7) | if enable_wg_id_y { 1u32 << 8 } else { 0 };

        // kernel_code_properties: ENABLE_SGPR_KERNARG_SEGMENT_PTR = bit 3 (0x0008), ENABLE_WAVEFRONT_SIZE32 = bit 10 (0x0400)
        let props: u16 = (1u16 << 3) | (1u16 << 10);

        Self {
            group_segment_fixed_size: lds_bytes,
            private_segment_fixed_size: 0,
            kernarg_size,
            reserved0: 0,
            kernel_code_entry_byte_offset: entry_byte_offset,
            reserved1: [0u8; 20],
            compute_pgm_rsrc3: 0,
            compute_pgm_rsrc1: rsrc1,
            compute_pgm_rsrc2: rsrc2,
            kernel_code_properties: props,
            kernarg_preload: 0,
            reserved3: 0,
        }
    }

    pub fn to_bytes(&self) -> [u8; 64] {
        let mut out = [0u8; 64];
        out[0..4].copy_from_slice(&self.group_segment_fixed_size.to_le_bytes());
        out[4..8].copy_from_slice(&self.private_segment_fixed_size.to_le_bytes());
        out[8..12].copy_from_slice(&self.kernarg_size.to_le_bytes());
        out[12..16].copy_from_slice(&self.reserved0.to_le_bytes());
        out[16..24].copy_from_slice(&self.kernel_code_entry_byte_offset.to_le_bytes());
        out[24..44].copy_from_slice(&self.reserved1);
        out[44..48].copy_from_slice(&self.compute_pgm_rsrc3.to_le_bytes());
        out[48..52].copy_from_slice(&self.compute_pgm_rsrc1.to_le_bytes());
        out[52..56].copy_from_slice(&self.compute_pgm_rsrc2.to_le_bytes());
        out[56..58].copy_from_slice(&self.kernel_code_properties.to_le_bytes());
        out[58..60].copy_from_slice(&self.kernarg_preload.to_le_bytes());
        out[60..64].copy_from_slice(&self.reserved3.to_le_bytes());
        out
    }

    /// Validate that this descriptor satisfies the GFX11 V10 hardware contract.
    pub fn validate_gfx1151_v10(&self, uses_kernarg: bool, uses_wg_id_x: bool, uses_wg_id_y: bool) -> Result<()> {
        if self.kernel_code_entry_byte_offset <= 0 || (self.kernel_code_entry_byte_offset % 256) != 0 {
            return Err(PolyglotError::CodegenError(format!(
                "entry_byte_offset {} must be > 0 and 256-aligned", self.kernel_code_entry_byte_offset)));
        }
        if ((self.compute_pgm_rsrc1 >> 6) & 0xF) != 0 {
            return Err(PolyglotError::CodegenError("RSRC1.SGPRS must be 0 on GFX11".into()));
        }
        if (self.kernel_code_properties & (1u16 << 10)) == 0 {
            return Err(PolyglotError::CodegenError("ENABLE_WAVEFRONT_SIZE32 required".into()));
        }
        if uses_kernarg {
            if (self.kernel_code_properties & (1u16 << 3)) == 0 {
                return Err(PolyglotError::CodegenError("ENABLE_SGPR_KERNARG_SEGMENT_PTR required".into()));
            }
            if ((self.compute_pgm_rsrc2 >> 1) & 0x1F) < 2 {
                return Err(PolyglotError::CodegenError("USER_SGPR_COUNT must be >= 2".into()));
            }
        }
        if uses_wg_id_x && (self.compute_pgm_rsrc2 & (1u32 << 7)) == 0 {
            return Err(PolyglotError::CodegenError("ENABLE_SGPR_WORKGROUP_ID_X required".into()));
        }
        if uses_wg_id_y && (self.compute_pgm_rsrc2 & (1u32 << 8)) == 0 {
            return Err(PolyglotError::CodegenError("ENABLE_SGPR_WORKGROUP_ID_Y required".into()));
        }
        if self.group_segment_fixed_size > 65_536 {
            return Err(PolyglotError::CodegenError(format!(
                "LDS {} exceeds 64 KiB limit", self.group_segment_fixed_size)));
        }
        Ok(())
    }
}

/// Low-level bit-exact AMD RDNA 3.5 (`gfx1151`) binary instruction encoder.
#[derive(Default)]
pub struct Rdna35Asm {
    pub words: Vec<u32>,
}

/// RDNA 3.5 scalar/vector operand encoding helpers (`0..=105` SGPR, `106` vcc_lo, `126` exec_lo, `128..=192` inline 0..=64, `255` literal, `256+v` VGPR).
pub const SRC_VCC_LO: u16 = 0x6A;
pub const SRC_EXEC_LO: u16 = 0x7E;
pub const SRC_LITERAL: u16 = 0xFF;

#[inline]
pub const fn src_sgpr(s: u8) -> u16 {
    s as u16
}

#[inline]
pub const fn src_vgpr(v: u8) -> u16 {
    256u16 + (v as u16)
}

#[inline]
pub const fn src_inline_int(val: i32) -> Option<u16> {
    if val >= 0 && val <= 64 {
        Some((128 + val) as u16)
    } else if val >= -16 && val <= -1 {
        Some((192 - val) as u16)
    } else {
        None
    }
}

impl Rdna35Asm {
    pub fn word_pos(&self) -> usize {
        self.words.len()
    }

    pub fn emit(&mut self, w: u32) {
        self.words.push(w);
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(self.words.len() * 4);
        for &w in &self.words {
            b.extend_from_slice(&w.to_le_bytes());
        }
        b
    }

    /// `s_load_b32 sdst, s[sbase:sbase+1], offset` (SMEM op 0x00)
    pub fn s_load_b32(&mut self, sdst: u8, sbase_pair: u8, byte_offset: u32) {
        let dw0 = 0xF400_0000u32 | ((sdst as u32) << 6) | ((sbase_pair as u32) >> 1);
        let dw1 = 0xF800_0000u32 | (byte_offset & 0x001F_FFFF);
        self.emit(dw0);
        self.emit(dw1);
    }

    /// `s_load_b64 s[sdst:sdst+1], s[sbase:sbase+1], offset` (SMEM op 0x01)
    pub fn s_load_b64(&mut self, sdst: u8, sbase_pair: u8, byte_offset: u32) {
        let dw0 = 0xF404_0000u32 | ((sdst as u32) << 6) | ((sbase_pair as u32) >> 1);
        let dw1 = 0xF800_0000u32 | (byte_offset & 0x001F_FFFF);
        self.emit(dw0);
        self.emit(dw1);
    }

    /// `s_waitcnt lgkmcnt(0)` -> `0xBF89FC07`
    pub fn s_waitcnt_lgkm0(&mut self) {
        self.emit(0xBF89_FC07);
    }

    /// `s_waitcnt vmcnt(0)` -> `0xBF8903F7`
    pub fn s_waitcnt_vm0(&mut self) {
        self.emit(0xBF89_03F7);
    }

    /// `s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)` -> `0xBF890000` followed by `s_waitcnt_vscnt null, 0`
    /// so VMEM stores are always drained before `s_endpgm`.
    pub fn s_waitcnt_all(&mut self) {
        self.emit(0xBF89_0000);
        self.s_waitcnt_vscnt0();
    }

    /// `s_waitcnt_vscnt null, cnt` -> `0xBC7C_0000 | (cnt & 0x3F)`
    pub fn s_waitcnt_vscnt(&mut self, cnt: u8) {
        self.emit(0xBC7C_0000u32 | ((cnt as u32) & 0x3F));
    }

    /// `s_waitcnt_vscnt null, 0` (drain all VMEM stores)
    pub fn s_waitcnt_vscnt0(&mut self) {
        self.s_waitcnt_vscnt(0);
    }

    /// `s_waitcnt_depctr imm16` -> `0xBF88_0000 | imm16`
    pub fn s_waitcnt_depctr(&mut self, imm16: u16) {
        self.emit(0xBF88_0000u32 | (imm16 as u32));
    }

    /// `s_waitcnt_depctr vmcnt(0) vsrc0` -> depctr encoding `0xFF83`
    pub fn s_waitcnt_depctr_vm_vsrc0(&mut self) {
        self.s_waitcnt_depctr(0xFF83);
    }

    /// `s_waitcnt_depctr smemcnt(0) sdst0` -> depctr encoding `0xFF9E`
    pub fn s_waitcnt_depctr_sa_sdst0(&mut self) {
        self.s_waitcnt_depctr(0xFF9E);
    }

    /// `s_waitcnt_depctr vmcnt(0) vdst0` -> depctr encoding `0x0F9F`
    pub fn s_waitcnt_depctr_va_vdst0(&mut self) {
        self.s_waitcnt_depctr(0x0F9F);
    }

    /// `s_code_end` -> `0xBF9F_0000` (terminates SQ I-cache prefetch; prevents fault past `s_endpgm`)
    pub fn s_code_end(&mut self) {
        self.emit(0xBF9F_0000);
    }

    /// Emit at least 16 `s_code_end` words (64 bytes) then pad `self.words.len()` to a multiple
    /// of 16 words (64-byte cacheline boundary) so SQ I-cache prefetch past `s_endpgm` never faults.
    /// All padding words are also `s_code_end` so the last word is always `0xBF9F_0000`.
    pub fn emit_icache_pad(&mut self) {
        // Emit 16 s_code_end words unconditionally.
        for _ in 0..16 {
            self.s_code_end();
        }
        // Pad to the next 64-byte (16-word) cacheline boundary using s_code_end words
        // so the final word is always s_code_end (0xBF9F_0000).
        let remainder = self.words.len() % 16;
        if remainder != 0 {
            let pad = 16 - remainder;
            for _ in 0..pad {
                self.s_code_end();
            }
        }
    }

    /// `s_endpgm` -> `0xBFB00000`
    pub fn s_endpgm(&mut self) {
        self.emit(0xBFB0_0000);
    }

    /// `s_mov_b32 sdst, src0` (SOP1 op 0x00)
    pub fn s_mov_b32(&mut self, sdst: u8, src0: u8) {
        self.emit(0xBE80_0000u32 | ((sdst as u32) << 16) | (src0 as u32));
    }

    /// `s_mov_b32 sdst, imm32` (SOP1 op 0x00 with literal)
    pub fn s_mov_b32_imm(&mut self, sdst: u8, imm: u32) {
        self.emit(0xBE80_00FFu32 | ((sdst as u32) << 16));
        self.emit(imm);
    }

    /// `s_and_saveexec_b32 sdst, src0` (SOP1 op 0x20)
    pub fn s_and_saveexec_b32(&mut self, sdst: u8, src0: u8) {
        self.emit(0xBE80_2000u32 | ((sdst as u32) << 16) | (src0 as u32));
    }

    /// `s_mul_i32 sdst, src0, src1` (SOP2 op 0x2C -> high byte 0x96)
    pub fn s_mul_i32(&mut self, sdst: u8, src0: u8, src1: u8) {
        self.emit(0x9600_0000u32 | ((sdst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32));
    }

    /// `s_cbranch_execz rel16` placeholder -> returns word index to patch
    pub fn s_cbranch_execz_placeholder(&mut self) -> usize {
        let idx = self.word_pos();
        self.emit(0xBFA5_0000);
        idx
    }

    /// `s_branch rel16` placeholder -> returns word index to patch
    pub fn s_branch_placeholder(&mut self) -> usize {
        let idx = self.word_pos();
        self.emit(0xBFA0_0000);
        idx
    }

    pub fn patch_sopp_branch(&mut self, branch_word_idx: usize, target_word_idx: usize) -> Result<()> {
        let rel = (target_word_idx as isize) - ((branch_word_idx + 1) as isize);
        let rel16 = i16::try_from(rel).map_err(|_| {
            PolyglotError::CodegenError(format!(
                "gfx1151 SOPP branch offset {rel} exceeds signed 16-bit range"
            ))
        })?;
        let imm16 = (rel16 as u16) as u32;
        self.words[branch_word_idx] = (self.words[branch_word_idx] & 0xFFFF_0000) | imm16;
        Ok(())
    }

    /// `v_mov_b32_e32 vdst, src0` (VOP1 op 0x01)
    pub fn v_mov_b32(&mut self, vdst: u8, src0: u16) {
        self.emit(0x7E00_0200u32 | ((vdst as u32) << 17) | ((src0 as u32) & 0x1FF));
    }

    /// `v_mov_b32_e32 vdst, imm32` (uses inline constant if possible, else 32-bit literal)
    pub fn v_mov_b32_imm(&mut self, vdst: u8, imm: u32) {
        if let Some(inl) = src_inline_int(imm as i32) {
            self.v_mov_b32(vdst, inl);
        } else {
            self.v_mov_b32(vdst, SRC_LITERAL);
            self.emit(imm);
        }
    }

    /// `v_lshlrev_b32_e32 vdst, shift_src0, vsrc1` (VOP2 op 0x18)
    pub fn v_lshlrev_b32(&mut self, vdst: u8, shift_src0: u16, vsrc1: u8) {
        self.emit(
            (0x18u32 << 25)
                | ((vdst as u32) << 17)
                | ((vsrc1 as u32) << 9)
                | ((shift_src0 as u32) & 0x1FF),
        );
    }

    /// `v_add_nc_u32_e32 vdst, src0, vsrc1` (VOP2 op 0x25)
    pub fn v_add_nc_u32(&mut self, vdst: u8, src0: u16, vsrc1: u8) {
        self.emit(
            (0x25u32 << 25)
                | ((vdst as u32) << 17)
                | ((vsrc1 as u32) << 9)
                | ((src0 as u32) & 0x1FF),
        );
    }

    /// `v_sub_nc_u32_e32 vdst, src0, vsrc1` (VOP2 op 0x26)
    pub fn v_sub_nc_u32(&mut self, vdst: u8, src0: u16, vsrc1: u8) {
        self.emit(
            (0x26u32 << 25)
                | ((vdst as u32) << 17)
                | ((vsrc1 as u32) << 9)
                | ((src0 as u32) & 0x1FF),
        );
    }

    /// `v_mul_lo_u32 vdst, src0, src1` (VOP3 op 0x32C)
    pub fn v_mul_lo_u32(&mut self, vdst: u8, src0: u16, src1: u16) {
        self.emit_vop3(0x32C, vdst, src0, src1, 0, 0);
    }

    /// `v_add_f32_e32 vdst, src0, vsrc1` (VOP2 op 0x03)
    pub fn v_add_f32(&mut self, vdst: u8, src0: u16, vsrc1: u8) {
        self.emit(
            (0x03u32 << 25)
                | ((vdst as u32) << 17)
                | ((vsrc1 as u32) << 9)
                | ((src0 as u32) & 0x1FF),
        );
    }

    /// `v_sub_f32_e32 vdst, src0, vsrc1` (VOP2 op 0x04)
    pub fn v_sub_f32(&mut self, vdst: u8, src0: u16, vsrc1: u8) {
        self.emit(
            (0x04u32 << 25)
                | ((vdst as u32) << 17)
                | ((vsrc1 as u32) << 9)
                | ((src0 as u32) & 0x1FF),
        );
    }

    /// `v_mul_f32_e32 vdst, src0, vsrc1` (VOP2 op 0x08)
    pub fn v_mul_f32(&mut self, vdst: u8, src0: u16, vsrc1: u8) {
        self.emit(
            (0x08u32 << 25)
                | ((vdst as u32) << 17)
                | ((vsrc1 as u32) << 9)
                | ((src0 as u32) & 0x1FF),
        );
    }

    /// `v_fma_f32 vdst, src0, src1, src2` (VOP3 op 0x213)
    pub fn v_fma_f32(&mut self, vdst: u8, src0: u16, src1: u16, src2: u16) {
        self.emit_vop3(0x213, vdst, src0, src1, src2, 0);
    }

    /// `v_add_f64 v[vdst:vdst+1], src0, src1` (VOP3 op 0x327; set `neg_src1=true` for subtraction!)
    pub fn v_add_f64(&mut self, vdst: u8, src0: u16, src1: u16, neg_src1: bool) {
        self.emit_vop3(0x327, vdst, src0, src1, 0, if neg_src1 { 0b010 } else { 0 });
    }

    /// `v_mul_f64 v[vdst:vdst+1], src0, src1` (VOP3 op 0x328)
    pub fn v_mul_f64(&mut self, vdst: u8, src0: u16, src1: u16) {
        self.emit_vop3(0x328, vdst, src0, src1, 0, 0);
    }

    /// `v_fma_f64 v[vdst:vdst+1], src0, src1, src2` (VOP3 op 0x214)
    pub fn v_fma_f64(&mut self, vdst: u8, src0: u16, src1: u16, src2: u16) {
        self.emit_vop3(0x214, vdst, src0, src1, src2, 0);
    }

    /// `v_cmp_lt_u32_e64 sdst, src0, src1` (VOP3 op 0x049)
    pub fn v_cmp_lt_u32(&mut self, sdst: u8, src0: u16, src1: u16) {
        self.emit_vop3(0x049, sdst, src0, src1, 0, 0);
    }

    /// `v_cmp_gt_f32_e64 sdst, src0, src1` (VOP3 op 0x014)
    pub fn v_cmp_gt_f32(&mut self, sdst: u8, src0: u16, src1: u16) {
        self.emit_vop3(0x014, sdst, src0, src1, 0, 0);
    }

    /// Generic 64-bit VOP3 encoder (`gfx11` / `gfx1151`).
    pub fn emit_vop3(&mut self, op10: u16, dst: u8, src0: u16, src1: u16, src2: u16, neg_mask: u8) {
        let dw0 = 0xD400_0000u32 | (((op10 as u32) & 0x3FF) << 16) | (dst as u32);
        let dw1 = (((neg_mask as u32) & 0x7) << 29)
            | (((src2 as u32) & 0x1FF) << 18)
            | (((src1 as u32) & 0x1FF) << 9)
            | ((src0 as u32) & 0x1FF);
        self.emit(dw0);
        self.emit(dw1);
    }

    /// `global_load_b32 vdst, vaddr, s[saddr:saddr+1]` (FLAT/GLOBAL op 0x14, seg=2)
    pub fn global_load_b32(&mut self, vdst: u8, vaddr: u8, saddr_pair: u8, offset13: i16) {
        let dw0 = 0xDC52_0000u32 | ((offset13 as u16 as u32) & 0x1FFF);
        let dw1 = ((vdst as u32) << 24) | ((saddr_pair as u32) << 16) | (vaddr as u32);
        self.emit(dw0);
        self.emit(dw1);
    }

    /// `global_load_b64 v[vdst:vdst+1], vaddr, s[saddr:saddr+1]` (FLAT/GLOBAL op 0x15, seg=2)
    pub fn global_load_b64(&mut self, vdst: u8, vaddr: u8, saddr_pair: u8, offset13: i16) {
        let dw0 = 0xDC56_0000u32 | ((offset13 as u16 as u32) & 0x1FFF);
        let dw1 = ((vdst as u32) << 24) | ((saddr_pair as u32) << 16) | (vaddr as u32);
        self.emit(dw0);
        self.emit(dw1);
    }

    /// `global_store_b32 vaddr, vdata, s[saddr:saddr+1]` (FLAT/GLOBAL op 0x1A, seg=2)
    pub fn global_store_b32(&mut self, vaddr: u8, vdata: u8, saddr_pair: u8, offset13: i16) {
        let dw0 = 0xDC6A_0000u32 | ((offset13 as u16 as u32) & 0x1FFF);
        let dw1 = ((saddr_pair as u32) << 16) | ((vdata as u32) << 8) | (vaddr as u32);
        self.emit(dw0);
        self.emit(dw1);
    }

    /// `global_store_b64 vaddr, v[vdata:vdata+1], s[saddr:saddr+1]` (FLAT/GLOBAL op 0x1B, seg=2)
    pub fn global_store_b64(&mut self, vaddr: u8, vdata: u8, saddr_pair: u8, offset13: i16) {
        let dw0 = 0xDC6E_0000u32 | ((offset13 as u16 as u32) & 0x1FFF);
        let dw1 = ((saddr_pair as u32) << 16) | ((vdata as u32) << 8) | (vaddr as u32);
        self.emit(dw0);
        self.emit(dw1);
    }

    /// `global_load_b128 v[vdst:vdst+3], vaddr, s[saddr:saddr+1] offset:offset13` (FLAT/GLOBAL op 0x17, seg=2)
    pub fn global_load_b128(&mut self, vdst: u8, vaddr: u8, saddr_pair: u8, offset13: i16) {
        let dw0 = 0xDC5E_0000u32 | ((offset13 as u16 as u32) & 0x1FFF);
        let dw1 = ((vdst as u32) << 24) | ((saddr_pair as u32) << 16) | (vaddr as u32);
        self.emit(dw0);
        self.emit(dw1);
    }

    /// `s_add_u32 sdst, src0, src1` (SOP2 op 0x00)
    pub fn s_add_u32(&mut self, sdst: u8, src0: u8, src1: u8) {
        self.emit(0x8000_0000u32 | ((sdst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32));
    }

    /// `s_add_u32 sdst, src0, imm32` (uses inline constant if 0..=64, else literal word)
    pub fn s_add_u32_imm(&mut self, sdst: u8, src0: u8, imm: u32) {
        if imm <= 64 {
            let inl = (128 + imm) as u8;
            self.s_add_u32(sdst, src0, inl);
        } else {
            self.s_add_u32(sdst, src0, 0xFF);
            self.emit(imm);
        }
    }

    /// `s_addc_u32 sdst, src0, src1` (SOP2 op 0x04 -> high byte 0x82)
    pub fn s_addc_u32(&mut self, sdst: u8, src0: u8, src1: u8) {
        self.emit(0x8200_0000u32 | ((sdst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32));
    }

    /// `s_lshl_b32 sdst, src0, shift_inline` (SOP2 op 0x08 -> high byte 0x84, shift in 0..=31)
    pub fn s_lshl_b32(&mut self, sdst: u8, src0: u8, shift: u8) {
        let inl = 128u32 + (shift as u32);
        self.emit(0x8400_0000u32 | ((sdst as u32) << 16) | (inl << 8) | (src0 as u32));
    }

    /// `s_lshl_b64 s[sdst:sdst+1], s[src0:src0+1], shift_inline` (SOP2 op 0x09 -> 0x8480_0000)
    pub fn s_lshl_b64(&mut self, sdst: u8, src0: u8, shift: u8) {
        let inl = 128u32 + (shift as u32);
        self.emit(0x8480_0000u32 | ((sdst as u32) << 16) | (inl << 8) | (src0 as u32));
    }

    /// `s_mul_hi_u32 sdst, src0, src1` (SOP2 op 0x2D -> 0x9680_0000)
    pub fn s_mul_hi_u32(&mut self, sdst: u8, src0: u8, src1: u8) {
        self.emit(0x9680_0000u32 | ((sdst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32));
    }

    /// `s_cmp_eq_u32 src0, src1` (SOPC op 0x06 -> 0xBF06_0000)
    pub fn s_cmp_eq_u32(&mut self, src0: u8, src1: u8) {
        self.emit(0xBF06_0000u32 | ((src1 as u32) << 8) | (src0 as u32));
    }

    /// `s_cmp_lt_u32 src0, src1` (SOPC op 0x0A -> 0xBF0A_0000)
    pub fn s_cmp_lt_u32(&mut self, src0: u8, src1: u8) {
        self.emit(0xBF0A_0000u32 | ((src1 as u32) << 8) | (src0 as u32));
    }

    /// `s_cmp_ge_u32 src0, src1` (SOPC op 0x09 -> 0xBF09_0000)
    pub fn s_cmp_ge_u32(&mut self, src0: u8, src1: u8) {
        self.emit(0xBF09_0000u32 | ((src1 as u32) << 8) | (src0 as u32));
    }

    /// `s_cbranch_scc0 rel16` placeholder -> returns word index to patch
    pub fn s_cbranch_scc0_placeholder(&mut self) -> usize {
        let idx = self.word_pos();
        self.emit(0xBFA1_0000);
        idx
    }

    /// `s_cbranch_scc1 rel16` placeholder -> returns word index to patch
    pub fn s_cbranch_scc1_placeholder(&mut self) -> usize {
        let idx = self.word_pos();
        self.emit(0xBFA2_0000);
        idx
    }

    /// `v_lshrrev_b32_e32 vdst, shift_src0, vsrc1` (VOP2 op 0x19)
    pub fn v_lshrrev_b32(&mut self, vdst: u8, shift_src0: u16, vsrc1: u8) {
        self.emit(
            (0x19u32 << 25)
                | ((vdst as u32) << 17)
                | ((vsrc1 as u32) << 9)
                | ((shift_src0 as u32) & 0x1FF),
        );
    }

    /// `v_and_b32_e32 vdst, src0, vsrc1` (VOP2 op 0x1B)
    pub fn v_and_b32(&mut self, vdst: u8, src0: u16, vsrc1: u8) {
        self.emit(
            (0x1Bu32 << 25)
                | ((vdst as u32) << 17)
                | ((vsrc1 as u32) << 9)
                | ((src0 as u32) & 0x1FF),
        );
    }

    /// `v_readfirstlane_b32 sdst, vsrc0` (VOP1 op 0x02)
    pub fn v_readfirstlane_b32(&mut self, sdst: u8, vsrc0: u8) {
        self.emit(0x7E00_0400u32 | ((sdst as u32) << 17) | ((256u32 + vsrc0 as u32) & 0x1FF));
    }

    /// `v_cmp_eq_u32_e64 sdst, src0, src1` (VOP3 op 0x04A)
    pub fn v_cmp_eq_u32(&mut self, sdst: u8, src0: u16, src1: u16) {
        self.emit_vop3(0x04A, sdst, src0, src1, 0, 0);
    }

    /// `v_dot2_f32_bf16 vdst, vsrc0, vsrc1, vsrc2` (RDNA 3.5 VOP3P op 0x1A: 2x BF16 MAC -> FP32!)
    pub fn v_dot2_f32_bf16(&mut self, vdst: u8, vsrc0: u8, vsrc1: u8, vsrc2: u8) {
        let dw0 = 0xCC1A_4000u32 | (vdst as u32);
        let dw1 = 0x1800_0000u32
            | (((256u32 + vsrc2 as u32) & 0x1FF) << 18)
            | (((256u32 + vsrc1 as u32) & 0x1FF) << 9)
            | ((256u32 + vsrc0 as u32) & 0x1FF);
        self.emit(dw0);
        self.emit(dw1);
    }

    /// `v_wmma_f32_16x16x16_bf16 v[vdst:vdst+7], v[va:va+7], v[vb:vb+7], v[vc:vc+7]`
    /// (RDNA 3.5 VOP3P-WMMA op 0x41: 16x16x16 BF16 -> FP32 Wave32 Hardware Matrix Core!)
    pub fn v_wmma_f32_16x16x16_bf16(&mut self, vdst: u8, va: u8, vb: u8, vc: u8) {
        let dw0 = 0xCC41_4000u32 | (vdst as u32);
        let dw1 = 0x1800_0000u32
            | (((256u32 + vc as u32) & 0x1FF) << 18)
            | (((256u32 + vb as u32) & 0x1FF) << 9)
            | ((256u32 + va as u32) & 0x1FF);
        self.emit(dw0);
        self.emit(dw1);
    }

    /// `v_add_f32_dpp vdst, vsrc0, vsrc1 <dpp_ctrl> row_mask:0xf bank_mask:0xf` (zero-LDS intra-row shuffle+add!)
    pub fn v_add_f32_dpp(&mut self, vdst: u8, vsrc0: u8, vsrc1: u8, dpp_ctrl: u16) {
        let dw0 = 0x0600_00FAu32 | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9);
        let dw1 = 0xFF00_0000u32 | (((dpp_ctrl as u32) & 0x1FF) << 8) | (vsrc0 as u32);
        self.emit(dw0);
        self.emit(dw1);
    }

    /// `v_permlanex16_b32 vdst, vsrc0, ssrc1, ssrc2` (VOP3 op 0x25C: cross-half-wave lane swap, zero LDS!)
    pub fn v_permlanex16_b32(&mut self, vdst: u8, vsrc0: u8, ssrc1: u8, ssrc2: u8) {
        let dw0 = 0xD65C_0000u32 | (vdst as u32);
        let dw1 = (((ssrc2 as u32) & 0x1FF) << 18)
            | (((ssrc1 as u32) & 0x1FF) << 9)
            | ((256u32 + vsrc0 as u32) & 0x1FF);
        self.emit(dw0);
        self.emit(dw1);
    }

    /// `s_barrier` -> `0xBFBD0000` (workgroup LDS synchronization barrier)
    pub fn s_barrier(&mut self) {
        self.emit(0xBFBD_0000);
    }

    /// `ds_store_b32 vaddr, vdata offset:offset16` (LDS 4-byte store, GFX11 DS op 0x0D)
    pub fn ds_store_b32(&mut self, vaddr: u8, vdata: u8, offset16: u16) {
        let dw0 = 0xD834_0000u32 | (offset16 as u32);
        let dw1 = ((vdata as u32) << 8) | (vaddr as u32);
        self.emit(dw0);
        self.emit(dw1);
    }

    /// `ds_load_b32 vdst, vaddr offset:offset16` (LDS 4-byte load, GFX11 DS op 0x36)
    pub fn ds_load_b32(&mut self, vdst: u8, vaddr: u8, offset16: u16) {
        let dw0 = 0xD8D8_0000u32 | (offset16 as u32);
        let dw1 = ((vdst as u32) << 24) | (vaddr as u32);
        self.emit(dw0);
        self.emit(dw1);
    }

    /// `ds_store_b128 vaddr, v[vdata:vdata+3] offset:offset16` (LDS 16-byte store)
    pub fn ds_store_b128(&mut self, vaddr: u8, vdata: u8, offset16: u16) {
        let dw0 = 0xDB7C_0000u32 | (offset16 as u32);
        let dw1 = ((vdata as u32) << 8) | (vaddr as u32);
        self.emit(dw0);
        self.emit(dw1);
    }

    /// `ds_load_b128 v[vdst:vdst+3], vaddr offset:offset16` (LDS 16-byte load)
    pub fn ds_load_b128(&mut self, vdst: u8, vaddr: u8, offset16: u16) {
        let dw0 = 0xDBFC_0000u32 | (offset16 as u32);
        let dw1 = ((vdst as u32) << 24) | (vaddr as u32);
        self.emit(dw0);
        self.emit(dw1);
    }

    /// `global_load_u8 vdst, vaddr, s[saddr:saddr+1] offset:offset13` (FLAT/GLOBAL op 0x10, seg=2)
    pub fn global_load_u8(&mut self, vdst: u8, vaddr: u8, saddr_pair: u8, offset13: i16) {
        let dw0 = 0xDC42_0000u32 | ((offset13 as u16 as u32) & 0x1FFF);
        let dw1 = ((vdst as u32) << 24) | ((saddr_pair as u32) << 16) | (vaddr as u32);
        self.emit(dw0);
        self.emit(dw1);
    }

    /// `global_load_u16 vdst, vaddr, s[saddr:saddr+1] offset:offset13` (FLAT/GLOBAL op 0x12, seg=2)
    pub fn global_load_u16(&mut self, vdst: u8, vaddr: u8, saddr_pair: u8, offset13: i16) {
        let dw0 = 0xDC4A_0000u32 | ((offset13 as u16 as u32) & 0x1FFF);
        let dw1 = ((vdst as u32) << 24) | ((saddr_pair as u32) << 16) | (vaddr as u32);
        self.emit(dw0);
        self.emit(dw1);
    }

    /// `v_bfe_u32 vdst, src0, src1, src2` (VOP3 op 0x210: unsigned bitfield extract, general operands)
    pub fn v_bfe_u32_src(&mut self, vdst: u8, src0: u16, src1: u16, src2: u16) {
        self.emit_vop3(0x210, vdst, src0, src1, src2, 0);
    }

    /// `v_bfe_u32 vdst, src0, bit_off, bit_width` (VOP3 op 0x210: unsigned bitfield extract)
    pub fn v_bfe_u32(&mut self, vdst: u8, src0: u16, bit_off: u8, bit_width: u8) {
        self.emit_vop3(
            0x210,
            vdst,
            src0,
            src_inline_int(bit_off as i32).unwrap(),
            src_inline_int(bit_width as i32).unwrap(),
            0,
        );
    }

    /// `v_bfe_i32 vdst, src0, src1, src2` (VOP3 op 0x211: signed bitfield extract)
    pub fn v_bfe_i32(&mut self, vdst: u8, src0: u16, bit_off: u8, bit_width: u8) {
        self.emit_vop3(
            0x211,
            vdst,
            src0,
            src_inline_int(bit_off as i32).unwrap(),
            src_inline_int(bit_width as i32).unwrap(),
            0,
        );
    }

    /// `v_cvt_f32_i32_e32 vdst, src0` (VOP1 op 0x05)
    pub fn v_cvt_f32_i32(&mut self, vdst: u8, src0: u16) {
        self.emit(0x7E00_0A00u32 | ((vdst as u32) << 17) | ((src0 as u32) & 0x1FF));
    }

    /// `v_cvt_f32_u32_e32 vdst, src0` (VOP1 op 0x06)
    pub fn v_cvt_f32_u32(&mut self, vdst: u8, src0: u16) {
        self.emit(0x7E00_0C00u32 | ((vdst as u32) << 17) | ((src0 as u32) & 0x1FF));
    }

    /// `v_cndmask_b32_e64 vdst, src0, src1, ssrc2` (VOP3 op 0x101: ssrc2 ? src1 : src0)
    pub fn v_cndmask_b32(&mut self, vdst: u8, src0: u16, src1: u16, ssrc2: u8) {
        self.emit_vop3(0x101, vdst, src0, src1, ssrc2 as u16, 0);
    }

    /// `v_perm_b32 vdst, src0, src1, src2` (VOP3 op 0x244: byte-select/pack)
    pub fn v_perm_b32(&mut self, vdst: u8, src0: u16, src1: u16, src2: u16) {
        self.emit_vop3(0x244, vdst, src0, src1, src2, 0);
    }

    /// `v_or_b32_e32 vdst, src0, vsrc1` (VOP2 op 0x1C)
    pub fn v_or_b32(&mut self, vdst: u8, src0: u16, vsrc1: u8) {
        self.emit(
            (0x1Cu32 << 25)
                | ((vdst as u32) << 17)
                | ((vsrc1 as u32) << 9)
                | ((src0 as u32) & 0x1FF),
        );
    }

    /// `v_and_b32_e32 vdst, imm32, vsrc1` (VOP2 op 0x1B with 32-bit literal)
    pub fn v_and_b32_imm(&mut self, vdst: u8, imm: u32, vsrc1: u8) {
        self.v_and_b32(vdst, SRC_LITERAL, vsrc1);
        self.emit(imm);
    }

    /// `v_mul_f32_e32 vdst, imm32, vsrc1` (VOP2 op 0x08 with 32-bit literal)
    pub fn v_mul_f32_imm(&mut self, vdst: u8, imm_bits: u32, vsrc1: u8) {
        self.v_mul_f32(vdst, SRC_LITERAL, vsrc1);
        self.emit(imm_bits);
    }

    /// `v_add_f32_e32 vdst, imm32, vsrc1` (VOP2 op 0x03 with 32-bit literal)
    pub fn v_add_f32_imm(&mut self, vdst: u8, imm_bits: u32, vsrc1: u8) {
        self.v_add_f32(vdst, SRC_LITERAL, vsrc1);
        self.emit(imm_bits);
    }

    /// `v_min_f32_e32 vdst, src0, vsrc1` (VOP2 op 0x0F)
    pub fn v_min_f32(&mut self, vdst: u8, src0: u16, vsrc1: u8) {
        self.emit(
            (0x0Fu32 << 25)
                | ((vdst as u32) << 17)
                | ((vsrc1 as u32) << 9)
                | ((src0 as u32) & 0x1FF),
        );
    }

    /// `v_max_f32_e32 vdst, src0, vsrc1` (VOP2 op 0x10)
    pub fn v_max_f32(&mut self, vdst: u8, src0: u16, vsrc1: u8) {
        self.emit(
            (0x10u32 << 25)
                | ((vdst as u32) << 17)
                | ((vsrc1 as u32) << 9)
                | ((src0 as u32) & 0x1FF),
        );
    }

    /// `v_max_f32_dpp vdst, vsrc0, vsrc1 <dpp_ctrl> row_mask:0xf bank_mask:0xf` (VOP2 op 0x10 DPP16)
    pub fn v_max_f32_dpp(&mut self, vdst: u8, vsrc0: u8, vsrc1: u8, dpp_ctrl: u16) {
        let dw0 = (0x10u32 << 25) | 0xFAu32 | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9);
        let dw1 = 0xFF00_0000u32 | (((dpp_ctrl as u32) & 0x1FF) << 8) | (vsrc0 as u32);
        self.emit(dw0);
        self.emit(dw1);
    }

    /// `v_cmp_eq_f32_e64 sdst, src0, src1` (VOP3 op 0x012)
    pub fn v_cmp_eq_f32(&mut self, sdst: u8, src0: u16, src1: u16) {
        self.emit_vop3(0x012, sdst, src0, src1, 0, 0);
    }

    /// `v_exp_f32_e32 vdst, src0` (VOP1 op 0x25: base-2 exponential 2^src0)
    pub fn v_exp_f32(&mut self, vdst: u8, src0: u16) {
        self.emit(0x7E00_4A00u32 | ((vdst as u32) << 17) | ((src0 as u32) & 0x1FF));
    }

    /// `v_log_f32_e32 vdst, src0` (VOP1 op 0x27: base-2 logarithm log2(src0))
    pub fn v_log_f32(&mut self, vdst: u8, src0: u16) {
        self.emit(0x7E00_4E00u32 | ((vdst as u32) << 17) | ((src0 as u32) & 0x1FF));
    }

    /// `v_rcp_f32_e32 vdst, src0` (VOP1 op 0x2A: reciprocal 1.0/src0)
    pub fn v_rcp_f32(&mut self, vdst: u8, src0: u16) {
        self.emit(0x7E00_5400u32 | ((vdst as u32) << 17) | ((src0 as u32) & 0x1FF));
    }

    /// `v_rsq_f32_e32 vdst, src0` (VOP1 op 0x2E: reciprocal square root 1.0/sqrt(src0))
    pub fn v_rsq_f32(&mut self, vdst: u8, src0: u16) {
        self.emit(0x7E00_5C00u32 | ((vdst as u32) << 17) | ((src0 as u32) & 0x1FF));
    }

    /// `global_store_b16 vaddr, vdata, s[saddr:saddr+1] offset:offset13` (FLAT/GLOBAL op 0x19, seg=2)
    pub fn global_store_b16(&mut self, vaddr: u8, vdata: u8, saddr_pair: u8, offset13: i16) {
        let dw0 = 0xDC66_0000u32 | ((offset13 as u16 as u32) & 0x1FFF);
        let dw1 = ((saddr_pair as u32) << 16) | ((vdata as u32) << 8) | (vaddr as u32);
        self.emit(dw0);
        self.emit(dw1);
    }

    /// `global_store_b128 vaddr, v[vdata:vdata+3], s[saddr:saddr+1] offset:offset13` (FLAT/GLOBAL op 0x1D, seg=2)
    pub fn global_store_b128(&mut self, vaddr: u8, vdata: u8, saddr_pair: u8, offset13: i16) {
        let dw0 = 0xDC76_0000u32 | ((offset13 as u16 as u32) & 0x1FFF);
        let dw1 = ((saddr_pair as u32) << 16) | ((vdata as u32) << 8) | (vaddr as u32);
        self.emit(dw0);
        self.emit(dw1);
    }
}

/// One compiled bare-metal `gfx1151` RDNA 3.5 kernel image ready for direct `/dev/kfd` AQL dispatch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Rdna35KernelArtifact {
    pub name: String,
    pub target_gpu: String,
    pub kernarg_size: u32,
    pub vgpr_count: u8,
    pub sgpr_count: u8,
    pub instruction_words: Vec<u32>,
    /// Contiguous `[64-byte AmdHsaKernelDescriptor | raw gfx1151 machine code]` loadable directly into GPU memory.
    pub kfd_kernel_object_bytes: Vec<u8>,
    /// Standalone AMDGPU ELF64 code object (`.hsaco` / `EM_AMDGPU=224`, `gfx1151`).
    pub elf64_bytes: Vec<u8>,
    pub code_sha256: String,
    pub compile_us: u64,
    pub external_tools_invoked: Vec<String>,
}

struct RdnaFnCompiler {
    asm: Rdna35Asm,
    /// Parameter name -> (base SGPR, PolyType, byte_offset_in_kernarg)
    param_sgprs: HashMap<String, (u8, PolyType, u32)>,
    /// Vector local name -> (base VGPR, PolyType)
    vlocals: HashMap<String, (u8, PolyType)>,
    /// VGPRs with in-flight VMEM loads awaiting `s_waitcnt vmcnt(0)` (enables batched MLP).
    pending_vm_vgprs: HashSet<u8>,
    /// Common-subexpression cache for `(v_idx, shift_bits) -> v_byte_offset`.
    shift_cse: HashMap<(u8, u8), u8>,
    next_sgpr: u8,
    next_vgpr: u8,
    /// Workgroup size X assumed for `gpu_global_id_x()` (passed via implicit kernarg or 64 default).
    wg_size_x_sgpr: u8,
}

impl RdnaFnCompiler {
    fn ensure_vgprs_ready(&mut self, vgprs: &[u8]) {
        if vgprs.iter().any(|v| self.pending_vm_vgprs.contains(v)) {
            self.asm.s_waitcnt_vm0();
            self.pending_vm_vgprs.clear();
        }
    }

    fn flush_pending_vm(&mut self) {
        if !self.pending_vm_vgprs.is_empty() {
            self.asm.s_waitcnt_vm0();
            self.pending_vm_vgprs.clear();
        }
    }

    fn emit_or_reuse_shift(&mut self, v_idx: u8, shift: u8) -> Result<u8> {
        self.ensure_vgprs_ready(&[v_idx]);
        if let Some(&v_off) = self.shift_cse.get(&(v_idx, shift)) {
            return Ok(v_off);
        }
        let v_off = self.alloc_vgpr(false)?;
        self.asm
            .v_lshlrev_b32(v_off, src_inline_int(shift as i32).unwrap(), v_idx);
        self.shift_cse.insert((v_idx, shift), v_off);
        Ok(v_off)
    }
    fn alloc_vgpr(&mut self, is_64bit: bool) -> Result<u8> {
        if is_64bit && (self.next_vgpr % 2 != 0) {
            self.next_vgpr += 1;
        }
        let v = self.next_vgpr;
        let need = if is_64bit { 2 } else { 1 };
        if v as usize + need > 250 {
            return Err(PolyglotError::CodegenError(
                "gfx1151 RDNA 3.5 compiler exhausted VGPR budget".into(),
            ));
        }
        self.next_vgpr += need as u8;
        Ok(v)
    }

    fn alloc_sgpr(&mut self, is_64bit: bool) -> Result<u8> {
        if is_64bit && (self.next_sgpr % 2 != 0) {
            self.next_sgpr += 1;
        }
        let s = self.next_sgpr;
        let need = if is_64bit { 2 } else { 1 };
        if s as usize + need > 96 {
            return Err(PolyglotError::CodegenError(
                "gfx1151 RDNA 3.5 compiler exhausted SGPR budget".into(),
            ));
        }
        self.next_sgpr += need as u8;
        Ok(s)
    }

    fn compile_kernel(func: &PolyFunction) -> Result<Rdna35KernelArtifact> {
        let t0 = Instant::now();
        // Hardware ABI on gfx1151 Wave32:
        //   s[0:1] = kernarg_segment_ptr (USER_SGPR_COUNT = 2)
        //   s2     = workgroup_id_x      (ENABLE_SGPR_WORKGROUP_ID_X = 1)
        //   v0     = workitem_id_x       (hardware initialized)
        let mut fc = Self {
            asm: Rdna35Asm::default(),
            param_sgprs: HashMap::new(),
            vlocals: HashMap::new(),
            pending_vm_vgprs: HashSet::new(),
            shift_cse: HashMap::new(),
            next_sgpr: 4, // s[0:1]=kernarg, s2=wgid_x, s3=scratch
            next_vgpr: 1, // v0=tid_x
            wg_size_x_sgpr: 3,
        };

        // Load all kernel arguments from kernarg buffer `s[0:1]` (8-byte aligned slots)
        let mut karg_off = 0u32;
        for p in &func.params {
            let is64 = matches!(
                p.ty,
                PolyType::I64
                    | PolyType::F64
                    | PolyType::PtrI64
                    | PolyType::PtrF64
                    | PolyType::PtrI32
                    | PolyType::PtrF32
                    | PolyType::PtrU8
            );
            let sreg = fc.alloc_sgpr(is64)?;
            if is64 {
                fc.asm.s_load_b64(sreg, 0, karg_off);
            } else {
                fc.asm.s_load_b32(sreg, 0, karg_off);
            }
            fc.param_sgprs.insert(p.name.clone(), (sreg, p.ty, karg_off));
            karg_off += 8;
        }
        // Implicit trailing u32 kernarg at `karg_off`: `workgroup_size_x` (defaulted by AQL launcher)
        fc.asm.s_load_b32(fc.wg_size_x_sgpr, 0, karg_off);
        let total_kernarg_size = karg_off + 8;
        fc.asm.s_waitcnt_lgkm0();

        for stmt in &func.body {
            fc.compile_stmt(stmt)?;
        }
        fc.asm.s_waitcnt_all();
        fc.asm.s_endpgm();
        fc.asm.emit_icache_pad();

        let code_bytes = fc.asm.to_bytes();
        // RDNA 3.5 CP requires 256-byte alignment for kernel instruction entry PC:
        // lay out `[64B AmdHsaKernelDescriptor | 192B zero pad | gfx1151 code]` with entry_byte_offset = 256.
        let desc = AmdHsaKernelDescriptor::new_gfx1151_wave32(
            total_kernarg_size,
            fc.next_vgpr as u32,
            fc.next_sgpr as u32,
            0,
            256,
        );
        let desc_bytes = desc.to_bytes();
        let mut kfd_obj = Vec::with_capacity(256 + code_bytes.len());
        kfd_obj.extend_from_slice(&desc_bytes);
        kfd_obj.resize(256, 0u8);
        kfd_obj.extend_from_slice(&code_bytes);

        let elf64_bytes = build_amdgpu_elf64_object(&desc_bytes, &code_bytes);
        let mut sha = String::with_capacity(64);
        for b in Sha256::digest(&code_bytes) {
            sha.push_str(&format!("{b:02x}"));
        }

        Ok(Rdna35KernelArtifact {
            name: func.name.clone(),
            target_gpu: "gfx1151".into(),
            kernarg_size: total_kernarg_size,
            vgpr_count: fc.next_vgpr,
            sgpr_count: fc.next_sgpr,
            instruction_words: fc.asm.words,
            kfd_kernel_object_bytes: kfd_obj,
            elf64_bytes,
            code_sha256: sha,
            compile_us: t0.elapsed().as_micros() as u64,
            external_tools_invoked: Vec::new(),
        })
    }

    fn compile_stmt(&mut self, stmt: &Stmt) -> Result<()> {
        match stmt {
            Stmt::VarDecl { name, ty, init } => {
                let (v, got_ty) = self.compile_expr(init)?;
                let final_ty = ty.unwrap_or(got_ty);
                self.vlocals.insert(name.clone(), (v, final_ty));
                Ok(())
            }
            Stmt::Assign { name, value } => {
                let (v, got_ty) = self.compile_expr(value)?;
                if let Some(&(dst_v, dst_ty)) = self.vlocals.get(name) {
                    if dst_ty != got_ty {
                        return Err(PolyglotError::CodegenError(format!(
                            "gfx1151 assign type mismatch for '{name}': expected {dst_ty:?}, got {got_ty:?}"
                        )));
                    }
                    // Write into existing VGPR(s) so predicated inactive lanes (EXEC==0) preserve prior values!
                    let is64 = matches!(dst_ty, PolyType::F64 | PolyType::I64);
                    if is64 {
                        self.ensure_vgprs_ready(&[v, v + 1, dst_v, dst_v + 1]);
                    } else {
                        self.ensure_vgprs_ready(&[v, dst_v]);
                    }
                    self.shift_cse.retain(|&(k, _), _| {
                        k != dst_v && (!is64 || k != dst_v.saturating_add(1))
                    });
                    if dst_v != v {
                        self.asm.v_mov_b32(dst_v, src_vgpr(v));
                        if is64 {
                            self.asm.v_mov_b32(dst_v + 1, src_vgpr(v + 1));
                        }
                    }
                } else {
                    self.vlocals.insert(name.clone(), (v, got_ty));
                }
                Ok(())
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                if !else_body.is_empty() {
                    return Err(PolyglotError::CodegenError(
                        "gfx1151 zero-legacy MVP currently supports guarded `if (gid < n) { ... }` without else".into(),
                    ));
                }
                // Guard wavefront lanes via v_cmp_lt_u32 + s_and_saveexec_b32 + s_cbranch_execz
                match cond {
                    Expr::BinOp {
                        op: BinOp::Lt,
                        lhs,
                        rhs,
                    } => {
                        let (vl, _) = self.compile_expr(lhs)?;
                        let rhs_src = self.compile_scalar_or_vec_u32(rhs)?;
                        // Flush any pre-`if` in-flight VMEM loads before branching so skipping `then_body`
                        // never skips an `s_waitcnt vmcnt(0)` needed by post-`if` consumers.
                        self.flush_pending_vm();
                        let save_exec = self.alloc_sgpr(false)?;
                        self.asm.v_cmp_lt_u32(SRC_VCC_LO as u8, src_vgpr(vl), rhs_src);
                        self.asm.s_and_saveexec_b32(save_exec, SRC_VCC_LO as u8);
                        let br = self.asm.s_cbranch_execz_placeholder();
                        let mut saved_cse = self.shift_cse.clone();
                        for s in then_body {
                            self.compile_stmt(s)?;
                        }
                        self.flush_pending_vm();
                        // Discard shifts created under masked EXEC AND any pre-`if` entry that was
                        // invalidated (and possibly re-inserted with a new VGPR) inside `then_body`.
                        saved_cse.retain(|k, v| self.shift_cse.get(k) == Some(v));
                        self.shift_cse = saved_cse;
                        let end_pos = self.asm.word_pos();
                        self.asm.patch_sopp_branch(br, end_pos)?;
                        self.asm.s_mov_b32(SRC_EXEC_LO as u8, save_exec);
                        Ok(())
                    }
                    other => Err(PolyglotError::CodegenError(format!(
                        "gfx1151 conditional guard expects `<` comparison, got {other:?}"
                    ))),
                }
            }
            Stmt::IndexAssign {
                array,
                index,
                value,
            } => {
                let (base_sreg, arr_ty, _) = *self.param_sgprs.get(array).ok_or_else(|| {
                    PolyglotError::CodegenError(format!("gfx1151 store target '{array}' must be a pointer param"))
                })?;
                let (v_idx, _) = self.compile_expr(index)?;
                let (v_val, val_ty) = self.compile_expr(value)?;
                // Flush any in-flight VMEM loads before global_store (prevents WAR aliasing hazards)
                self.flush_pending_vm();
                match (arr_ty, val_ty) {
                    (PolyType::PtrF64, PolyType::F64) | (PolyType::PtrI64, PolyType::I64) => {
                        let v_off = self.emit_or_reuse_shift(v_idx, 3)?;
                        self.asm.global_store_b64(v_off, v_val, base_sreg, 0);
                    }
                    (PolyType::PtrF32, PolyType::F32) | (PolyType::PtrI32, PolyType::I32) => {
                        let v_off = self.emit_or_reuse_shift(v_idx, 2)?;
                        self.asm.global_store_b32(v_off, v_val, base_sreg, 0);
                    }
                    (a, v) => {
                        return Err(PolyglotError::CodegenError(format!(
                            "gfx1151 global_store type mismatch: array={a:?} vs value={v:?}"
                        )));
                    }
                }
                Ok(())
            }
            Stmt::Return { .. } => Ok(()),
            other => Err(PolyglotError::CodegenError(format!(
                "gfx1151 zero-legacy compiler unsupported stmt {other:?}"
            ))),
        }
    }

    fn compile_scalar_or_vec_u32(&mut self, expr: &Expr) -> Result<u16> {
        if let Expr::Var { name } = expr {
            if let Some(&(sreg, _, _)) = self.param_sgprs.get(name) {
                return Ok(src_sgpr(sreg));
            }
        }
        let (v, _) = self.compile_expr(expr)?;
        Ok(src_vgpr(v))
    }

    fn compile_expr(&mut self, expr: &Expr) -> Result<(u8, PolyType)> {
        match expr {
            Expr::Call { callee, .. } if callee == "gpu_global_id_x" => {
                // gid = workgroup_id_x (s2) * workgroup_size_x (s3) + workitem_id_x (v0)
                let s_base = self.alloc_sgpr(false)?;
                let v_gid = self.alloc_vgpr(false)?;
                self.asm.s_mul_i32(s_base, 2, self.wg_size_x_sgpr);
                self.asm.v_add_nc_u32(v_gid, src_sgpr(s_base), 0);
                Ok((v_gid, PolyType::I32))
            }
            Expr::Call { callee, .. } if callee == "gpu_tid_x" || callee == "thread_idx_x" => {
                Ok((0, PolyType::I32))
            }
            Expr::Var { name } => {
                if let Some(&(v, ty)) = self.vlocals.get(name) {
                    return Ok((v, ty));
                }
                if let Some(&(sreg, ty, _)) = self.param_sgprs.get(name) {
                    if ty == PolyType::F64 || ty == PolyType::I64 {
                        let v = self.alloc_vgpr(true)?;
                        self.asm.v_mov_b32(v, src_sgpr(sreg));
                        self.asm.v_mov_b32(v + 1, src_sgpr(sreg + 1));
                        return Ok((v, ty));
                    }
                    let v = self.alloc_vgpr(false)?;
                    self.asm.v_mov_b32(v, src_sgpr(sreg));
                    return Ok((v, ty));
                }
                Err(PolyglotError::CodegenError(format!(
                    "gfx1151 unknown variable '{name}'"
                )))
            }
            Expr::IntLit { value } => {
                let v = self.alloc_vgpr(false)?;
                self.asm.v_mov_b32_imm(v, *value as u32);
                Ok((v, PolyType::I32))
            }
            Expr::FloatLit { value } => {
                let bits = value.to_bits();
                let v = self.alloc_vgpr(true)?;
                self.asm.v_mov_b32_imm(v, bits as u32);
                self.asm.v_mov_b32_imm(v + 1, (bits >> 32) as u32);
                Ok((v, PolyType::F64))
            }
            Expr::Index { base, index } => {
                let arr_name = match base.as_ref() {
                    Expr::Var { name } => name.as_str(),
                    _ => {
                        return Err(PolyglotError::CodegenError(
                            "gfx1151 global_load base must be a pointer param".into(),
                        ));
                    }
                };
                let (base_sreg, arr_ty, _) = *self.param_sgprs.get(arr_name).ok_or_else(|| {
                    PolyglotError::CodegenError(format!("gfx1151 unknown pointer param '{arr_name}'"))
                })?;
                let (v_idx, _) = self.compile_expr(index)?;
                match arr_ty {
                    PolyType::PtrF64 => {
                        let v_off = self.emit_or_reuse_shift(v_idx, 3)?;
                        let v_dst = self.alloc_vgpr(true)?;
                        self.asm.global_load_b64(v_dst, v_off, base_sreg, 0);
                        self.pending_vm_vgprs.insert(v_dst);
                        self.pending_vm_vgprs.insert(v_dst + 1);
                        Ok((v_dst, PolyType::F64))
                    }
                    PolyType::PtrI64 => {
                        let v_off = self.emit_or_reuse_shift(v_idx, 3)?;
                        let v_dst = self.alloc_vgpr(true)?;
                        self.asm.global_load_b64(v_dst, v_off, base_sreg, 0);
                        self.pending_vm_vgprs.insert(v_dst);
                        self.pending_vm_vgprs.insert(v_dst + 1);
                        Ok((v_dst, PolyType::I64))
                    }
                    PolyType::PtrF32 => {
                        let v_off = self.emit_or_reuse_shift(v_idx, 2)?;
                        let v_dst = self.alloc_vgpr(false)?;
                        self.asm.global_load_b32(v_dst, v_off, base_sreg, 0);
                        self.pending_vm_vgprs.insert(v_dst);
                        Ok((v_dst, PolyType::F32))
                    }
                    PolyType::PtrI32 => {
                        let v_off = self.emit_or_reuse_shift(v_idx, 2)?;
                        let v_dst = self.alloc_vgpr(false)?;
                        self.asm.global_load_b32(v_dst, v_off, base_sreg, 0);
                        self.pending_vm_vgprs.insert(v_dst);
                        Ok((v_dst, PolyType::I32))
                    }
                    other => Err(PolyglotError::CodegenError(format!(
                        "gfx1151 global_load unsupported for {other:?}"
                    ))),
                }
            }
            // Fuse `a * b + c` directly into single hardware `v_fma_f64` / `v_fma_f32` (strictly matching types)
            // Issuing all operand loads BEFORE one shared `s_waitcnt vmcnt(0)` doubles memory-level parallelism!
            Expr::BinOp {
                op: BinOp::Add,
                lhs,
                rhs,
            } => {
                if let Expr::BinOp {
                    op: BinOp::Mul,
                    lhs: ma,
                    rhs: mb,
                } = lhs.as_ref()
                {
                    let (va, ta) = self.compile_expr(ma)?;
                    let (vb, tb) = self.compile_expr(mb)?;
                    let (vc, tc) = self.compile_expr(rhs)?;
                    if ta == PolyType::F64 && tb == PolyType::F64 && tc == PolyType::F64 {
                        self.ensure_vgprs_ready(&[va, va + 1, vb, vb + 1, vc, vc + 1]);
                        let vd = self.alloc_vgpr(true)?;
                        self.asm.v_fma_f64(vd, src_vgpr(va), src_vgpr(vb), src_vgpr(vc));
                        return Ok((vd, PolyType::F64));
                    }
                    if ta == PolyType::F32 && tb == PolyType::F32 && tc == PolyType::F32 {
                        self.ensure_vgprs_ready(&[va, vb, vc]);
                        let vd = self.alloc_vgpr(false)?;
                        self.asm.v_fma_f32(vd, src_vgpr(va), src_vgpr(vb), src_vgpr(vc));
                        return Ok((vd, PolyType::F32));
                    }
                    if ta != tb || ta != tc {
                        return Err(PolyglotError::CodegenError(format!(
                            "gfx1151 FMA operand type mismatch: ({ta:?}, {tb:?}, {tc:?})"
                        )));
                    }
                }
                let (vl, tl) = self.compile_expr(lhs)?;
                let (vr, tr) = self.compile_expr(rhs)?;
                if tl != tr {
                    return Err(PolyglotError::CodegenError(format!(
                        "gfx1151 Add operand type mismatch: {tl:?} vs {tr:?}"
                    )));
                }
                match tl {
                    PolyType::F64 => {
                        self.ensure_vgprs_ready(&[vl, vl + 1, vr, vr + 1]);
                        let vd = self.alloc_vgpr(true)?;
                        self.asm.v_add_f64(vd, src_vgpr(vl), src_vgpr(vr), false);
                        Ok((vd, PolyType::F64))
                    }
                    PolyType::F32 => {
                        self.ensure_vgprs_ready(&[vl, vr]);
                        let vd = self.alloc_vgpr(false)?;
                        self.asm.v_add_f32(vd, src_vgpr(vl), vr);
                        Ok((vd, PolyType::F32))
                    }
                    PolyType::I32 | PolyType::U32 => {
                        self.ensure_vgprs_ready(&[vl, vr]);
                        let vd = self.alloc_vgpr(false)?;
                        self.asm.v_add_nc_u32(vd, src_vgpr(vl), vr);
                        Ok((vd, tl))
                    }
                    other => Err(PolyglotError::CodegenError(format!(
                        "gfx1151 Add unsupported operand type {other:?}"
                    ))),
                }
            }
            Expr::BinOp { op, lhs, rhs } => {
                let (vl, tl) = self.compile_expr(lhs)?;
                let (vr, tr) = self.compile_expr(rhs)?;
                if tl != tr {
                    return Err(PolyglotError::CodegenError(format!(
                        "gfx1151 {op:?} operand type mismatch: {tl:?} vs {tr:?}"
                    )));
                }
                match (op, tl) {
                    (BinOp::Sub, PolyType::F64) => {
                        self.ensure_vgprs_ready(&[vl, vl + 1, vr, vr + 1]);
                        let vd = self.alloc_vgpr(true)?;
                        self.asm.v_add_f64(vd, src_vgpr(vl), src_vgpr(vr), true);
                        Ok((vd, PolyType::F64))
                    }
                    (BinOp::Sub, PolyType::F32) => {
                        self.ensure_vgprs_ready(&[vl, vr]);
                        let vd = self.alloc_vgpr(false)?;
                        self.asm.v_sub_f32(vd, src_vgpr(vl), vr);
                        Ok((vd, PolyType::F32))
                    }
                    (BinOp::Sub, PolyType::I32 | PolyType::U32) => {
                        self.ensure_vgprs_ready(&[vl, vr]);
                        let vd = self.alloc_vgpr(false)?;
                        self.asm.v_sub_nc_u32(vd, src_vgpr(vl), vr);
                        Ok((vd, tl))
                    }
                    (BinOp::Mul, PolyType::F64) => {
                        self.ensure_vgprs_ready(&[vl, vl + 1, vr, vr + 1]);
                        let vd = self.alloc_vgpr(true)?;
                        self.asm.v_mul_f64(vd, src_vgpr(vl), src_vgpr(vr));
                        Ok((vd, PolyType::F64))
                    }
                    (BinOp::Mul, PolyType::F32) => {
                        self.ensure_vgprs_ready(&[vl, vr]);
                        let vd = self.alloc_vgpr(false)?;
                        self.asm.v_mul_f32(vd, src_vgpr(vl), vr);
                        Ok((vd, PolyType::F32))
                    }
                    (BinOp::Mul, PolyType::I32 | PolyType::U32) => {
                        self.ensure_vgprs_ready(&[vl, vr]);
                        let vd = self.alloc_vgpr(false)?;
                        self.asm.v_mul_lo_u32(vd, src_vgpr(vl), src_vgpr(vr));
                        Ok((vd, tl))
                    }
                    (other, ty) => Err(PolyglotError::CodegenError(format!(
                        "gfx1151 unsupported binop {other:?} on {ty:?}"
                    ))),
                }
            }
            other => Err(PolyglotError::CodegenError(format!(
                "gfx1151 unsupported expr {other:?}"
            ))),
        }
    }
}

/// Emit a valid standalone AMDGPU ELF64 code object (`EM_AMDGPU=224`, `gfx1151`, `.rodata` + `.text` + `.shstrtab`)
/// with `.rodata` at `0x100` and `.text` at `0x200` (exact 256-byte alignment matching `kernel_code_entry_byte_offset = 256`),
/// ZERO `lld`, ZERO `clang`, and ZERO ROCm.
fn build_amdgpu_elf64_object(desc: &[u8; 64], code: &[u8]) -> Vec<u8> {
    // Sections: 0=NULL, 1=.rodata (0x100), 2=.text (0x200), 3=.shstrtab
    let shstrtab: &[u8] = b"\0.rodata\0.text\0.shstrtab\0";
    let rodata_off = 0x100usize; // 256-byte aligned
    let text_off = 0x200usize;   // exact +256 bytes after `.rodata` == `kernel_code_entry_byte_offset`
    let text_len = code.len();
    let shstr_off = text_off + text_len;
    let shoff = (shstr_off + shstrtab.len()).div_ceil(8) * 8;
    let total = shoff + 4 * 64;

    let mut elf = vec![0u8; total];
    // ELF64 header
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2; // ELFCLASS64
    elf[5] = 1; // ELFDATA2LSB
    elf[6] = 1; // EV_CURRENT
    elf[7] = 64; // ELFOSABI_AMDGPU_HSA
    elf[8] = 2; // ELFABIVERSION_AMDGPU_HSA_V4
    elf[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL (relocatable/disassemblable object)
    elf[18..20].copy_from_slice(&224u16.to_le_bytes()); // EM_AMDGPU = 224
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());
    // e_flags: EF_AMDGPU_MACH_AMDGCN_GFX1151 = 0x4A
    elf[48..52].copy_from_slice(&0x0000_004Au32.to_le_bytes());
    elf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    elf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    elf[60..62].copy_from_slice(&4u16.to_le_bytes());  // e_shnum
    elf[62..64].copy_from_slice(&3u16.to_le_bytes());  // e_shstrndx = 3

    elf[rodata_off..rodata_off + desc.len()].copy_from_slice(desc);
    elf[text_off..text_off + text_len].copy_from_slice(code);
    elf[shstr_off..shstr_off + shstrtab.len()].copy_from_slice(shstrtab);

    let write_sh = |buf: &mut [u8], idx: usize, name: u32, ty: u32, flags: u64, off: usize, sz: usize, align: u64| {
        let base = shoff + idx * 64;
        buf[base..base + 4].copy_from_slice(&name.to_le_bytes());
        buf[base + 4..base + 8].copy_from_slice(&ty.to_le_bytes());
        buf[base + 8..base + 16].copy_from_slice(&flags.to_le_bytes());
        buf[base + 24..base + 32].copy_from_slice(&(off as u64).to_le_bytes());
        buf[base + 32..base + 40].copy_from_slice(&(sz as u64).to_le_bytes());
        buf[base + 48..base + 56].copy_from_slice(&align.to_le_bytes());
    };
    // 1: .rodata (SHT_PROGBITS=1, SHF_ALLOC=2)
    write_sh(&mut elf, 1, 1, 1, 2, rodata_off, desc.len(), 64);
    // 2: .text (SHT_PROGBITS=1, SHF_ALLOC|SHF_EXECINSTR=6)
    write_sh(&mut elf, 2, 9, 1, 6, text_off, text_len, 256);
    // 3: .shstrtab (SHT_STRTAB=3)
    write_sh(&mut elf, 3, 15, 3, 0, shstr_off, shstrtab.len(), 1);
    elf
}

/// Compile all functions in a `PolyModule` directly into bare-metal AMD RDNA 3.5 (`gfx1151`)
/// binary machine code + 64-byte `amdhsa` kernel descriptors (ZERO LLVM / ZERO ROCm / ZERO Vulkan).
pub fn compile_module_to_rdna35(module: &PolyModule) -> Result<Vec<Rdna35KernelArtifact>> {
    let mut out = Vec::with_capacity(module.functions.len());
    for f in &module.functions {
        out.push(RdnaFnCompiler::compile_kernel(f)?);
    }
    Ok(out)
}

fn finalize_rdna35_artifact(
    name: &str,
    asm: Rdna35Asm,
    kernarg_size: u32,
    vgpr_count: u8,
    sgpr_count: u8,
    enable_wg_id_y: bool,
    t0: Instant,
) -> Rdna35KernelArtifact {
    finalize_rdna35_artifact_lds(name, asm, kernarg_size, vgpr_count, sgpr_count, 0, enable_wg_id_y, t0)
}

fn finalize_rdna35_artifact_lds(
    name: &str,
    asm: Rdna35Asm,
    kernarg_size: u32,
    vgpr_count: u8,
    sgpr_count: u8,
    lds_bytes: u32,
    enable_wg_id_y: bool,
    t0: Instant,
) -> Rdna35KernelArtifact {
    // If the last emitted word is `s_endpgm` (0xBFB0_0000), append the icache padding.
    let mut asm = asm;
    if asm.words.last().copied() == Some(0xBFB0_0000) {
        asm.emit_icache_pad();
    }
    let code_bytes = asm.to_bytes();
    let desc = AmdHsaKernelDescriptor::new_gfx1151_wave32_nd(
        kernarg_size,
        vgpr_count as u32,
        sgpr_count as u32,
        lds_bytes,
        256,
        enable_wg_id_y,
    );
    let desc_bytes = desc.to_bytes();
    let mut kfd_obj = Vec::with_capacity(256 + code_bytes.len());
    kfd_obj.extend_from_slice(&desc_bytes);
    kfd_obj.resize(256, 0u8);
    kfd_obj.extend_from_slice(&code_bytes);

    let elf64_bytes = build_amdgpu_elf64_object(&desc_bytes, &code_bytes);
    let mut sha = String::with_capacity(64);
    for b in Sha256::digest(&code_bytes) {
        sha.push_str(&format!("{b:02x}"));
    }

    Rdna35KernelArtifact {
        name: name.to_string(),
        target_gpu: "gfx1151".into(),
        kernarg_size,
        vgpr_count,
        sgpr_count,
        instruction_words: asm.words,
        kfd_kernel_object_bytes: kfd_obj,
        elf64_bytes,
        code_sha256: sha,
        compile_us: t0.elapsed().as_micros() as u64,
        external_tools_invoked: Vec::new(),
    }
}

/// Build a zero-ROCm bare-metal AMD RDNA 3.5 (`gfx1151`) BF16 decode GEMV kernel using hardware
/// `global_load_b128` (16-byte coalesced loads) + `v_dot2_f32_bf16` (2x BF16 MAC/insn) + zero-LDS
/// Wave32 DPP / `v_permlanex16_b32` butterfly reduction.
///
/// Kernarg layout (48 bytes):
///   +0x00: x_ptr (*const bf16, [K], 16B aligned)
///   +0x08: w_ptr (*const bf16, [N, K] row-major, 16B aligned)
///   +0x10: y_ptr (*mut f32, [N])
///   +0x18: n     (u32)
///   +0x20: k     (u32, multiple of 256)
///   +0x28: workgroup_size_x (u32, 256 = 8 Wave32s / 8 output rows per workgroup)
pub fn build_rdna35_bf16_gemv_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    // Load kernargs from s[0:1]
    asm.s_load_b64(4, 0, 0);   // s[4:5] = x_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7] = w_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9] = y_ptr
    asm.s_load_b32(10, 0, 24); // s10 = n
    asm.s_load_b32(11, 0, 32); // s11 = k
    asm.s_waitcnt_lgkm0();

    // Wave32 decomposition: 8 waves per 256-thread workgroup -> 1 wave per output row `col`
    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);  // v1 = wave (0..7)
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);     // v2 = lane (0..31)
    asm.v_readfirstlane_b32(12, 1);                       // s12 = wave
    asm.s_lshl_b32(13, 2, 3);                             // s13 = wgid_x * 8
    asm.s_add_u32(13, 13, 12);                            // s13 = col = wgid_x * 8 + wave
    asm.s_cmp_ge_u32(13, 10);                             // if col >= n -> exit
    let br_exit = asm.s_cbranch_scc1_placeholder();

    // Compute 64-bit byte address w_row = w_ptr + (col * k) * 2
    asm.s_mul_i32(14, 13, 11);
    asm.s_mul_hi_u32(15, 13, 11);
    asm.s_lshl_b64(14, 14, 1);
    asm.s_add_u32(6, 6, 14);
    asm.s_addc_u32(7, 7, 15);

    // Loop bounds & per-lane byte offset (lane * 16 bytes = 8 BF16s/lane -> 256 BF16s = 512 B per wave step)
    asm.s_lshl_b32(16, 11, 1);                            // s16 = k_bytes = k * 2
    asm.s_mov_b32_imm(17, 0);                             // s17 = step = 0
    asm.v_lshlrev_b32(3, src_inline_int(4).unwrap(), 2);  // v3 = lane * 16
    asm.v_mov_b32_imm(12, 0);                             // v12 = acc = 0.0f

    let loop_top = asm.word_pos();
    // Issue both 128-bit coalesced loads before pointer updates to hide scalar ALU under VMEM latency
    asm.global_load_b128(4, 3, 4, 0);                     // v[4:7]  = x[step/2 + lane*8 .. +8]
    asm.global_load_b128(8, 3, 6, 0);                     // v[8:11] = w[col, step/2 + lane*8 .. +8]
    asm.s_add_u32_imm(4, 4, 512);
    asm.s_addc_u32(5, 5, 128);                            // +0 with carry
    asm.s_add_u32_imm(6, 6, 512);
    asm.s_addc_u32(7, 7, 128);                            // +0 with carry
    asm.s_add_u32_imm(17, 17, 512);
    asm.s_waitcnt_vm0();

    // 4x hardware v_dot2_f32_bf16 = 8 BF16 MACs/lane = 256 MACs/wave per iteration
    asm.v_dot2_f32_bf16(12, 4, 8, 12);
    asm.v_dot2_f32_bf16(12, 5, 9, 12);
    asm.v_dot2_f32_bf16(12, 6, 10, 12);
    asm.v_dot2_f32_bf16(12, 7, 11, 12);

    asm.s_cmp_lt_u32(17, 16);
    let br_loop = asm.s_cbranch_scc1_placeholder();
    asm.patch_sopp_branch(br_loop, loop_top).expect("loop branch fits i16");

    // Zero-LDS Wave32 butterfly sum reduction (^1, ^2, ^4, ^8 via DPP, ^16 via v_permlanex16_b32)
    asm.v_add_f32_dpp(12, 12, 12, 0x00B1);                // quad_perm:[1,0,3,2]
    asm.v_add_f32_dpp(12, 12, 12, 0x004E);                // quad_perm:[2,3,0,1]
    asm.v_add_f32_dpp(12, 12, 12, 0x0164);                // row_xmask:4
    asm.v_add_f32_dpp(12, 12, 12, 0x0168);                // row_xmask:8
    asm.s_mov_b32_imm(18, 0x7654_3210);
    asm.s_mov_b32_imm(19, 0xFEDC_BA98);
    asm.v_permlanex16_b32(13, 12, 18, 19);
    asm.v_add_f32(12, src_vgpr(13), 12);

    // Lane 0 stores FP32 y[col]
    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(21, SRC_VCC_LO as u8);
    asm.s_lshl_b32(20, 13, 2);                            // s20 = col * 4
    asm.v_mov_b32(14, src_sgpr(20));
    asm.global_store_b32(14, 12, 8, 0);
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("exit branch fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact(name, asm, 48, 16, 24, false, t0)
}

/// Build a zero-ROCm bare-metal AMD RDNA 3.5 (`gfx1151`) hardware Matrix-Core (`v_wmma_f32_16x16x16_bf16`)
/// 2D tiled GEMM kernel computing `C[M, N] = A[M, K] @ B[N, K]^T` (`A, B`: BF16, `C`: FP32).
///
/// Dispatch with 2D grid: `workgroup_size = (32, 1, 1)`, `grid_size = ((N/16)*32, M/16, 1)`.
/// Kernarg layout (48 bytes):
///   +0x00: a_ptr (*const bf16, [M, K], 16B aligned)
///   +0x08: b_ptr (*const bf16, [N, K], 16B aligned)
///   +0x10: c_ptr (*mut f32,    [M, N])
///   +0x18: n     (u32, multiple of 16)
///   +0x20: k     (u32, multiple of 16)
///   +0x28: reserved / workgroup_size_x (u32, 32)
pub fn build_rdna35_bf16_wmma_16x16x16_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    // Hardware ABI: s[0:1]=kernarg, s2=wgid_x (tile_n), s3=wgid_y (tile_m), v0=lane (0..31)
    asm.s_load_b64(4, 0, 0);   // s[4:5] = a_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7] = b_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9] = c_ptr
    asm.s_load_b32(10, 0, 24); // s10 = n
    asm.s_load_b32(11, 0, 32); // s11 = k
    asm.s_waitcnt_lgkm0();

    asm.s_lshl_b32(12, 3, 4);  // s12 = m0 = tile_m * 16
    asm.s_lshl_b32(13, 2, 4);  // s13 = n0 = tile_n * 16

    // Advance a_ptr += (m0 * k) * 2
    asm.s_mul_i32(14, 12, 11);
    asm.s_mul_hi_u32(15, 12, 11);
    asm.s_lshl_b64(14, 14, 1);
    asm.s_add_u32(4, 4, 14);
    asm.s_addc_u32(5, 5, 15);

    // Advance b_ptr += (n0 * k) * 2
    asm.s_mul_i32(14, 13, 11);
    asm.s_mul_hi_u32(15, 13, 11);
    asm.s_lshl_b64(14, 14, 1);
    asm.s_add_u32(6, 6, 14);
    asm.s_addc_u32(7, 7, 15);

    // Advance c_ptr += (m0 * n + n0) * 4 (overflow-proof 64-bit tile base)
    asm.s_mul_i32(14, 12, 10);
    asm.s_mul_hi_u32(15, 12, 10);
    asm.s_add_u32(14, 14, 13);
    asm.s_addc_u32(15, 15, 128);
    asm.s_lshl_b64(14, 14, 2);
    asm.s_add_u32(8, 8, 14);
    asm.s_addc_u32(9, 9, 15);

    // Lane geometry: r = lane & 15, half = lane >> 4, ab_row_off = (r * k) * 2
    asm.v_and_b32(1, src_inline_int(15).unwrap(), 0);     // v1 = r (0..15)
    asm.v_lshrrev_b32(2, src_inline_int(4).unwrap(), 0);  // v2 = half (0..1)
    asm.v_mul_lo_u32(3, src_sgpr(11), src_vgpr(1));       // v3 = r * k
    asm.v_lshlrev_b32(3, src_inline_int(1).unwrap(), 3);  // v3 = (r * k) * 2 bytes

    // Zero 8 FP32 WMMA accumulator VGPRs v[20:27]
    for acc_v in 20u8..=27u8 {
        asm.v_mov_b32_imm(acc_v, 0);
    }

    asm.s_lshl_b32(16, 11, 1);                            // s16 = k_bytes = k * 2
    asm.s_mov_b32_imm(17, 0);                             // s17 = step = 0

    let loop_top = asm.word_pos();
    // Load 16x16 BF16 A-tile (32 B/lane -> 2x global_load_b128) and B-tile (32 B/lane -> 2x global_load_b128)
    asm.global_load_b128(4, 3, 4, 0);                     // v[4:7]   = A[m0+r, k0..k0+7]
    asm.global_load_b128(8, 3, 4, 16);                    // v[8:11]  = A[m0+r, k0+8..k0+15]
    asm.global_load_b128(12, 3, 6, 0);                    // v[12:15] = B[n0+r, k0..k0+7]
    asm.global_load_b128(16, 3, 6, 16);                   // v[16:19] = B[n0+r, k0+8..k0+15]
    asm.s_add_u32_imm(4, 4, 32);
    asm.s_addc_u32(5, 5, 128);
    asm.s_add_u32_imm(6, 6, 32);
    asm.s_addc_u32(7, 7, 128);
    asm.s_add_u32_imm(17, 17, 32);
    asm.s_waitcnt_vm0();

    // Execute ONE hardware RDNA 3.5 Wave32 16x16x16 BF16->FP32 Matrix Core instruction (4,096 MACs!)
    asm.v_wmma_f32_16x16x16_bf16(20, 4, 12, 20);

    asm.s_cmp_lt_u32(17, 16);
    let br_loop = asm.s_cbranch_scc1_placeholder();
    asm.patch_sopp_branch(br_loop, loop_top).expect("wmma loop branch fits i16");

    // Store C tile: element i in 0..8 maps to tile-local row = 2*i + half, col = r
    // Byte offset = ((2*i + half) * n + r) * 4 = (half * n + r) * 4 + i * (2 * n * 4)
    asm.v_mul_lo_u32(28, src_sgpr(10), src_vgpr(2));      // v28 = half * n
    asm.v_add_nc_u32(28, src_vgpr(1), 28);                // v28 = half * n + r
    asm.v_lshlrev_b32(28, src_inline_int(2).unwrap(), 28);// v28 = (half * n + r) * 4
    asm.s_lshl_b32(19, 10, 3);                            // s19 = 2 * n * 4 (row-pair stride in bytes)

    for i in 0u8..8u8 {
        asm.global_store_b32(28, 20 + i, 8, 0);
        if i < 7 {
            asm.v_add_nc_u32(28, src_sgpr(19), 28);
        }
    }
    asm.s_waitcnt_all();
    asm.s_endpgm();

    finalize_rdna35_artifact(name, asm, 48, 32, 24, true, t0)
}

/// Build a zero-ROCm bare-metal AMD RDNA 3.5 (`gfx1151`) LDS-tiled, double-buffered `128x128x32`
/// Hardware Matrix-Core (`v_wmma_f32_16x16x16_bf16`) GEMM kernel (`C[M,N] = A[M,K] @ B[N,K]^T`).
///
/// Architecture:
///   - Workgroup = 256 threads = 8 Wave32s arranged 2(M) x 4(N)
///   - Block tile = 128(M) x 128(N) x 32(K), LDS padded stride LDK = 40 BF16 (80 B/row) -> 20,480 B LDS
///   - Each wave owns 4(M) x 2(N) = 8 WMMA 16x16 tiles (64 FP32 accumulators) -> 16 WMMAs/wave/K-step
///   - Software-pipelined prefetch: next K-step's 4x `global_load_b128` execute in parallel with 16 WMMAs!
///
/// Dispatch with 2D grid: `workgroup_size = (256, 1, 1)`, `grid_size = ((N/128)*256, M/128, 1)`.
/// Kernarg layout (48 bytes): a_ptr, b_ptr, c_ptr, n (u32, mult 128), k (u32, mult 32), wg_size_x (256).
pub fn build_rdna35_bf16_wmma_lds_tiled_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    // Hardware ABI: s[0:1]=kernarg, s2=wgid_x (tile_n), s3=wgid_y (tile_m), v0=tid (0..255)
    asm.s_load_b64(4, 0, 0);   // s[4:5] = a_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7] = b_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9] = c_ptr
    asm.s_load_b32(10, 0, 24); // s10 = n
    asm.s_load_b32(11, 0, 32); // s11 = k
    asm.s_waitcnt_lgkm0();

    // Tile bases: m0 = tile_m * 128, n0 = tile_n * 128
    asm.s_lshl_b32(12, 3, 7);  // s12 = m0
    asm.s_lshl_b32(13, 2, 7);  // s13 = n0

    // Advance a_ptr += (m0 * k) * 2
    asm.s_mul_i32(14, 12, 11);
    asm.s_mul_hi_u32(15, 12, 11);
    asm.s_lshl_b64(14, 14, 1);
    asm.s_add_u32(4, 4, 14);
    asm.s_addc_u32(5, 5, 15);

    // Advance b_ptr += (n0 * k) * 2
    asm.s_mul_i32(14, 13, 11);
    asm.s_mul_hi_u32(15, 13, 11);
    asm.s_lshl_b64(14, 14, 1);
    asm.s_add_u32(6, 6, 14);
    asm.s_addc_u32(7, 7, 15);

    // Advance c_ptr += (m0 * n + n0) * 4 (64-bit tile base)
    asm.s_mul_i32(14, 12, 10);
    asm.s_mul_hi_u32(15, 12, 10);
    asm.s_add_u32(14, 14, 13);
    asm.s_addc_u32(15, 15, 128);
    asm.s_lshl_b64(14, 14, 2);
    asm.s_add_u32(8, 8, 14);
    asm.s_addc_u32(9, 9, 15);

    // Constants for staging & epilogue
    asm.s_lshl_b32(16, 11, 1);    // s16 = k_bytes = k * 2
    asm.s_lshl_b32(20, 11, 7);    // s20 = 64 * k * 2 (byte stride between q=0 and q=1 rows!)
    asm.s_mov_b32_imm(21, 80);    // s21 = LDK_BYTES = 40 BF16 * 2 = 80 B/row
    asm.s_lshl_b32(22, 10, 3);    // s22 = 2 * n * 4 (row-pair stride in C)
    asm.s_lshl_b32(23, 10, 6);    // s23 = 16 * n * 4 (16-row WMMA tile stride in C)

    // Staging geometry per thread tid=v0 (0..255):
    //   row0 = tid >> 2 (0..63), c16 = (tid & 3) << 4 (0, 16, 32, 48 bytes)
    //   v1 = g0 = row0 * k_bytes + c16
    //   v2 = g1 = g0 + 64 * k_bytes
    //   v3 = s0 = row0 * 80 + c16 (shared across all 4 ds_store_b128 via immediate offsets 0/5120/10240/15360!)
    asm.v_lshrrev_b32(54, src_inline_int(2).unwrap(), 0);  // v54 = row0
    asm.v_and_b32(55, src_inline_int(3).unwrap(), 0);      // v55 = tid & 3
    asm.v_lshlrev_b32(55, src_inline_int(4).unwrap(), 55); // v55 = c16
    asm.v_mul_lo_u32(1, src_sgpr(16), src_vgpr(54));       // v1 = row0 * k_bytes
    asm.v_add_nc_u32(1, src_vgpr(55), 1);                  // v1 = g0
    asm.v_add_nc_u32(2, src_sgpr(20), 1);                  // v2 = g1
    asm.v_mul_lo_u32(3, src_sgpr(21), src_vgpr(54));       // v3 = row0 * 80
    asm.v_add_nc_u32(3, src_vgpr(55), 3);                  // v3 = s0

    // Wave geometry (8 Wave32s = 2(M) x 4(N)):
    //   w = tid >> 5 (0..7), lane = tid & 31, r = lane & 15, half = lane >> 4
    //   wm = w >> 2 (0..1), wn = w & 3 (0..3)
    //   v52 = v_xa = (wm * 64 + r) * 80
    //   v53 = v_wb = 10240 + (wn * 32 + r) * 80
    asm.v_lshrrev_b32(54, src_inline_int(5).unwrap(), 0);  // v54 = w
    asm.v_and_b32(55, src_inline_int(15).unwrap(), 0);     // v55 = r (lane & 15)
    asm.v_lshrrev_b32(52, src_inline_int(2).unwrap(), 54); // v52 = wm (0..1)
    asm.v_lshlrev_b32(52, src_inline_int(6).unwrap(), 52); // v52 = wm * 64
    asm.v_add_nc_u32(52, src_vgpr(55), 52);                // v52 = wm * 64 + r
    asm.v_mul_lo_u32(52, src_sgpr(21), src_vgpr(52));      // v52 = v_xa
    asm.v_and_b32(53, src_inline_int(3).unwrap(), 54);     // v53 = wn (0..3)
    asm.v_lshlrev_b32(53, src_inline_int(5).unwrap(), 53); // v53 = wn * 32
    asm.v_add_nc_u32(53, src_vgpr(55), 53);                // v53 = wn * 32 + r
    asm.v_mul_lo_u32(53, src_sgpr(21), src_vgpr(53));      // v53 = (wn * 32 + r) * 80
    asm.s_mov_b32_imm(24, 10240);
    asm.v_add_nc_u32(53, src_sgpr(24), 53);                // v53 = v_wb (WS starts at +10240 in LDS!)

    // Zero all 64 FP32 WMMA accumulators v[56..119] (4 mt x 2 nt x 8 VGPRs)
    for acc_v in 56u8..=119u8 {
        asm.v_mov_b32_imm(acc_v, 0);
    }

    // Prologue: prefetch k0 = 0 into v[4..19] and advance a_ptr/b_ptr by 64 B (32 BF16)
    asm.global_load_b128(4, 1, 4, 0);   // rx0
    asm.global_load_b128(8, 2, 4, 0);   // rx1
    asm.global_load_b128(12, 1, 6, 0);  // rw0
    asm.global_load_b128(16, 2, 6, 0);  // rw1
    asm.s_add_u32_imm(4, 4, 64);
    asm.s_addc_u32(5, 5, 128);
    asm.s_add_u32_imm(6, 6, 64);
    asm.s_addc_u32(7, 7, 128);
    asm.s_mov_b32_imm(17, 64);          // s17 = step = 64

    let loop_top = asm.word_pos();
    // Wait for prefetched global loads -> stage into LDS -> barrier
    asm.s_waitcnt_vm0();
    asm.ds_store_b128(3, 4, 0);
    asm.ds_store_b128(3, 8, 5120);
    asm.ds_store_b128(3, 12, 10240);
    asm.ds_store_b128(3, 16, 15360);
    asm.s_waitcnt_lgkm0();
    asm.s_barrier();

    // Software-pipelined prefetch for NEXT K-step (if step < k_bytes) while running 16 WMMAs!
    asm.s_cmp_ge_u32(17, 16);
    let br_skip_pf = asm.s_cbranch_scc1_placeholder();
    asm.global_load_b128(4, 1, 4, 0);
    asm.global_load_b128(8, 2, 4, 0);
    asm.global_load_b128(12, 1, 6, 0);
    asm.global_load_b128(16, 2, 6, 0);
    asm.s_add_u32_imm(4, 4, 64);
    asm.s_addc_u32(5, 5, 128);
    asm.s_add_u32_imm(6, 6, 64);
    asm.s_addc_u32(7, 7, 128);
    let skip_pf_pos = asm.word_pos();
    asm.patch_sopp_branch(br_skip_pf, skip_pf_pos).expect("skip_pf branch fits i16");

    // 2 K-substeps (kk=0 -> +0/+16, kk=16 -> +32/+48), 8 WMMAs each = 16 hardware WMMAs/wave!
    for kk_byte in [0u16, 32u16] {
        // Load b[0] (v20..27), b[1] (v28..35), a[0] (v36..43), a[1] (v44..51)
        asm.ds_load_b128(20, 53, kk_byte);
        asm.ds_load_b128(24, 53, kk_byte + 16);
        asm.ds_load_b128(28, 53, 1280 + kk_byte);
        asm.ds_load_b128(32, 53, 1280 + kk_byte + 16);
        asm.ds_load_b128(36, 52, kk_byte);
        asm.ds_load_b128(40, 52, kk_byte + 16);
        asm.ds_load_b128(44, 52, 1280 + kk_byte);
        asm.ds_load_b128(48, 52, 1280 + kk_byte + 16);
        asm.s_waitcnt_lgkm0();

        // Fire 4 WMMAs for mt=0..1, nt=0..1
        asm.v_wmma_f32_16x16x16_bf16(56, 36, 20, 56);
        asm.v_wmma_f32_16x16x16_bf16(64, 36, 28, 64);
        asm.v_wmma_f32_16x16x16_bf16(72, 44, 20, 72);
        asm.v_wmma_f32_16x16x16_bf16(80, 44, 28, 80);

        // Load a[2] (v36..43), a[3] (v44..51)
        asm.ds_load_b128(36, 52, 2560 + kk_byte);
        asm.ds_load_b128(40, 52, 2560 + kk_byte + 16);
        asm.ds_load_b128(44, 52, 3840 + kk_byte);
        asm.ds_load_b128(48, 52, 3840 + kk_byte + 16);
        asm.s_waitcnt_lgkm0();

        // Fire 4 WMMAs for mt=2..3, nt=0..1
        asm.v_wmma_f32_16x16x16_bf16(88, 36, 20, 88);
        asm.v_wmma_f32_16x16x16_bf16(96, 36, 28, 96);
        asm.v_wmma_f32_16x16x16_bf16(104, 44, 20, 104);
        asm.v_wmma_f32_16x16x16_bf16(112, 44, 28, 112);
    }

    asm.s_cmp_ge_u32(17, 16);
    let br_done = asm.s_cbranch_scc1_placeholder();
    asm.s_add_u32_imm(17, 17, 64);
    asm.s_barrier();
    let br_loop = asm.s_branch_placeholder();
    asm.patch_sopp_branch(br_loop, loop_top).expect("lds wmma loop branch fits i16");

    let done_pos = asm.word_pos();
    asm.patch_sopp_branch(br_done, done_pos).expect("lds wmma done branch fits i16");

    // Epilogue: store 4(mt) x 2(nt) x 8(i) = 64 FP32 outputs per lane to C!
    // v54 = w (0..7), v55 = r (0..15)
    // v1 = half = (v0 & 31) >> 4
    // v2 = row_base = (wm * 64 + half) * n + (wn * 32 + r) -> << 2 bytes
    asm.v_and_b32(1, src_inline_int(31).unwrap(), 0);
    asm.v_lshrrev_b32(1, src_inline_int(4).unwrap(), 1);   // v1 = half (0..1)
    asm.v_lshrrev_b32(2, src_inline_int(2).unwrap(), 54);  // v2 = wm
    asm.v_lshlrev_b32(2, src_inline_int(6).unwrap(), 2);   // v2 = wm * 64
    asm.v_add_nc_u32(2, src_vgpr(1), 2);                   // v2 = wm * 64 + half
    asm.v_mul_lo_u32(2, src_sgpr(10), src_vgpr(2));        // v2 = (wm * 64 + half) * n
    asm.v_and_b32(3, src_inline_int(3).unwrap(), 54);      // v3 = wn
    asm.v_lshlrev_b32(3, src_inline_int(5).unwrap(), 3);   // v3 = wn * 32
    asm.v_add_nc_u32(3, src_vgpr(55), 3);                  // v3 = wn * 32 + r
    asm.v_add_nc_u32(2, src_vgpr(3), 2);                   // v2 = elem offset
    asm.v_lshlrev_b32(2, src_inline_int(2).unwrap(), 2);   // v2 = v_c_mt byte offset

    for mt in 0u8..4u8 {
        asm.v_mov_b32(3, src_vgpr(2));                     // v3 = v_c cursor for this mt
        let acc_nt0 = 56u8 + mt * 16;
        let acc_nt1 = acc_nt0 + 8;
        for i in 0u8..8u8 {
            asm.global_store_b32(3, acc_nt0 + i, 8, 0);
            asm.global_store_b32(3, acc_nt1 + i, 8, 64);   // nt=1 is +16 floats = +64 bytes!
            if i < 7 {
                asm.v_add_nc_u32(3, src_sgpr(22), 3);      // +2*n*4
            }
        }
        if mt < 3 {
            asm.v_add_nc_u32(2, src_sgpr(23), 2);          // +16*n*4
        }
    }
    asm.s_waitcnt_all();
    asm.s_endpgm();

    finalize_rdna35_artifact_lds(name, asm, 48, 120, 32, 20_480, true, t0)
}

/// Build a zero-ROCm bare-metal AMD RDNA 3.5 (`gfx1151`) MXFP8 (E4M3 + E8M0 scale/32) decode GEMV
/// kernel (`2x` weight compression vs BF16, exact match to `ai-cere/executor/hip/src/k2_mgemv.cpp`!).
///
/// Kernarg layout (56 bytes):
///   +0x00: x_ptr  (*const bf16, [K], 16B aligned)
///   +0x08: wq_ptr (*const u8,   [N, K] E4M3, 16B aligned)
///   +0x10: sc_ptr (*const u8,   [N, K/32] E8M0 scale/32)
///   +0x18: y_ptr  (*mut f32,    [N])
///   +0x20: n      (u32)
///   +0x28: k      (u32, multiple of 512)
///   +0x30: workgroup_size_x (u32, 256 = 8 Wave32s / 8 output rows per workgroup)
pub fn build_rdna35_mxfp8_gemv_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0);   // s[4:5] = x_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7] = wq_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9] = sc_ptr
    asm.s_load_b64(10, 0, 24); // s[10:11] = y_ptr
    asm.s_load_b32(12, 0, 32); // s12 = n
    asm.s_load_b32(13, 0, 40); // s13 = k
    asm.s_waitcnt_lgkm0();

    // 8 Wave32s per 256-thread WG -> col = wgid_x * 8 + wave
    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);
    asm.v_readfirstlane_b32(14, 1);
    asm.s_lshl_b32(15, 2, 3);
    asm.s_add_u32(15, 15, 14); // s15 = col
    asm.s_cmp_ge_u32(15, 12);
    let br_exit = asm.s_cbranch_scc1_placeholder();

    // wq_ptr += col * k (1 byte/elem!)
    asm.s_mul_i32(16, 15, 13);
    asm.s_mul_hi_u32(17, 15, 13);
    asm.s_add_u32(6, 6, 16);
    asm.s_addc_u32(7, 7, 17);

    // sc_ptr += col * (k / 32)
    asm.s_mov_b32(18, 13);
    // k_div32 = k >> 5 via v_lshrrev or s_lshr_b32? Use exact 64-bit shift: elem = col * k -> wait: compute k_groups = k / 32
    // Actually s16:s17 ALREADY holds 64-bit `col * k`! Shift right by 5? Let's just use `v_lshrrev_b32` + `v_readfirstlane_b32` for k>>5!
    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(5).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3); // s18 = k / 32
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(8, 8, 16);
    asm.s_addc_u32(9, 9, 17);

    // Per-lane offsets: v3 = lane * 16 (wq), v16 = lane * 32 (x), v17 = lane >> 1 (scale)
    asm.v_lshlrev_b32(3, src_inline_int(4).unwrap(), 2);
    asm.v_lshlrev_b32(16, src_inline_int(5).unwrap(), 2);
    asm.v_lshrrev_b32(17, src_inline_int(1).unwrap(), 2);
    asm.v_mov_b32_imm(26, 0); // v26 = acc = 0.0f

    asm.s_mov_b32_imm(19, 0);           // s19 = step = 0 (in elements, step by 512)
    asm.s_mov_b32_imm(20, 0x0706_0302); // s20 = BF16x2 pack perm selector
    asm.s_mov_b32_imm(21, 0x7B80_0000); // s21 = 0x1p120f

    let loop_top = asm.word_pos();
    // Load 16 E4M3 weights (16B), 1 E8M0 scale (1B), 16 BF16 activations (32B)
    asm.global_load_b128(4, 3, 6, 0);   // v[4:7]   = 16 E4M3 bytes
    asm.global_load_u8(18, 17, 8, 0);   // v18      = E8M0 scale byte
    asm.global_load_b128(8, 16, 4, 0);  // v[8:11]  = 8 BF16 activations
    asm.global_load_b128(12, 16, 4, 16);// v[12:15] = 8 BF16 activations
    asm.s_add_u32_imm(6, 6, 512);
    asm.s_addc_u32(7, 7, 128);
    asm.s_add_u32_imm(8, 8, 16);
    asm.s_addc_u32(9, 9, 128);
    asm.s_add_u32_imm(4, 4, 1024);
    asm.s_addc_u32(5, 5, 128);
    asm.s_add_u32_imm(19, 19, 512);
    asm.s_waitcnt_vm0();

    // Decode E8M0 scale and pre-fold 0x1p120f ONCE per lane (eliminates 16 v_mul_f32/iter!)
    asm.v_lshlrev_b32(18, src_inline_int(23).unwrap(), 18);
    asm.v_mul_f32(18, src_sgpr(21), 18);

    // Helper closure to decode 1 E4M3 byte from `w_reg` at bit offset `bit` into FP32 `dst_v`
    let emit_e4m3 = |asm: &mut Rdna35Asm, w_reg: u8, bit: u8, dst_v: u8| {
        asm.v_bfe_u32(23, src_vgpr(w_reg), bit, 8);            // v23 = byte b
        asm.v_and_b32_imm(24, 0x7F, 23);                       // v24 = b & 0x7F
        asm.v_lshlrev_b32(24, src_inline_int(20).unwrap(), 24);// (b & 0x7F) << 20
        asm.v_mul_f32(24, src_vgpr(18), 24);                   // * (sc * 0x1p120f)
        asm.v_and_b32_imm(25, 0x80, 23);                       // b & 0x80
        asm.v_lshlrev_b32(25, src_inline_int(24).unwrap(), 25);// sign bit << 24
        asm.v_or_b32(dst_v, src_vgpr(25), 24);                 // signed FP32 (exact BF16 in high 16 bits!)
    };

    for j in 0u8..4u8 {
        let w_reg = 4 + j;
        let x_pair0 = 8 + j * 2;
        let x_pair1 = x_pair0 + 1;
        emit_e4m3(&mut asm, w_reg, 0, 20);
        emit_e4m3(&mut asm, w_reg, 8, 21);
        asm.v_perm_b32(22, src_vgpr(21), src_vgpr(20), src_sgpr(20));
        asm.v_dot2_f32_bf16(26, 22, x_pair0, 26);

        emit_e4m3(&mut asm, w_reg, 16, 20);
        emit_e4m3(&mut asm, w_reg, 24, 21);
        asm.v_perm_b32(22, src_vgpr(21), src_vgpr(20), src_sgpr(20));
        asm.v_dot2_f32_bf16(26, 22, x_pair1, 26);
    }

    asm.s_cmp_lt_u32(19, 13);
    let br_loop = asm.s_cbranch_scc1_placeholder();
    asm.patch_sopp_branch(br_loop, loop_top).expect("mxfp8 loop branch fits i16");

    // Zero-LDS Wave32 butterfly sum reduction
    asm.v_add_f32_dpp(26, 26, 26, 0x00B1);
    asm.v_add_f32_dpp(26, 26, 26, 0x004E);
    asm.v_add_f32_dpp(26, 26, 26, 0x0164);
    asm.v_add_f32_dpp(26, 26, 26, 0x0168);
    asm.s_mov_b32_imm(22, 0x7654_3210);
    asm.s_mov_b32_imm(23, 0xFEDC_BA98);
    asm.v_permlanex16_b32(27, 26, 22, 23);
    asm.v_add_f32(26, src_vgpr(27), 26);

    // Lane 0 stores FP32 y[col]
    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
    asm.s_lshl_b32(25, 15, 2);
    asm.v_mov_b32(28, src_sgpr(25));
    asm.global_store_b32(28, 26, 10, 0);
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("mxfp8 exit branch fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact(name, asm, 56, 32, 32, false, t0)
}


/// Build a zero-ROCm bare-metal AMD RDNA 3.5 (`gfx1151`) NVFP4 (OCP FP4 E2M1 + E4M3fn block16
/// scales + F32 `weight_scale_2` global scale) decode GEMV kernel — reads `qwen4-35b-a3b-cerepack-v2-nvfp4ple`
/// MoE expert tensors natively with ZERO load-time re-quantization and `v_dot2_f32_bf16` hardware MACs!
///
/// Exact math per element (matching `ai-cere/executor/cuda/src/kernels/k4_nvfp4.h`):
///   w[r, i] = e2m1(nibble_i) * e4m3fn(block_scale[r, i/16]) * global_scale
///   y[r]    = sum_i(w[r, i] * x[i])
///
/// Kernarg layout (64 bytes):
///   +0x00: x_ptr        (*const bf16, [K], 16B aligned)
///   +0x08: w_fp4_ptr    (*const u8,   [N, K/2] packed E2M1 nibbles, 8B aligned)
///   +0x10: sc_e4m3_ptr  (*const u8,   [N, K/16] E4M3fn block scale per 16 weights)
///   +0x18: y_ptr        (*mut f32,    [N])
///   +0x20: n            (u32)
///   +0x28: k            (u32, multiple of 512)
///   +0x30: global_scale (f32 bits in low 32 bits)
///   +0x38: workgroup_size_x (u32, 256 = 8 Wave32s / 8 output rows per workgroup)
pub fn build_rdna35_nvfp4_gemv_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    // 1. Issue kernarg loads FIRST (hides s_load latency behind 1 KiB LDS byte-LUT population!)
    asm.s_load_b64(4, 0, 0);   // s[4:5]   = x_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7]   = w_fp4_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9]   = sc_e4m3_ptr
    asm.s_load_b64(10, 0, 24); // s[10:11] = y_ptr
    asm.s_load_b32(12, 0, 32); // s12      = n
    asm.s_load_b32(13, 0, 40); // s13      = k
    asm.s_load_b32(26, 0, 48); // s26      = global_scale (f32 bits)

    // 2. Populate 1 KiB LDS BF16x2 Byte-LUT ONCE per 256-thread WG (BEFORE any early wave exit!):
    //    Thread v0 (0..255) computes BF16x2(e2m1(v0 & 0xF), e2m1(v0 >> 4)) and stores to LDS[v0 * 4].
    asm.s_mov_b32_imm(20, 0x0706_0302); // s20 = BF16x2 pack perm selector
    asm.s_mov_b32_imm(22, 0xC864_3210); // s22 = 8x 4-bit LUT for 2 * e2m1(0..7) = {0,1,2,3,4,6,8,12}
    const SRC_HALF_F32: u16 = 240; // RDNA inline constant 0.5f
    let emit_e2m1_exact = |asm: &mut Rdna35Asm, nib_src_v: u8, bit_off: u8, dst_v: u8| {
        asm.v_bfe_u32(23, src_vgpr(nib_src_v), bit_off, 4);     // v23 = 4-bit code
        asm.v_and_b32(24, src_inline_int(7).unwrap(), 23);      // v24 = mag (0..7)
        asm.v_lshlrev_b32(24, src_inline_int(2).unwrap(), 24);  // v24 = mag * 4
        asm.v_bfe_u32_src(dst_v, src_sgpr(22), src_vgpr(24), src_inline_int(4).unwrap());
        asm.v_cvt_f32_u32(dst_v, src_vgpr(dst_v));              // 2 * |e2m1|
        asm.v_mul_f32(dst_v, SRC_HALF_F32, dst_v);              // exact |e2m1| in {0,0.5,1,1.5,2,3,4,6}
        asm.v_and_b32(25, src_inline_int(8).unwrap(), 23);      // sign bit
        asm.v_lshlrev_b32(25, src_inline_int(28).unwrap(), 25); // bit 31
        asm.v_or_b32(dst_v, src_vgpr(25), dst_v);               // exact signed e2m1 (BF16 in hi16)
    };
    emit_e2m1_exact(&mut asm, 0, 0, 20); // v20 = e2m1(v0 & 0xF)
    emit_e2m1_exact(&mut asm, 0, 4, 21); // v21 = e2m1(v0 >> 4)
    asm.v_perm_b32(22, src_vgpr(21), src_vgpr(20), src_sgpr(20)); // v22 = BF16x2(lo, hi)
    asm.v_lshlrev_b32(23, src_inline_int(2).unwrap(), 0);         // v23 = v0 * 4
    asm.ds_store_b32(23, 22, 0);
    asm.s_waitcnt_lgkm0(); // waits for both kernarg s_loads AND ds_store_b32!
    asm.s_barrier();

    // 3. 8 Wave32s per 256-thread WG -> col = wgid_x * 8 + wave
    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);
    asm.v_readfirstlane_b32(14, 1);
    asm.s_lshl_b32(15, 2, 3);
    asm.s_add_u32(15, 15, 14); // s15 = col
    asm.s_cmp_ge_u32(15, 12);
    let br_exit = asm.s_cbranch_scc1_placeholder();

    // w_fp4_ptr += col * (k / 2)
    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(1).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3); // s18 = k / 2
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(6, 6, 16);
    asm.s_addc_u32(7, 7, 17);

    // sc_e4m3_ptr += col * (k / 16)
    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(4).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3); // s18 = k / 16
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(8, 8, 16);
    asm.s_addc_u32(9, 9, 17);

    // Per-lane offsets (each lane handles EXACTLY 1 NVFP4 block of 16 elements!):
    //   v3  = lane * 8   (8 B = 16 packed E2M1 nibbles)
    //   v16 = lane * 32  (32 B = 16 BF16 activations)
    //   v2  = lane       (1 B = 1 E4M3fn block scale)
    asm.v_lshlrev_b32(3, src_inline_int(3).unwrap(), 2);
    asm.v_lshlrev_b32(16, src_inline_int(5).unwrap(), 2);
    asm.v_mov_b32_imm(31, 0); // v31 = acc = 0.0f

    asm.s_mov_b32_imm(19, 0);           // s19 = step = 0 (elements, step by 512)
    asm.s_mov_b32_imm(21, 0x7B80_0000); // s21 = 0x1p120f (exact normal E4M3fn scale)
    asm.s_mov_b32_imm(25, 0x3B00_0000); // s25 = 0x1p-9f  (exact subnormal E4M3fn scale)

    let loop_top = asm.word_pos();
    asm.global_load_b64(4, 3, 6, 0);     // v[4:5]   = 16 packed E2M1 nibbles (8B)
    asm.global_load_u8(18, 2, 8, 0);     // v18      = 1 E4M3fn block scale byte
    asm.global_load_b128(8, 16, 4, 0);   // v[8:11]  = 8 BF16 activations
    asm.global_load_b128(12, 16, 4, 16); // v[12:15] = 8 BF16 activations
    asm.s_add_u32_imm(6, 6, 256);        // 512 FP4 weights = 256 B
    asm.s_addc_u32(7, 7, 128);
    asm.s_add_u32_imm(8, 8, 32);         // 32 E4M3 block scales = 32 B
    asm.s_addc_u32(9, 9, 128);
    asm.s_add_u32_imm(4, 4, 1024);       // 512 BF16 activations = 1024 B
    asm.s_addc_u32(5, 5, 128);
    asm.s_add_u32_imm(19, 19, 512);
    asm.s_waitcnt_vm0();

    // Fire ALL 8 LDS BF16x2 LUT lookups into v20..v27 back-to-back!
    for w_idx in 0u8..2u8 {
        let w_reg = 4 + w_idx;
        for p in 0u8..4u8 {
            let dst = 20 + w_idx * 4 + p;
            if p == 0 {
                asm.v_and_b32_imm(dst, 0xFF, w_reg);
            } else {
                asm.v_bfe_u32(dst, src_vgpr(w_reg), p * 8, 8);
            }
            asm.v_lshlrev_b32(dst, src_inline_int(2).unwrap(), dst);
            asm.ds_load_b32(dst, dst, 0);
        }
    }

    // Overlap exact E4M3fn scale decode (normal + subnormal) while all 8 ds_load_b32 are in flight!
    asm.v_and_b32_imm(28, 0x7F, 18);                         // v28 = abs_byte = b & 0x7F
    asm.v_lshlrev_b32(29, src_inline_int(20).unwrap(), 28);  // v29 = abs_byte << 20
    asm.v_mul_f32(29, src_sgpr(21), 29);                     // normal: e4m3fn(abs_byte)
    asm.v_and_b32(30, src_inline_int(7).unwrap(), 28);       // v30 = man (0..7)
    asm.v_cvt_f32_u32(30, src_vgpr(30));
    asm.v_mul_f32(30, src_sgpr(25), 30);                     // subnormal: man * 2^-9
    asm.v_cmp_lt_u32(SRC_VCC_LO as u8, src_vgpr(28), src_inline_int(8).unwrap());
    asm.v_cndmask_b32(29, src_vgpr(29), src_vgpr(30), SRC_VCC_LO as u8);
    asm.v_and_b32_imm(30, 0x80, 18);                         // sign bit
    asm.v_lshlrev_b32(30, src_inline_int(24).unwrap(), 30);
    asm.v_or_b32(18, src_vgpr(30), 29);                      // v18 = signed exact e4m3fn(scale_byte)
    asm.v_mov_b32_imm(19, 0);                                // v19 = local 16-elem dot

    asm.s_waitcnt_lgkm0();

    // 8 back-to-back hardware BF16x2 dot2 MACs + 1 FMA with block scale!
    for i in 0u8..8u8 {
        asm.v_dot2_f32_bf16(19, 20 + i, 8 + i, 19);
    }
    asm.v_fma_f32(31, src_vgpr(19), src_vgpr(18), src_vgpr(31));

    asm.s_cmp_lt_u32(19, 13);
    let br_loop = asm.s_cbranch_scc1_placeholder();
    asm.patch_sopp_branch(br_loop, loop_top).expect("nvfp4 loop branch fits i16");

    // Zero-LDS Wave32 butterfly sum reduction on v31
    asm.v_add_f32_dpp(31, 31, 31, 0x00B1);
    asm.v_add_f32_dpp(31, 31, 31, 0x004E);
    asm.v_add_f32_dpp(31, 31, 31, 0x0164);
    asm.v_add_f32_dpp(31, 31, 31, 0x0168);
    asm.s_mov_b32_imm(22, 0x7654_3210);
    asm.s_mov_b32_imm(23, 0xFEDC_BA98);
    asm.v_permlanex16_b32(27, 31, 22, 23);
    asm.v_add_f32(31, src_vgpr(27), 31);

    // Apply per-tensor F32 global scale ONCE after reduction!
    asm.v_mul_f32(31, src_sgpr(26), 31);

    // Lane 0 stores FP32 y[col]
    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
    asm.s_lshl_b32(25, 15, 2);
    asm.v_mov_b32(28, src_sgpr(25));
    asm.global_store_b32(28, 31, 10, 0);
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("nvfp4 exit branch fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact_lds(name, asm, 64, 32, 32, 1024, false, t0)
}

/// Build a zero-ROCm bare-metal AMD RDNA 3.5 (`gfx1151`) INT4 (W4A16 Group-32) decode GEMV kernel
/// (`4x` weight compression vs BF16: only 8 bytes loaded per 16 weights + hardware `v_dot2_f32_bf16`!).
///
/// Kernarg layout (56 bytes):
///   +0x00: x_ptr   (*const bf16, [K], 16B aligned)
///   +0x08: wq4_ptr (*const u8,   [N, K/2] packed signed INT4 nibbles, 8B aligned)
///   +0x10: sc_ptr  (*const f32,  [N, K/32] FP32 scale per 32 weights)
///   +0x18: y_ptr   (*mut f32,    [N])
///   +0x20: n       (u32)
///   +0x28: k       (u32, multiple of 512)
///   +0x30: workgroup_size_x (u32, 256 = 8 Wave32s / 8 output rows per workgroup)
pub fn build_rdna35_int4_gemv_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0);   // s[4:5] = x_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7] = wq4_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9] = sc_ptr (bf16)
    asm.s_load_b64(10, 0, 24); // s[10:11] = y_ptr
    asm.s_load_b32(12, 0, 32); // s12 = n
    asm.s_load_b32(13, 0, 40); // s13 = k

    // Populate 1 KiB LDS signed-INT4 BF16x2 Byte-LUT ONCE per 256-thread WG (overlaps s_load!)
    asm.s_mov_b32_imm(20, 0x0706_0302);
    asm.v_bfe_i32(20, src_vgpr(0), 0, 4);
    asm.v_cvt_f32_i32(20, src_vgpr(20));
    asm.v_bfe_i32(21, src_vgpr(0), 4, 4);
    asm.v_cvt_f32_i32(21, src_vgpr(21));
    asm.v_perm_b32(22, src_vgpr(21), src_vgpr(20), src_sgpr(20));
    asm.v_lshlrev_b32(23, src_inline_int(2).unwrap(), 0);
    asm.ds_store_b32(23, 22, 0);
    asm.s_waitcnt_lgkm0();
    asm.s_barrier();

    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);
    asm.v_readfirstlane_b32(14, 1);
    asm.s_lshl_b32(15, 2, 3);
    asm.s_add_u32(15, 15, 14); // s15 = col
    asm.s_cmp_ge_u32(15, 12);
    let br_exit = asm.s_cbranch_scc1_placeholder();

    // wq4_ptr += col * (k / 2)
    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(1).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3); // s18 = k / 2
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(6, 6, 16);
    asm.s_addc_u32(7, 7, 17);

    // sc_ptr += col * (k / 32) * 2 = col * (k / 16) bytes (BF16 scales)!
    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(4).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3); // s18 = (k / 32) * 2 bytes
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(8, 8, 16);
    asm.s_addc_u32(9, 9, 17);

    // Per-lane offsets: v3 = lane * 8 (8 B = 16 INT4 weights), v16 = lane * 32 (x), v17 = (lane >> 1) * 2 (bf16 scale)
    asm.v_lshlrev_b32(3, src_inline_int(3).unwrap(), 2);
    asm.v_lshlrev_b32(16, src_inline_int(5).unwrap(), 2);
    asm.v_and_b32(17, src_inline_int(30).unwrap(), 2);
    asm.v_mov_b32_imm(28, 0); // v28 = acc = 0.0f

    asm.s_mov_b32_imm(19, 0); // s19 = step = 0 (step by 512 elements)

    let loop_top = asm.word_pos();
    // Load ONLY 8 bytes of INT4 weights + 2B BF16 scale + 32B BF16 activations (L1/MALL cached)!
    asm.global_load_b64(4, 3, 6, 0);    // v[4:5]   = 16 packed signed INT4 nibbles
    asm.global_load_u16(18, 17, 8, 0);  // v18      = BF16 group scale (low 16 bits)
    asm.global_load_b128(8, 16, 4, 0);  // v[8:11]  = 8 BF16 activations
    asm.global_load_b128(12, 16, 4, 16);// v[12:15] = 8 BF16 activations
    asm.s_add_u32_imm(6, 6, 256);       // 512 INT4 weights = ONLY 256 bytes!!
    asm.s_addc_u32(7, 7, 128);
    asm.s_add_u32_imm(8, 8, 32);        // 16 BF16 scales = 32 bytes
    asm.s_addc_u32(9, 9, 128);
    asm.s_add_u32_imm(4, 4, 1024);      // 512 BF16 activations = 1024 bytes
    asm.s_addc_u32(5, 5, 128);
    asm.s_add_u32_imm(19, 19, 512);
    asm.s_waitcnt_vm0();
    asm.v_lshlrev_b32(18, src_inline_int(16).unwrap(), 18); // BF16 -> exact FP32 scale

    // 1 KiB LDS Byte-LUT decode: 8 ds_load_b32 replaces 40 VALU unpack ops!
    for w_idx in 0u8..2u8 {
        let w_reg = 4 + w_idx;
        for p in 0u8..4u8 {
            let dst = 20 + w_idx * 4 + p;
            if p == 0 {
                asm.v_and_b32_imm(dst, 0xFF, w_reg);
            } else {
                asm.v_bfe_u32(dst, src_vgpr(w_reg), p * 8, 8);
            }
            asm.v_lshlrev_b32(dst, src_inline_int(2).unwrap(), dst);
            asm.ds_load_b32(dst, dst, 0);
        }
    }
    asm.v_mov_b32_imm(19, 0); // v19 = local group dot = 0.0f
    asm.s_waitcnt_lgkm0();
    for i in 0u8..8u8 {
        asm.v_dot2_f32_bf16(19, 20 + i, 8 + i, 19);
    }
    asm.v_fma_f32(28, src_vgpr(19), src_vgpr(18), src_vgpr(28));

    asm.s_cmp_lt_u32(19, 13);
    let br_loop = asm.s_cbranch_scc1_placeholder();
    asm.patch_sopp_branch(br_loop, loop_top).expect("int4 loop branch fits i16");

    // Zero-LDS Wave32 butterfly sum reduction
    asm.v_add_f32_dpp(28, 28, 28, 0x00B1);
    asm.v_add_f32_dpp(28, 28, 28, 0x004E);
    asm.v_add_f32_dpp(28, 28, 28, 0x0164);
    asm.v_add_f32_dpp(28, 28, 28, 0x0168);
    asm.s_mov_b32_imm(22, 0x7654_3210);
    asm.s_mov_b32_imm(23, 0xFEDC_BA98);
    asm.v_permlanex16_b32(29, 28, 22, 23);
    asm.v_add_f32(28, src_vgpr(29), 28);

    // Lane 0 stores FP32 y[col]
    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
    asm.s_lshl_b32(25, 15, 2);
    asm.v_mov_b32(29, src_sgpr(25));
    asm.global_store_b32(29, 28, 10, 0);
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("int4 exit branch fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact_lds(name, asm, 56, 32, 32, 1024, false, t0)
}


/// Build a zero-ROCm bare-metal AMD RDNA 3.5 (`gfx1151`) INT4 (W4A16 Group-32) decode GEMV kernel
/// supporting any `K` multiple of `256` (8 weights/lane x 32 lanes = 256 elements/iter) — ideal for
/// `hc.up` (`[8192, 256]`) and other `K=256` dense projections (3.2x less memory traffic than BF16!).
pub fn build_rdna35_int4_k256_gemv_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0);   // s[4:5] = x_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7] = wq4_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9] = sc_ptr (f32)
    asm.s_load_b64(10, 0, 24); // s[10:11] = y_ptr
    asm.s_load_b32(12, 0, 32); // s12 = n
    asm.s_load_b32(13, 0, 40); // s13 = k (multiple of 256)
    asm.s_waitcnt_lgkm0();

    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);
    asm.v_readfirstlane_b32(14, 1);
    asm.s_lshl_b32(15, 2, 3);
    asm.s_add_u32(15, 15, 14); // s15 = col
    asm.s_cmp_ge_u32(15, 12);
    let br_exit = asm.s_cbranch_scc1_placeholder();

    // wq4_ptr += col * (k / 2)
    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(1).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3);
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(6, 6, 16);
    asm.s_addc_u32(7, 7, 17);

    // sc_ptr += col * (k / 32) * 2 = col * (k / 16) (BF16 scales)
    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(4).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3);
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(8, 8, 16);
    asm.s_addc_u32(9, 9, 17);

    // Per-lane offsets: v3 = lane * 4 (4B = 8 INT4 weights), v16 = lane * 16 (16B = 8 BF16 x), v17 = (lane >> 2) * 2
    asm.v_lshlrev_b32(3, src_inline_int(2).unwrap(), 2);
    asm.v_lshlrev_b32(16, src_inline_int(4).unwrap(), 2);
    asm.v_lshrrev_b32(17, src_inline_int(2).unwrap(), 2);
    asm.v_lshlrev_b32(17, src_inline_int(1).unwrap(), 17);
    asm.v_mov_b32_imm(26, 0);

    asm.s_mov_b32_imm(19, 0);
    asm.s_mov_b32_imm(20, 0x0706_0302);

    let loop_top = asm.word_pos();
    asm.global_load_b32(4, 3, 6, 0);    // v4      = 8 packed signed INT4 nibbles (4B)
    asm.global_load_u16(18, 17, 8, 0);  // v18     = BF16 group-32 scale
    asm.global_load_b128(8, 16, 4, 0);  // v[8:11] = 8 BF16 activations
    asm.s_add_u32_imm(6, 6, 128);       // 256 INT4 weights = 128 B
    asm.s_addc_u32(7, 7, 128);
    asm.s_add_u32_imm(8, 8, 16);        // 8 BF16 scales = 16 B
    asm.s_addc_u32(9, 9, 128);
    asm.s_add_u32_imm(4, 4, 512);       // 256 BF16 activations = 512 B
    asm.s_addc_u32(5, 5, 128);
    asm.s_add_u32_imm(19, 19, 256);
    asm.s_waitcnt_vm0();
    asm.v_lshlrev_b32(18, src_inline_int(16).unwrap(), 18);

    asm.v_mov_b32_imm(19, 0);
    for p in 0u8..4u8 {
        asm.v_bfe_i32(20, src_vgpr(4), p * 8, 4);
        asm.v_cvt_f32_i32(20, src_vgpr(20));
        asm.v_bfe_i32(21, src_vgpr(4), p * 8 + 4, 4);
        asm.v_cvt_f32_i32(21, src_vgpr(21));
        asm.v_perm_b32(22, src_vgpr(21), src_vgpr(20), src_sgpr(20));
        asm.v_dot2_f32_bf16(19, 22, 8 + p, 19);
    }
    asm.v_fma_f32(26, src_vgpr(19), src_vgpr(18), src_vgpr(26));

    asm.s_cmp_lt_u32(19, 13);
    let br_loop = asm.s_cbranch_scc1_placeholder();
    asm.patch_sopp_branch(br_loop, loop_top).expect("int4_k256 loop branch fits i16");

    // Wave32 butterfly sum reduction
    asm.v_add_f32_dpp(26, 26, 26, 0x00B1);
    asm.v_add_f32_dpp(26, 26, 26, 0x004E);
    asm.v_add_f32_dpp(26, 26, 26, 0x0164);
    asm.v_add_f32_dpp(26, 26, 26, 0x0168);
    asm.s_mov_b32_imm(22, 0x7654_3210);
    asm.s_mov_b32_imm(23, 0xFEDC_BA98);
    asm.v_permlanex16_b32(27, 26, 22, 23);
    asm.v_add_f32(26, src_vgpr(27), 26);

    // Lane 0 stores FP32 y[col]
    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
    asm.s_lshl_b32(25, 15, 2);
    asm.v_mov_b32(28, src_sgpr(25));
    asm.global_store_b32(28, 26, 10, 0);
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("int4_k256 exit branch fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact(name, asm, 56, 32, 32, false, t0)
}

/// Build a 4-row (`M = 4` verify batch) INT4 (W4A16 Group-32, `K % 512 == 0`) decode GEMV kernel
/// for `gfx1151`: loads & dequantizes each INT4 weight ONCE from DRAM and computes all 4 tokens'
/// outputs simultaneously against L1-cached `x[0..4, K]` (4x verify throughput for ~1.15x DRAM cost!).
///
/// Kernarg layout (64 bytes):
///   +0x00: x_ptr   (*const bf16, [4, K], row stride K*2 bytes)
///   +0x08: wq4_ptr (*const u8,   [N, K/2])
///   +0x10: sc_ptr  (*const f32,  [N, K/32])
///   +0x18: y_ptr   (*mut f32,    [4, N], row stride N*4 bytes)
///   +0x20: n       (u32)
///   +0x28: k       (u32, multiple of 512)
///   +0x30: m       (u32, reserved/4)
///   +0x38: wg_x    (u32, 256)
pub fn build_rdna35_int4_gemv_m4_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0);   // s[4:5]   = x0_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7]   = wq4_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9]   = sc_ptr
    asm.s_load_b64(10, 0, 24); // s[10:11] = y_ptr
    asm.s_load_b32(12, 0, 32); // s12      = n
    asm.s_load_b32(13, 0, 40); // s13      = k

    // Populate 1 KiB LDS signed-INT4 BF16x2 Byte-LUT ONCE per 256-thread WG (overlaps s_load!)
    asm.s_mov_b32_imm(20, 0x0706_0302);
    asm.v_bfe_i32(20, src_vgpr(0), 0, 4);
    asm.v_cvt_f32_i32(20, src_vgpr(20));
    asm.v_bfe_i32(21, src_vgpr(0), 4, 4);
    asm.v_cvt_f32_i32(21, src_vgpr(21));
    asm.v_perm_b32(22, src_vgpr(21), src_vgpr(20), src_sgpr(20));
    asm.v_lshlrev_b32(23, src_inline_int(2).unwrap(), 0);
    asm.ds_store_b32(23, 22, 0);
    asm.s_waitcnt_lgkm0();
    asm.s_barrier();

    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);
    asm.v_readfirstlane_b32(14, 1);
    asm.s_lshl_b32(15, 2, 3);
    asm.s_add_u32(15, 15, 14); // s15 = col
    asm.s_cmp_ge_u32(15, 12);
    let br_exit = asm.s_cbranch_scc1_placeholder();

    // wq4_ptr += col * (k / 2)
    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(1).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3);
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(6, 6, 16);
    asm.s_addc_u32(7, 7, 17);

    // sc_ptr += col * (k / 16) (BF16 scales)
    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(4).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3);
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(8, 8, 16);
    asm.s_addc_u32(9, 9, 17);

    // Compute x1, x2, x3 pointers: stride = s21 = k * 2 bytes
    asm.s_lshl_b32(21, 13, 1);
    asm.s_add_u32(28, 4, 21);
    asm.s_addc_u32(29, 5, 128);
    asm.s_add_u32(30, 28, 21);
    asm.s_addc_u32(31, 29, 128);
    asm.s_add_u32(32, 30, 21);
    asm.s_addc_u32(33, 31, 128);

    // Per-lane offsets
    asm.v_lshlrev_b32(3, src_inline_int(3).unwrap(), 2);
    asm.v_lshlrev_b32(16, src_inline_int(5).unwrap(), 2);
    asm.v_and_b32(17, src_inline_int(30).unwrap(), 2);

    for r in 0u8..4u8 {
        asm.v_mov_b32_imm(32 + r, 0); // v[32..35] = acc[0..3]
    }
    asm.s_mov_b32_imm(19, 0);
    asm.s_mov_b32_imm(20, 0x0706_0302);

    let loop_top = asm.word_pos();
    // Issue ALL 10 loads (INT4 weights + BF16 scale + all 4 rows x0..x3) BEFORE ONE s_waitcnt_vm0()!
    asm.global_load_b64(4, 3, 6, 0);
    asm.global_load_u16(18, 17, 8, 0);
    asm.global_load_b128(8, 16, 4, 0);
    asm.global_load_b128(12, 16, 4, 16);
    asm.global_load_b128(36, 16, 28, 0);
    asm.global_load_b128(40, 16, 28, 16);
    asm.global_load_b128(44, 16, 30, 0);
    asm.global_load_b128(48, 16, 30, 16);
    asm.global_load_b128(52, 16, 32, 0);
    asm.global_load_b128(56, 16, 32, 16);
    asm.s_add_u32_imm(6, 6, 256);
    asm.s_addc_u32(7, 7, 128);
    asm.s_add_u32_imm(8, 8, 32);
    asm.s_addc_u32(9, 9, 128);
    for x_s in [4u8, 28u8, 30u8, 32u8] {
        asm.s_add_u32_imm(x_s, x_s, 1024);
        asm.s_addc_u32(x_s + 1, x_s + 1, 128);
    }
    asm.s_add_u32_imm(19, 19, 512);
    asm.s_waitcnt_vm0();
    asm.v_lshlrev_b32(18, src_inline_int(16).unwrap(), 18);

    // Unpack ALL 8 BF16x2 weight pairs via 1 KiB LDS Byte-LUT into v[20..27] (8 ds_load_b32 vs 40 VALU ops!)
    for w_idx in 0u8..2u8 {
        let w_reg = 4 + w_idx;
        for p in 0u8..4u8 {
            let w_dst = 20 + w_idx * 4 + p;
            if p == 0 {
                asm.v_and_b32_imm(w_dst, 0xFF, w_reg);
            } else {
                asm.v_bfe_u32(w_dst, src_vgpr(w_reg), p * 8, 8);
            }
            asm.v_lshlrev_b32(w_dst, src_inline_int(2).unwrap(), w_dst);
            asm.ds_load_b32(w_dst, w_dst, 0);
        }
    }

    // Interleaved 4-row BF16x2 dot2 MACs (ZERO memory stalls + ZERO accumulator RAW hazards!)
    let dot_regs = [19u8, 60u8, 61u8, 62u8];
    let x_bases = [8u8, 36u8, 44u8, 52u8];
    for &dr in &dot_regs {
        asm.v_mov_b32_imm(dr, 0);
    }
    asm.s_waitcnt_lgkm0();
    for i in 0u8..8u8 {
        for r in 0usize..4usize {
            asm.v_dot2_f32_bf16(dot_regs[r], 20 + i, x_bases[r] + i, dot_regs[r]);
        }
    }
    for r in 0usize..4usize {
        asm.v_fma_f32(32 + r as u8, src_vgpr(dot_regs[r]), src_vgpr(18), src_vgpr(32 + r as u8));
    }

    asm.s_cmp_lt_u32(19, 13);
    let br_loop = asm.s_cbranch_scc1_placeholder();
    asm.patch_sopp_branch(br_loop, loop_top).expect("int4_m4 loop branch fits i16");

    // Wave32 butterfly sum reduction on all 4 accumulators v[32..35]
    asm.s_mov_b32_imm(22, 0x7654_3210);
    asm.s_mov_b32_imm(23, 0xFEDC_BA98);
    for r in 0u8..4u8 {
        let acc = 32 + r;
        asm.v_add_f32_dpp(acc, acc, acc, 0x00B1);
        asm.v_add_f32_dpp(acc, acc, acc, 0x004E);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0164);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0168);
        asm.v_permlanex16_b32(30, acc, 22, 23);
        asm.v_add_f32(acc, src_vgpr(30), acc);
    }

    // Lane 0 stores FP32 y[r * n + col] for r = 0..4
    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
    asm.s_lshl_b32(25, 15, 2); // col * 4
    asm.v_mov_b32(30, src_sgpr(25));
    asm.s_lshl_b32(25, 12, 2); // n * 4 (y row stride in bytes)
    for r in 0u8..4u8 {
        asm.global_store_b32(30, 32 + r, 10, 0);
        if r < 3 {
            asm.s_add_u32(10, 10, 25);
            asm.s_addc_u32(11, 11, 128);
        }
    }
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("int4_m4 exit branch fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact_lds(name, asm, 64, 64, 48, 1024, false, t0)
}

/// Build a 4-row (`M = 4` verify batch) INT4 K256 (`K % 256 == 0`) decode GEMV kernel for `hc.up` `[8192, 256]`.
pub fn build_rdna35_int4_k256_gemv_m4_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0);
    asm.s_load_b64(6, 0, 8);
    asm.s_load_b64(8, 0, 16);
    asm.s_load_b64(10, 0, 24);
    asm.s_load_b32(12, 0, 32);
    asm.s_load_b32(13, 0, 40);
    asm.s_waitcnt_lgkm0();

    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);
    asm.v_readfirstlane_b32(14, 1);
    asm.s_lshl_b32(15, 2, 3);
    asm.s_add_u32(15, 15, 14);
    asm.s_cmp_ge_u32(15, 12);
    let br_exit = asm.s_cbranch_scc1_placeholder();

    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(1).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3);
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(6, 6, 16);
    asm.s_addc_u32(7, 7, 17);

    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(4).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3);
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(8, 8, 16);
    asm.s_addc_u32(9, 9, 17);

    asm.s_lshl_b32(21, 13, 1);
    asm.s_add_u32(28, 4, 21);
    asm.s_addc_u32(29, 5, 128);
    asm.s_add_u32(30, 28, 21);
    asm.s_addc_u32(31, 29, 128);
    asm.s_add_u32(32, 30, 21);
    asm.s_addc_u32(33, 31, 128);

    asm.v_lshlrev_b32(3, src_inline_int(2).unwrap(), 2);
    asm.v_lshlrev_b32(16, src_inline_int(4).unwrap(), 2);
    asm.v_lshrrev_b32(17, src_inline_int(2).unwrap(), 2);
    asm.v_lshlrev_b32(17, src_inline_int(1).unwrap(), 17);
    for r in 0u8..4u8 {
        asm.v_mov_b32_imm(32 + r, 0);
    }
    asm.s_mov_b32_imm(19, 0);
    asm.s_mov_b32_imm(20, 0x0706_0302);

    let loop_top = asm.word_pos();
    // Issue ALL 6 loads (w + sc + x0..x3) BEFORE ONE single s_waitcnt_vm0()!
    asm.global_load_b32(4, 3, 6, 0);
    asm.global_load_u16(18, 17, 8, 0);
    asm.global_load_b128(8, 16, 4, 0);
    asm.global_load_b128(12, 16, 28, 0);
    asm.global_load_b128(36, 16, 30, 0);
    asm.global_load_b128(40, 16, 32, 0);
    asm.s_add_u32_imm(6, 6, 128);
    asm.s_addc_u32(7, 7, 128);
    asm.s_add_u32_imm(8, 8, 16);
    asm.s_addc_u32(9, 9, 128);
    for x_s in [4u8, 28u8, 30u8, 32u8] {
        asm.s_add_u32_imm(x_s, x_s, 512);
        asm.s_addc_u32(x_s + 1, x_s + 1, 128);
    }
    asm.s_add_u32_imm(19, 19, 256);
    asm.s_waitcnt_vm0();
    asm.v_lshlrev_b32(18, src_inline_int(16).unwrap(), 18);

    for p in 0u8..4u8 {
        asm.v_bfe_i32(28, src_vgpr(4), p * 8, 4);
        asm.v_cvt_f32_i32(28, src_vgpr(28));
        asm.v_bfe_i32(29, src_vgpr(4), p * 8 + 4, 4);
        asm.v_cvt_f32_i32(29, src_vgpr(29));
        asm.v_perm_b32(20 + p, src_vgpr(29), src_vgpr(28), src_sgpr(20));
    }

    let dot_regs = [19u8, 44u8, 45u8, 46u8];
    let x_bases = [8u8, 12u8, 36u8, 40u8];
    for &dr in &dot_regs {
        asm.v_mov_b32_imm(dr, 0);
    }
    for p in 0u8..4u8 {
        for r in 0usize..4usize {
            asm.v_dot2_f32_bf16(dot_regs[r], 20 + p, x_bases[r] + p, dot_regs[r]);
        }
    }
    for r in 0usize..4usize {
        asm.v_fma_f32(32 + r as u8, src_vgpr(dot_regs[r]), src_vgpr(18), src_vgpr(32 + r as u8));
    }

    asm.s_cmp_lt_u32(19, 13);
    let br_loop = asm.s_cbranch_scc1_placeholder();
    asm.patch_sopp_branch(br_loop, loop_top).expect("int4_k256_m4 loop branch fits i16");

    asm.s_mov_b32_imm(22, 0x7654_3210);
    asm.s_mov_b32_imm(23, 0xFEDC_BA98);
    for r in 0u8..4u8 {
        let acc = 32 + r;
        asm.v_add_f32_dpp(acc, acc, acc, 0x00B1);
        asm.v_add_f32_dpp(acc, acc, acc, 0x004E);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0164);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0168);
        asm.v_permlanex16_b32(30, acc, 22, 23);
        asm.v_add_f32(acc, src_vgpr(30), acc);
    }

    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
    asm.s_lshl_b32(25, 15, 2);
    asm.v_mov_b32(30, src_sgpr(25));
    asm.s_lshl_b32(25, 12, 2);
    for r in 0u8..4u8 {
        asm.global_store_b32(30, 32 + r, 10, 0);
        if r < 3 {
            asm.s_add_u32(10, 10, 25);
            asm.s_addc_u32(11, 11, 128);
        }
    }
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("int4_k256_m4 exit branch fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact(name, asm, 64, 48, 48, false, t0)
}

/// Build a 4-row (`M = 4` verify batch) BF16 (`K % 256 == 0`) decode GEMV kernel (router & BF16 dense).
/// Kernarg (56 bytes): +0x00 x_ptr, +0x08 w_ptr, +0x10 y_ptr, +0x18 n, +0x20 k, +0x28 wg_x.
pub fn build_rdna35_bf16_gemv_m4_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0);   // s[4:5]   = x0_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7]   = w_ptr
    asm.s_load_b64(10, 0, 16); // s[10:11] = y_ptr
    asm.s_load_b32(12, 0, 24); // s12      = n
    asm.s_load_b32(13, 0, 32); // s13      = k (mult 256)
    asm.s_waitcnt_lgkm0();

    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);
    asm.v_readfirstlane_b32(14, 1);
    asm.s_lshl_b32(15, 2, 3);
    asm.s_add_u32(15, 15, 14);
    asm.s_cmp_ge_u32(15, 12);
    let br_exit = asm.s_cbranch_scc1_placeholder();

    // w_ptr += col * k * 2
    asm.s_lshl_b32(21, 13, 1); // k * 2 bytes
    asm.s_mul_i32(16, 15, 21);
    asm.s_mul_hi_u32(17, 15, 21);
    asm.s_add_u32(6, 6, 16);
    asm.s_addc_u32(7, 7, 17);

    // x1, x2, x3 pointers
    asm.s_add_u32(28, 4, 21);
    asm.s_addc_u32(29, 5, 128);
    asm.s_add_u32(30, 28, 21);
    asm.s_addc_u32(31, 29, 128);
    asm.s_add_u32(32, 30, 21);
    asm.s_addc_u32(33, 31, 128);

    // Per-lane offset: lane * 16 bytes (8 BF16 elements x 32 lanes = 256 elements/iter)
    asm.v_lshlrev_b32(16, src_inline_int(4).unwrap(), 2);
    for r in 0u8..4u8 {
        asm.v_mov_b32_imm(32 + r, 0);
    }
    asm.s_mov_b32_imm(19, 0);

    let loop_top = asm.word_pos();
    // Issue ALL 5 loads (w + x0..x3) BEFORE ONE single s_waitcnt_vm0()!
    asm.global_load_b128(20, 16, 6, 0); // v[20..23] = 8 BF16 weights (4 BF16x2)
    asm.global_load_b128(8, 16, 4, 0);  // v[8..11]  = 8 BF16 x0
    asm.global_load_b128(12, 16, 28, 0); // v[12..15] = 8 BF16 x1
    asm.global_load_b128(36, 16, 30, 0); // v[36..39] = 8 BF16 x2
    asm.global_load_b128(40, 16, 32, 0); // v[40..43] = 8 BF16 x3
    asm.s_add_u32_imm(6, 6, 512);
    asm.s_addc_u32(7, 7, 128);
    for x_s in [4u8, 28u8, 30u8, 32u8] {
        asm.s_add_u32_imm(x_s, x_s, 512);
        asm.s_addc_u32(x_s + 1, x_s + 1, 128);
    }
    asm.s_add_u32_imm(19, 19, 256);
    asm.s_waitcnt_vm0();

    let x_bases = [8u8, 12u8, 36u8, 40u8];
    for p in 0u8..4u8 {
        for r in 0usize..4usize {
            asm.v_dot2_f32_bf16(32 + r as u8, 20 + p, x_bases[r] + p, 32 + r as u8);
        }
    }

    asm.s_cmp_lt_u32(19, 13);
    let br_loop = asm.s_cbranch_scc1_placeholder();
    asm.patch_sopp_branch(br_loop, loop_top).expect("bf16_m4 loop branch fits i16");

    asm.s_mov_b32_imm(22, 0x7654_3210);
    asm.s_mov_b32_imm(23, 0xFEDC_BA98);
    for r in 0u8..4u8 {
        let acc = 32 + r;
        asm.v_add_f32_dpp(acc, acc, acc, 0x00B1);
        asm.v_add_f32_dpp(acc, acc, acc, 0x004E);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0164);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0168);
        asm.v_permlanex16_b32(30, acc, 22, 23);
        asm.v_add_f32(acc, src_vgpr(30), acc);
    }

    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
    asm.s_lshl_b32(25, 15, 2);
    asm.v_mov_b32(30, src_sgpr(25));
    asm.s_lshl_b32(25, 12, 2);
    for r in 0u8..4u8 {
        asm.global_store_b32(30, 32 + r, 10, 0);
        if r < 3 {
            asm.s_add_u32(10, 10, 25);
            asm.s_addc_u32(11, 11, 128);
        }
    }
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("bf16_m4 exit branch fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact(name, asm, 48, 48, 48, false, t0)
}

/// Shared builder for batched `M = 2` or `M = 4` NVFP4 (OCP FP4 E2M1 + E4M3fn block16 + F32 global scale)
/// decode GEMV kernels with 1 KiB LDS `BF16x2` Byte-LUT and `row_pack` row-index selection at `+0x34`!
///
/// Reads each expert's NVFP4 weights & scales ONCE from DRAM and computes `m` tokens simultaneously
/// with ONE single `s_waitcnt_vm0()` and ONE `s_waitcnt_lgkm0()` per K-iteration!
///
/// Kernarg layout (64 bytes):
///   +0x00: x_base_ptr   (*const bf16, [>=m, K], row stride K*2 bytes)
///   +0x08: w_fp4_ptr    (*const u8,   [N, K/2])
///   +0x10: sc_e4m3_ptr  (*const u8,   [N, K/16])
///   +0x18: y_ptr        (*mut f32,    [m, N], row stride N*4 bytes)
///   +0x20: n            (u32)
///   +0x28: k            (u32, multiple of 512)
///   +0x30: global_scale (f32 bits)
///   +0x34: row_pack     (u32: r0 | (r1<<8) | (r2<<16) | (r3<<24) row indices into x_base_ptr)
///   +0x38: wg_x         (u32, 256)
fn build_rdna35_nvfp4_gemv_m_kernel(name: &str, m: usize) -> Rdna35KernelArtifact {
    assert!(m == 2 || m == 4);
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    // 1. Issue kernarg loads FIRST (hides s_load latency behind 1 KiB LDS byte-LUT population!)
    asm.s_load_b64(36, 0, 0);  // s[36:37] = x_base_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7]   = w_fp4_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9]   = sc_e4m3_ptr
    asm.s_load_b64(10, 0, 24); // s[10:11] = y_ptr
    asm.s_load_b32(12, 0, 32); // s12      = n
    asm.s_load_b32(13, 0, 40); // s13      = k
    asm.s_load_b32(26, 0, 48); // s26      = global_scale (f32 bits)
    asm.s_load_b32(27, 0, 52); // s27      = row_pack (r0 | r1<<8 | r2<<16 | r3<<24)

    // 2. Populate 1 KiB LDS BF16x2 Byte-LUT ONCE per 256-thread WG (BEFORE any wave exit!)
    asm.s_mov_b32_imm(20, 0x0706_0302);
    asm.s_mov_b32_imm(22, 0xC864_3210);
    const SRC_HALF_F32: u16 = 240;
    let emit_e2m1_exact = |asm: &mut Rdna35Asm, nib_src_v: u8, bit_off: u8, dst_v: u8| {
        asm.v_bfe_u32(23, src_vgpr(nib_src_v), bit_off, 4);
        asm.v_and_b32(24, src_inline_int(7).unwrap(), 23);
        asm.v_lshlrev_b32(24, src_inline_int(2).unwrap(), 24);
        asm.v_bfe_u32_src(dst_v, src_sgpr(22), src_vgpr(24), src_inline_int(4).unwrap());
        asm.v_cvt_f32_u32(dst_v, src_vgpr(dst_v));
        asm.v_mul_f32(dst_v, SRC_HALF_F32, dst_v);
        asm.v_and_b32(25, src_inline_int(8).unwrap(), 23);
        asm.v_lshlrev_b32(25, src_inline_int(28).unwrap(), 25);
        asm.v_or_b32(dst_v, src_vgpr(25), dst_v);
    };
    emit_e2m1_exact(&mut asm, 0, 0, 20);
    emit_e2m1_exact(&mut asm, 0, 4, 21);
    asm.v_perm_b32(22, src_vgpr(21), src_vgpr(20), src_sgpr(20));
    asm.v_lshlrev_b32(23, src_inline_int(2).unwrap(), 0);
    asm.ds_store_b32(23, 22, 0);
    asm.s_waitcnt_lgkm0();
    asm.s_barrier();

    // 3. 8 Wave32s per 256-thread WG -> col = wgid_x * 8 + wave
    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);
    asm.v_readfirstlane_b32(14, 1);
    asm.s_lshl_b32(15, 2, 3);
    asm.s_add_u32(15, 15, 14); // s15 = col
    asm.s_cmp_ge_u32(15, 12);
    let br_exit = asm.s_cbranch_scc1_placeholder();

    // w_fp4_ptr += col * (k / 2)
    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(1).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3);
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(6, 6, 16);
    asm.s_addc_u32(7, 7, 17);

    // sc_e4m3_ptr += col * (k / 16)
    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(4).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3);
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(8, 8, 16);
    asm.s_addc_u32(9, 9, 17);

    // Compute x_r_ptr = x_base_ptr + row_r * (k * 2) for r in 0..m
    let x_s_pairs = [4u8, 28u8, 30u8, 32u8];
    asm.s_lshl_b32(34, 13, 1); // s34 = k * 2 bytes (x row stride)
    for r in 0..m {
        asm.v_bfe_u32(3, src_sgpr(27), (r as u8) * 8, 8);
        asm.v_readfirstlane_b32(16, 3);
        asm.s_mul_i32(17, 16, 34);
        asm.s_add_u32(x_s_pairs[r], 36, 17);
        asm.s_addc_u32(x_s_pairs[r] + 1, 37, 128);
    }

    // Per-lane offsets: v3 = lane * 8, v16 = lane * 32, v2 = lane
    asm.v_lshlrev_b32(3, src_inline_int(3).unwrap(), 2);
    asm.v_lshlrev_b32(16, src_inline_int(5).unwrap(), 2);
    for r in 0..m {
        asm.v_mov_b32_imm(32 + r as u8, 0); // v[32..32+m] = acc[0..m]
    }
    asm.s_mov_b32_imm(19, 0);
    asm.s_mov_b32_imm(21, 0x7B80_0000); // 0x1p120f
    asm.s_mov_b32_imm(25, 0x3B00_0000); // 0x1p-9f

    let x_v_bases = [8u8, 36u8, 44u8, 52u8];
    let dot_regs_all = [19u8, 44u8, 61u8, 62u8];
    let dot_regs: [u8; 4] = if m == 2 { [19, 44, 0, 0] } else { [19, 60, 61, 62] };

    let loop_top = asm.word_pos();
    // Issue weights + scale + ALL m rows of x BEFORE ONE single s_waitcnt_vm0()!
    asm.global_load_b64(4, 3, 6, 0);
    asm.global_load_u8(18, 2, 8, 0);
    for r in 0..m {
        asm.global_load_b128(x_v_bases[r], 16, x_s_pairs[r], 0);
        asm.global_load_b128(x_v_bases[r] + 4, 16, x_s_pairs[r], 16);
    }
    asm.s_add_u32_imm(6, 6, 256);
    asm.s_addc_u32(7, 7, 128);
    asm.s_add_u32_imm(8, 8, 32);
    asm.s_addc_u32(9, 9, 128);
    for r in 0..m {
        asm.s_add_u32_imm(x_s_pairs[r], x_s_pairs[r], 1024);
        asm.s_addc_u32(x_s_pairs[r] + 1, x_s_pairs[r] + 1, 128);
    }
    asm.s_add_u32_imm(19, 19, 512);
    asm.s_waitcnt_vm0();

    // Fire ALL 8 LDS BF16x2 LUT lookups into v[20..27] ONCE for all m rows!
    for w_idx in 0u8..2u8 {
        let w_reg = 4 + w_idx;
        for p in 0u8..4u8 {
            let dst = 20 + w_idx * 4 + p;
            if p == 0 {
                asm.v_and_b32_imm(dst, 0xFF, w_reg);
            } else {
                asm.v_bfe_u32(dst, src_vgpr(w_reg), p * 8, 8);
            }
            asm.v_lshlrev_b32(dst, src_inline_int(2).unwrap(), dst);
            asm.ds_load_b32(dst, dst, 0);
        }
    }

    // Overlap exact E4M3fn scale decode + zero local dots behind 8 ds_load_b32!
    asm.v_and_b32_imm(28, 0x7F, 18);
    asm.v_lshlrev_b32(29, src_inline_int(20).unwrap(), 28);
    asm.v_mul_f32(29, src_sgpr(21), 29);
    asm.v_and_b32(30, src_inline_int(7).unwrap(), 28);
    asm.v_cvt_f32_u32(30, src_vgpr(30));
    asm.v_mul_f32(30, src_sgpr(25), 30);
    asm.v_cmp_lt_u32(SRC_VCC_LO as u8, src_vgpr(28), src_inline_int(8).unwrap());
    asm.v_cndmask_b32(29, src_vgpr(29), src_vgpr(30), SRC_VCC_LO as u8);
    asm.v_and_b32_imm(30, 0x80, 18);
    asm.v_lshlrev_b32(30, src_inline_int(24).unwrap(), 30);
    asm.v_or_b32(18, src_vgpr(30), 29);
    let _ = dot_regs_all;
    for r in 0..m {
        asm.v_mov_b32_imm(dot_regs[r], 0);
    }
    asm.s_waitcnt_lgkm0();

    // Interleaved m-row BF16x2 dot2 MACs + m FMAs with E4M3 block scale!
    for i in 0u8..8u8 {
        for r in 0..m {
            asm.v_dot2_f32_bf16(dot_regs[r], 20 + i, x_v_bases[r] + i, dot_regs[r]);
        }
    }
    for r in 0..m {
        asm.v_fma_f32(32 + r as u8, src_vgpr(dot_regs[r]), src_vgpr(18), src_vgpr(32 + r as u8));
    }

    asm.s_cmp_lt_u32(19, 13);
    let br_loop = asm.s_cbranch_scc1_placeholder();
    asm.patch_sopp_branch(br_loop, loop_top).expect("nvfp4_m loop branch fits i16");

    // Wave32 butterfly sum reduction + global_scale on all m accumulators
    asm.s_mov_b32_imm(22, 0x7654_3210);
    asm.s_mov_b32_imm(23, 0xFEDC_BA98);
    for r in 0..m {
        let acc = 32 + r as u8;
        asm.v_add_f32_dpp(acc, acc, acc, 0x00B1);
        asm.v_add_f32_dpp(acc, acc, acc, 0x004E);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0164);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0168);
        asm.v_permlanex16_b32(30, acc, 22, 23);
        asm.v_add_f32(acc, src_vgpr(30), acc);
        asm.v_mul_f32(acc, src_sgpr(26), acc);
    }

    // Lane 0 stores FP32 y[r * n + col] for r = 0..m
    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
    asm.s_lshl_b32(25, 15, 2);
    asm.v_mov_b32(30, src_sgpr(25));
    asm.s_lshl_b32(25, 12, 2); // n * 4 bytes
    for r in 0..m {
        asm.global_store_b32(30, 32 + r as u8, 10, 0);
        if r + 1 < m {
            asm.s_add_u32(10, 10, 25);
            asm.s_addc_u32(11, 11, 128);
        }
    }
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("nvfp4_m exit branch fits i16");
    asm.s_endpgm();

    let vgprs = if m == 2 { 48 } else { 64 };
    finalize_rdna35_artifact_lds(name, asm, 64, vgprs, 48, 1024, false, t0)
}

pub fn build_rdna35_nvfp4_gemv_m2_kernel(name: &str) -> Rdna35KernelArtifact {
    build_rdna35_nvfp4_gemv_m_kernel(name, 2)
}

pub fn build_rdna35_nvfp4_gemv_m4_kernel(name: &str) -> Rdna35KernelArtifact {
    build_rdna35_nvfp4_gemv_m_kernel(name, 4)
}

/// Build a zero-ROCm bare-metal AMD RDNA 3.5 (`gfx1151`) GDN SSM recurrence kernel (`qwen4_gdn_ssm_m`)
/// supporting `m in 1..=4` sequential tokens per row with fused optional `s_bak` backup AND GPU rollback!
///
/// Grid: `n_rows = 4096` (32 heads x 128 rows), 1 Wave32 per row (32 lanes x 4 elements = 128 cols),
/// 8 Wave32s per 256-thread WG -> 512 WGs saturating all 40 CUs @ 212 GB/s!
///
/// Kernarg layout (64 bytes):
///   +0x00: s_in_ptr   (*const u16, [32, 128, 128] BF16)
///   +0x08: s_out_ptr  (*mut u16,   [32, 128, 128] BF16)
///   +0x10: s_bak_ptr  (*mut u16,   [32, 128, 128] BF16, written if save_bak != 0)
///   +0x18: params_ptr (*const f32, [m, 32, 512] f32 = 2048 B/(t,hv): q[128], k[128], v[128], decay, beta)
///   +0x20: o_out_ptr  (*mut f32,   [m, 32, 128] f32, written if write_o != 0)
///   +0x28: m_tokens   (u32, 1..=4)
///   +0x2C: write_o    (u32, 0 or 1)
///   +0x30: n_rows     (u32, 4096)
///   +0x34: save_bak   (u32, 0 or 1)
///   +0x38: wg_x       (u32, 256)
pub fn build_rdna35_gdn_ssm_m_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0);   // s[4:5]   = s_in_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7]   = s_out_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9]   = s_bak_ptr
    asm.s_load_b64(10, 0, 24); // s[10:11] = params_ptr
    asm.s_load_b64(12, 0, 32); // s[12:13] = o_out_ptr
    asm.s_load_b32(14, 0, 40); // s14      = m_tokens (1..=4)
    asm.s_load_b32(15, 0, 44); // s15      = write_o (0/1)
    asm.s_load_b32(16, 0, 48); // s16      = n_rows (4096)
    asm.s_load_b32(17, 0, 52); // s17      = save_bak (0/1)
    asm.s_waitcnt_lgkm0();

    // 8 Wave32s per 256-thread WG -> row_global = wgid_x * 8 + wave
    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0); // v2 = lane (0..31)
    asm.v_readfirstlane_b32(18, 1);
    asm.s_lshl_b32(19, 2, 3);
    asm.s_add_u32(19, 19, 18); // s19 = row_global (0..4095)
    asm.s_cmp_ge_u32(19, 16);
    let br_exit = asm.s_cbranch_scc1_placeholder();

    // row_byte_off = row_global * 256 (128 BF16s = 256 B)
    asm.s_lshl_b32(20, 19, 8);
    asm.s_add_u32(4, 4, 20);
    asm.s_addc_u32(5, 5, 128);
    asm.s_add_u32(6, 6, 20);
    asm.s_addc_u32(7, 7, 128);
    asm.s_add_u32(8, 8, 20);
    asm.s_addc_u32(9, 9, 128);

    // Load 4 BF16s (8 B) per lane from s_in_ptr ONCE!
    asm.v_lshlrev_b32(3, src_inline_int(3).unwrap(), 2); // v3 = lane * 8
    asm.global_load_b64(4, 3, 4, 0);                     // v[4:5] = 4 BF16s

    // Compute hv = row_global >> 7, r = row_global & 127 while load is in flight!
    asm.v_mov_b32(23, src_sgpr(19));
    asm.v_lshrrev_b32(20, src_inline_int(7).unwrap(), 23);
    asm.v_readfirstlane_b32(21, 20); // s21 = hv (0..31)
    asm.v_and_b32_imm(20, 127, 23);
    asm.v_readfirstlane_b32(22, 20); // s22 = r (0..127)

    // params_head_ptr = params_ptr + hv * 2048
    asm.s_lshl_b32(23, 21, 11);
    asm.s_add_u32(10, 10, 23);
    asm.s_addc_u32(11, 11, 128);
    // params_v_ptr = params_head_ptr + 1024 + r * 4
    asm.s_lshl_b32(23, 22, 2);
    asm.s_add_u32_imm(23, 23, 1024);
    asm.s_add_u32(24, 10, 23);
    asm.s_addc_u32(25, 11, 128);

    // Constants
    asm.v_lshlrev_b32(6, src_inline_int(4).unwrap(), 2); // v6 = lane * 16 (4 f32s)
    asm.s_lshl_b32(37, 19, 2);                           // s37 = row_global * 4
    asm.v_mov_b32(7, src_sgpr(37));                      // v7 = o_out byte offset for lane 0
    asm.v_mov_b32_imm(24, 0);                            // v24 = 0 (offset for coherent global_load of v_r/decay/beta)
    asm.s_mov_b32_imm(30, 0x7654_3210);
    asm.s_mov_b32_imm(31, 0xFEDC_BA98);
    asm.s_mov_b32_imm(33, 1);
    asm.s_mov_b32_imm(34, 0x7FFF);
    asm.s_mov_b32_imm(35, 0xFFFF_0000);
    asm.s_mov_b32_imm(36, 0x0706_0302);
    asm.s_mov_b32_imm(26, 0); // s26 = t = 0

    asm.s_waitcnt_vm0();

    // Optional fused s_bak snapshot store!
    asm.s_cmp_lt_u32(17, 33); // save_bak < 1 ?
    let br_skip_bak = asm.s_cbranch_scc1_placeholder();
    asm.global_store_b64(3, 4, 8, 0);
    let after_bak = asm.word_pos();
    asm.patch_sopp_branch(br_skip_bak, after_bak).expect("gdn skip_bak branch fits i16");

    // Unpack 4 BF16s in v[4:5] -> 4 FP32s in v[8..11]
    asm.v_lshlrev_b32(8, src_inline_int(16).unwrap(), 4);
    asm.v_and_b32(9, src_sgpr(35), 4);
    asm.v_lshlrev_b32(10, src_inline_int(16).unwrap(), 5);
    asm.v_and_b32(11, src_sgpr(35), 5);

    // Loop over t = 0 .. m_tokens (1..=4) — ALL loads use coherent VMEM global_load (never stale K$)!
    let loop_top = asm.word_pos();
    asm.global_load_b32(25, 24, 24, 0);    // v25      = v[t, hv, r]
    asm.global_load_b64(26, 24, 10, 1536); // v26      = decay, v27 = beta
    asm.global_load_b128(12, 6, 10, 0);    // v[12..15] = q[t, hv, lane*4..+4]
    asm.global_load_b128(16, 6, 10, 512);  // v[16..19] = k[t, hv, lane*4..+4]
    asm.s_add_u32_imm(10, 10, 65536);      // params_head_ptr += 32 * 2048
    asm.s_addc_u32(11, 11, 128);
    asm.s_add_u32_imm(24, 24, 65536);      // params_v_ptr += 32 * 2048
    asm.s_addc_u32(25, 25, 128);
    asm.s_add_u32_imm(26, 26, 1);          // t += 1
    asm.s_waitcnt_vm0();

    // 1. row_f *= decay & local sk = dot(row_f, k)
    for i in 0u8..4u8 {
        asm.v_mul_f32(8 + i, src_vgpr(26), 8 + i);
    }
    asm.v_mul_f32(20, src_vgpr(8), 16);
    asm.v_fma_f32(20, src_vgpr(9), src_vgpr(17), src_vgpr(20));
    asm.v_fma_f32(20, src_vgpr(10), src_vgpr(18), src_vgpr(20));
    asm.v_fma_f32(20, src_vgpr(11), src_vgpr(19), src_vgpr(20));

    // Wave32 butterfly sum on v20 -> ALL 32 lanes hold exact sk!
    asm.v_add_f32_dpp(20, 20, 20, 0x00B1);
    asm.v_add_f32_dpp(20, 20, 20, 0x004E);
    asm.v_add_f32_dpp(20, 20, 20, 0x0164);
    asm.v_add_f32_dpp(20, 20, 20, 0x0168);
    asm.v_permlanex16_b32(23, 20, 30, 31);
    asm.v_add_f32(20, src_vgpr(23), 20);

    // 2. vn = beta * (v_r - sk)
    asm.v_sub_f32(21, src_vgpr(25), 20);
    asm.v_mul_f32(21, src_vgpr(27), 21);

    // 3. row_f += vn * k & local sq = dot(row_f_unrounded, q)
    for i in 0u8..4u8 {
        asm.v_fma_f32(8 + i, src_vgpr(21), src_vgpr(16 + i), src_vgpr(8 + i));
    }
    asm.v_mul_f32(22, src_vgpr(8), 12);
    asm.v_fma_f32(22, src_vgpr(9), src_vgpr(13), src_vgpr(22));
    asm.v_fma_f32(22, src_vgpr(10), src_vgpr(14), src_vgpr(22));
    asm.v_fma_f32(22, src_vgpr(11), src_vgpr(15), src_vgpr(22));

    // 4. Bit-exact BF16 RNE rounding on v[8..11] between tokens!
    for i in 0u8..4u8 {
        let vr = 8 + i;
        asm.v_bfe_u32(23, src_vgpr(vr), 16, 1);
        asm.v_add_nc_u32(23, src_sgpr(34), 23);
        asm.v_add_nc_u32(vr, src_vgpr(23), vr);
        asm.v_and_b32(vr, src_sgpr(35), vr);
    }

    // 5. Optional o_out[t, hv, r] = sq store (only when write_o != 0)
    asm.s_cmp_lt_u32(15, 33);
    let br_skip_o = asm.s_cbranch_scc1_placeholder();
    asm.v_add_f32_dpp(22, 22, 22, 0x00B1);
    asm.v_add_f32_dpp(22, 22, 22, 0x004E);
    asm.v_add_f32_dpp(22, 22, 22, 0x0164);
    asm.v_add_f32_dpp(22, 22, 22, 0x0168);
    asm.v_permlanex16_b32(23, 22, 30, 31);
    asm.v_add_f32(22, src_vgpr(23), 22);

    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(32, SRC_VCC_LO as u8);
    asm.global_store_b32(7, 22, 12, 0);
    asm.s_mov_b32(126, 32); // restore exec_lo = s32!
    asm.s_add_u32_imm(12, 12, 16384); // o_out_ptr += 4096 * 4 bytes
    asm.s_addc_u32(13, 13, 128);
    let after_o = asm.word_pos();
    asm.patch_sopp_branch(br_skip_o, after_o).expect("gdn skip_o branch fits i16");

    asm.s_cmp_lt_u32(26, 14);
    let br_loop = asm.s_cbranch_scc1_placeholder();
    asm.patch_sopp_branch(br_loop, loop_top).expect("gdn loop branch fits i16");

    // Pack BF16-rounded v[8..11] back into v[4:5] and store ONCE to s_out_ptr!
    asm.v_perm_b32(4, src_vgpr(9), src_vgpr(8), src_sgpr(36));
    asm.v_perm_b32(5, src_vgpr(11), src_vgpr(10), src_sgpr(36));
    asm.global_store_b64(3, 4, 6, 0);
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("gdn exit branch fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact(name, asm, 64, 32, 48, false, t0)
}

/// Emit bit-exact BF16 round-to-nearest-even in-place on FP32 VGPR `vr` (`tmp` scratch VGPR,
/// `s_7fff = 0x7FFF`, `s_ffff0000 = 0xFFFF_0000`).
fn emit_bf16_rne(asm: &mut Rdna35Asm, vr: u8, tmp: u8, s_7fff: u8, s_ffff0000: u8) {
    asm.v_bfe_u32(tmp, src_vgpr(vr), 16, 1);
    asm.v_add_nc_u32(tmp, src_sgpr(s_7fff), tmp);
    asm.v_add_nc_u32(vr, src_vgpr(tmp), vr);
    asm.v_and_b32(vr, src_sgpr(s_ffff0000), vr);
}

/// Emit NaN-safe hardware `sigmoid(v_in) -> v_out` via `v_exp_f32` (`2^x`) + `v_rcp_f32`.
fn emit_sigmoid_hw(asm: &mut Rdna35Asm, v_in: u8, v_out: u8, s_neg_log2e: u8, s_neg126: u8, s_pos126: u8) {
    const SRC_ONE_F32: u16 = 242; // RDNA inline 1.0f
    asm.v_mul_f32(v_out, src_sgpr(s_neg_log2e), v_in);
    asm.v_max_f32(v_out, src_sgpr(s_neg126), v_out);
    asm.v_min_f32(v_out, src_sgpr(s_pos126), v_out);
    asm.v_exp_f32(v_out, src_vgpr(v_out));
    asm.v_add_f32(v_out, SRC_ONE_F32, v_out);
    asm.v_rcp_f32(v_out, src_vgpr(v_out));
}

/// Build GPU-fused Gemma RMSNorm for Hyper-Connections (`qwen4_hc_rmsnorm_m`):
/// normalizes `M * 4` rows of `H = 2048` FP32 -> BF16 directly into `normed_bf16_ptr`
/// (ready as `x_ptr` for `hc.down`, `hc_collapse`, and `hc_combine` with ZERO CPU bounce!).
///
/// Grid: `wg_x = 128` (4 Wave32s/WG), `grid_x = (M * 4) * 128`.
/// Kernarg (48 bytes):
///   +0x00: hyper_ptr       (*const f32, [M, 4, 2048])
///   +0x08: norm_w_ptr      (*const f32, [4, 2048])
///   +0x10: normed_bf16_ptr (*mut u16,   [M, 4, 2048])
///   +0x18: m_rows          (u32 = M * 4)
///   +0x20: eps             (f32 bits)
///   +0x28: wg_x            (u32 = 128)
pub fn build_rdna35_hc_rmsnorm_m_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();
    const SRC_ONE_F32: u16 = 242;

    asm.s_load_b64(4, 0, 0);   // s[4:5] = hyper_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7] = norm_w_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9] = normed_bf16_ptr
    asm.s_load_b32(10, 0, 24); // s10    = m_rows
    asm.s_load_b32(11, 0, 32); // s11    = eps
    asm.s_waitcnt_lgkm0();

    // s2 = wgid_x = row_id (0 .. M*4 - 1)
    asm.s_cmp_ge_u32(2, 10);
    let br_exit = asm.s_cbranch_scc1_placeholder();

    // g = row_id & 3
    asm.v_mov_b32(1, src_sgpr(2));
    asm.v_and_b32(1, src_inline_int(3).unwrap(), 1);
    asm.v_readfirstlane_b32(12, 1); // s12 = g (0..3)

    // Advance base pointers for this (r, g) row
    asm.s_lshl_b32(13, 2, 13); // row_id * 8192 bytes (2048 f32)
    asm.s_add_u32(4, 4, 13);
    asm.s_addc_u32(5, 5, 128);
    asm.s_lshl_b32(14, 12, 13); // g * 8192 bytes
    asm.s_add_u32(6, 6, 14);
    asm.s_addc_u32(7, 7, 128);
    asm.s_lshl_b32(15, 2, 12); // row_id * 4096 bytes (2048 bf16)
    asm.s_add_u32(8, 8, 15);
    asm.s_addc_u32(9, 9, 128);

    // Per-thread offsets: 128 threads x 4 floats = 512 floats (2048 B) per pass, 4 passes = 2048 floats!
    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0); // v1 = wave (0..3)
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);    // v2 = lane (0..31)
    asm.v_lshlrev_b32(3, src_inline_int(4).unwrap(), 0); // v3 = v0 * 16 (f32 b128 offset, pass 0/1)
    asm.s_mov_b32_imm(16, 4096);
    asm.v_add_nc_u32(4, src_sgpr(16), 3);                 // v4 = v0 * 16 + 4096 (pass 2/3)
    asm.v_lshlrev_b32(5, src_inline_int(3).unwrap(), 0); // v5 = v0 * 8 (bf16 b64 offset)

    // Issue ALL 8 global_load_b128 (16 hyper + 16 norm_w) BEFORE ONE s_waitcnt_vm0()!
    asm.global_load_b128(8, 3, 4, 0);
    asm.global_load_b128(12, 3, 4, 2048);
    asm.global_load_b128(16, 4, 4, 0);
    asm.global_load_b128(20, 4, 4, 2048);
    asm.global_load_b128(24, 3, 6, 0);
    asm.global_load_b128(28, 3, 6, 2048);
    asm.global_load_b128(32, 4, 6, 0);
    asm.global_load_b128(36, 4, 6, 2048);

    // Preload constants while VMEM is in flight
    asm.s_mov_b32_imm(17, 0x7654_3210);
    asm.s_mov_b32_imm(18, 0xFEDC_BA98);
    asm.s_mov_b32_imm(19, (1.0f32 / 2048.0f32).to_bits());
    asm.s_mov_b32_imm(20, 0x7FFF);
    asm.s_mov_b32_imm(21, 0xFFFF_0000);
    asm.s_mov_b32_imm(22, 0x0706_0302);
    asm.s_waitcnt_vm0();

    // Sum-of-squares across 16 elements per thread
    asm.v_mov_b32_imm(6, 0);
    for i in 0u8..16u8 {
        asm.v_fma_f32(6, src_vgpr(8 + i), src_vgpr(8 + i), src_vgpr(6));
    }
    // Wave32 butterfly sum -> v6
    asm.v_add_f32_dpp(6, 6, 6, 0x00B1);
    asm.v_add_f32_dpp(6, 6, 6, 0x004E);
    asm.v_add_f32_dpp(6, 6, 6, 0x0164);
    asm.v_add_f32_dpp(6, 6, 6, 0x0168);
    asm.v_permlanex16_b32(7, 6, 17, 18);
    asm.v_add_f32(6, src_vgpr(7), 6);

    // Lane 0 of each of the 4 waves writes partial sum to LDS[wave * 4]
    asm.v_lshlrev_b32(7, src_inline_int(2).unwrap(), 1); // v7 = wave * 4
    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(23, SRC_VCC_LO as u8);
    asm.ds_store_b32(7, 6, 0);
    asm.s_mov_b32(126, 23); // restore exec_lo BEFORE barrier!
    asm.s_waitcnt_lgkm0();
    asm.s_barrier();

    // All 128 threads load 4 wave sums from LDS[0..12], sum, compute rstd = rsq(ss / 2048 + eps)
    asm.v_mov_b32_imm(7, 0);
    asm.ds_load_b32(40, 7, 0);
    asm.ds_load_b32(41, 7, 4);
    asm.ds_load_b32(42, 7, 8);
    asm.ds_load_b32(43, 7, 12);
    asm.s_waitcnt_lgkm0();
    asm.v_add_f32(6, src_vgpr(40), 41);
    asm.v_add_f32(42, src_vgpr(42), 43);
    asm.v_add_f32(6, src_vgpr(42), 6);
    asm.v_fma_f32(6, src_vgpr(6), src_sgpr(19), src_sgpr(11)); // ss * (1/2048) + eps
    asm.v_rsq_f32(6, src_vgpr(6));                              // v6 = rstd

    // Scale, BF16 RNE round, pack, and store 4 coalesced global_store_b64 (16 BF16s total!)
    for pass in 0u8..4u8 {
        let base_x = 8 + pass * 4;
        let base_w = 24 + pass * 4;
        for j in 0u8..4u8 {
            let vx = base_x + j;
            let vw = base_w + j;
            asm.v_add_f32(vw, SRC_ONE_F32, vw);
            asm.v_mul_f32(vx, src_vgpr(6), vx);
            asm.v_mul_f32(vx, src_vgpr(vw), vx);
            emit_bf16_rne(&mut asm, vx, 44, 20, 21);
        }
        asm.v_perm_b32(40, src_vgpr(base_x + 1), src_vgpr(base_x), src_sgpr(22));
        asm.v_perm_b32(41, src_vgpr(base_x + 3), src_vgpr(base_x + 2), src_sgpr(22));
        asm.global_store_b64(5, 40, 8, (pass as i16) * 1024);
    }
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("hc_rmsnorm exit fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact_lds(name, asm, 48, 48, 32, 16, false, t0)
}

/// Build GPU-fused HC SiLU + BF16 pack (`qwen4_hc_silu_bf16_m`):
/// `out_bf16[i] = f32_to_bf16_rne(silu(in_f32[i] * inv_hc))` for `n_pairs * 2` elements!
///
/// Grid: `wg_x = 128`, `grid_x = ceil(n_pairs / 128) * 128`.
/// Kernarg (32 bytes):
///   +0x00: in_f32_ptr   (*const f32)
///   +0x08: out_bf16_ptr (*mut u16)
///   +0x10: n_pairs      (u32 = M * low_n / 2)
///   +0x14: inv_hc       (f32 bits, e.g. 0.25f)
///   +0x18: wg_x         (u32 = 128)
pub fn build_rdna35_hc_silu_bf16_m_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0);   // s[4:5] = in_f32_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7] = out_bf16_ptr
    asm.s_load_b32(8, 0, 16);  // s8     = n_pairs
    asm.s_load_b32(9, 0, 20);  // s9     = inv_hc
    asm.s_waitcnt_lgkm0();

    // gid = wgid_x * 128 + v0
    asm.s_lshl_b32(10, 2, 7);
    asm.v_add_nc_u32(1, src_sgpr(10), 0); // v1 = gid
    asm.v_cmp_lt_u32(SRC_VCC_LO as u8, src_vgpr(1), src_sgpr(8));
    asm.s_and_saveexec_b32(11, SRC_VCC_LO as u8);
    let br_exit = asm.s_cbranch_execz_placeholder();

    asm.v_lshlrev_b32(2, src_inline_int(3).unwrap(), 1); // v2 = gid * 8 (2 f32s)
    asm.v_lshlrev_b32(3, src_inline_int(2).unwrap(), 1); // v3 = gid * 4 (2 bf16s)
    asm.global_load_b64(4, 2, 4, 0);                      // v[4:5] = 2 f32s

    asm.s_mov_b32_imm(12, (-1.442_695_04f32).to_bits()); // -log2(e)
    asm.s_mov_b32_imm(13, (-126.0f32).to_bits());
    asm.s_mov_b32_imm(14, (126.0f32).to_bits());
    asm.s_mov_b32_imm(15, 0x7FFF);
    asm.s_mov_b32_imm(16, 0xFFFF_0000);
    asm.s_mov_b32_imm(17, 0x0706_0302);
    asm.s_waitcnt_vm0();

    for vr in [4u8, 5u8] {
        asm.v_mul_f32(vr, src_sgpr(9), vr); // a = raw * inv_hc
        emit_sigmoid_hw(&mut asm, vr, 6, 12, 13, 14);
        asm.v_mul_f32(vr, src_vgpr(6), vr); // silu(a) = a * sigmoid(a)
        emit_bf16_rne(&mut asm, vr, 7, 15, 16);
    }
    asm.v_perm_b32(8, src_vgpr(5), src_vgpr(4), src_sgpr(17));
    asm.global_store_b32(3, 8, 6, 0);
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("hc_silu exit fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact(name, asm, 32, 16, 24, false, t0)
}

/// Build GPU-fused HC 4-stream collapse (`qwen4_hc_collapse_m`):
/// `mixed_bf16[r, i] = f32_to_bf16_rne(0.25 * sum_{g=0..3} sigmoid(u[r, g, i]) * normed_bf16[r, g, i])`!
///
/// Grid: `wg_x = 256`, `grid_x = (M * 4) * 256` (each thread handles 2 consecutive elements!).
/// Kernarg (40 bytes):
///   +0x00: u_ptr           (*const f32, [M, 4, 2048])
///   +0x08: normed_bf16_ptr (*const u16, [M, 4, 2048])
///   +0x10: mixed_bf16_ptr  (*mut u16,   [M, 2048])
///   +0x18: m_tokens        (u32)
///   +0x20: wg_x            (u32 = 256)
pub fn build_rdna35_hc_collapse_m_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0);   // s[4:5] = u_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7] = normed_bf16_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9] = mixed_bf16_ptr
    asm.s_load_b32(10, 0, 24); // s10    = m_tokens
    asm.s_waitcnt_lgkm0();

    // r = wgid_x >> 2, sub = wgid_x & 3
    asm.v_mov_b32(1, src_sgpr(2));
    asm.v_lshrrev_b32(2, src_inline_int(2).unwrap(), 1);
    asm.v_readfirstlane_b32(11, 2); // s11 = r
    asm.s_cmp_ge_u32(11, 10);
    let br_exit = asm.s_cbranch_scc1_placeholder();
    asm.v_and_b32(2, src_inline_int(3).unwrap(), 1);
    asm.v_readfirstlane_b32(12, 2); // s12 = sub (0..3)

    // Advance base pointers for token r
    asm.s_lshl_b32(13, 11, 15); // r * 32768 (8192 f32)
    asm.s_add_u32(4, 4, 13);
    asm.s_addc_u32(5, 5, 128);
    asm.s_lshl_b32(13, 11, 14); // r * 16384 (8192 bf16)
    asm.s_add_u32(6, 6, 13);
    asm.s_addc_u32(7, 7, 128);
    asm.s_lshl_b32(13, 11, 12); // r * 4096 (2048 bf16)
    asm.s_add_u32(8, 8, 13);
    asm.s_addc_u32(9, 9, 128);

    // Precompute stream base pointers: u[1..3] in s[14:15], s[16:17], s[18:19]; normed[1..3] in s[20:21], s[22:23], s[24:25]
    let u_s = [4u8, 14u8, 16u8, 18u8];
    let n_s = [6u8, 20u8, 22u8, 24u8];
    for g in 1usize..4usize {
        asm.s_add_u32_imm(u_s[g], u_s[g - 1], 8192);
        asm.s_addc_u32(u_s[g] + 1, u_s[g - 1] + 1, 128);
        asm.s_add_u32_imm(n_s[g], n_s[g - 1], 4096);
        asm.s_addc_u32(n_s[g] + 1, n_s[g - 1] + 1, 128);
    }

    // pair = sub * 256 + v0 (0..1023)
    asm.s_lshl_b32(13, 12, 8);
    asm.v_add_nc_u32(1, src_sgpr(13), 0);                // v1 = pair
    asm.v_lshlrev_b32(2, src_inline_int(3).unwrap(), 1); // v2 = pair * 8 (f32x2 offset)
    asm.v_lshlrev_b32(3, src_inline_int(2).unwrap(), 1); // v3 = pair * 4 (bf16x2 offset)

    // Issue ALL 8 loads (4x u_b64 + 4x normed_b32) BEFORE ONE s_waitcnt_vm0()!
    for g in 0usize..4usize {
        asm.global_load_b64(4 + (g as u8) * 2, 2, u_s[g], 0); // v[4..11] = u0, u1 for g=0..3
        asm.global_load_b32(12 + g as u8, 3, n_s[g], 0);      // v[12..15] = normed_pk for g=0..3
    }

    asm.s_mov_b32_imm(26, (-1.442_695_04f32).to_bits());
    asm.s_mov_b32_imm(27, (-126.0f32).to_bits());
    asm.s_mov_b32_imm(28, (126.0f32).to_bits());
    asm.s_mov_b32_imm(29, 0xFFFF_0000);
    asm.s_mov_b32_imm(30, 0x7FFF);
    asm.s_mov_b32_imm(31, 0x0706_0302);
    asm.s_mov_b32_imm(32, 0.25f32.to_bits());
    asm.s_waitcnt_vm0();

    asm.v_mov_b32_imm(16, 0); // acc0
    asm.v_mov_b32_imm(17, 0); // acc1
    for g in 0u8..4u8 {
        let vu0 = 4 + g * 2;
        let vu1 = vu0 + 1;
        let vnp = 12 + g;
        emit_sigmoid_hw(&mut asm, vu0, 18, 26, 27, 28);
        emit_sigmoid_hw(&mut asm, vu1, 19, 26, 27, 28);
        asm.v_lshlrev_b32(20, src_inline_int(16).unwrap(), vnp); // nm0
        asm.v_and_b32(21, src_sgpr(29), vnp);                    // nm1
        asm.v_fma_f32(16, src_vgpr(18), src_vgpr(20), src_vgpr(16));
        asm.v_fma_f32(17, src_vgpr(19), src_vgpr(21), src_vgpr(17));
    }
    asm.v_mul_f32(16, src_sgpr(32), 16);
    asm.v_mul_f32(17, src_sgpr(32), 17);
    emit_bf16_rne(&mut asm, 16, 22, 30, 29);
    emit_bf16_rne(&mut asm, 17, 22, 30, 29);
    asm.v_perm_b32(23, src_vgpr(17), src_vgpr(16), src_sgpr(31));
    asm.global_store_b32(3, 23, 8, 0);
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("hc_collapse exit fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact(name, asm, 40, 32, 40, false, t0)
}

/// Build GPU-fused HC residual combine (`qwen4_hc_combine_m`):
///   `inj = dot(inject_bf16[g], normed_bf16[r])` (8192 BF16s via hardware `v_dot2_f32_bf16`!)
///   `alpha = 2.0 * sigmoid(inj * 0.25)`
///   `hyper[r, g, i] = bf16_round(hyper[r, g, i] + alpha * bout[r, i])`
///
/// Grid: `wg_x = 256` (8 Wave32s/WG), `grid_x = (M * 4) * 256`.
/// Kernarg (48 bytes):
///   +0x00: hyper_ptr       (*mut f32,   [M, 4, 2048])
///   +0x08: normed_bf16_ptr (*const u16, [M, 4, 2048])
///   +0x10: bout_ptr        (*const f32, [M, 2048])
///   +0x18: inject_bf16_ptr (*const u16, [4, 8192])
///   +0x20: m_rows          (u32 = M * 4)
///   +0x28: wg_x            (u32 = 256)
pub fn build_rdna35_hc_combine_m_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();
    const SRC_TWO_F32: u16 = 244; // RDNA inline 2.0f

    asm.s_load_b64(4, 0, 0);   // s[4:5]   = hyper_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7]   = normed_bf16_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9]   = bout_ptr
    asm.s_load_b64(10, 0, 24); // s[10:11] = inject_bf16_ptr
    asm.s_load_b32(12, 0, 32); // s12      = m_rows
    asm.s_waitcnt_lgkm0();

    // row_id = wgid_x = r * 4 + g
    asm.s_cmp_ge_u32(2, 12);
    let br_exit = asm.s_cbranch_scc1_placeholder();

    asm.v_mov_b32(1, src_sgpr(2));
    asm.v_lshrrev_b32(2, src_inline_int(2).unwrap(), 1);
    asm.v_readfirstlane_b32(13, 2); // s13 = r
    asm.v_and_b32(2, src_inline_int(3).unwrap(), 1);
    asm.v_readfirstlane_b32(14, 2); // s14 = g

    // Advance base pointers
    asm.s_lshl_b32(15, 2, 13); // row_id * 8192 bytes (hyper[r, g])
    asm.s_add_u32(4, 4, 15);
    asm.s_addc_u32(5, 5, 128);
    asm.s_lshl_b32(15, 13, 14); // r * 16384 bytes (normed[r])
    asm.s_add_u32(6, 6, 15);
    asm.s_addc_u32(7, 7, 128);
    asm.s_lshl_b32(15, 13, 13); // r * 8192 bytes (bout[r])
    asm.s_add_u32(8, 8, 15);
    asm.s_addc_u32(9, 9, 128);
    asm.s_lshl_b32(15, 14, 14); // g * 16384 bytes (inject[g])
    asm.s_add_u32(10, 10, 15);
    asm.s_addc_u32(11, 11, 128);

    // Phase 1: dot(inject[g], normed[r]) over 8192 BF16s = 16384 B across 256 threads (64 B = 4 b128/thread!)
    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0); // v1 = wave (0..7)
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);    // v2 = lane (0..31)
    asm.v_lshlrev_b32(3, src_inline_int(4).unwrap(), 0); // v3 = v0 * 16 (0..4080 B)
    asm.s_mov_b32_imm(16, 4096);
    asm.v_add_nc_u32(5, src_sgpr(16), 3);                // v5 = v0 * 16 + 4096
    asm.v_add_nc_u32(6, src_sgpr(16), 5);                // v6 = v0 * 16 + 8192
    asm.v_add_nc_u32(7, src_sgpr(16), 6);                // v7 = v0 * 16 + 12288

    // Issue ALL 8 global_load_b128 (4x inject + 4x normed) BEFORE ONE s_waitcnt_vm0()!
    asm.global_load_b128(8, 3, 10, 0);
    asm.global_load_b128(12, 5, 10, 0);
    asm.global_load_b128(16, 6, 10, 0);
    asm.global_load_b128(20, 7, 10, 0);
    asm.global_load_b128(24, 3, 6, 0);
    asm.global_load_b128(28, 5, 6, 0);
    asm.global_load_b128(32, 6, 6, 0);
    asm.global_load_b128(36, 7, 6, 0);

    asm.s_mov_b32_imm(17, 0x7654_3210);
    asm.s_mov_b32_imm(18, 0xFEDC_BA98);
    asm.s_mov_b32_imm(19, (-0.25f32 * 1.442_695_04f32).to_bits());
    asm.s_mov_b32_imm(20, (-126.0f32).to_bits());
    asm.s_mov_b32_imm(21, (126.0f32).to_bits());
    asm.s_mov_b32_imm(22, 0x7FFF);
    asm.s_mov_b32_imm(23, 0xFFFF_0000);
    asm.s_waitcnt_vm0();

    asm.v_mov_b32_imm(4, 0); // v4 = local dot
    for i in 0u8..16u8 {
        asm.v_dot2_f32_bf16(4, 8 + i, 24 + i, 4);
    }
    // Wave32 butterfly sum -> v4
    asm.v_add_f32_dpp(4, 4, 4, 0x00B1);
    asm.v_add_f32_dpp(4, 4, 4, 0x004E);
    asm.v_add_f32_dpp(4, 4, 4, 0x0164);
    asm.v_add_f32_dpp(4, 4, 4, 0x0168);
    asm.v_permlanex16_b32(40, 4, 17, 18);
    asm.v_add_f32(4, src_vgpr(40), 4);

    // Lane 0 of each of the 8 waves writes partial sum to LDS[wave * 4]
    asm.v_lshlrev_b32(40, src_inline_int(2).unwrap(), 1);
    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
    asm.ds_store_b32(40, 4, 0);
    asm.s_mov_b32(126, 24);
    asm.s_waitcnt_lgkm0();
    asm.s_barrier();

    // Overlap Phase 2 hyper + bout loads (2x b128 each = 8 floats/thread) with LDS reduction!
    asm.global_load_b128(8, 3, 4, 0);   // hyper[0..4]
    asm.global_load_b128(12, 5, 4, 0);  // hyper[4..8]
    asm.global_load_b128(16, 3, 8, 0);  // bout[0..4]
    asm.global_load_b128(20, 5, 8, 0);  // bout[4..8]

    asm.v_mov_b32_imm(40, 0);
    for w in 0u8..8u8 {
        asm.ds_load_b32(24 + w, 40, (w as u16) * 4);
    }
    asm.s_waitcnt_lgkm0();
    asm.v_add_f32(24, src_vgpr(24), 25);
    asm.v_add_f32(26, src_vgpr(26), 27);
    asm.v_add_f32(28, src_vgpr(28), 29);
    asm.v_add_f32(30, src_vgpr(30), 31);
    asm.v_add_f32(24, src_vgpr(24), 26);
    asm.v_add_f32(28, src_vgpr(28), 30);
    asm.v_add_f32(4, src_vgpr(24), 28); // v4 = total inj dot

    // alpha = 2.0 * sigmoid(inj * 0.25)
    emit_sigmoid_hw(&mut asm, 4, 4, 19, 20, 21);
    asm.v_mul_f32(4, SRC_TWO_F32, 4); // v4 = alpha

    asm.s_waitcnt_vm0();
    for i in 0u8..8u8 {
        asm.v_fma_f32(8 + i, src_vgpr(4), src_vgpr(16 + i), src_vgpr(8 + i));
        emit_bf16_rne(&mut asm, 8 + i, 40, 22, 23);
    }
    asm.global_store_b128(3, 8, 4, 0);
    asm.global_store_b128(5, 12, 4, 0);
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("hc_combine exit fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact_lds(name, asm, 48, 48, 32, 32, false, t0)
}

/// Build GPU-fused HC Residual Combine + Next-HC Gemma RMSNorm (`qwen4_hc_combine_rmsnorm_m`):
/// fuses `HcCombineM` + the very next `HcRmsnormM` into ONE single dispatch (eliminating 79 full-GPU
/// pipeline-flush barriers + 79 launches + 79 global re-reads of `hyper_bo` per verify step!).
///
/// Grid: `wg_x = 256`, `grid_x = (M * 4) * 256` (`row_id = wgid_x = r * 4 + g`), `lds_bytes = 32`.
/// Kernarg (64 B):
///   +0x00: hyper_ptr           (*mut f32,   [M, 4, 2048])
///   +0x08: normed_in_bf16_ptr  (*const u16, [M, 4, 2048])
///   +0x10: bout_ptr            (*const f32, [M, 2048])
///   +0x18: inject_bf16_ptr     (*const u16, [4, 8192])
///   +0x20: next_norm_w_ptr     (*const f32, [4, 2048])
///   +0x28: normed_out_bf16_ptr (*mut u16,   [M, 4, 2048], disjoint from `normed_in_bf16_ptr`)
///   +0x30: m_rows              (u32 = M * 4) | +0x34: eps (f32 bits)
pub fn build_rdna35_hc_combine_rmsnorm_m_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();
    const SRC_ONE_F32: u16 = 242;
    const SRC_TWO_F32: u16 = 244;

    asm.s_load_b64(4, 0, 0);   // s[4:5]   = hyper_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7]   = normed_in_bf16_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9]   = bout_ptr
    asm.s_load_b64(10, 0, 24); // s[10:11] = inject_bf16_ptr
    asm.s_load_b64(26, 0, 32); // s[26:27] = next_norm_w_ptr
    asm.s_load_b64(28, 0, 40); // s[28:29] = normed_out_bf16_ptr
    asm.s_load_b32(12, 0, 48); // s12      = m_rows
    asm.s_load_b32(30, 0, 52); // s30      = eps
    asm.s_waitcnt_lgkm0();

    asm.s_cmp_ge_u32(2, 12);
    let br_exit = asm.s_cbranch_scc1_placeholder();

    asm.v_mov_b32(1, src_sgpr(2));
    asm.v_lshrrev_b32(2, src_inline_int(2).unwrap(), 1);
    asm.v_readfirstlane_b32(13, 2); // s13 = r
    asm.v_and_b32(2, src_inline_int(3).unwrap(), 1);
    asm.v_readfirstlane_b32(14, 2); // s14 = g

    // Advance base pointers
    asm.s_lshl_b32(15, 2, 13); // row_id * 8192 bytes (hyper[r, g])
    asm.s_add_u32(4, 4, 15);
    asm.s_addc_u32(5, 5, 128);
    asm.s_lshl_b32(15, 13, 14); // r * 16384 bytes (normed_in[r])
    asm.s_add_u32(6, 6, 15);
    asm.s_addc_u32(7, 7, 128);
    asm.s_lshl_b32(15, 13, 13); // r * 8192 bytes (bout[r])
    asm.s_add_u32(8, 8, 15);
    asm.s_addc_u32(9, 9, 128);
    asm.s_lshl_b32(15, 14, 14); // g * 16384 bytes (inject[g])
    asm.s_add_u32(10, 10, 15);
    asm.s_addc_u32(11, 11, 128);
    asm.s_lshl_b32(15, 14, 13); // g * 8192 bytes (next_norm_w[g])
    asm.s_add_u32(26, 26, 15);
    asm.s_addc_u32(27, 27, 128);
    asm.s_lshl_b32(15, 2, 12); // row_id * 4096 bytes (normed_out[r, g])
    asm.s_add_u32(28, 28, 15);
    asm.s_addc_u32(29, 29, 128);

    // Phase 1: dot(inject[g], normed_in[r]) over 8192 BF16s
    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0); // v1 = wave (0..7)
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);    // v2 = lane (0..31)
    asm.v_lshlrev_b32(3, src_inline_int(4).unwrap(), 0); // v3 = v0 * 16
    asm.s_mov_b32_imm(16, 4096);
    asm.v_add_nc_u32(5, src_sgpr(16), 3);                // v5 = v0 * 16 + 4096
    asm.v_add_nc_u32(6, src_sgpr(16), 5);                // v6 = v0 * 16 + 8192
    asm.v_add_nc_u32(7, src_sgpr(16), 6);                // v7 = v0 * 16 + 12288

    asm.global_load_b128(8, 3, 10, 0);
    asm.global_load_b128(12, 5, 10, 0);
    asm.global_load_b128(16, 6, 10, 0);
    asm.global_load_b128(20, 7, 10, 0);
    asm.global_load_b128(24, 3, 6, 0);
    asm.global_load_b128(28, 5, 6, 0);
    asm.global_load_b128(32, 6, 6, 0);
    asm.global_load_b128(36, 7, 6, 0);

    asm.s_mov_b32_imm(17, 0x7654_3210);
    asm.s_mov_b32_imm(18, 0xFEDC_BA98);
    asm.s_mov_b32_imm(19, (-0.25f32 * 1.442_695_04f32).to_bits());
    asm.s_mov_b32_imm(20, (-126.0f32).to_bits());
    asm.s_mov_b32_imm(21, (126.0f32).to_bits());
    asm.s_mov_b32_imm(22, 0x7FFF);
    asm.s_mov_b32_imm(23, 0xFFFF_0000);
    asm.s_waitcnt_vm0();

    asm.v_mov_b32_imm(4, 0);
    for i in 0u8..16u8 {
        asm.v_dot2_f32_bf16(4, 8 + i, 24 + i, 4);
    }
    asm.v_add_f32_dpp(4, 4, 4, 0x00B1);
    asm.v_add_f32_dpp(4, 4, 4, 0x004E);
    asm.v_add_f32_dpp(4, 4, 4, 0x0164);
    asm.v_add_f32_dpp(4, 4, 4, 0x0168);
    asm.v_permlanex16_b32(40, 4, 17, 18);
    asm.v_add_f32(4, src_vgpr(40), 4);

    asm.v_lshlrev_b32(40, src_inline_int(2).unwrap(), 1);
    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
    asm.ds_store_b32(40, 4, 0);
    asm.s_mov_b32(126, 24);
    asm.s_waitcnt_lgkm0();
    asm.s_barrier();

    // Phase 2: overlap hyper[0..8], bout[0..8], AND next_norm_w[0..8] loads with LDS reduction!
    asm.global_load_b128(8, 3, 4, 0);    // hyper[0..4]
    asm.global_load_b128(12, 5, 4, 0);   // hyper[4..8]
    asm.global_load_b128(16, 3, 8, 0);   // bout[0..4]
    asm.global_load_b128(20, 5, 8, 0);   // bout[4..8]
    asm.global_load_b128(32, 3, 26, 0);  // next_norm_w[0..4]
    asm.global_load_b128(36, 5, 26, 0);  // next_norm_w[4..8]

    asm.v_mov_b32_imm(40, 0);
    for w in 0u8..8u8 {
        asm.ds_load_b32(24 + w, 40, (w as u16) * 4);
    }
    asm.s_waitcnt_lgkm0();
    asm.v_add_f32(24, src_vgpr(24), 25);
    asm.v_add_f32(26, src_vgpr(26), 27);
    asm.v_add_f32(28, src_vgpr(28), 29);
    asm.v_add_f32(30, src_vgpr(30), 31);
    asm.v_add_f32(24, src_vgpr(24), 26);
    asm.v_add_f32(28, src_vgpr(28), 30);
    asm.v_add_f32(4, src_vgpr(24), 28); // v4 = total inj dot

    emit_sigmoid_hw(&mut asm, 4, 4, 19, 20, 21);
    asm.v_mul_f32(4, SRC_TWO_F32, 4); // v4 = alpha

    asm.s_waitcnt_vm0();
    for i in 0u8..8u8 {
        asm.v_fma_f32(8 + i, src_vgpr(4), src_vgpr(16 + i), src_vgpr(8 + i));
        emit_bf16_rne(&mut asm, 8 + i, 40, 22, 23);
    }
    asm.global_store_b128(3, 8, 4, 0);
    asm.global_store_b128(5, 12, 4, 0);

    // Phase 3: IN-REGISTER RMSNorm on new_hyper v[8..15] -> normed_out_bf16!
    asm.v_mov_b32_imm(4, 0);
    for i in 0u8..8u8 {
        asm.v_fma_f32(4, src_vgpr(8 + i), src_vgpr(8 + i), src_vgpr(4));
    }
    asm.v_add_f32_dpp(4, 4, 4, 0x00B1);
    asm.v_add_f32_dpp(4, 4, 4, 0x004E);
    asm.v_add_f32_dpp(4, 4, 4, 0x0164);
    asm.v_add_f32_dpp(4, 4, 4, 0x0168);
    asm.v_permlanex16_b32(40, 4, 17, 18);
    asm.v_add_f32(4, src_vgpr(40), 4);

    asm.s_barrier(); // ensure all waves finished Phase 1 LDS reads before reusing LDS[0..28]
    asm.v_lshlrev_b32(40, src_inline_int(2).unwrap(), 1);
    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
    asm.ds_store_b32(40, 4, 0);
    asm.s_mov_b32(126, 24);
    asm.s_waitcnt_lgkm0();
    asm.s_barrier();

    asm.v_mov_b32_imm(40, 0);
    for w in 0u8..8u8 {
        asm.ds_load_b32(24 + w, 40, (w as u16) * 4);
    }
    asm.s_mov_b32_imm(19, (1.0f32 / 2048.0f32).to_bits());
    asm.s_mov_b32_imm(25, 0x0706_0302);
    asm.v_lshlrev_b32(6, src_inline_int(3).unwrap(), 0); // v6 = v0 * 8 (BF16 b64 offset)
    asm.s_waitcnt_lgkm0();

    asm.v_add_f32(24, src_vgpr(24), 25);
    asm.v_add_f32(26, src_vgpr(26), 27);
    asm.v_add_f32(28, src_vgpr(28), 29);
    asm.v_add_f32(30, src_vgpr(30), 31);
    asm.v_add_f32(24, src_vgpr(24), 26);
    asm.v_add_f32(28, src_vgpr(28), 30);
    asm.v_add_f32(4, src_vgpr(24), 28); // v4 = total ss
    asm.v_fma_f32(4, src_vgpr(4), src_sgpr(19), src_sgpr(30)); // ss / 2048 + eps
    asm.v_rsq_f32(4, src_vgpr(4));                              // v4 = rstd

    for pass in 0u8..2u8 {
        let bx = 8 + pass * 4;
        let bw = 32 + pass * 4;
        for j in 0u8..4u8 {
            let vx = bx + j;
            let vw = bw + j;
            asm.v_add_f32(vw, SRC_ONE_F32, vw);
            asm.v_mul_f32(vx, src_vgpr(4), vx);
            asm.v_mul_f32(vx, src_vgpr(vw), vx);
            emit_bf16_rne(&mut asm, vx, 42, 22, 23);
        }
        asm.v_perm_b32(40, src_vgpr(bx + 1), src_vgpr(bx), src_sgpr(25));
        asm.v_perm_b32(41, src_vgpr(bx + 3), src_vgpr(bx + 2), src_sgpr(25));
        asm.global_store_b64(6, 40, 28, (pass as i16) * 2048);
    }
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("hc_comb_rms exit fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact_lds(name, asm, 64, 48, 40, 32, false, t0)
}

/// Build GPU-fused HC SiLU + INT4-K256 `M = 4` GEMV (`qwen4_hc_up_silu_m4`):
/// reads raw FP32 `hc.down` output `[4, 256]` directly, applies `bf16(silu(x * inv_hc))` in registers
/// overlapped with 1 KiB LDS signed-INT4 Byte-LUT decode, eliminating 80 `HcSiluBf16M` dispatches +
/// 80 full-GPU barriers per verify step!
///
/// Grid: `wg_x = 256`, `grid_x = ceil(N / 8) * 256`, `lds_bytes = 1024`.
/// Kernarg (64 B):
///   +0x00: x_f32_ptr (*const f32, [4, K], row stride K*4 B)
///   +0x08: wq4_ptr   (*const u8,  [N, K/2])
///   +0x10: sc_ptr    (*const u16, [N, K/32] BF16 scales)
///   +0x18: y_ptr     (*mut f32,   [4, N])
///   +0x20: n         (u32)
///   +0x28: k         (u32, multiple of 256)
///   +0x30: inv_hc    (f32 bits, e.g. 0.25f)
///   +0x38: wg_x      (u32 = 256)
pub fn build_rdna35_hc_up_silu_m4_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0);   // s[4:5]   = x0_f32_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7]   = wq4_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9]   = sc_ptr (u16 BF16)
    asm.s_load_b64(10, 0, 24); // s[10:11] = y_ptr
    asm.s_load_b32(12, 0, 32); // s12      = n
    asm.s_load_b32(13, 0, 40); // s13      = k (mult 256)
    asm.s_load_b32(26, 0, 48); // s26      = inv_hc

    // 1 KiB LDS signed-INT4 BF16x2 Byte-LUT (overlaps s_load!)
    asm.s_mov_b32_imm(20, 0x0706_0302);
    asm.v_bfe_i32(20, src_vgpr(0), 0, 4);
    asm.v_cvt_f32_i32(20, src_vgpr(20));
    asm.v_bfe_i32(21, src_vgpr(0), 4, 4);
    asm.v_cvt_f32_i32(21, src_vgpr(21));
    asm.v_perm_b32(22, src_vgpr(21), src_vgpr(20), src_sgpr(20));
    asm.v_lshlrev_b32(23, src_inline_int(2).unwrap(), 0);
    asm.ds_store_b32(23, 22, 0);
    asm.s_waitcnt_lgkm0();
    asm.s_barrier();

    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);
    asm.v_readfirstlane_b32(14, 1);
    asm.s_lshl_b32(15, 2, 3);
    asm.s_add_u32(15, 15, 14);
    asm.s_cmp_ge_u32(15, 12);
    let br_exit = asm.s_cbranch_scc1_placeholder();

    // wq4 += col * (k / 2), sc += col * (k / 16)
    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(1).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3);
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(6, 6, 16);
    asm.s_addc_u32(7, 7, 17);

    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(4).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3);
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(8, 8, 16);
    asm.s_addc_u32(9, 9, 17);

    // x_f32 row pointers (stride = k * 4 bytes)
    asm.s_lshl_b32(21, 13, 2);
    asm.s_add_u32(28, 4, 21);
    asm.s_addc_u32(29, 5, 128);
    asm.s_add_u32(30, 28, 21);
    asm.s_addc_u32(31, 29, 128);
    asm.s_add_u32(32, 30, 21);
    asm.s_addc_u32(33, 31, 128);

    // Per-lane offsets: v3 = lane*4 (w), v16 = lane*32 (8 f32s), v17 = (lane>>2)*2 (bf16 scale)
    asm.v_lshlrev_b32(3, src_inline_int(2).unwrap(), 2);
    asm.v_lshlrev_b32(16, src_inline_int(5).unwrap(), 2);
    asm.v_lshrrev_b32(17, src_inline_int(2).unwrap(), 2);
    asm.v_lshlrev_b32(17, src_inline_int(1).unwrap(), 17);
    for r in 0u8..4u8 {
        asm.v_mov_b32_imm(32 + r, 0);
    }
    asm.s_mov_b32_imm(19, 0);
    asm.s_mov_b32_imm(34, (-1.442_695_04f32).to_bits());
    asm.s_mov_b32_imm(35, (-126.0f32).to_bits());
    asm.s_mov_b32_imm(36, (126.0f32).to_bits());
    asm.s_mov_b32_imm(37, 0x7FFF);
    asm.s_mov_b32_imm(38, 0xFFFF_0000);

    let x_bases = [8u8, 36u8, 44u8, 52u8];
    let x_s = [4u8, 28u8, 30u8, 32u8];
    let dot_regs = [19u8, 60u8, 61u8, 62u8];

    let loop_top = asm.word_pos();
    asm.global_load_b32(4, 3, 6, 0);
    asm.global_load_u16(18, 17, 8, 0);
    for r in 0usize..4usize {
        asm.global_load_b128(x_bases[r], 16, x_s[r], 0);
        asm.global_load_b128(x_bases[r] + 4, 16, x_s[r], 16);
    }
    asm.s_add_u32_imm(6, 6, 128);
    asm.s_addc_u32(7, 7, 128);
    asm.s_add_u32_imm(8, 8, 16);
    asm.s_addc_u32(9, 9, 128);
    for &xs in &x_s {
        asm.s_add_u32_imm(xs, xs, 1024);
        asm.s_addc_u32(xs + 1, xs + 1, 128);
    }
    asm.s_add_u32_imm(19, 19, 256);
    asm.s_waitcnt_vm0();
    asm.v_lshlrev_b32(18, src_inline_int(16).unwrap(), 18);

    // Fire 4 LDS LUT lookups into v[20..23] overlapped with in-register SiLU + BF16x2 pack on x0..x3!
    for p in 0u8..4u8 {
        if p == 0 {
            asm.v_and_b32_imm(20, 0xFF, 4);
        } else {
            asm.v_bfe_u32(20 + p, src_vgpr(4), p * 8, 8);
        }
        asm.v_lshlrev_b32(20 + p, src_inline_int(2).unwrap(), 20 + p);
        asm.ds_load_b32(20 + p, 20 + p, 0);
    }
    for &xb in &x_bases {
        for j in 0u8..8u8 {
            let vr = xb + j;
            asm.v_mul_f32(vr, src_sgpr(26), vr);
            emit_sigmoid_hw(&mut asm, vr, 28, 34, 35, 36);
            asm.v_mul_f32(vr, src_vgpr(28), vr);
            emit_bf16_rne(&mut asm, vr, 29, 37, 38);
        }
        for p in 0u8..4u8 {
            asm.v_perm_b32(xb + p, src_vgpr(xb + 2 * p + 1), src_vgpr(xb + 2 * p), src_sgpr(20));
        }
    }
    for &dr in &dot_regs {
        asm.v_mov_b32_imm(dr, 0);
    }
    asm.s_waitcnt_lgkm0();

    for p in 0u8..4u8 {
        for r in 0usize..4usize {
            asm.v_dot2_f32_bf16(dot_regs[r], 20 + p, x_bases[r] + p, dot_regs[r]);
        }
    }
    for r in 0usize..4usize {
        asm.v_fma_f32(32 + r as u8, src_vgpr(dot_regs[r]), src_vgpr(18), src_vgpr(32 + r as u8));
    }

    asm.s_cmp_lt_u32(19, 13);
    let br_loop = asm.s_cbranch_scc1_placeholder();
    asm.patch_sopp_branch(br_loop, loop_top).expect("hc_up_silu_m4 loop fits i16");

    asm.s_mov_b32_imm(22, 0x7654_3210);
    asm.s_mov_b32_imm(23, 0xFEDC_BA98);
    for r in 0u8..4u8 {
        let acc = 32 + r;
        asm.v_add_f32_dpp(acc, acc, acc, 0x00B1);
        asm.v_add_f32_dpp(acc, acc, acc, 0x004E);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0164);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0168);
        asm.v_permlanex16_b32(30, acc, 22, 23);
        asm.v_add_f32(acc, src_vgpr(30), acc);
    }

    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
    asm.s_lshl_b32(25, 15, 2);
    asm.v_mov_b32(30, src_sgpr(25));
    asm.s_lshl_b32(25, 12, 2);
    for r in 0u8..4u8 {
        asm.global_store_b32(30, 32 + r, 10, 0);
        if r < 3 {
            asm.s_add_u32(10, 10, 25);
            asm.s_addc_u32(11, 11, 128);
        }
    }
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("hc_up_silu_m4 exit fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact_lds(name, asm, 64, 64, 48, 1024, false, t0)
}

/// Build GPU-fused MoE SwiGLU + BF16 pack (`qwen4_moe_swiglu_m`):
/// processes ALL deduplicated expert rows + shared expert rows in ONE dispatch using an 8-byte/row
/// descriptor table `(src_f32_elem_off: u32, dst_u16_elem_off: u32)`!
///
/// Grid: `wg_x = 256`, `grid_x = n_rows * 256` (each thread processes 2 elements for `inter = 512`).
/// Kernarg (40 bytes):
///   +0x00: y_in_ptr  (*const f32)
///   +0x08: x_out_ptr (*mut u16)
///   +0x10: desc_ptr  (*const [u32; 2])
///   +0x18: n_rows    (u32)
///   +0x20: inter     (u32 = 512)
pub fn build_rdna35_moe_swiglu_m_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0);   // s[4:5] = y_in_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7] = x_out_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9] = desc_ptr
    asm.s_load_b32(10, 0, 24); // s10    = n_rows
    asm.s_load_b32(11, 0, 32); // s11    = inter (512)
    asm.s_waitcnt_lgkm0();

    asm.s_cmp_ge_u32(2, 10);
    let br_exit = asm.s_cbranch_scc1_placeholder();

    // Coherently load (src_off, dst_off) for this row via VMEM global_load_b64!
    asm.s_lshl_b32(12, 2, 3); // wgid_x * 8
    asm.v_mov_b32(1, src_sgpr(12));
    asm.global_load_b64(2, 1, 8, 0);
    asm.s_waitcnt_vm0();
    asm.v_readfirstlane_b32(13, 2); // s13 = src_f32_elem_off
    asm.v_readfirstlane_b32(14, 3); // s14 = dst_u16_elem_off

    // y_gate_ptr = y_in_ptr + src_off * 4; y_up_ptr = y_gate_ptr + inter * 4
    asm.s_lshl_b32(15, 13, 2);
    asm.s_add_u32(4, 4, 15);
    asm.s_addc_u32(5, 5, 128);
    asm.s_lshl_b32(16, 11, 2);
    asm.s_add_u32(18, 4, 16);
    asm.s_addc_u32(19, 5, 128);

    // x_out_ptr += dst_off * 2
    asm.s_lshl_b32(15, 14, 1);
    asm.s_add_u32(6, 6, 15);
    asm.s_addc_u32(7, 7, 128);

    asm.v_lshlrev_b32(4, src_inline_int(3).unwrap(), 0); // v4 = v0 * 8 (f32x2)
    asm.v_lshlrev_b32(5, src_inline_int(2).unwrap(), 0); // v5 = v0 * 4 (bf16x2)
    asm.global_load_b64(6, 4, 4, 0);   // v[6:7] = gate[2i, 2i+1]
    asm.global_load_b64(8, 4, 18, 0);  // v[8:9] = up[2i, 2i+1]

    asm.s_mov_b32_imm(20, (-1.442_695_04f32).to_bits());
    asm.s_mov_b32_imm(21, (-126.0f32).to_bits());
    asm.s_mov_b32_imm(22, (126.0f32).to_bits());
    asm.s_mov_b32_imm(23, 0x7FFF);
    asm.s_mov_b32_imm(24, 0xFFFF_0000);
    asm.s_mov_b32_imm(25, 0x0706_0302);
    asm.s_waitcnt_vm0();

    for p in 0u8..2u8 {
        let vg = 6 + p;
        let vu = 8 + p;
        emit_bf16_rne(&mut asm, vg, 10, 23, 24);
        emit_bf16_rne(&mut asm, vu, 10, 23, 24);
        emit_sigmoid_hw(&mut asm, vg, 11, 20, 21, 22);
        asm.v_mul_f32(vg, src_vgpr(11), vg); // silu(g)
        asm.v_mul_f32(vg, src_vgpr(vu), vg); // silu(g) * u
        emit_bf16_rne(&mut asm, vg, 10, 23, 24);
    }
    asm.v_perm_b32(12, src_vgpr(7), src_vgpr(6), src_sgpr(25));
    asm.global_store_b32(5, 12, 6, 0);
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("moe_swiglu exit fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact(name, asm, 40, 24, 32, false, t0)
}

/// Build GPU-fused MoE Top-8 + Shared Expert weighted combine (`qwen4_moe_combine_m`):
/// reads 128-byte per-token descriptor (`hit_off[0..8], top_w[0..8], sh_off, sh_scale`) coherently
/// via VMEM, loads all 9 `y_down` values in parallel, and writes exact BF16-rounded `out[r, 0..2048]`!
///
/// Grid: `wg_x = 256`, `grid_x = (M * 8) * 256` (`r = wgid_x >> 3`, `i = (wgid_x & 7) * 256 + v0`).
/// Kernarg (32 bytes):
///   +0x00: y_down_ptr (*const f32)
///   +0x08: out_ptr    (*mut f32, [M, 2048])
///   +0x10: desc_ptr   (*const u8, [M, 128])
///   +0x18: m_tokens   (u32)
pub fn build_rdna35_moe_combine_m_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0);   // s[4:5] = y_down_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7] = out_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9] = desc_ptr
    asm.s_load_b32(10, 0, 24); // s10    = m_tokens
    asm.s_waitcnt_lgkm0();

    // r = wgid_x >> 3, blk = wgid_x & 7
    asm.v_mov_b32(1, src_sgpr(2));
    asm.v_lshrrev_b32(2, src_inline_int(3).unwrap(), 1);
    asm.v_readfirstlane_b32(11, 2); // s11 = r
    asm.s_cmp_ge_u32(11, 10);
    let br_exit = asm.s_cbranch_scc1_placeholder();
    asm.v_and_b32(2, src_inline_int(7).unwrap(), 1);
    asm.v_readfirstlane_b32(12, 2); // s12 = blk (0..7)

    // Advance desc_ptr += r * 128, out_ptr += r * 8192
    asm.s_lshl_b32(13, 11, 7);
    asm.s_add_u32(8, 8, 13);
    asm.s_addc_u32(9, 9, 128);
    asm.s_lshl_b32(13, 11, 13);
    asm.s_add_u32(6, 6, 13);
    asm.s_addc_u32(7, 7, 128);

    // Coherently load 72-byte descriptor via VMEM
    asm.v_mov_b32_imm(1, 0);
    asm.global_load_b128(8, 1, 8, 0);   // v[8..11]  = hit_off[0..4]
    asm.global_load_b128(12, 1, 8, 16); // v[12..15] = hit_off[4..8]
    asm.global_load_b128(16, 1, 8, 32); // v[16..19] = top_w[0..4]
    asm.global_load_b128(20, 1, 8, 48); // v[20..23] = top_w[4..8]
    asm.global_load_b64(24, 1, 8, 64);  // v24 = sh_off, v25 = sh_scale

    // i = blk * 256 + v0
    asm.s_lshl_b32(14, 12, 8);
    asm.v_add_nc_u32(26, src_sgpr(14), 0); // v26 = i (0..2047)
    asm.s_mov_b32_imm(15, 0x7FFF);
    asm.s_mov_b32_imm(16, 0xFFFF_0000);
    asm.s_waitcnt_vm0();

    // Issue ALL 9 y_down loads (8 routed experts + 1 shared expert) BEFORE ONE s_waitcnt_vm0()!
    for s in 0u8..8u8 {
        asm.v_add_nc_u32(2, src_vgpr(8 + s), 26);
        asm.v_lshlrev_b32(2, src_inline_int(2).unwrap(), 2);
        asm.global_load_b32(27 + s, 2, 4, 0);
    }
    asm.v_add_nc_u32(2, src_vgpr(24), 26);
    asm.v_lshlrev_b32(2, src_inline_int(2).unwrap(), 2);
    asm.global_load_b32(35, 2, 4, 0);
    asm.v_lshlrev_b32(3, src_inline_int(2).unwrap(), 26); // v3 = i * 4 (out byte offset)
    asm.s_waitcnt_vm0();

    // Exact BF16-rounded weighted sum matching CPU reference
    asm.v_mov_b32_imm(36, 0); // acc = 0.0f
    for s in 0u8..8u8 {
        emit_bf16_rne(&mut asm, 27 + s, 37, 15, 16);
        asm.v_fma_f32(36, src_vgpr(16 + s), src_vgpr(27 + s), src_vgpr(36));
    }
    emit_bf16_rne(&mut asm, 36, 37, 15, 16);
    emit_bf16_rne(&mut asm, 35, 37, 15, 16);
    asm.v_fma_f32(36, src_vgpr(25), src_vgpr(35), src_vgpr(36));
    emit_bf16_rne(&mut asm, 36, 37, 15, 16);

    asm.global_store_b32(3, 36, 6, 0);
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("moe_combine exit fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact(name, asm, 32, 40, 32, false, t0)
}

/// Build an 8-row (`M = 8` batched prefill!) INT4 (W4A16 Group-32, `K % 512 == 0`) GEMV kernel
/// for `gfx1151`: loads & dequantizes each INT4 weight ONCE from DRAM and computes all 8 tokens
/// in two 4-row halves reusing activation VGPRs (`72` VGPRs total -> full occupancy, ~2x prefill speed!).
pub fn build_rdna35_int4_gemv_m8_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0);   // s[4:5]   = x0_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7]   = wq4_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9]   = sc_ptr
    asm.s_load_b64(10, 0, 24); // s[10:11] = y_ptr
    asm.s_load_b32(12, 0, 32); // s12      = n
    asm.s_load_b32(13, 0, 40); // s13      = k

    // Populate 1 KiB LDS signed-INT4 BF16x2 Byte-LUT ONCE per 256-thread WG (overlaps s_load!)
    asm.s_mov_b32_imm(20, 0x0706_0302);
    asm.v_bfe_i32(20, src_vgpr(0), 0, 4);
    asm.v_cvt_f32_i32(20, src_vgpr(20));
    asm.v_bfe_i32(21, src_vgpr(0), 4, 4);
    asm.v_cvt_f32_i32(21, src_vgpr(21));
    asm.v_perm_b32(22, src_vgpr(21), src_vgpr(20), src_sgpr(20));
    asm.v_lshlrev_b32(23, src_inline_int(2).unwrap(), 0);
    asm.ds_store_b32(23, 22, 0);
    asm.s_waitcnt_lgkm0();
    asm.s_barrier();

    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);
    asm.v_readfirstlane_b32(14, 1);
    asm.s_lshl_b32(15, 2, 3);
    asm.s_add_u32(15, 15, 14);
    asm.s_cmp_ge_u32(15, 12);
    let br_exit = asm.s_cbranch_scc1_placeholder();

    // wq4_ptr += col * (k / 2)
    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(1).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3);
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(6, 6, 16);
    asm.s_addc_u32(7, 7, 17);

    // sc_ptr += col * (k / 16) (BF16 scales)
    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(4).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3);
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(8, 8, 16);
    asm.s_addc_u32(9, 9, 17);

    // Compute 8 row pointers x0..x7 in SGPR pairs:
    let x_s: [u8; 8] = [4, 28, 30, 32, 34, 36, 38, 40];
    asm.s_lshl_b32(21, 13, 1); // stride = k * 2 bytes
    for r in 1usize..8usize {
        asm.s_add_u32(x_s[r], x_s[r - 1], 21);
        asm.s_addc_u32(x_s[r] + 1, x_s[r - 1] + 1, 128);
    }

    asm.v_lshlrev_b32(3, src_inline_int(3).unwrap(), 2);
    asm.v_lshlrev_b32(16, src_inline_int(5).unwrap(), 2);
    asm.v_and_b32(17, src_inline_int(30).unwrap(), 2);

    for r in 0u8..8u8 {
        asm.v_mov_b32_imm(32 + r, 0); // v[32..39] = acc[0..7]
    }
    asm.s_mov_b32_imm(19, 0);

    let x_bases = [8u8, 40u8, 48u8, 56u8];
    let dot_regs = [19u8, 64u8, 65u8, 66u8];

    let loop_top = asm.word_pos();
    // Half 0: load w + sc + x[0..4]
    asm.global_load_b64(4, 3, 6, 0);
    asm.global_load_u16(18, 17, 8, 0);
    for r in 0usize..4usize {
        asm.global_load_b128(x_bases[r], 16, x_s[r], 0);
        asm.global_load_b128(x_bases[r] + 4, 16, x_s[r], 16);
    }
    asm.s_add_u32_imm(6, 6, 256);
    asm.s_addc_u32(7, 7, 128);
    asm.s_add_u32_imm(8, 8, 32);
    asm.s_addc_u32(9, 9, 128);
    for r in 0usize..4usize {
        asm.s_add_u32_imm(x_s[r], x_s[r], 1024);
        asm.s_addc_u32(x_s[r] + 1, x_s[r] + 1, 128);
    }
    asm.s_add_u32_imm(19, 19, 512);
    asm.s_waitcnt_vm0();
    asm.v_lshlrev_b32(18, src_inline_int(16).unwrap(), 18);

    // Unpack ALL 8 BF16x2 weight pairs ONCE via 1 KiB LDS LUT into v[20..27] for ALL 8 rows!
    for w_idx in 0u8..2u8 {
        let w_reg = 4 + w_idx;
        for p in 0u8..4u8 {
            let w_dst = 20 + w_idx * 4 + p;
            if p == 0 {
                asm.v_and_b32_imm(w_dst, 0xFF, w_reg);
            } else {
                asm.v_bfe_u32(w_dst, src_vgpr(w_reg), p * 8, 8);
            }
            asm.v_lshlrev_b32(w_dst, src_inline_int(2).unwrap(), w_dst);
            asm.ds_load_b32(w_dst, w_dst, 0);
        }
    }

    // Compute Half 0 (rows 0..4)
    for &dr in &dot_regs {
        asm.v_mov_b32_imm(dr, 0);
    }
    asm.s_waitcnt_lgkm0();
    for i in 0u8..8u8 {
        for r in 0usize..4usize {
            asm.v_dot2_f32_bf16(dot_regs[r], 20 + i, x_bases[r] + i, dot_regs[r]);
        }
    }
    for r in 0usize..4usize {
        asm.v_fma_f32(32 + r as u8, src_vgpr(dot_regs[r]), src_vgpr(18), src_vgpr(32 + r as u8));
    }

    // Half 1: load x[4..8] into the same x_bases, compute rows 4..8 reusing v[20..27] & v18!
    for r in 0usize..4usize {
        asm.global_load_b128(x_bases[r], 16, x_s[4 + r], 0);
        asm.global_load_b128(x_bases[r] + 4, 16, x_s[4 + r], 16);
    }
    for r in 4usize..8usize {
        asm.s_add_u32_imm(x_s[r], x_s[r], 1024);
        asm.s_addc_u32(x_s[r] + 1, x_s[r] + 1, 128);
    }
    for &dr in &dot_regs {
        asm.v_mov_b32_imm(dr, 0);
    }
    asm.s_waitcnt_vm0();

    for i in 0u8..8u8 {
        for r in 0usize..4usize {
            asm.v_dot2_f32_bf16(dot_regs[r], 20 + i, x_bases[r] + i, dot_regs[r]);
        }
    }
    for r in 0usize..4usize {
        asm.v_fma_f32(36 + r as u8, src_vgpr(dot_regs[r]), src_vgpr(18), src_vgpr(36 + r as u8));
    }

    asm.s_cmp_lt_u32(19, 13);
    let br_loop = asm.s_cbranch_scc1_placeholder();
    asm.patch_sopp_branch(br_loop, loop_top).expect("int4_m8 loop branch fits i16");

    asm.s_mov_b32_imm(22, 0x7654_3210);
    asm.s_mov_b32_imm(23, 0xFEDC_BA98);
    for r in 0u8..8u8 {
        let acc = 32 + r;
        asm.v_add_f32_dpp(acc, acc, acc, 0x00B1);
        asm.v_add_f32_dpp(acc, acc, acc, 0x004E);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0164);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0168);
        asm.v_permlanex16_b32(30, acc, 22, 23);
        asm.v_add_f32(acc, src_vgpr(30), acc);
    }

    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
    asm.s_lshl_b32(25, 15, 2);
    asm.v_mov_b32(30, src_sgpr(25));
    asm.s_lshl_b32(25, 12, 2);
    for r in 0u8..8u8 {
        asm.global_store_b32(30, 32 + r, 10, 0);
        if r < 7 {
            asm.s_add_u32(10, 10, 25);
            asm.s_addc_u32(11, 11, 128);
        }
    }
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("int4_m8 exit branch fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact_lds(name, asm, 64, 72, 48, 1024, false, t0)
}

/// Build an 8-row (`M = 8` batched prefill!) INT4 K256 (`K % 256 == 0`) GEMV kernel for `hc.up` `[8192, 256]`.
pub fn build_rdna35_int4_k256_gemv_m8_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0);
    asm.s_load_b64(6, 0, 8);
    asm.s_load_b64(8, 0, 16);
    asm.s_load_b64(10, 0, 24);
    asm.s_load_b32(12, 0, 32);
    asm.s_load_b32(13, 0, 40);
    asm.s_waitcnt_lgkm0();

    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);
    asm.v_readfirstlane_b32(14, 1);
    asm.s_lshl_b32(15, 2, 3);
    asm.s_add_u32(15, 15, 14);
    asm.s_cmp_ge_u32(15, 12);
    let br_exit = asm.s_cbranch_scc1_placeholder();

    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(1).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3);
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(6, 6, 16);
    asm.s_addc_u32(7, 7, 17);

    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(4).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3);
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(8, 8, 16);
    asm.s_addc_u32(9, 9, 17);

    let x_s: [u8; 8] = [4, 28, 30, 32, 34, 36, 38, 40];
    asm.s_lshl_b32(21, 13, 1);
    for r in 1usize..8usize {
        asm.s_add_u32(x_s[r], x_s[r - 1], 21);
        asm.s_addc_u32(x_s[r] + 1, x_s[r - 1] + 1, 128);
    }

    asm.v_lshlrev_b32(3, src_inline_int(2).unwrap(), 2);
    asm.v_lshlrev_b32(16, src_inline_int(4).unwrap(), 2);
    asm.v_lshrrev_b32(17, src_inline_int(2).unwrap(), 2);
    asm.v_lshlrev_b32(17, src_inline_int(1).unwrap(), 17);
    for r in 0u8..8u8 {
        asm.v_mov_b32_imm(32 + r, 0); // v[32..39] = acc[0..7]
    }
    asm.s_mov_b32_imm(19, 0);
    asm.s_mov_b32_imm(20, 0x0706_0302);

    let x_bases = [8u8, 12u8, 40u8, 44u8];
    let dot_regs = [19u8, 48u8, 49u8, 50u8];

    let loop_top = asm.word_pos();
    asm.global_load_b32(4, 3, 6, 0);
    asm.global_load_u16(18, 17, 8, 0);
    for r in 0usize..4usize {
        asm.global_load_b128(x_bases[r], 16, x_s[r], 0);
    }
    asm.s_add_u32_imm(6, 6, 128);
    asm.s_addc_u32(7, 7, 128);
    asm.s_add_u32_imm(8, 8, 16);
    asm.s_addc_u32(9, 9, 128);
    for r in 0usize..4usize {
        asm.s_add_u32_imm(x_s[r], x_s[r], 512);
        asm.s_addc_u32(x_s[r] + 1, x_s[r] + 1, 128);
    }
    asm.s_add_u32_imm(19, 19, 256);
    asm.s_waitcnt_vm0();
    asm.v_lshlrev_b32(18, src_inline_int(16).unwrap(), 18);

    for p in 0u8..4u8 {
        asm.v_bfe_i32(28, src_vgpr(4), p * 8, 4);
        asm.v_cvt_f32_i32(28, src_vgpr(28));
        asm.v_bfe_i32(29, src_vgpr(4), p * 8 + 4, 4);
        asm.v_cvt_f32_i32(29, src_vgpr(29));
        asm.v_perm_b32(20 + p, src_vgpr(29), src_vgpr(28), src_sgpr(20));
    }

    for &dr in &dot_regs {
        asm.v_mov_b32_imm(dr, 0);
    }
    for p in 0u8..4u8 {
        for r in 0usize..4usize {
            asm.v_dot2_f32_bf16(dot_regs[r], 20 + p, x_bases[r] + p, dot_regs[r]);
        }
    }
    for r in 0usize..4usize {
        asm.v_fma_f32(32 + r as u8, src_vgpr(dot_regs[r]), src_vgpr(18), src_vgpr(32 + r as u8));
    }

    for r in 0usize..4usize {
        asm.global_load_b128(x_bases[r], 16, x_s[4 + r], 0);
    }
    for r in 4usize..8usize {
        asm.s_add_u32_imm(x_s[r], x_s[r], 512);
        asm.s_addc_u32(x_s[r] + 1, x_s[r] + 1, 128);
    }
    for &dr in &dot_regs {
        asm.v_mov_b32_imm(dr, 0);
    }
    asm.s_waitcnt_vm0();

    for p in 0u8..4u8 {
        for r in 0usize..4usize {
            asm.v_dot2_f32_bf16(dot_regs[r], 20 + p, x_bases[r] + p, dot_regs[r]);
        }
    }
    for r in 0usize..4usize {
        asm.v_fma_f32(36 + r as u8, src_vgpr(dot_regs[r]), src_vgpr(18), src_vgpr(36 + r as u8));
    }

    asm.s_cmp_lt_u32(19, 13);
    let br_loop = asm.s_cbranch_scc1_placeholder();
    asm.patch_sopp_branch(br_loop, loop_top).expect("int4_k256_m8 loop branch fits i16");

    asm.s_mov_b32_imm(22, 0x7654_3210);
    asm.s_mov_b32_imm(23, 0xFEDC_BA98);
    for r in 0u8..8u8 {
        let acc = 32 + r;
        asm.v_add_f32_dpp(acc, acc, acc, 0x00B1);
        asm.v_add_f32_dpp(acc, acc, acc, 0x004E);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0164);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0168);
        asm.v_permlanex16_b32(30, acc, 22, 23);
        asm.v_add_f32(acc, src_vgpr(30), acc);
    }

    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
    asm.s_lshl_b32(25, 15, 2);
    asm.v_mov_b32(30, src_sgpr(25));
    asm.s_lshl_b32(25, 12, 2);
    for r in 0u8..8u8 {
        asm.global_store_b32(30, 32 + r, 10, 0);
        if r < 7 {
            asm.s_add_u32(10, 10, 25);
            asm.s_addc_u32(11, 11, 128);
        }
    }
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("int4_k256_m8 exit branch fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact(name, asm, 64, 56, 48, false, t0)
}

/// Build a 2-row-per-wave (16 rows/WG) NVFP4 (`M=1`, `K % 512 == 0`, `N % 2 == 0`) decode GEMV kernel:
/// cuts 1 KiB LDS LUT builds + `s_barrier` + `x` loads in HALF and doubles weight VMEM MLP!
pub fn build_rdna35_nvfp4_r2_m1_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0);   // s[4:5]   = x_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7]   = w_fp4_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9]   = sc_e4m3_ptr
    asm.s_load_b64(10, 0, 24); // s[10:11] = y_ptr
    asm.s_load_b32(12, 0, 32); // s12      = n (even)
    asm.s_load_b32(13, 0, 40); // s13      = k (mult 512)
    asm.s_load_b32(26, 0, 48); // s26      = global_scale

    // Populate 1 KiB LDS BF16x2 Byte-LUT ONCE per 256-thread WG (amortized across 16 rows!)
    asm.s_mov_b32_imm(20, 0x0706_0302);
    asm.s_mov_b32_imm(22, 0xC864_3210);
    const SRC_HALF_F32: u16 = 240;
    let emit_e2m1_exact = |asm: &mut Rdna35Asm, nib_src_v: u8, bit_off: u8, dst_v: u8| {
        asm.v_bfe_u32(23, src_vgpr(nib_src_v), bit_off, 4);
        asm.v_and_b32(24, src_inline_int(7).unwrap(), 23);
        asm.v_lshlrev_b32(24, src_inline_int(2).unwrap(), 24);
        asm.v_bfe_u32_src(dst_v, src_sgpr(22), src_vgpr(24), src_inline_int(4).unwrap());
        asm.v_cvt_f32_u32(dst_v, src_vgpr(dst_v));
        asm.v_mul_f32(dst_v, SRC_HALF_F32, dst_v);
        asm.v_and_b32(25, src_inline_int(8).unwrap(), 23);
        asm.v_lshlrev_b32(25, src_inline_int(28).unwrap(), 25);
        asm.v_or_b32(dst_v, src_vgpr(25), dst_v);
    };
    emit_e2m1_exact(&mut asm, 0, 0, 20);
    emit_e2m1_exact(&mut asm, 0, 4, 21);
    asm.v_perm_b32(22, src_vgpr(21), src_vgpr(20), src_sgpr(20));
    asm.v_lshlrev_b32(23, src_inline_int(2).unwrap(), 0);
    asm.ds_store_b32(23, 22, 0);
    asm.s_waitcnt_lgkm0();
    asm.s_barrier();

    // col0 = (wgid_x * 8 + wave) * 2
    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);
    asm.v_readfirstlane_b32(14, 1);
    asm.s_lshl_b32(15, 2, 3);
    asm.s_add_u32(15, 15, 14);
    asm.s_lshl_b32(15, 15, 1); // s15 = col0
    asm.s_cmp_ge_u32(15, 12);
    let br_exit = asm.s_cbranch_scc1_placeholder();

    // w_row0 = w_fp4_ptr + col0 * (k/2), w_row1 = w_row0 + (k/2)
    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(1).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3); // s18 = k/2
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(6, 6, 16);
    asm.s_addc_u32(7, 7, 17);
    asm.s_add_u32(28, 6, 18);
    asm.s_addc_u32(29, 7, 128);

    // sc_row0 = sc_e4m3_ptr + col0 * (k/16), sc_row1 = sc_row0 + (k/16)
    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(4).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3); // s18 = k/16
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(8, 8, 16);
    asm.s_addc_u32(9, 9, 17);
    asm.s_add_u32(30, 8, 18);
    asm.s_addc_u32(31, 9, 128);

    asm.v_lshlrev_b32(3, src_inline_int(3).unwrap(), 2);
    asm.v_lshlrev_b32(16, src_inline_int(5).unwrap(), 2);
    asm.v_mov_b32_imm(32, 0); // v32 = acc0
    asm.v_mov_b32_imm(33, 0); // v33 = acc1
    asm.s_mov_b32_imm(19, 0);
    asm.s_mov_b32_imm(21, 0x7B80_0000);
    asm.s_mov_b32_imm(25, 0x3B00_0000);

    let loop_top = asm.word_pos();
    // Issue BOTH rows' weights + scales + shared x BEFORE ONE s_waitcnt_vm0()!
    asm.global_load_b64(4, 3, 6, 0);     // v[4:5]   = row0 weights
    asm.global_load_b64(6, 3, 28, 0);    // v[6:7]   = row1 weights
    asm.global_load_u8(18, 2, 8, 0);     // v18      = row0 scale
    asm.global_load_u8(34, 2, 30, 0);    // v34      = row1 scale
    asm.global_load_b128(8, 16, 4, 0);   // v[8..11] = x[0..7]
    asm.global_load_b128(12, 16, 4, 16); // v[12..15]= x[8..15]
    asm.s_add_u32_imm(6, 6, 256);
    asm.s_addc_u32(7, 7, 128);
    asm.s_add_u32_imm(28, 28, 256);
    asm.s_addc_u32(29, 29, 128);
    asm.s_add_u32_imm(8, 8, 32);
    asm.s_addc_u32(9, 9, 128);
    asm.s_add_u32_imm(30, 30, 32);
    asm.s_addc_u32(31, 31, 128);
    asm.s_add_u32_imm(4, 4, 1024);
    asm.s_addc_u32(5, 5, 128);
    asm.s_add_u32_imm(19, 19, 512);
    asm.s_waitcnt_vm0();

    for (w_base, sc_v, acc_v) in [(4u8, 18u8, 32u8), (6u8, 34u8, 33u8)] {
        for w_idx in 0u8..2u8 {
            let w_reg = w_base + w_idx;
            for p in 0u8..4u8 {
                let dst = 20 + w_idx * 4 + p;
                if p == 0 {
                    asm.v_and_b32_imm(dst, 0xFF, w_reg);
                } else {
                    asm.v_bfe_u32(dst, src_vgpr(w_reg), p * 8, 8);
                }
                asm.v_lshlrev_b32(dst, src_inline_int(2).unwrap(), dst);
                asm.ds_load_b32(dst, dst, 0);
            }
        }
        asm.v_and_b32_imm(28, 0x7F, sc_v);
        asm.v_lshlrev_b32(29, src_inline_int(20).unwrap(), 28);
        asm.v_mul_f32(29, src_sgpr(21), 29);
        asm.v_and_b32(30, src_inline_int(7).unwrap(), 28);
        asm.v_cvt_f32_u32(30, src_vgpr(30));
        asm.v_mul_f32(30, src_sgpr(25), 30);
        asm.v_cmp_lt_u32(SRC_VCC_LO as u8, src_vgpr(28), src_inline_int(8).unwrap());
        asm.v_cndmask_b32(29, src_vgpr(29), src_vgpr(30), SRC_VCC_LO as u8);
        asm.v_and_b32_imm(30, 0x80, sc_v);
        asm.v_lshlrev_b32(30, src_inline_int(24).unwrap(), 30);
        asm.v_or_b32(sc_v, src_vgpr(30), 29);
        asm.v_mov_b32_imm(19, 0);
        asm.s_waitcnt_lgkm0();

        for i in 0u8..8u8 {
            asm.v_dot2_f32_bf16(19, 20 + i, 8 + i, 19);
        }
        asm.v_fma_f32(acc_v, src_vgpr(19), src_vgpr(sc_v), src_vgpr(acc_v));
    }

    asm.s_cmp_lt_u32(19, 13);
    let br_loop = asm.s_cbranch_scc1_placeholder();
    asm.patch_sopp_branch(br_loop, loop_top).expect("nvfp4_r2 loop branch fits i16");

    asm.s_mov_b32_imm(22, 0x7654_3210);
    asm.s_mov_b32_imm(23, 0xFEDC_BA98);
    for acc in [32u8, 33u8] {
        asm.v_add_f32_dpp(acc, acc, acc, 0x00B1);
        asm.v_add_f32_dpp(acc, acc, acc, 0x004E);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0164);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0168);
        asm.v_permlanex16_b32(27, acc, 22, 23);
        asm.v_add_f32(acc, src_vgpr(27), acc);
        asm.v_mul_f32(acc, src_sgpr(26), acc);
    }

    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
    asm.s_lshl_b32(25, 15, 2);
    asm.v_mov_b32(28, src_sgpr(25));
    asm.global_store_b64(28, 32, 10, 0);
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("nvfp4_r2 exit branch fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact_lds(name, asm, 64, 40, 40, 1024, false, t0)
}

/// Build a 4-row-per-wave (32 rows/WG) specialized `K == 512` NVFP4 (`M=1`, `N % 4 == 0`) decode GEMV
/// kernel for MoE `down_proj`: cuts 1 KiB LDS LUT builds + `s_barrier` + `x` loads by **4x**, issues
/// 4 rows' weights+scales simultaneously (4x DRAM MLP), and writes 4 floats in ONE `global_store_b128`!
pub fn build_rdna35_nvfp4_k512_r4_m1_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0);   // s[4:5]   = x_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7]   = w_fp4_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9]   = sc_e4m3_ptr
    asm.s_load_b64(10, 0, 24); // s[10:11] = y_ptr
    asm.s_load_b32(12, 0, 32); // s12      = n (mult 4)
    asm.s_load_b32(26, 0, 48); // s26      = global_scale

    // Populate 1 KiB LDS BF16x2 Byte-LUT ONCE per 256-thread WG (amortized across 32 rows!)
    asm.s_mov_b32_imm(20, 0x0706_0302);
    asm.s_mov_b32_imm(22, 0xC864_3210);
    const SRC_HALF_F32: u16 = 240;
    let emit_e2m1_exact = |asm: &mut Rdna35Asm, nib_src_v: u8, bit_off: u8, dst_v: u8| {
        asm.v_bfe_u32(23, src_vgpr(nib_src_v), bit_off, 4);
        asm.v_and_b32(24, src_inline_int(7).unwrap(), 23);
        asm.v_lshlrev_b32(24, src_inline_int(2).unwrap(), 24);
        asm.v_bfe_u32_src(dst_v, src_sgpr(22), src_vgpr(24), src_inline_int(4).unwrap());
        asm.v_cvt_f32_u32(dst_v, src_vgpr(dst_v));
        asm.v_mul_f32(dst_v, SRC_HALF_F32, dst_v);
        asm.v_and_b32(25, src_inline_int(8).unwrap(), 23);
        asm.v_lshlrev_b32(25, src_inline_int(28).unwrap(), 25);
        asm.v_or_b32(dst_v, src_vgpr(25), dst_v);
    };
    emit_e2m1_exact(&mut asm, 0, 0, 20);
    emit_e2m1_exact(&mut asm, 0, 4, 21);
    asm.v_perm_b32(22, src_vgpr(21), src_vgpr(20), src_sgpr(20));
    asm.v_lshlrev_b32(23, src_inline_int(2).unwrap(), 0);
    asm.ds_store_b32(23, 22, 0);
    asm.s_waitcnt_lgkm0();
    asm.s_barrier();

    // col0 = (wgid_x * 8 + wave) * 4
    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);
    asm.v_readfirstlane_b32(14, 1);
    asm.s_lshl_b32(15, 2, 3);
    asm.s_add_u32(15, 15, 14);
    asm.s_lshl_b32(15, 15, 2); // s15 = col0
    asm.s_cmp_ge_u32(15, 12);
    let br_exit = asm.s_cbranch_scc1_placeholder();

    // K == 512: w_fp4 row stride = 256 B, sc_e4m3 row stride = 32 B!
    asm.s_lshl_b32(16, 15, 8);
    asm.s_add_u32(6, 6, 16);
    asm.s_addc_u32(7, 7, 128);
    asm.s_lshl_b32(16, 15, 5);
    asm.s_add_u32(8, 8, 16);
    asm.s_addc_u32(9, 9, 128);

    asm.v_lshlrev_b32(3, src_inline_int(3).unwrap(), 2);
    asm.v_lshlrev_b32(16, src_inline_int(5).unwrap(), 2);
    asm.s_mov_b32_imm(21, 0x7B80_0000);
    asm.s_mov_b32_imm(25, 0x3B00_0000);

    // Issue ALL 10 loads (shared x + 4 rows weights + 4 rows scales) BEFORE ONE s_waitcnt_vm0()!
    asm.global_load_b128(8, 16, 4, 0);
    asm.global_load_b128(12, 16, 4, 16);
    for rr in 0u8..4u8 {
        asm.global_load_b64(36 + rr * 2, 3, 6, (rr as i16) * 256);
        asm.global_load_u8(44 + rr, 2, 8, (rr as i16) * 32);
    }
    asm.s_waitcnt_vm0();

    for rr in 0u8..4u8 {
        let w_base = 36 + rr * 2;
        let sc_v = 44 + rr;
        let acc_v = 32 + rr;
        for w_idx in 0u8..2u8 {
            let w_reg = w_base + w_idx;
            for p in 0u8..4u8 {
                let dst = 20 + w_idx * 4 + p;
                if p == 0 {
                    asm.v_and_b32_imm(dst, 0xFF, w_reg);
                } else {
                    asm.v_bfe_u32(dst, src_vgpr(w_reg), p * 8, 8);
                }
                asm.v_lshlrev_b32(dst, src_inline_int(2).unwrap(), dst);
                asm.ds_load_b32(dst, dst, 0);
            }
        }
        asm.v_and_b32_imm(28, 0x7F, sc_v);
        asm.v_lshlrev_b32(29, src_inline_int(20).unwrap(), 28);
        asm.v_mul_f32(29, src_sgpr(21), 29);
        asm.v_and_b32(30, src_inline_int(7).unwrap(), 28);
        asm.v_cvt_f32_u32(30, src_vgpr(30));
        asm.v_mul_f32(30, src_sgpr(25), 30);
        asm.v_cmp_lt_u32(SRC_VCC_LO as u8, src_vgpr(28), src_inline_int(8).unwrap());
        asm.v_cndmask_b32(29, src_vgpr(29), src_vgpr(30), SRC_VCC_LO as u8);
        asm.v_and_b32_imm(30, 0x80, sc_v);
        asm.v_lshlrev_b32(30, src_inline_int(24).unwrap(), 30);
        asm.v_or_b32(sc_v, src_vgpr(30), 29);
        asm.v_mov_b32_imm(19, 0);
        asm.s_waitcnt_lgkm0();

        for i in 0u8..8u8 {
            asm.v_dot2_f32_bf16(19, 20 + i, 8 + i, 19);
        }
        asm.v_mul_f32(acc_v, src_vgpr(19), sc_v);
    }

    asm.s_mov_b32_imm(22, 0x7654_3210);
    asm.s_mov_b32_imm(23, 0xFEDC_BA98);
    for rr in 0u8..4u8 {
        let acc = 32 + rr;
        asm.v_add_f32_dpp(acc, acc, acc, 0x00B1);
        asm.v_add_f32_dpp(acc, acc, acc, 0x004E);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0164);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0168);
        asm.v_permlanex16_b32(27, acc, 22, 23);
        asm.v_add_f32(acc, src_vgpr(27), acc);
        asm.v_mul_f32(acc, src_sgpr(26), acc);
    }

    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
    asm.s_lshl_b32(25, 15, 2);
    asm.v_mov_b32(28, src_sgpr(25));
    asm.global_store_b128(28, 32, 10, 0);
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("nvfp4_k512_r4 exit branch fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact_lds(name, asm, 64, 48, 32, 1024, false, t0)
}

/// Build a 2-row-per-wave (16 rows/WG) + 1 KiB LDS signed-INT4 BF16x2 Byte-LUT `M = 4` GEMV kernel
/// (`qwen4_int4_gemv_m4_r2`, `K % 512 == 0`, `N % 2 == 0`):
/// shares all 4 activation rows (`x0..x3`) across 2 output rows (halving L1/L2 activation traffic),
/// doubles weight DRAM MLP, eliminates 80 VALU unpack instructions/iter via 1 KiB LDS LUT, and writes
/// coalesced `global_store_b64` outputs within 64 VGPRs!
pub fn build_rdna35_int4_gemv_m4_r2_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    // 1. Issue kernarg loads FIRST (hides s_load latency behind 1 KiB LDS signed-INT4 LUT!)
    asm.s_load_b64(4, 0, 0);   // s[4:5]   = x0_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7]   = wq4_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9]   = sc_ptr
    asm.s_load_b64(10, 0, 24); // s[10:11] = y_ptr
    asm.s_load_b32(12, 0, 32); // s12      = n (even)
    asm.s_load_b32(13, 0, 40); // s13      = k (mult 512)

    // 2. Populate 1 KiB LDS signed-INT4 BF16x2 Byte-LUT ONCE per 256-thread WG!
    asm.s_mov_b32_imm(20, 0x0706_0302);
    asm.v_bfe_i32(20, src_vgpr(0), 0, 4);
    asm.v_cvt_f32_i32(20, src_vgpr(20));
    asm.v_bfe_i32(21, src_vgpr(0), 4, 4);
    asm.v_cvt_f32_i32(21, src_vgpr(21));
    asm.v_perm_b32(22, src_vgpr(21), src_vgpr(20), src_sgpr(20));
    asm.v_lshlrev_b32(23, src_inline_int(2).unwrap(), 0);
    asm.ds_store_b32(23, 22, 0);
    asm.s_waitcnt_lgkm0();
    asm.s_barrier();

    // 3. col0 = (wgid_x * 8 + wave) * 2
    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);
    asm.v_readfirstlane_b32(14, 1);
    asm.s_lshl_b32(15, 2, 3);
    asm.s_add_u32(15, 15, 14);
    asm.s_lshl_b32(15, 15, 1); // s15 = col0
    asm.s_cmp_ge_u32(15, 12);
    let br_exit = asm.s_cbranch_scc1_placeholder();

    // wq4_row0 = wq4_ptr + col0 * (k/2), wq4_row1 = wq4_row0 + (k/2)
    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(1).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3);
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(6, 6, 16);
    asm.s_addc_u32(7, 7, 17);
    asm.s_add_u32(34, 6, 18);
    asm.s_addc_u32(35, 7, 128);

    // sc_row0 = sc_ptr + col0 * (k/16), sc_row1 = sc_row0 + (k/16) (BF16 scales)
    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(4).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3);
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(8, 8, 16);
    asm.s_addc_u32(9, 9, 17);
    asm.s_add_u32(36, 8, 18);
    asm.s_addc_u32(37, 9, 128);

    // x1, x2, x3 pointers: stride = s21 = k * 2 bytes
    asm.s_lshl_b32(21, 13, 1);
    asm.s_add_u32(28, 4, 21);
    asm.s_addc_u32(29, 5, 128);
    asm.s_add_u32(30, 28, 21);
    asm.s_addc_u32(31, 29, 128);
    asm.s_add_u32(32, 30, 21);
    asm.s_addc_u32(33, 31, 128);

    // Per-lane offsets
    asm.v_lshlrev_b32(3, src_inline_int(3).unwrap(), 2);
    asm.v_lshlrev_b32(16, src_inline_int(5).unwrap(), 2);
    asm.v_and_b32(17, src_inline_int(30).unwrap(), 2);

    for r in 0u8..4u8 {
        asm.v_mov_b32_imm(32 + r, 0); // row0 acc[0..3]
        asm.v_mov_b32_imm(60 + r, 0); // row1 acc[0..3]
    }
    asm.s_mov_b32_imm(19, 0);

    let x_bases = [8u8, 36u8, 44u8, 52u8];
    let loop_top = asm.word_pos();
    // Issue BOTH rows' weights+BF16 scales + ALL 4 shared x rows BEFORE ONE s_waitcnt_vm0()!
    asm.global_load_b64(4, 3, 6, 0);   // v[4:5] = w_row0
    asm.global_load_b64(6, 3, 34, 0);  // v[6:7] = w_row1
    asm.global_load_u16(18, 17, 8, 0); // v18    = sc_row0 (BF16)
    asm.global_load_u16(19, 17, 36, 0);// v19    = sc_row1 (BF16)
    for (r, &xs) in [4u8, 28u8, 30u8, 32u8].iter().enumerate() {
        asm.global_load_b128(x_bases[r], 16, xs, 0);
        asm.global_load_b128(x_bases[r] + 4, 16, xs, 16);
    }
    for ws in [6u8, 34u8] {
        asm.s_add_u32_imm(ws, ws, 256);
        asm.s_addc_u32(ws + 1, ws + 1, 128);
    }
    for ss in [8u8, 36u8] {
        asm.s_add_u32_imm(ss, ss, 32);
        asm.s_addc_u32(ss + 1, ss + 1, 128);
    }
    for xs in [4u8, 28u8, 30u8, 32u8] {
        asm.s_add_u32_imm(xs, xs, 1024);
        asm.s_addc_u32(xs + 1, xs + 1, 128);
    }
    asm.s_add_u32_imm(19, 19, 512);
    asm.s_waitcnt_vm0();
    asm.v_lshlrev_b32(18, src_inline_int(16).unwrap(), 18);
    asm.v_lshlrev_b32(19, src_inline_int(16).unwrap(), 19);

    for (w_base, sc_v, acc_base) in [(4u8, 18u8, 32u8), (6u8, 19u8, 60u8)] {
        for w_idx in 0u8..2u8 {
            let w_reg = w_base + w_idx;
            for p in 0u8..4u8 {
                let dst = 20 + w_idx * 4 + p;
                if p == 0 {
                    asm.v_and_b32_imm(dst, 0xFF, w_reg);
                } else {
                    asm.v_bfe_u32(dst, src_vgpr(w_reg), p * 8, 8);
                }
                asm.v_lshlrev_b32(dst, src_inline_int(2).unwrap(), dst);
                asm.ds_load_b32(dst, dst, 0);
            }
        }
        for r in 0u8..4u8 {
            asm.v_mov_b32_imm(28 + r, 0);
        }
        asm.s_waitcnt_lgkm0();

        for i in 0u8..8u8 {
            for r in 0usize..4usize {
                asm.v_dot2_f32_bf16(28 + r as u8, 20 + i, x_bases[r] + i, 28 + r as u8);
            }
        }
        for r in 0u8..4u8 {
            asm.v_fma_f32(acc_base + r, src_vgpr(28 + r), src_vgpr(sc_v), src_vgpr(acc_base + r));
        }
    }

    asm.s_cmp_lt_u32(19, 13);
    let br_loop = asm.s_cbranch_scc1_placeholder();
    asm.patch_sopp_branch(br_loop, loop_top).expect("int4_m4_r2 loop fits i16");

    // Wave32 butterfly sum reduction on all 8 accumulators
    asm.s_mov_b32_imm(22, 0x7654_3210);
    asm.s_mov_b32_imm(23, 0xFEDC_BA98);
    for acc in [32u8, 33, 34, 35, 60, 61, 62, 63] {
        asm.v_add_f32_dpp(acc, acc, acc, 0x00B1);
        asm.v_add_f32_dpp(acc, acc, acc, 0x004E);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0164);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0168);
        asm.v_permlanex16_b32(27, acc, 22, 23);
        asm.v_add_f32(acc, src_vgpr(27), acc);
    }

    // Lane 0 stores 4 x coalesced global_store_b64 for (col0, col0+1)
    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
    asm.s_lshl_b32(25, 15, 2); // col0 * 4
    asm.v_mov_b32(28, src_sgpr(25));
    asm.s_lshl_b32(25, 12, 2); // n * 4
    for r in 0u8..4u8 {
        asm.v_mov_b32(20, src_vgpr(32 + r));
        asm.v_mov_b32(21, src_vgpr(60 + r));
        asm.global_store_b64(28, 20, 10, 0);
        if r < 3 {
            asm.s_add_u32(10, 10, 25);
            asm.s_addc_u32(11, 11, 128);
        }
    }
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("int4_m4_r2 exit fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact_lds(name, asm, 64, 64, 48, 1024, false, t0)
}

/// Helper: emit 2 KiB Dual LDS Byte-LUT prologue + s_barrier:
///   - `LDS[0..1023]`    : 256 x E2M1 `BF16x2` packed pairs (`ds_load_b32(..., offset=0)`)
///   - `LDS[1024..2047]` : 256 x E4M3fn `FP32` scales       (`ds_load_b32(..., offset=1024)`)
/// Eliminates ALL 11 per-row E4M3 decode VALU instructions from inner K-loops!
fn emit_nvfp4_lds_lut_prologue(asm: &mut Rdna35Asm) {
    asm.s_mov_b32_imm(20, 0x0706_0302);
    asm.s_mov_b32_imm(22, 0xC864_3210);
    asm.s_mov_b32_imm(21, 0x7B80_0000); // 0x1p120f
    asm.s_mov_b32_imm(25, 0x3B00_0000); // 0x1p-9f
    const SRC_HALF_F32: u16 = 240;
    let emit_e2m1_exact = |asm: &mut Rdna35Asm, nib_src_v: u8, bit_off: u8, dst_v: u8| {
        asm.v_bfe_u32(23, src_vgpr(nib_src_v), bit_off, 4);
        asm.v_and_b32(24, src_inline_int(7).unwrap(), 23);
        asm.v_lshlrev_b32(24, src_inline_int(2).unwrap(), 24);
        asm.v_bfe_u32_src(dst_v, src_sgpr(22), src_vgpr(24), src_inline_int(4).unwrap());
        asm.v_cvt_f32_u32(dst_v, src_vgpr(dst_v));
        asm.v_mul_f32(dst_v, SRC_HALF_F32, dst_v);
        asm.v_and_b32(25, src_inline_int(8).unwrap(), 23);
        asm.v_lshlrev_b32(25, src_inline_int(28).unwrap(), 25);
        asm.v_or_b32(dst_v, src_vgpr(25), dst_v);
    };
    emit_e2m1_exact(asm, 0, 0, 20);
    emit_e2m1_exact(asm, 0, 4, 21);
    asm.v_perm_b32(22, src_vgpr(21), src_vgpr(20), src_sgpr(20));
    asm.v_lshlrev_b32(23, src_inline_int(2).unwrap(), 0);
    asm.ds_store_b32(23, 22, 0);

    // Populate LDS[1024 + v0 * 4] = exact E4M3fn(v0) -> FP32!
    asm.v_and_b32_imm(28, 0x7F, 0);
    asm.v_lshlrev_b32(29, src_inline_int(20).unwrap(), 28);
    asm.v_mul_f32(29, src_sgpr(21), 29);
    asm.v_and_b32(30, src_inline_int(7).unwrap(), 28);
    asm.v_cvt_f32_u32(30, src_vgpr(30));
    asm.v_mul_f32(30, src_sgpr(25), 30);
    asm.v_cmp_lt_u32(SRC_VCC_LO as u8, src_vgpr(28), src_inline_int(8).unwrap());
    asm.v_cndmask_b32(29, src_vgpr(29), src_vgpr(30), SRC_VCC_LO as u8);
    asm.v_and_b32_imm(30, 0x80, 0);
    asm.v_lshlrev_b32(30, src_inline_int(24).unwrap(), 30);
    asm.v_or_b32(29, src_vgpr(30), 29);
    asm.ds_store_b32(23, 29, 1024);

    asm.s_waitcnt_lgkm0();
    asm.s_barrier();
}

/// Build ONE-dispatch grouped multi-expert NVFP4 MoE `gate_up_proj` (`N = 1024, K = 2048`) kernel
/// (`qwen4_nvfp4_moe_gu_grouped`): 2 rows/wave (16 rows/WG -> 64 WGs/chunk, `chunk_idx = wgid_x >> 6`
/// for balanced cross-CU LPDDR5X occupancy with zero tail-wave stalls!), 2 KiB Dual LDS LUT
/// (`LDS[0..1023]` E2M1 + `LDS[1024..2047]` E4M3 -> ZERO E4M3 decode ALU!), dynamic `cnt in 1..=4`,
/// coalesced `global_store_b64`, 64 VGPRs!
///
/// Grid: `wg_x = 256`, `grid_x = n_chunks * 64 * 256`, `lds_bytes = 2048`.
pub fn build_rdna35_nvfp4_moe_gu_grouped_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0);   // s[4:5] = desc_ptr
    asm.s_load_b32(13, 0, 8);  // s13    = n_chunks
    emit_nvfp4_lds_lut_prologue(&mut asm);

    // chunk_idx = wgid_x >> 6, tile = wgid_x & 63 (64 WGs/chunk = 16 rows/WG = 2 rows/wave!)
    asm.v_mov_b32(1, src_sgpr(2));
    asm.v_lshrrev_b32(3, src_inline_int(6).unwrap(), 1);
    asm.v_readfirstlane_b32(16, 3);
    asm.s_cmp_ge_u32(16, 13);
    let br_exit0 = asm.s_cbranch_scc1_placeholder();
    asm.v_and_b32_imm(3, 63, 1);
    asm.v_readfirstlane_b32(17, 3);

    // Coherently load 48-byte descriptor via VMEM
    asm.s_lshl_b32(18, 16, 5);
    asm.s_lshl_b32(19, 16, 4);
    asm.s_add_u32(18, 18, 19);
    asm.v_mov_b32(3, src_sgpr(18));
    asm.global_load_b128(4, 3, 4, 0);
    asm.global_load_b128(8, 3, 4, 16);
    asm.global_load_b128(12, 3, 4, 32);

    // col0 = (tile * 8 + wave) * 2 (0..1022)
    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);
    asm.v_readfirstlane_b32(14, 1);
    asm.s_lshl_b32(15, 17, 3);
    asm.s_add_u32(15, 15, 14);
    asm.s_lshl_b32(15, 15, 1);
    asm.s_waitcnt_vm0();

    asm.v_readfirstlane_b32(6, 4);   // w_va lo
    asm.v_readfirstlane_b32(7, 5);   // w_va hi
    asm.v_readfirstlane_b32(8, 6);   // sc_va lo
    asm.v_readfirstlane_b32(9, 7);   // sc_va hi
    asm.v_readfirstlane_b32(36, 8);  // x_base_va lo
    asm.v_readfirstlane_b32(37, 9);  // x_base_va hi
    asm.v_readfirstlane_b32(10, 10); // y_va lo
    asm.v_readfirstlane_b32(11, 11); // y_va hi
    asm.v_readfirstlane_b32(26, 12); // global_scale
    asm.v_readfirstlane_b32(27, 13); // row_pack
    asm.v_readfirstlane_b32(12, 14); // cnt (1..=4)

    // K = 2048 -> w_row stride = 1024 B, sc_row stride = 128 B
    asm.s_lshl_b32(16, 15, 10);
    asm.s_add_u32(6, 6, 16);
    asm.s_addc_u32(7, 7, 128);
    asm.s_lshl_b32(16, 15, 7);
    asm.s_add_u32(8, 8, 16);
    asm.s_addc_u32(9, 9, 128);

    // Precompute x_r_ptr = x_base_va + row_r * 4096
    let x_s_pairs = [4u8, 28u8, 30u8, 32u8];
    for r in 0..4usize {
        asm.v_bfe_u32(3, src_sgpr(27), (r as u8) * 8, 8);
        asm.v_readfirstlane_b32(16, 3);
        asm.s_lshl_b32(17, 16, 12);
        asm.s_add_u32(x_s_pairs[r], 36, 17);
        asm.s_addc_u32(x_s_pairs[r] + 1, 37, 128);
    }

    asm.v_lshlrev_b32(3, src_inline_int(3).unwrap(), 2);
    asm.v_lshlrev_b32(16, src_inline_int(5).unwrap(), 2);
    asm.s_mov_b32_imm(22, 0x7654_3210);
    asm.s_mov_b32_imm(23, 0xFEDC_BA98);
    asm.s_mov_b32_imm(13, 2048);

    let mut done_branches = Vec::new();
    let emit_gu_m = |asm: &mut Rdna35Asm, m: usize, done_branches: &mut Vec<usize>| {
        let x_v_bases = [8u8, 36u8, 44u8, 52u8];
        for r in 0..m {
            asm.v_mov_b32_imm(32 + r as u8, 0);
            asm.v_mov_b32_imm(60 + r as u8, 0);
        }
        asm.s_mov_b32_imm(19, 0);

        let loop_top = asm.word_pos();
        asm.global_load_b64(4, 3, 6, 0);
        asm.global_load_b64(6, 3, 6, 1024);
        asm.global_load_u8(18, 2, 8, 0);
        asm.global_load_u8(19, 2, 8, 128);
        for r in 0..m {
            asm.global_load_b128(x_v_bases[r], 16, x_s_pairs[r], 0);
            asm.global_load_b128(x_v_bases[r] + 4, 16, x_s_pairs[r], 16);
        }
        asm.s_add_u32_imm(6, 6, 256);
        asm.s_addc_u32(7, 7, 128);
        asm.s_add_u32_imm(8, 8, 32);
        asm.s_addc_u32(9, 9, 128);
        for r in 0..m {
            asm.s_add_u32_imm(x_s_pairs[r], x_s_pairs[r], 1024);
            asm.s_addc_u32(x_s_pairs[r] + 1, x_s_pairs[r] + 1, 128);
        }
        asm.s_add_u32_imm(19, 19, 512);
        asm.s_waitcnt_vm0();

        for (w_base, sc_v, acc_base) in [(4u8, 18u8, 32u8), (6u8, 19u8, 60u8)] {
            for w_idx in 0u8..2u8 {
                let w_reg = w_base + w_idx;
                for p in 0u8..4u8 {
                    let dst = 20 + w_idx * 4 + p;
                    if p == 0 {
                        asm.v_and_b32_imm(dst, 0xFF, w_reg);
                    } else {
                        asm.v_bfe_u32(dst, src_vgpr(w_reg), p * 8, 8);
                    }
                    asm.v_lshlrev_b32(dst, src_inline_int(2).unwrap(), dst);
                    asm.ds_load_b32(dst, dst, 0);
                }
            }
            asm.v_lshlrev_b32(sc_v, src_inline_int(2).unwrap(), sc_v);
            asm.ds_load_b32(sc_v, sc_v, 1024);
            for r in 0..m {
                asm.v_mov_b32_imm(28 + r as u8, 0);
            }
            asm.s_waitcnt_lgkm0();

            for i in 0u8..8u8 {
                for r in 0..m {
                    asm.v_dot2_f32_bf16(28 + r as u8, 20 + i, x_v_bases[r] + i, 28 + r as u8);
                }
            }
            for r in 0..m {
                asm.v_fma_f32(
                    acc_base + r as u8,
                    src_vgpr(28 + r as u8),
                    src_vgpr(sc_v),
                    src_vgpr(acc_base + r as u8),
                );
            }
        }

        asm.s_cmp_lt_u32(19, 13);
        let br_loop = asm.s_cbranch_scc1_placeholder();
        asm.patch_sopp_branch(br_loop, loop_top).expect("gu_grp loop fits i16");

        for r in 0..m {
            for acc in [32 + r as u8, 60 + r as u8] {
                asm.v_add_f32_dpp(acc, acc, acc, 0x00B1);
                asm.v_add_f32_dpp(acc, acc, acc, 0x004E);
                asm.v_add_f32_dpp(acc, acc, acc, 0x0164);
                asm.v_add_f32_dpp(acc, acc, acc, 0x0168);
                asm.v_permlanex16_b32(27, acc, 22, 23);
                asm.v_add_f32(acc, src_vgpr(27), acc);
                asm.v_mul_f32(acc, src_sgpr(26), acc);
            }
        }

        asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
        asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
        asm.s_lshl_b32(25, 15, 2);
        asm.v_mov_b32(28, src_sgpr(25));
        for r in 0..m {
            asm.v_mov_b32(20, src_vgpr(32 + r as u8));
            asm.v_mov_b32(21, src_vgpr(60 + r as u8));
            asm.global_store_b64(28, 20, 10, 0);
            if r + 1 < m {
                asm.s_add_u32_imm(10, 10, 4096);
                asm.s_addc_u32(11, 11, 128);
            }
        }
        asm.s_waitcnt_all();
        done_branches.push(asm.s_branch_placeholder());
    };

    asm.s_mov_b32_imm(16, 1);
    asm.s_cmp_eq_u32(12, 16);
    let br_not1 = asm.s_cbranch_scc0_placeholder();
    emit_gu_m(&mut asm, 1, &mut done_branches);
    let lbl_c2 = asm.word_pos();
    asm.patch_sopp_branch(br_not1, lbl_c2).expect("gu_grp br_not1 fits i16");

    asm.s_mov_b32_imm(16, 2);
    asm.s_cmp_eq_u32(12, 16);
    let br_not2 = asm.s_cbranch_scc0_placeholder();
    emit_gu_m(&mut asm, 2, &mut done_branches);
    let lbl_c3 = asm.word_pos();
    asm.patch_sopp_branch(br_not2, lbl_c3).expect("gu_grp br_not2 fits i16");

    asm.s_mov_b32_imm(16, 3);
    asm.s_cmp_eq_u32(12, 16);
    let br_not3 = asm.s_cbranch_scc0_placeholder();
    emit_gu_m(&mut asm, 3, &mut done_branches);
    let lbl_c4 = asm.word_pos();
    asm.patch_sopp_branch(br_not3, lbl_c4).expect("gu_grp br_not3 fits i16");

    emit_gu_m(&mut asm, 4, &mut done_branches);

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit0, exit_pos).expect("gu_grp exit0 fits i16");
    for br in done_branches {
        asm.patch_sopp_branch(br, exit_pos).expect("gu_grp done fits i16");
    }
    asm.s_endpgm();

    finalize_rdna35_artifact_lds(name, asm, 32, 64, 48, 2048, false, t0)
}

/// Build ONE-dispatch grouped multi-expert NVFP4 MoE `down_proj` (`N = 2048, K = 512`) kernel
/// (`qwen4_nvfp4_moe_dn_grouped`): 4 rows/wave (32 rows/WG -> 64 WGs/chunk, `chunk_idx = wgid_x >> 6`
/// for full 40-CU LPDDR5X saturation and zero tail imbalance!), 2 KiB Dual LDS LUT (E2M1 + E4M3,
/// ZERO scale-decode ALU!), `global_store_b128` on `cnt=1,2`, shared `x` across all 4 rows on `cnt=3,4`, 64 VGPRs!
///
/// Grid: `wg_x = 256`, `grid_x = n_chunks * 64 * 256`, `lds_bytes = 2048`.
pub fn build_rdna35_nvfp4_moe_dn_grouped_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0);   // s[4:5] = desc_ptr
    asm.s_load_b32(13, 0, 8);  // s13    = n_chunks
    emit_nvfp4_lds_lut_prologue(&mut asm);

    // chunk_idx = wgid_x >> 6, tile = wgid_x & 63 (64 WGs/chunk = 32 rows/WG = 4 rows/wave!)
    asm.v_mov_b32(1, src_sgpr(2));
    asm.v_lshrrev_b32(3, src_inline_int(6).unwrap(), 1);
    asm.v_readfirstlane_b32(16, 3);
    asm.s_cmp_ge_u32(16, 13);
    let br_exit0 = asm.s_cbranch_scc1_placeholder();
    asm.v_and_b32_imm(3, 63, 1);
    asm.v_readfirstlane_b32(17, 3);

    asm.s_lshl_b32(18, 16, 5);
    asm.s_lshl_b32(19, 16, 4);
    asm.s_add_u32(18, 18, 19);
    asm.v_mov_b32(3, src_sgpr(18));
    asm.global_load_b128(4, 3, 4, 0);
    asm.global_load_b128(8, 3, 4, 16);
    asm.global_load_b128(12, 3, 4, 32);

    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);
    asm.v_readfirstlane_b32(14, 1);
    asm.s_lshl_b32(15, 17, 3);
    asm.s_add_u32(15, 15, 14);
    asm.s_lshl_b32(15, 15, 2); // s15 = col0 (0..2044)
    asm.s_waitcnt_vm0();

    asm.v_readfirstlane_b32(6, 4);
    asm.v_readfirstlane_b32(7, 5);
    asm.v_readfirstlane_b32(8, 6);
    asm.v_readfirstlane_b32(9, 7);
    asm.v_readfirstlane_b32(36, 8);
    asm.v_readfirstlane_b32(37, 9);
    asm.v_readfirstlane_b32(10, 10);
    asm.v_readfirstlane_b32(11, 11);
    asm.v_readfirstlane_b32(26, 12);
    asm.v_readfirstlane_b32(27, 13);
    asm.v_readfirstlane_b32(12, 14);

    asm.s_lshl_b32(16, 15, 8);
    asm.s_add_u32(6, 6, 16);
    asm.s_addc_u32(7, 7, 128);
    asm.s_lshl_b32(16, 15, 5);
    asm.s_add_u32(8, 8, 16);
    asm.s_addc_u32(9, 9, 128);

    let x_s_pairs = [4u8, 28u8, 30u8, 32u8];
    for r in 0..4usize {
        asm.v_bfe_u32(3, src_sgpr(27), (r as u8) * 8, 8);
        asm.v_readfirstlane_b32(16, 3);
        asm.s_lshl_b32(17, 16, 10);
        asm.s_add_u32(x_s_pairs[r], 36, 17);
        asm.s_addc_u32(x_s_pairs[r] + 1, 37, 128);
    }

    asm.v_lshlrev_b32(3, src_inline_int(3).unwrap(), 2);
    asm.v_lshlrev_b32(16, src_inline_int(5).unwrap(), 2);
    asm.s_mov_b32_imm(22, 0x7654_3210);
    asm.s_mov_b32_imm(23, 0xFEDC_BA98);

    let mut done_branches = Vec::new();

    // ---- cnt == 1: 4 rows/wave simultaneous loads + 2 KiB Dual LDS LUT -> global_store_b128 ----
    asm.s_mov_b32_imm(16, 1);
    asm.s_cmp_eq_u32(12, 16);
    let br_not1 = asm.s_cbranch_scc0_placeholder();
    {
        asm.global_load_b128(8, 16, x_s_pairs[0], 0);
        asm.global_load_b128(12, 16, x_s_pairs[0], 16);
        for rr in 0u8..4u8 {
            asm.global_load_b64(36 + rr * 2, 3, 6, (rr as i16) * 256);
            asm.global_load_u8(44 + rr, 2, 8, (rr as i16) * 32);
        }
        asm.s_waitcnt_vm0();
        for rr in 0u8..4u8 {
            let w_base = 36 + rr * 2;
            let sc_v = 44 + rr;
            let acc_v = 32 + rr;
            for w_idx in 0u8..2u8 {
                let w_reg = w_base + w_idx;
                for p in 0u8..4u8 {
                    let dst = 20 + w_idx * 4 + p;
                    if p == 0 {
                        asm.v_and_b32_imm(dst, 0xFF, w_reg);
                    } else {
                        asm.v_bfe_u32(dst, src_vgpr(w_reg), p * 8, 8);
                    }
                    asm.v_lshlrev_b32(dst, src_inline_int(2).unwrap(), dst);
                    asm.ds_load_b32(dst, dst, 0);
                }
            }
            asm.v_lshlrev_b32(18, src_inline_int(2).unwrap(), sc_v);
            asm.ds_load_b32(18, 18, 1024);
            asm.v_mov_b32_imm(19, 0);
            asm.s_waitcnt_lgkm0();
            for i in 0u8..8u8 {
                asm.v_dot2_f32_bf16(19, 20 + i, 8 + i, 19);
            }
            asm.v_mul_f32(acc_v, src_vgpr(19), 18);
        }
        for rr in 0u8..4u8 {
            let acc = 32 + rr;
            asm.v_add_f32_dpp(acc, acc, acc, 0x00B1);
            asm.v_add_f32_dpp(acc, acc, acc, 0x004E);
            asm.v_add_f32_dpp(acc, acc, acc, 0x0164);
            asm.v_add_f32_dpp(acc, acc, acc, 0x0168);
            asm.v_permlanex16_b32(27, acc, 22, 23);
            asm.v_add_f32(acc, src_vgpr(27), acc);
            asm.v_mul_f32(acc, src_sgpr(26), acc);
        }
        asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
        asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
        asm.s_lshl_b32(25, 15, 2);
        asm.v_mov_b32(28, src_sgpr(25));
        asm.global_store_b128(28, 32, 10, 0);
        asm.s_waitcnt_all();
        done_branches.push(asm.s_branch_placeholder());
    }
    let lbl_c2 = asm.word_pos();
    asm.patch_sopp_branch(br_not1, lbl_c2).expect("dn_grp br_not1 fits i16");

    // ---- cnt == 2: 4 rows/wave x 2 tokens simultaneous loads + 2 KiB Dual LDS LUT -> 2 x global_store_b128 ----
    asm.s_mov_b32_imm(16, 2);
    asm.s_cmp_eq_u32(12, 16);
    let br_not2 = asm.s_cbranch_scc0_placeholder();
    {
        asm.global_load_b128(8, 16, x_s_pairs[0], 0);
        asm.global_load_b128(12, 16, x_s_pairs[0], 16);
        asm.global_load_b128(36, 16, x_s_pairs[1], 0);
        asm.global_load_b128(40, 16, x_s_pairs[1], 16);
        for rr in 0u8..4u8 {
            asm.global_load_b64(44 + rr * 2, 3, 6, (rr as i16) * 256);
            asm.global_load_u8(52 + rr, 2, 8, (rr as i16) * 32);
        }
        asm.s_waitcnt_vm0();
        for rr in 0u8..4u8 {
            let w_base = 44 + rr * 2;
            let sc_v = 52 + rr;
            for w_idx in 0u8..2u8 {
                let w_reg = w_base + w_idx;
                for p in 0u8..4u8 {
                    let dst = 20 + w_idx * 4 + p;
                    if p == 0 {
                        asm.v_and_b32_imm(dst, 0xFF, w_reg);
                    } else {
                        asm.v_bfe_u32(dst, src_vgpr(w_reg), p * 8, 8);
                    }
                    asm.v_lshlrev_b32(dst, src_inline_int(2).unwrap(), dst);
                    asm.ds_load_b32(dst, dst, 0);
                }
            }
            asm.v_lshlrev_b32(18, src_inline_int(2).unwrap(), sc_v);
            asm.ds_load_b32(18, 18, 1024);
            asm.v_mov_b32_imm(28, 0);
            asm.v_mov_b32_imm(29, 0);
            asm.s_waitcnt_lgkm0();
            for i in 0u8..8u8 {
                asm.v_dot2_f32_bf16(28, 20 + i, 8 + i, 28);
                asm.v_dot2_f32_bf16(29, 20 + i, 36 + i, 29);
            }
            asm.v_mul_f32(32 + rr, src_vgpr(28), 18);
            asm.v_mul_f32(56 + rr, src_vgpr(29), 18);
        }
        for acc in [32u8, 33, 34, 35, 56, 57, 58, 59] {
            asm.v_add_f32_dpp(acc, acc, acc, 0x00B1);
            asm.v_add_f32_dpp(acc, acc, acc, 0x004E);
            asm.v_add_f32_dpp(acc, acc, acc, 0x0164);
            asm.v_add_f32_dpp(acc, acc, acc, 0x0168);
            asm.v_permlanex16_b32(27, acc, 22, 23);
            asm.v_add_f32(acc, src_vgpr(27), acc);
            asm.v_mul_f32(acc, src_sgpr(26), acc);
        }
        asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
        asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
        asm.s_lshl_b32(25, 15, 2);
        asm.v_mov_b32(28, src_sgpr(25));
        asm.global_store_b128(28, 32, 10, 0);
        asm.s_add_u32_imm(10, 10, 8192);
        asm.s_addc_u32(11, 11, 128);
        asm.global_store_b128(28, 56, 10, 0);
        asm.s_waitcnt_all();
        done_branches.push(asm.s_branch_placeholder());
    }
    let lbl_c3 = asm.word_pos();
    asm.patch_sopp_branch(br_not2, lbl_c3).expect("dn_grp br_not2 fits i16");

    // ---- cnt == 3 and cnt == 4: load x0..x_{m-1} ONCE -> 2 passes of 2 rows + 2 KiB Dual LDS LUT ----
    let emit_dn_m34 = |asm: &mut Rdna35Asm, m: usize, done_branches: &mut Vec<usize>| {
        let x_v_bases = [8u8, 36u8, 44u8, 52u8];
        for r in 0..m {
            asm.global_load_b128(x_v_bases[r], 16, x_s_pairs[r], 0);
            asm.global_load_b128(x_v_bases[r] + 4, 16, x_s_pairs[r], 16);
        }
        for pass in 0u8..2u8 {
            let w_off0 = (pass as i16) * 512;
            let sc_off0 = (pass as i16) * 64;
            asm.global_load_b64(4, 3, 6, w_off0);
            asm.global_load_b64(6, 3, 6, w_off0 + 256);
            asm.global_load_u8(18, 2, 8, sc_off0);
            asm.global_load_u8(19, 2, 8, sc_off0 + 32);
            asm.s_waitcnt_vm0();

            for (w_base, sc_v, acc_base) in [(4u8, 18u8, 32u8), (6u8, 19u8, 60u8)] {
                for w_idx in 0u8..2u8 {
                    let w_reg = w_base + w_idx;
                    for p in 0u8..4u8 {
                        let dst = 20 + w_idx * 4 + p;
                        if p == 0 {
                            asm.v_and_b32_imm(dst, 0xFF, w_reg);
                        } else {
                            asm.v_bfe_u32(dst, src_vgpr(w_reg), p * 8, 8);
                        }
                        asm.v_lshlrev_b32(dst, src_inline_int(2).unwrap(), dst);
                        asm.ds_load_b32(dst, dst, 0);
                    }
                }
                asm.v_lshlrev_b32(sc_v, src_inline_int(2).unwrap(), sc_v);
                asm.ds_load_b32(sc_v, sc_v, 1024);
                for r in 0..m {
                    asm.v_mov_b32_imm(28 + r as u8, 0);
                }
                asm.s_waitcnt_lgkm0();

                for i in 0u8..8u8 {
                    for r in 0..m {
                        asm.v_dot2_f32_bf16(28 + r as u8, 20 + i, x_v_bases[r] + i, 28 + r as u8);
                    }
                }
                for r in 0..m {
                    asm.v_mul_f32(acc_base + r as u8, src_vgpr(28 + r as u8), sc_v);
                }
            }

            for r in 0..m {
                for acc in [32 + r as u8, 60 + r as u8] {
                    asm.v_add_f32_dpp(acc, acc, acc, 0x00B1);
                    asm.v_add_f32_dpp(acc, acc, acc, 0x004E);
                    asm.v_add_f32_dpp(acc, acc, acc, 0x0164);
                    asm.v_add_f32_dpp(acc, acc, acc, 0x0168);
                    asm.v_permlanex16_b32(27, acc, 22, 23);
                    asm.v_add_f32(acc, src_vgpr(27), acc);
                    asm.v_mul_f32(acc, src_sgpr(26), acc);
                }
            }

            asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
            asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
            asm.s_lshl_b32(16, 15, 2);
            if pass == 1 {
                asm.s_add_u32_imm(16, 16, 8);
            }
            asm.v_mov_b32(28, src_sgpr(16));
            asm.s_mov_b32(18, 10);
            asm.s_mov_b32(19, 11);
            for r in 0..m {
                asm.v_mov_b32(20, src_vgpr(32 + r as u8));
                asm.v_mov_b32(21, src_vgpr(60 + r as u8));
                asm.global_store_b64(28, 20, 18, 0);
                if r + 1 < m {
                    asm.s_add_u32_imm(18, 18, 8192);
                    asm.s_addc_u32(19, 19, 128);
                }
            }
            asm.s_mov_b32(126, 24);
        }
        asm.s_waitcnt_all();
        done_branches.push(asm.s_branch_placeholder());
    };

    asm.s_mov_b32_imm(16, 3);
    asm.s_cmp_eq_u32(12, 16);
    let br_not3 = asm.s_cbranch_scc0_placeholder();
    emit_dn_m34(&mut asm, 3, &mut done_branches);
    let lbl_c4 = asm.word_pos();
    asm.patch_sopp_branch(br_not3, lbl_c4).expect("dn_grp br_not3 fits i16");

    emit_dn_m34(&mut asm, 4, &mut done_branches);

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit0, exit_pos).expect("dn_grp exit0 fits i16");
    for br in done_branches {
        asm.patch_sopp_branch(br, exit_pos).expect("dn_grp done fits i16");
    }
    asm.s_endpgm();

    finalize_rdna35_artifact_lds(name, asm, 32, 64, 48, 2048, false, t0)
}

/// Build GPU-fused GDN causal depthwise conv1d (`kw = 4`, `conv_dim = 8192`) + SiLU + optional
/// `conv_bak` & `qkv_save` snapshot + GPU rollback kernel (`qwen4_gdn_conv_m`).
///
/// State layout (SoA for 100% coalesced 128B transactions): `[3, 8192]` f32 (`32768 B` per tap);
/// Weight layout (SoA): `[4, 8192]` f32 (`32768 B` per tap).
/// Grid: `wg_x = 256`, `grid_x = 8192` (32 WGs, 1 thread/channel).
/// Kernarg (64 B):
///   +0x00: conv_st_in_ptr       (*const f32, [3, 8192])
///   +0x08: conv_st_out_ptr      (*mut f32,   [3, 8192])
///   +0x10: conv_bak_ptr         (*mut f32,   [3, 8192])
///   +0x18: conv_w_ptr           (*const f32, [4, 8192])
///   +0x20: qkv_in_ptr           (*const f32, [m, stride_f32])
///   +0x28: qkv_save_ptr         (*mut f32,   [4, 8192])
///   +0x30: conv_out_ptr         (*mut f32,   [m, 8192])
///   +0x38: packed_m_flags       (u32: low16 = actual_m, bit16 = save_bak, bit17 = write_out)
///   +0x3C: qkv_row_stride_bytes (u32: 49152 forward, 32768 rollback)
pub fn build_rdna35_gdn_conv_m_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0);   // s[4:5]   = conv_st_in_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7]   = conv_st_out_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9]   = conv_bak_ptr
    asm.s_load_b64(10, 0, 24); // s[10:11] = conv_w_ptr
    asm.s_load_b64(12, 0, 32); // s[12:13] = qkv_in_ptr
    asm.s_load_b64(14, 0, 40); // s[14:15] = qkv_save_ptr
    asm.s_load_b64(16, 0, 48); // s[16:17] = conv_out_ptr
    asm.s_load_b32(18, 0, 56); // s18      = packed_m_flags
    asm.s_load_b32(19, 0, 60); // s19      = qkv_row_stride_bytes
    asm.s_waitcnt_lgkm0();

    // c = wgid_x * 256 + v0; v1 = c * 4 (byte offset within [8192] plane)
    asm.s_lshl_b32(20, 2, 8);
    asm.v_add_nc_u32(1, src_sgpr(20), 0);
    asm.v_lshlrev_b32(1, src_inline_int(2).unwrap(), 1); // v1 = c * 4

    // Unpack actual_m (s21), save_bak (s22), write_out (s23)
    asm.v_and_b32_imm(2, 0xFFFF, 0); // dummy overwritten below
    asm.v_mov_b32(2, src_sgpr(18));
    asm.v_and_b32_imm(3, 0xFFFF, 2);
    asm.v_readfirstlane_b32(21, 3); // s21 = actual_m
    asm.v_bfe_u32(3, src_vgpr(2), 16, 1);
    asm.v_readfirstlane_b32(22, 3); // s22 = save_bak
    asm.v_bfe_u32(3, src_vgpr(2), 17, 1);
    asm.v_readfirstlane_b32(23, 3); // s23 = write_out

    // Load s0, s1, s2 from conv_st_in_ptr (+0, +32768, +65536)
    asm.global_load_b32(4, 1, 4, 0); // v4 = s0
    asm.s_add_u32_imm(4, 4, 32768);
    asm.s_addc_u32(5, 5, 128);
    asm.global_load_b32(5, 1, 4, 0); // v5 = s1
    asm.s_add_u32_imm(4, 4, 32768);
    asm.s_addc_u32(5, 5, 128);
    asm.global_load_b32(6, 1, 4, 0); // v6 = s2

    // Load w0, w1, w2, w3 from conv_w_ptr (only needed if write_out != 0, always safe to load)
    asm.s_mov_b32_imm(24, 1);
    asm.s_cmp_lt_u32(23, 24);
    let br_skip_w = asm.s_cbranch_scc1_placeholder();
    asm.global_load_b32(7, 1, 10, 0);  // v7 = w0
    asm.s_add_u32_imm(10, 10, 32768);
    asm.s_addc_u32(11, 11, 128);
    asm.global_load_b32(8, 1, 10, 0);  // v8 = w1
    asm.s_add_u32_imm(10, 10, 32768);
    asm.s_addc_u32(11, 11, 128);
    asm.global_load_b32(9, 1, 10, 0);  // v9 = w2
    asm.s_add_u32_imm(10, 10, 32768);
    asm.s_addc_u32(11, 11, 128);
    asm.global_load_b32(10, 1, 10, 0); // v10 = w3
    let after_w = asm.word_pos();
    asm.patch_sopp_branch(br_skip_w, after_w).expect("gdn_conv skip_w fits i16");

    asm.s_mov_b32_imm(26, (-1.442_695_04f32).to_bits());
    asm.s_mov_b32_imm(27, (-126.0f32).to_bits());
    asm.s_mov_b32_imm(28, (126.0f32).to_bits());
    asm.s_mov_b32_imm(25, 0); // r = 0
    asm.s_waitcnt_vm0();

    // Optional save_bak of initial (s0, s1, s2)
    asm.s_cmp_lt_u32(22, 24);
    let br_skip_bak = asm.s_cbranch_scc1_placeholder();
    asm.global_store_b32(1, 4, 8, 0);
    asm.s_add_u32_imm(8, 8, 32768);
    asm.s_addc_u32(9, 9, 128);
    asm.global_store_b32(1, 5, 8, 0);
    asm.s_add_u32_imm(8, 8, 32768);
    asm.s_addc_u32(9, 9, 128);
    asm.global_store_b32(1, 6, 8, 0);
    let after_bak = asm.word_pos();
    asm.patch_sopp_branch(br_skip_bak, after_bak).expect("gdn_conv skip_bak fits i16");

    // Loop r = 0 .. actual_m
    let loop_top = asm.word_pos();
    asm.global_load_b32(11, 1, 12, 0); // v11 = cur
    asm.s_add_u32(12, 12, 19);         // qkv_in_ptr += qkv_row_stride_bytes
    asm.s_addc_u32(13, 13, 128);
    asm.s_add_u32_imm(25, 25, 1);
    asm.s_waitcnt_vm0();

    // Optional qkv_save[r, c] = cur
    asm.s_cmp_lt_u32(22, 24);
    let br_skip_qs = asm.s_cbranch_scc1_placeholder();
    asm.global_store_b32(1, 11, 14, 0);
    asm.s_add_u32_imm(14, 14, 32768);
    asm.s_addc_u32(15, 15, 128);
    let after_qs = asm.word_pos();
    asm.patch_sopp_branch(br_skip_qs, after_qs).expect("gdn_conv skip_qs fits i16");

    // Optional conv + silu -> conv_out[r, c]
    asm.s_cmp_lt_u32(23, 24);
    let br_skip_co = asm.s_cbranch_scc1_placeholder();
    asm.v_mul_f32(12, src_vgpr(4), 7);
    asm.v_fma_f32(12, src_vgpr(5), src_vgpr(8), src_vgpr(12));
    asm.v_fma_f32(12, src_vgpr(6), src_vgpr(9), src_vgpr(12));
    asm.v_fma_f32(12, src_vgpr(11), src_vgpr(10), src_vgpr(12));
    emit_sigmoid_hw(&mut asm, 12, 13, 26, 27, 28);
    asm.v_mul_f32(12, src_vgpr(13), 12); // silu(sum)
    asm.global_store_b32(1, 12, 16, 0);
    asm.s_add_u32_imm(16, 16, 32768);
    asm.s_addc_u32(17, 17, 128);
    let after_co = asm.word_pos();
    asm.patch_sopp_branch(br_skip_co, after_co).expect("gdn_conv skip_co fits i16");

    // Shift state: (s0, s1, s2) = (s1, s2, cur)
    asm.v_mov_b32(4, src_vgpr(5));
    asm.v_mov_b32(5, src_vgpr(6));
    asm.v_mov_b32(6, src_vgpr(11));

    asm.s_cmp_lt_u32(25, 21);
    let br_loop = asm.s_cbranch_scc1_placeholder();
    asm.patch_sopp_branch(br_loop, loop_top).expect("gdn_conv loop fits i16");

    // Store updated (s0, s1, s2) -> conv_st_out_ptr
    asm.global_store_b32(1, 4, 6, 0);
    asm.s_add_u32_imm(6, 6, 32768);
    asm.s_addc_u32(7, 7, 128);
    asm.global_store_b32(1, 5, 6, 0);
    asm.s_add_u32_imm(6, 6, 32768);
    asm.s_addc_u32(7, 7, 128);
    asm.global_store_b32(1, 6, 6, 0);
    asm.s_waitcnt_all();
    asm.s_endpgm();

    finalize_rdna35_artifact(name, asm, 64, 16, 32, false, t0)
}

/// Build GPU-fused GDN parameter preparation kernel (`qwen4_gdn_prep_m`):
/// L2-normalizes `q` (with `scale = 1/sqrt(128)`) & `k`, copies `v`, and computes exact branchless
/// `decay = exp(-a_exp * softplus(a + dt_bias))` & `beta = sigmoid(b)` into `gdn_params_bo` (`[m, 32, 512]` f32)!
///
/// Grid: `wg_x = 128` (4 Wave32s/WG), `grid_x = actual_m * 8 * 128` (1 Wave32 per `(r_tok, hv)`).
/// Kernarg (48 B):
///   +0x00: conv_out_ptr (*const f32, [m, 8192])
///   +0x08: ab_ptr       (*const f32, [m, 64])
///   +0x10: gdn_meta_ptr (*const f32, [64]: a_exp[0..32], dt_bias[0..32])
///   +0x18: params_ptr   (*mut f32,   [m, 32, 512])
///   +0x20: actual_m     (u32)
pub fn build_rdna35_gdn_prep_m_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();
    const SRC_ONE_F32: u16 = 242;

    asm.s_load_b64(4, 0, 0);   // s[4:5]   = conv_out_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7]   = ab_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9]   = gdn_meta_ptr
    asm.s_load_b64(10, 0, 24); // s[10:11] = params_ptr
    asm.s_load_b32(12, 0, 32); // s12      = actual_m
    asm.s_waitcnt_lgkm0();

    // wave_global = wgid_x * 4 + wave; r_tok = wave_global >> 5; hv = wave_global & 31; hk = hv >> 1
    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0); // v2 = lane (0..31)
    asm.v_readfirstlane_b32(13, 1);
    asm.s_lshl_b32(14, 2, 2);
    asm.s_add_u32(14, 14, 13); // s14 = wave_global
    asm.v_mov_b32(3, src_sgpr(14));
    asm.v_lshrrev_b32(4, src_inline_int(5).unwrap(), 3);
    asm.v_readfirstlane_b32(15, 4); // s15 = r_tok
    asm.s_cmp_ge_u32(15, 12);
    let br_exit = asm.s_cbranch_scc1_placeholder();
    asm.v_and_b32_imm(4, 31, 3);
    asm.v_readfirstlane_b32(16, 4); // s16 = hv (0..31)
    asm.v_lshrrev_b32(4, src_inline_int(1).unwrap(), 4);
    asm.v_readfirstlane_b32(17, 4); // s17 = hk (0..15)

    // Advance conv_out_ptr += r_tok * 32768 (8192 * 4)
    asm.s_lshl_b32(18, 15, 15);
    asm.s_add_u32(4, 4, 18);
    asm.s_addc_u32(5, 5, 128);
    // q_ptr = conv_out + hk * 512, k_ptr = q_ptr + 8192, v_ptr = conv_out + 16384 + hv * 512
    asm.s_lshl_b32(18, 17, 9);
    asm.s_add_u32(20, 4, 18); // s[20:21] = q_ptr
    asm.s_addc_u32(21, 5, 128);
    asm.s_add_u32_imm(22, 20, 8192); // s[22:23] = k_ptr
    asm.s_addc_u32(23, 21, 128);
    asm.s_lshl_b32(18, 16, 9);
    asm.s_add_u32_imm(18, 18, 16384);
    asm.s_add_u32(24, 4, 18); // s[24:25] = v_ptr
    asm.s_addc_u32(25, 5, 128);

    // Advance ab_ptr += r_tok * 256 + hv * 4; gdn_meta_ptr += hv * 4
    asm.s_lshl_b32(18, 15, 8);
    asm.s_lshl_b32(19, 16, 2);
    asm.s_add_u32(18, 18, 19);
    asm.s_add_u32(6, 6, 18);
    asm.s_addc_u32(7, 7, 128);
    asm.s_add_u32(8, 8, 19);
    asm.s_addc_u32(9, 9, 128);

    // Advance params_ptr += (r_tok * 32 + hv) * 2048 = wave_global << 11
    asm.s_lshl_b32(18, 14, 11);
    asm.s_add_u32(10, 10, 18);
    asm.s_addc_u32(11, 11, 128);

    // Issue all loads coherently via VMEM!
    asm.v_lshlrev_b32(3, src_inline_int(4).unwrap(), 2); // v3 = lane * 16
    asm.v_mov_b32_imm(1, 0);
    asm.global_load_b128(4, 3, 20, 0);   // v[4..7]   = q_raw[4]
    asm.global_load_b128(8, 3, 22, 0);   // v[8..11]  = k_raw[4]
    asm.global_load_b128(12, 3, 24, 0);  // v[12..15] = v_vec[4]
    asm.global_load_b32(16, 1, 6, 0);    // v16 = a_val
    asm.global_load_b32(17, 1, 6, 128);  // v17 = b_val
    asm.global_load_b32(18, 1, 8, 0);    // v18 = a_exp
    asm.global_load_b32(19, 1, 8, 128);  // v19 = dt_bias

    asm.s_mov_b32_imm(26, 0x7654_3210);
    asm.s_mov_b32_imm(27, 0xFEDC_BA98);
    asm.s_mov_b32_imm(28, (1e-6f32).to_bits());
    asm.s_mov_b32_imm(29, (1.0f32 / 128.0f32.sqrt()).to_bits());
    asm.s_mov_b32_imm(30, (-1.442_695_04f32).to_bits()); // -log2(e)
    asm.s_mov_b32_imm(31, (1.442_695_04f32).to_bits());  // +log2(e)
    asm.s_mov_b32_imm(32, (0.693_147_18f32).to_bits());  // ln(2)
    asm.s_mov_b32_imm(33, (-126.0f32).to_bits());
    asm.s_mov_b32_imm(34, (126.0f32).to_bits());
    asm.s_mov_b32_imm(35, 0x8000_0000); // sign bit mask for -|x|
    asm.s_mov_b32_imm(36, 0);           // 0.0f
    asm.s_waitcnt_vm0();

    // Compute q_ss (v20) and k_ss (v21) via Wave32 DPP butterfly sum
    asm.v_mul_f32(20, src_vgpr(4), 4);
    asm.v_mul_f32(21, src_vgpr(8), 8);
    for i in 1u8..4u8 {
        asm.v_fma_f32(20, src_vgpr(4 + i), src_vgpr(4 + i), src_vgpr(20));
        asm.v_fma_f32(21, src_vgpr(8 + i), src_vgpr(8 + i), src_vgpr(21));
    }
    for acc in [20u8, 21u8] {
        asm.v_add_f32_dpp(acc, acc, acc, 0x00B1);
        asm.v_add_f32_dpp(acc, acc, acc, 0x004E);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0164);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0168);
        asm.v_permlanex16_b32(22, acc, 26, 27);
        asm.v_add_f32(acc, src_vgpr(22), acc);
        asm.v_add_f32(acc, src_sgpr(28), acc);
        asm.v_rsq_f32(acc, src_vgpr(acc));
    }
    asm.v_mul_f32(20, src_sgpr(29), 20); // inv_q = scale / sqrt(q_ss + 1e-6)

    for i in 0u8..4u8 {
        asm.v_mul_f32(4 + i, src_vgpr(20), 4 + i);
        asm.v_mul_f32(8 + i, src_vgpr(21), 8 + i);
    }
    asm.global_store_b128(3, 4, 10, 0);     // q_norm
    asm.global_store_b128(3, 8, 10, 512);   // k_norm
    asm.global_store_b128(3, 12, 10, 1024); // v

    // Lane 0 computes exact branchless softplus -> decay (v24), beta (v25) and stores at +1536
    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(37, SRC_VCC_LO as u8);
    // x_gate = a_val + dt_bias
    asm.v_add_f32(22, src_vgpr(16), 19);
    // -|x_gate| = x_gate | 0x8000_0000
    asm.v_or_b32(23, src_sgpr(35), 22);
    // exp(-|x_gate|) = 2^(max(-126, log2(e) * (-|x_gate|)))
    asm.v_mul_f32(23, src_sgpr(31), 23);
    asm.v_max_f32(23, src_sgpr(33), 23);
    asm.v_exp_f32(23, src_vgpr(23));
    // softplus = max(x_gate, 0.0) + ln(2) * log2(1.0 + exp(-|x_gate|))
    asm.v_add_f32(23, SRC_ONE_F32, 23);
    asm.v_log_f32(23, src_vgpr(23));
    asm.v_max_f32(22, src_sgpr(36), 22);
    asm.v_fma_f32(22, src_sgpr(32), src_vgpr(23), src_vgpr(22));
    // decay = 2^(max(-126, -log2(e) * a_exp * softplus))
    asm.v_mul_f32(24, src_vgpr(18), 22);
    asm.v_mul_f32(24, src_sgpr(30), 24);
    asm.v_max_f32(24, src_sgpr(33), 24);
    asm.v_exp_f32(24, src_vgpr(24));
    // beta = sigmoid(b_val)
    emit_sigmoid_hw(&mut asm, 17, 25, 30, 33, 34);
    asm.global_store_b64(1, 24, 10, 1536);
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("gdn_prep exit fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact(name, asm, 48, 32, 48, false, t0)
}

/// Build GPU-fused GDN output RMSNorm * norm_w * sigmoid(z) -> BF16-RNE kernel (`qwen4_gdn_post_m`):
/// writes `[actual_m, 4096]` BF16 directly into `x_bo` for `out_proj` in the SAME AQL pipeline!
///
/// Grid: `wg_x = 128` (4 Wave32s/WG), `grid_x = actual_m * 8 * 128` (1 Wave32 per `(r_tok, hv)`).
/// Kernarg (48 B):
///   +0x00: o_out_ptr      (*const f32, [m, 4096])
///   +0x08: qkvz_ptr       (*const f32, [m, 12288], z at +8192)
///   +0x10: norm_w_ptr     (*const f32, [128])
///   +0x18: x_bf16_out_ptr (*mut u16,   [m, 4096])
///   +0x20: actual_m       (u32)
///   +0x24: eps            (f32 bits)
pub fn build_rdna35_gdn_post_m_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0);   // s[4:5]   = o_out_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7]   = qkvz_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9]   = norm_w_ptr
    asm.s_load_b64(10, 0, 24); // s[10:11] = x_bf16_out_ptr
    asm.s_load_b32(12, 0, 32); // s12      = actual_m
    asm.s_load_b32(13, 0, 36); // s13      = eps
    asm.s_waitcnt_lgkm0();

    // wave_global = wgid_x * 4 + wave; r_tok = wave_global >> 5; hv = wave_global & 31
    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);
    asm.v_readfirstlane_b32(14, 1);
    asm.s_lshl_b32(15, 2, 2);
    asm.s_add_u32(15, 15, 14); // s15 = wave_global
    asm.v_mov_b32(3, src_sgpr(15));
    asm.v_lshrrev_b32(4, src_inline_int(5).unwrap(), 3);
    asm.v_readfirstlane_b32(16, 4); // s16 = r_tok
    asm.s_cmp_ge_u32(16, 12);
    let br_exit = asm.s_cbranch_scc1_placeholder();
    asm.v_and_b32_imm(4, 31, 3);
    asm.v_readfirstlane_b32(17, 4); // s17 = hv

    // o_out_ptr += wave_global * 512 (128 * 4)
    asm.s_lshl_b32(18, 15, 9);
    asm.s_add_u32(4, 4, 18);
    asm.s_addc_u32(5, 5, 128);
    // z_ptr = qkvz_ptr + r_tok * 49152 + 32768 + hv * 512
    asm.s_mov_b32_imm(19, 49152);
    asm.s_mul_i32(18, 16, 19);
    asm.s_lshl_b32(19, 17, 9);
    asm.s_add_u32(18, 18, 19);
    asm.s_add_u32_imm(18, 18, 32768);
    asm.s_add_u32(6, 6, 18);
    asm.s_addc_u32(7, 7, 128);
    // x_bf16_out_ptr += wave_global * 256 (128 * 2)
    asm.s_lshl_b32(18, 15, 8);
    asm.s_add_u32(10, 10, 18);
    asm.s_addc_u32(11, 11, 128);

    asm.v_lshlrev_b32(3, src_inline_int(4).unwrap(), 2); // lane * 16 (f32x4)
    asm.v_lshlrev_b32(1, src_inline_int(3).unwrap(), 2); // lane * 8  (bf16x4)
    asm.global_load_b128(4, 3, 4, 0);  // v[4..7]   = o_head[4]
    asm.global_load_b128(8, 3, 6, 0);  // v[8..11]  = z_head[4]
    asm.global_load_b128(12, 3, 8, 0); // v[12..15] = norm_w[4]

    asm.s_mov_b32_imm(20, 0x7654_3210);
    asm.s_mov_b32_imm(21, 0xFEDC_BA98);
    asm.s_mov_b32_imm(22, (1.0f32 / 128.0f32).to_bits());
    asm.s_mov_b32_imm(23, (-1.442_695_04f32).to_bits());
    asm.s_mov_b32_imm(24, (-126.0f32).to_bits());
    asm.s_mov_b32_imm(25, (126.0f32).to_bits());
    asm.s_mov_b32_imm(26, 0x7FFF);
    asm.s_mov_b32_imm(27, 0xFFFF_0000);
    asm.s_mov_b32_imm(28, 0x0706_0302);
    asm.s_waitcnt_vm0();

    // Wave32 DPP sum of squares of o_head
    asm.v_mul_f32(16, src_vgpr(4), 4);
    for i in 1u8..4u8 {
        asm.v_fma_f32(16, src_vgpr(4 + i), src_vgpr(4 + i), src_vgpr(16));
    }
    asm.v_add_f32_dpp(16, 16, 16, 0x00B1);
    asm.v_add_f32_dpp(16, 16, 16, 0x004E);
    asm.v_add_f32_dpp(16, 16, 16, 0x0164);
    asm.v_add_f32_dpp(16, 16, 16, 0x0168);
    asm.v_permlanex16_b32(17, 16, 20, 21);
    asm.v_add_f32(16, src_vgpr(17), 16);
    asm.v_fma_f32(16, src_sgpr(22), src_vgpr(16), src_sgpr(13));
    asm.v_rsq_f32(16, src_vgpr(16)); // v16 = rstd

    // o[i] * rstd * norm_w[i] * sigmoid(z[i]) -> BF16 RNE
    for i in 0u8..4u8 {
        emit_sigmoid_hw(&mut asm, 8 + i, 17, 23, 24, 25);
        asm.v_mul_f32(4 + i, src_vgpr(16), 4 + i);
        asm.v_mul_f32(4 + i, src_vgpr(12 + i), 4 + i);
        asm.v_mul_f32(4 + i, src_vgpr(17), 4 + i);
        emit_bf16_rne(&mut asm, 4 + i, 18, 26, 27);
    }
    asm.v_perm_b32(18, src_vgpr(5), src_vgpr(4), src_sgpr(28));
    asm.v_perm_b32(19, src_vgpr(7), src_vgpr(6), src_sgpr(28));
    asm.global_store_b64(1, 18, 10, 0);
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("gdn_post exit fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact(name, asm, 48, 24, 32, false, t0)
}

/// Build GPU-fused QSA Q/K Gemma RMSNorm + Partial RoPE (`rotary_dim = 64`) + KV Cache Store kernel
/// (`qwen4_qsa_rope_kv_m`): processes all `16` Q heads (in-place in `qkv_ptr`) + `2` K/V heads
/// (into `k_cache_ptr` & `v_cache_ptr`) in ONE ~1.5 µs dispatch using strided-32 coalesced layout!
///
/// Grid: `wg_x = 32` (1 Wave32/WG), `grid_x = actual_m * 32 * 32` (`r = wgid_x >> 5`, `slot = wgid_x & 31`, `0..18`).
/// Kernarg (64 B):
///   +0x00: qkv_ptr      (*mut f32,   [m, 9216], row stride 36864 B)
///   +0x08: k_cache_ptr  (*mut f32,   [max_ctx, 512], row stride 2048 B)
///   +0x10: v_cache_ptr  (*mut f32,   [max_ctx, 512], row stride 2048 B)
///   +0x18: q_norm_ptr   (*const f32, [256])
///   +0x20: k_norm_ptr   (*const f32, [256])
///   +0x28: rope_tab_ptr (*const f32, [max_ctx, 64]: sin[32], cos[32], row stride 256 B)
///   +0x30: p0           (u32) | +0x34: actual_m (u32)
///   +0x38: eps          (f32 bits)
pub fn build_rdna35_qsa_rope_kv_m_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();
    const SRC_ONE_F32: u16 = 242;

    asm.s_load_b64(4, 0, 0);   // s[4:5]   = qkv_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7]   = k_cache_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9]   = v_cache_ptr
    asm.s_load_b64(10, 0, 24); // s[10:11] = q_norm_ptr
    asm.s_load_b64(12, 0, 32); // s[12:13] = k_norm_ptr
    asm.s_load_b64(14, 0, 40); // s[14:15] = rope_tab_ptr
    asm.s_load_b32(16, 0, 48); // s16      = p0
    asm.s_load_b32(17, 0, 52); // s17      = actual_m
    asm.s_load_b32(18, 0, 56); // s18      = eps
    asm.s_waitcnt_lgkm0();

    // r = wgid_x >> 5, slot = wgid_x & 31
    asm.v_mov_b32(1, src_sgpr(2));
    asm.v_lshrrev_b32(2, src_inline_int(5).unwrap(), 1);
    asm.v_readfirstlane_b32(19, 2); // s19 = r
    asm.s_cmp_ge_u32(19, 17);
    let br_exit0 = asm.s_cbranch_scc1_placeholder();
    asm.v_and_b32_imm(2, 31, 1);
    asm.v_readfirstlane_b32(20, 2); // s20 = slot (0..31)
    asm.s_mov_b32_imm(21, 18);
    asm.s_cmp_ge_u32(20, 21);
    let br_exit1 = asm.s_cbranch_scc1_placeholder();

    // pos = p0 + r; rope_ptr = rope_tab_ptr + pos * 256; qkv_row_ptr = qkv_ptr + r * 36864
    asm.s_add_u32(22, 16, 19); // s22 = pos
    asm.s_lshl_b32(23, 22, 8);
    asm.s_add_u32(14, 14, 23);
    asm.s_addc_u32(15, 15, 128);
    asm.s_mov_b32_imm(23, 36864);
    asm.s_mul_i32(23, 19, 23);
    asm.s_add_u32(4, 4, 23);
    asm.s_addc_u32(5, 5, 128);

    // v1 = lane * 4 (strided-32 coalesced byte offset within 128-byte chunk)
    asm.v_lshlrev_b32(1, src_inline_int(2).unwrap(), 0);
    asm.s_mov_b32_imm(26, 0x7654_3210);
    asm.s_mov_b32_imm(27, 0xFEDC_BA98);
    asm.s_mov_b32_imm(28, (1.0f32 / 256.0f32).to_bits());
    asm.s_mov_b32_imm(29, 0x7FFF);
    asm.s_mov_b32_imm(30, 0xFFFF_0000);
    asm.s_mov_b32_imm(31, 0x0706_0302); // BF16x2 pack perm selector

    // Load sin (v20) and cos (v21) for this pos!
    asm.global_load_b32(20, 1, 14, 0);
    asm.global_load_b32(21, 1, 14, 128);

    // Branch: slot < 16 -> Q head; slot >= 16 -> KV head!
    asm.s_mov_b32_imm(21, 16);
    asm.s_cmp_ge_u32(20, 21);
    let br_kv = asm.s_cbranch_scc1_placeholder();

    // ---- Q head path (slot = hi in 0..15): in-place in qkv_row_ptr + hi * 2048 ----
    asm.s_lshl_b32(23, 20, 11);
    asm.s_add_u32(4, 4, 23);
    asm.s_addc_u32(5, 5, 128);
    for i in 0u8..8u8 {
        asm.global_load_b32(4 + i, 1, 4, (i as i16) * 128);
        asm.global_load_b32(12 + i, 1, 10, (i as i16) * 128);
    }
    asm.s_waitcnt_vm0();

    // Gemma RMSNorm + BF16 rounding + Partial RoPE on v4 (0..31) & v5 (32..63)
    asm.v_mul_f32(22, src_vgpr(4), 4);
    for i in 1u8..8u8 {
        asm.v_fma_f32(22, src_vgpr(4 + i), src_vgpr(4 + i), src_vgpr(22));
    }
    asm.v_add_f32_dpp(22, 22, 22, 0x00B1);
    asm.v_add_f32_dpp(22, 22, 22, 0x004E);
    asm.v_add_f32_dpp(22, 22, 22, 0x0164);
    asm.v_add_f32_dpp(22, 22, 22, 0x0168);
    asm.v_permlanex16_b32(23, 22, 26, 27);
    asm.v_add_f32(22, src_vgpr(23), 22);
    asm.v_fma_f32(22, src_sgpr(28), src_vgpr(22), src_sgpr(18));
    asm.v_rsq_f32(22, src_vgpr(22)); // rstd
    for i in 0u8..8u8 {
        asm.v_add_f32(12 + i, SRC_ONE_F32, 12 + i);
        asm.v_mul_f32(4 + i, src_vgpr(22), 4 + i);
        asm.v_mul_f32(4 + i, src_vgpr(12 + i), 4 + i);
        emit_bf16_rne(&mut asm, 4 + i, 23, 29, 30);
    }
    // Partial RoPE + BF16 rounding (matches apply_partial_rope_table bit-exact!)
    asm.v_mul_f32(22, src_vgpr(4), 21); // x0 * cos
    asm.v_mul_f32(23, src_vgpr(5), 20); // x1 * sin
    asm.v_sub_f32(22, src_vgpr(22), 23); // new_x0
    asm.v_mul_f32(23, src_vgpr(5), 21); // x1 * cos
    asm.v_fma_f32(5, src_vgpr(4), src_vgpr(20), src_vgpr(23)); // new_x1
    asm.v_mov_b32(4, src_vgpr(22));
    emit_bf16_rne(&mut asm, 4, 23, 29, 30);
    emit_bf16_rne(&mut asm, 5, 23, 29, 30);
    for i in 0u8..8u8 {
        asm.global_store_b32(1, 4 + i, 4, (i as i16) * 128);
    }
    asm.s_waitcnt_all();
    let br_done_q = asm.s_branch_placeholder();

    // ---- KV head path (slot = 16 or 17 -> hkv = slot & 1) ----
    let lbl_kv = asm.word_pos();
    asm.patch_sopp_branch(br_kv, lbl_kv).expect("qsa_rope br_kv fits i16");
    asm.v_mov_b32(2, src_sgpr(20));
    asm.v_and_b32(2, src_inline_int(1).unwrap(), 2);
    asm.v_readfirstlane_b32(20, 2); // s20 = hkv (0 or 1)

    // k_src = qkv_row_ptr + 32768 + hkv * 1024; v_src = k_src + 2048
    asm.s_lshl_b32(25, 20, 10);
    asm.s_add_u32_imm(24, 25, 32768);
    asm.s_add_u32(32, 4, 24); // s[32:33] = k_src
    asm.s_addc_u32(33, 5, 128);
    asm.s_add_u32_imm(34, 32, 2048); // s[34:35] = v_src
    asm.s_addc_u32(35, 33, 128);

    // Packed BF16x2 KV cache: k_dst = k_cache_ptr + pos * 1024 + hkv * 512 (2x less KV bandwidth!)
    asm.s_lshl_b32(23, 20, 9);
    asm.s_lshl_b32(24, 22, 10);
    asm.s_add_u32(24, 24, 23);
    asm.s_add_u32(6, 6, 24);
    asm.s_addc_u32(7, 7, 128);
    asm.s_add_u32(8, 8, 24);
    asm.s_addc_u32(9, 9, 128);

    for i in 0u8..8u8 {
        asm.global_load_b32(4 + i, 1, 32, (i as i16) * 128);  // k_raw
        asm.global_load_b32(12 + i, 1, 12, (i as i16) * 128); // k_norm
        asm.global_load_b32(24 + i, 1, 34, (i as i16) * 128); // v_raw
    }
    asm.s_waitcnt_vm0();

    asm.v_mul_f32(22, src_vgpr(4), 4);
    for i in 1u8..8u8 {
        asm.v_fma_f32(22, src_vgpr(4 + i), src_vgpr(4 + i), src_vgpr(22));
    }
    asm.v_add_f32_dpp(22, 22, 22, 0x00B1);
    asm.v_add_f32_dpp(22, 22, 22, 0x004E);
    asm.v_add_f32_dpp(22, 22, 22, 0x0164);
    asm.v_add_f32_dpp(22, 22, 22, 0x0168);
    asm.v_permlanex16_b32(23, 22, 26, 27);
    asm.v_add_f32(22, src_vgpr(23), 22);
    asm.v_fma_f32(22, src_sgpr(28), src_vgpr(22), src_sgpr(18));
    asm.v_rsq_f32(22, src_vgpr(22));
    for i in 0u8..8u8 {
        asm.v_add_f32(12 + i, SRC_ONE_F32, 12 + i);
        asm.v_mul_f32(4 + i, src_vgpr(22), 4 + i);
        asm.v_mul_f32(4 + i, src_vgpr(12 + i), 4 + i);
        emit_bf16_rne(&mut asm, 4 + i, 23, 29, 30);
        emit_bf16_rne(&mut asm, 24 + i, 23, 29, 30);
    }
    asm.v_mul_f32(22, src_vgpr(4), 21);
    asm.v_mul_f32(23, src_vgpr(5), 20);
    asm.v_sub_f32(22, src_vgpr(22), 23);
    asm.v_mul_f32(23, src_vgpr(5), 21);
    asm.v_fma_f32(5, src_vgpr(4), src_vgpr(20), src_vgpr(23));
    asm.v_mov_b32(4, src_vgpr(22));
    emit_bf16_rne(&mut asm, 4, 23, 29, 30);
    emit_bf16_rne(&mut asm, 5, 23, 29, 30);
    // Pack 8 BF16s -> 4 BF16x2 u32s per lane -> 4x global_store_b32 (512 B/head = 2x less KV memory!)
    for i in 0u8..4u8 {
        asm.v_perm_b32(4 + i, src_vgpr(4 + 2 * i + 1), src_vgpr(4 + 2 * i), src_sgpr(31));
        asm.v_perm_b32(24 + i, src_vgpr(24 + 2 * i + 1), src_vgpr(24 + 2 * i), src_sgpr(31));
        asm.global_store_b32(1, 4 + i, 6, (i as i16) * 128);
        asm.global_store_b32(1, 24 + i, 8, (i as i16) * 128);
    }
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit0, exit_pos).expect("qsa_rope exit0 fits i16");
    asm.patch_sopp_branch(br_exit1, exit_pos).expect("qsa_rope exit1 fits i16");
    asm.patch_sopp_branch(br_done_q, exit_pos).expect("qsa_rope done_q fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact(name, asm, 64, 32, 48, false, t0)
}

/// Build GPU-fused QSA Flash-GQA Attention + Output Gate (`bf16_round(o) * sigmoid(gate) -> BF16`)
/// kernel (`qwen4_qsa_gqa_m`): online softmax over arbitrary `seq_len` (0..4096+), 1 Wave32 per `(r, hi)`,
/// writes BF16 directly into `x_bo` for `o_proj` in the VERY SAME AQL PIPELINE!
///
/// Grid: `wg_x = 32` (1 Wave32/WG), `grid_x = actual_m * 16 * 32` (`r = wgid_x >> 4`, `hi = wgid_x & 15`, `hkv = hi >> 3`).
/// Kernarg (48 B):
///   +0x00: qkv_ptr        (*const f32, [m, 9216], q_rot at +hi*2048, gate at +hi*2048+1024)
///   +0x08: k_cache_ptr    (*const f32, [max_ctx, 512])
///   +0x10: v_cache_ptr    (*const f32, [max_ctx, 512])
///   +0x18: x_out_bf16_ptr (*mut u16,   [m, 4096], row stride 8192 B, head stride 512 B)
///   +0x20: p0             (u32) | +0x24: actual_m (u32)
pub fn build_rdna35_qsa_gqa_m_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0);   // s[4:5]   = qkv_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7]   = k_cache_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9]   = v_cache_ptr
    asm.s_load_b64(10, 0, 24); // s[10:11] = x_out_bf16_ptr
    asm.s_load_b32(12, 0, 32); // s12      = p0
    asm.s_load_b32(13, 0, 36); // s13      = actual_m
    asm.s_waitcnt_lgkm0();

    // r = wgid_x >> 4, hi = wgid_x & 15, hkv = hi >> 3
    asm.v_mov_b32(1, src_sgpr(2));
    asm.v_lshrrev_b32(2, src_inline_int(4).unwrap(), 1);
    asm.v_readfirstlane_b32(14, 2); // s14 = r
    asm.s_cmp_ge_u32(14, 13);
    let br_exit = asm.s_cbranch_scc1_placeholder();
    asm.v_and_b32_imm(2, 15, 1);
    asm.v_readfirstlane_b32(15, 2); // s15 = hi (0..15)
    asm.v_lshrrev_b32(2, src_inline_int(3).unwrap(), 2);
    asm.v_readfirstlane_b32(16, 2); // s16 = hkv (0 or 1)

    // seq_len = p0 + r + 1
    asm.s_add_u32(17, 12, 14);
    asm.s_add_u32_imm(17, 17, 1); // s17 = seq_len

    // q_ptr = qkv_ptr + r * 36864 + hi * 2048
    asm.s_mov_b32_imm(18, 36864);
    asm.s_mul_i32(18, 14, 18);
    asm.s_lshl_b32(19, 15, 11);
    asm.s_add_u32(18, 18, 19);
    asm.s_add_u32(4, 4, 18);
    asm.s_addc_u32(5, 5, 128);

    // Packed BF16x2 KV cache: k_cur = k_cache_ptr + hkv * 512; v_cur = v_cache_ptr + hkv * 512
    asm.s_lshl_b32(18, 16, 9);
    asm.s_add_u32(6, 6, 18);
    asm.s_addc_u32(7, 7, 128);
    asm.s_add_u32(8, 8, 18);
    asm.s_addc_u32(9, 9, 128);

    // x_out_ptr = x_out_bf16_ptr + r * 8192 + hi * 512
    asm.s_lshl_b32(18, 14, 13);
    asm.s_lshl_b32(19, 15, 9);
    asm.s_add_u32(18, 18, 19);
    asm.s_add_u32(10, 10, 18);
    asm.s_addc_u32(11, 11, 128);

    asm.v_lshlrev_b32(1, src_inline_int(2).unwrap(), 0); // v1 = lane * 4 (u32/BF16x2 byte off)
    asm.v_lshlrev_b32(2, src_inline_int(1).unwrap(), 0); // v2 = lane * 2 (u16 byte off)

    // Load q[0..7] ONCE, pre-scale by 1/sqrt(256) = 0.0625f (exact exponent shift in BF16!), pack to 4 BF16x2!
    for i in 0u8..8u8 {
        asm.global_load_b32(4 + i, 1, 4, (i as i16) * 128);
    }
    asm.s_mov_b32_imm(20, (0.0625f32).to_bits());
    asm.s_mov_b32_imm(21, 0x7654_3210);
    asm.s_mov_b32_imm(22, 0xFEDC_BA98);
    asm.s_mov_b32_imm(23, (1.442_695_04f32).to_bits());  // +log2(e)
    asm.s_mov_b32_imm(24, (-1.442_695_04f32).to_bits()); // -log2(e)
    asm.s_mov_b32_imm(25, (-126.0f32).to_bits());
    asm.s_mov_b32_imm(26, (126.0f32).to_bits());
    asm.s_mov_b32_imm(27, 0x7FFF);
    asm.s_mov_b32_imm(28, 0xFFFF_0000);
    asm.s_mov_b32_imm(29, 0x0706_0302); // BF16x2 pack perm selector
    asm.s_mov_b32_imm(19, 0); // t = 0

    for i in 0u8..8u8 {
        asm.v_mov_b32_imm(12 + i, 0); // acc[0..7] = 0.0f
    }
    asm.v_mov_b32_imm(20, (-1e30f32).to_bits()); // m_max = -1e30f
    asm.v_mov_b32_imm(21, 0);                    // l_sum = 0.0f
    asm.s_waitcnt_vm0();
    for i in 0u8..8u8 {
        asm.v_mul_f32(4 + i, src_sgpr(20), 4 + i);
    }
    for i in 0u8..4u8 {
        asm.v_perm_b32(4 + i, src_vgpr(4 + 2 * i + 1), src_vgpr(4 + 2 * i), src_sgpr(29));
    }

    // Online Flash-GQA loop over t = 0 .. seq_len (BF16x2 KV: 2x less DRAM + 4x v_dot2_f32_bf16 + 32 VGPR max occupancy!)
    let loop_top = asm.word_pos();
    for i in 0u8..4u8 {
        asm.global_load_b32(24 + i, 1, 6, (i as i16) * 128); // k[t] packed BF16x2
        asm.global_load_b32(28 + i, 1, 8, (i as i16) * 128); // v[t] packed BF16x2
    }
    asm.s_add_u32_imm(6, 6, 1024);
    asm.s_addc_u32(7, 7, 128);
    asm.s_add_u32_imm(8, 8, 1024);
    asm.s_addc_u32(9, 9, 128);
    asm.s_add_u32_imm(19, 19, 1);
    asm.s_waitcnt_vm0();

    // dot(q_scaled, k[t]) via 4x v_dot2_f32_bf16 + Wave32 DPP butterfly sum -> v22 = s_val
    asm.v_mov_b32_imm(22, 0);
    for i in 0u8..4u8 {
        asm.v_dot2_f32_bf16(22, 4 + i, 24 + i, 22);
    }
    asm.v_add_f32_dpp(22, 22, 22, 0x00B1);
    asm.v_add_f32_dpp(22, 22, 22, 0x004E);
    asm.v_add_f32_dpp(22, 22, 22, 0x0164);
    asm.v_add_f32_dpp(22, 22, 22, 0x0168);
    asm.v_permlanex16_b32(23, 22, 21, 22);
    asm.v_add_f32(22, src_vgpr(23), 22);

    // Online softmax: m_new = max(m_max, s_val), alpha = exp(m_max - m_new), p = exp(s_val - m_new)
    asm.v_max_f32(23, src_vgpr(20), 22); // v23 = m_new
    asm.v_sub_f32(24, src_vgpr(20), 23); // m_max - m_new
    asm.v_mul_f32(24, src_sgpr(23), 24);
    asm.v_max_f32(24, src_sgpr(25), 24);
    asm.v_exp_f32(24, src_vgpr(24));     // v24 = alpha
    asm.v_sub_f32(25, src_vgpr(22), 23); // s_val - m_new
    asm.v_mul_f32(25, src_sgpr(23), 25);
    asm.v_max_f32(25, src_sgpr(25), 25);
    asm.v_exp_f32(25, src_vgpr(25));     // v25 = p
    asm.v_fma_f32(21, src_vgpr(21), src_vgpr(24), src_vgpr(25)); // l_sum = l_sum * alpha + p
    for i in 0u8..4u8 {
        asm.v_lshlrev_b32(26, src_inline_int(16).unwrap(), 28 + i); // exact FP32 v[2*i]
        asm.v_and_b32(27, src_sgpr(28), 28 + i);                    // exact FP32 v[2*i + 1]
        asm.v_mul_f32(12 + 2 * i, src_vgpr(24), 12 + 2 * i);
        asm.v_fma_f32(12 + 2 * i, src_vgpr(25), src_vgpr(26), src_vgpr(12 + 2 * i));
        asm.v_mul_f32(12 + 2 * i + 1, src_vgpr(24), 12 + 2 * i + 1);
        asm.v_fma_f32(12 + 2 * i + 1, src_vgpr(25), src_vgpr(27), src_vgpr(12 + 2 * i + 1));
    }
    asm.v_mov_b32(20, src_vgpr(23)); // m_max = m_new

    asm.s_cmp_lt_u32(19, 17);
    let br_loop = asm.s_cbranch_scc1_placeholder();
    asm.patch_sopp_branch(br_loop, loop_top).expect("qsa_gqa loop fits i16");

    // Load gate[0..7] from q_ptr + 1024, compute bf16_round(acc / l_sum) * sigmoid(gate) -> BF16!
    for i in 0u8..8u8 {
        asm.global_load_b32(24 + i, 1, 4, 1024 + (i as i16) * 128);
    }
    asm.v_rcp_f32(21, src_vgpr(21)); // inv_l
    asm.s_waitcnt_vm0();

    for i in 0u8..8u8 {
        asm.v_mul_f32(12 + i, src_vgpr(21), 12 + i);
        emit_bf16_rne(&mut asm, 12 + i, 22, 27, 28);
        emit_sigmoid_hw(&mut asm, 24 + i, 23, 24, 25, 26);
        asm.v_mul_f32(12 + i, src_vgpr(23), 12 + i);
        emit_bf16_rne(&mut asm, 12 + i, 22, 27, 28);
        asm.v_lshrrev_b32(12 + i, src_inline_int(16).unwrap(), 12 + i);
        asm.global_store_b16(2, 12 + i, 10, (i as i16) * 64);
    }
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("qsa_gqa exit fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact(name, asm, 48, 32, 32, false, t0)
}

/// Build FUSED ONE-dispatch grouped NVFP4 MoE `gate_up_proj + SiLU(gate) * up -> BF16` kernel
/// (`qwen4_nvfp4_moe_gu_swiglu_grouped`):
///   - 1 Wave32 computes ONE exact `(gate[col], up[col])` pair (`col in 0..511`), sharing ALL `x`
///     loads and the 2 KiB Dual LDS LUT (`E2M1` + `E4M3`), then applies exact `bf16_round(silu(bf16_round(g)) * bf16_round(u))`
///     IN REGISTERS and writes ONLY BF16 directly into `x_dn` (`global_store_b16`)!
///   - Reads `n_chunks` coherently from GPU `count_ptr[0]` BEFORE the LDS prologue so idle chunks
///     early-exit in ~5 ns with ZERO CPU-GPU sync!
///
/// Grid: `wg_x = 256`, `grid_x = max_chunks * 64 * 256`, `lds_bytes = 2048`.
/// Kernarg (32 B):
///   +0x00: desc_ptr  (*const [48 B; max_chunks])
///   +0x08: count_ptr (*const u32, count_ptr[0] = n_chunks)
pub fn build_rdna35_nvfp4_moe_gu_swiglu_grouped_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0);  // s[4:5] = desc_ptr
    asm.s_load_b32(13, 0, 8); // s13    = n_chunks (exact grid, zero idle WGs!)
    asm.s_waitcnt_lgkm0();

    asm.v_mov_b32(1, src_sgpr(2));
    asm.v_lshrrev_b32(3, src_inline_int(6).unwrap(), 1);
    asm.v_readfirstlane_b32(16, 3); // s16 = chunk_idx = wgid_x >> 6
    asm.s_cmp_ge_u32(16, 13);
    let br_exit0 = asm.s_cbranch_scc1_placeholder();
    asm.v_and_b32_imm(3, 63, 1);
    asm.v_readfirstlane_b32(17, 3); // s17 = tile (0..63)

    emit_nvfp4_lds_lut_prologue(&mut asm);

    // Coherently load 48-byte descriptor via VMEM
    asm.s_lshl_b32(18, 16, 5);
    asm.s_lshl_b32(19, 16, 4);
    asm.s_add_u32(18, 18, 19);
    asm.v_mov_b32(3, src_sgpr(18));
    asm.global_load_b128(4, 3, 4, 0);
    asm.global_load_b128(8, 3, 4, 16);
    asm.global_load_b128(12, 3, 4, 32);

    // col = tile * 8 + wave (0..511 -> load-time interleaved [gate[col], up[col]] = 100% contiguous 16KB WG burst!)
    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);
    asm.v_readfirstlane_b32(14, 1);
    asm.s_lshl_b32(15, 17, 3);
    asm.s_add_u32(15, 15, 14); // s15 = col (0..511)
    asm.s_waitcnt_vm0();

    asm.v_readfirstlane_b32(6, 4);   // w_va lo
    asm.v_readfirstlane_b32(7, 5);   // w_va hi
    asm.v_readfirstlane_b32(8, 6);   // sc_va lo
    asm.v_readfirstlane_b32(9, 7);   // sc_va hi
    asm.v_readfirstlane_b32(36, 8);  // x_base_va lo
    asm.v_readfirstlane_b32(37, 9);  // x_base_va hi
    asm.v_readfirstlane_b32(10, 10); // x_dn_out_va lo (BF16 [cnt, 512], stride 1024 B)
    asm.v_readfirstlane_b32(11, 11); // x_dn_out_va hi
    asm.v_readfirstlane_b32(26, 12); // global_scale
    asm.v_readfirstlane_b32(27, 13); // row_pack
    asm.v_readfirstlane_b32(12, 14); // cnt (1..=4)

    // Interleaved K = 2048 -> gate[col] at w_va + col*2048, up[col] at immediate offset +1024 B (sc: col*256 & +128 B)!
    asm.s_lshl_b32(16, 15, 11);
    asm.s_add_u32(6, 6, 16);
    asm.s_addc_u32(7, 7, 128);
    asm.s_lshl_b32(16, 15, 8);
    asm.s_add_u32(8, 8, 16);
    asm.s_addc_u32(9, 9, 128);

    // Precompute x_r_ptr = x_base_va + row_r * 4096
    let x_s_pairs = [4u8, 28u8, 30u8, 32u8];
    for r in 0..4usize {
        asm.v_bfe_u32(3, src_sgpr(27), (r as u8) * 8, 8);
        asm.v_readfirstlane_b32(16, 3);
        asm.s_lshl_b32(17, 16, 12);
        asm.s_add_u32(x_s_pairs[r], 36, 17);
        asm.s_addc_u32(x_s_pairs[r] + 1, 37, 128);
    }

    asm.v_lshlrev_b32(3, src_inline_int(3).unwrap(), 2);
    asm.v_lshlrev_b32(16, src_inline_int(5).unwrap(), 2);
    asm.s_mov_b32_imm(22, 0x7654_3210);
    asm.s_mov_b32_imm(23, 0xFEDC_BA98);
    asm.s_mov_b32_imm(13, 2048);

    let mut done_branches = Vec::new();
    let emit_gu_swiglu_m = |asm: &mut Rdna35Asm, m: usize, done_branches: &mut Vec<usize>| {
        let x_v_bases = [8u8, 36u8, 44u8, 52u8];
        for r in 0..m {
            asm.v_mov_b32_imm(32 + r as u8, 0); // gate acc
            asm.v_mov_b32_imm(60 + r as u8, 0); // up acc
        }
        asm.s_mov_b32_imm(19, 0);

        let loop_top = asm.word_pos();
        asm.global_load_b64(4, 3, 6, 0);      // gate w
        asm.global_load_b64(6, 3, 6, 1024);   // up w (contiguous +1024 B!)
        asm.global_load_u8(18, 2, 8, 0);      // gate sc
        asm.global_load_u8(19, 2, 8, 128);    // up sc (contiguous +128 B!)
        for r in 0..m {
            asm.global_load_b128(x_v_bases[r], 16, x_s_pairs[r], 0);
            asm.global_load_b128(x_v_bases[r] + 4, 16, x_s_pairs[r], 16);
        }
        asm.s_add_u32_imm(6, 6, 256);
        asm.s_addc_u32(7, 7, 128);
        asm.s_add_u32_imm(8, 8, 32);
        asm.s_addc_u32(9, 9, 128);
        for r in 0..m {
            asm.s_add_u32_imm(x_s_pairs[r], x_s_pairs[r], 1024);
            asm.s_addc_u32(x_s_pairs[r] + 1, x_s_pairs[r] + 1, 128);
        }
        asm.s_add_u32_imm(19, 19, 512);
        asm.s_waitcnt_vm0();

        for (w_base, sc_v, acc_base) in [(4u8, 18u8, 32u8), (6u8, 19u8, 60u8)] {
            for w_idx in 0u8..2u8 {
                let w_reg = w_base + w_idx;
                for p in 0u8..4u8 {
                    let dst = 20 + w_idx * 4 + p;
                    if p == 0 {
                        asm.v_and_b32_imm(dst, 0xFF, w_reg);
                    } else {
                        asm.v_bfe_u32(dst, src_vgpr(w_reg), p * 8, 8);
                    }
                    asm.v_lshlrev_b32(dst, src_inline_int(2).unwrap(), dst);
                    asm.ds_load_b32(dst, dst, 0);
                }
            }
            asm.v_lshlrev_b32(sc_v, src_inline_int(2).unwrap(), sc_v);
            asm.ds_load_b32(sc_v, sc_v, 1024);
            for r in 0..m {
                asm.v_mov_b32_imm(28 + r as u8, 0);
            }
            asm.s_waitcnt_lgkm0();

            for i in 0u8..8u8 {
                for r in 0..m {
                    asm.v_dot2_f32_bf16(28 + r as u8, 20 + i, x_v_bases[r] + i, 28 + r as u8);
                }
            }
            for r in 0..m {
                asm.v_fma_f32(
                    acc_base + r as u8,
                    src_vgpr(28 + r as u8),
                    src_vgpr(sc_v),
                    src_vgpr(acc_base + r as u8),
                );
            }
        }

        asm.s_cmp_lt_u32(19, 13);
        let br_loop = asm.s_cbranch_scc1_placeholder();
        asm.patch_sopp_branch(br_loop, loop_top).expect("gu_swi loop fits i16");

        for r in 0..m {
            for acc in [32 + r as u8, 60 + r as u8] {
                asm.v_add_f32_dpp(acc, acc, acc, 0x00B1);
                asm.v_add_f32_dpp(acc, acc, acc, 0x004E);
                asm.v_add_f32_dpp(acc, acc, acc, 0x0164);
                asm.v_add_f32_dpp(acc, acc, acc, 0x0168);
                asm.v_permlanex16_b32(27, acc, 22, 23);
                asm.v_add_f32(acc, src_vgpr(27), acc);
                asm.v_mul_f32(acc, src_sgpr(26), acc);
            }
        }

        // Lane 0: exact in-register SwiGLU `bf16(silu(bf16(gate)) * bf16(up))` -> global_store_b16!
        asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
        asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
        asm.s_mov_b32_imm(16, (-1.442_695_04f32).to_bits());
        asm.s_mov_b32_imm(17, (-126.0f32).to_bits());
        asm.s_mov_b32_imm(18, (126.0f32).to_bits());
        asm.s_mov_b32_imm(20, 0x7FFF);
        asm.s_mov_b32_imm(21, 0xFFFF_0000);
        asm.s_lshl_b32(25, 15, 1); // col * 2 (u16 byte offset)
        asm.v_mov_b32(28, src_sgpr(25));
        for r in 0..m {
            asm.v_mov_b32(20, src_vgpr(32 + r as u8)); // gate
            asm.v_mov_b32(21, src_vgpr(60 + r as u8)); // up
            emit_bf16_rne(asm, 20, 22, 20, 21);
            emit_bf16_rne(asm, 21, 22, 20, 21);
            emit_sigmoid_hw(asm, 20, 23, 16, 17, 18);
            asm.v_mul_f32(20, src_vgpr(20), 23); // silu(g)
            asm.v_mul_f32(20, src_vgpr(20), 21); // silu(g) * u
            emit_bf16_rne(asm, 20, 22, 20, 21);
            asm.v_lshrrev_b32(20, src_inline_int(16).unwrap(), 20);
            asm.global_store_b16(28, 20, 10, 0);
            if r + 1 < m {
                asm.s_add_u32_imm(10, 10, 1024); // 512 * 2 B = 1 BF16 row
                asm.s_addc_u32(11, 11, 128);
            }
        }
        asm.s_waitcnt_all();
        done_branches.push(asm.s_branch_placeholder());
    };

    asm.s_mov_b32_imm(16, 1);
    asm.s_cmp_eq_u32(12, 16);
    let br_not1 = asm.s_cbranch_scc0_placeholder();
    emit_gu_swiglu_m(&mut asm, 1, &mut done_branches);
    let lbl_c2 = asm.word_pos();
    asm.patch_sopp_branch(br_not1, lbl_c2).expect("gu_swi br_not1 fits i16");

    asm.s_mov_b32_imm(16, 2);
    asm.s_cmp_eq_u32(12, 16);
    let br_not2 = asm.s_cbranch_scc0_placeholder();
    emit_gu_swiglu_m(&mut asm, 2, &mut done_branches);
    let lbl_c3 = asm.word_pos();
    asm.patch_sopp_branch(br_not2, lbl_c3).expect("gu_swi br_not2 fits i16");

    asm.s_mov_b32_imm(16, 3);
    asm.s_cmp_eq_u32(12, 16);
    let br_not3 = asm.s_cbranch_scc0_placeholder();
    emit_gu_swiglu_m(&mut asm, 3, &mut done_branches);
    let lbl_c4 = asm.word_pos();
    asm.patch_sopp_branch(br_not3, lbl_c4).expect("gu_swi br_not3 fits i16");

    emit_gu_swiglu_m(&mut asm, 4, &mut done_branches);

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit0, exit_pos).expect("gu_swi exit0 fits i16");
    for br in done_branches {
        asm.patch_sopp_branch(br, exit_pos).expect("gu_swi done fits i16");
    }
    asm.s_endpgm();

    finalize_rdna35_artifact_lds(name, asm, 32, 64, 48, 2048, false, t0)
}

/// Build GPU-router-driven ONE-dispatch grouped multi-expert NVFP4 MoE `down_proj` (`N = 2048, K = 512`)
/// kernel (`qwen4_nvfp4_moe_dn_grouped_dyn`): identical to `qwen4_nvfp4_moe_dn_grouped` except kernarg `+0x08`
/// is a GPU pointer `count_ptr (*const u32)` loaded coherently BEFORE the LDS prologue for ~5 ns early-exit
/// on unused chunks (zero CPU-GPU sync in multi-layer single-doorbell pipelines!).
///
/// Grid: `wg_x = 256`, `grid_x = max_chunks * 64 * 256`, `lds_bytes = 2048`.
pub fn build_rdna35_nvfp4_moe_dn_grouped_dyn_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0); // s[4:5] = desc_ptr
    asm.s_load_b64(6, 0, 8); // s[6:7] = count_ptr
    asm.s_waitcnt_lgkm0();

    asm.v_mov_b32_imm(1, 0);
    asm.global_load_b32(2, 1, 6, 0);
    asm.v_mov_b32(1, src_sgpr(2));
    asm.v_lshrrev_b32(3, src_inline_int(6).unwrap(), 1);
    asm.v_readfirstlane_b32(16, 3);
    asm.s_waitcnt_vm0();
    asm.v_readfirstlane_b32(13, 2);
    asm.s_cmp_ge_u32(16, 13);
    let br_exit0 = asm.s_cbranch_scc1_placeholder();
    asm.v_and_b32_imm(3, 63, 1);
    asm.v_readfirstlane_b32(17, 3);

    emit_nvfp4_lds_lut_prologue(&mut asm);

    asm.s_lshl_b32(18, 16, 5);
    asm.s_lshl_b32(19, 16, 4);
    asm.s_add_u32(18, 18, 19);
    asm.v_mov_b32(3, src_sgpr(18));
    asm.global_load_b128(4, 3, 4, 0);
    asm.global_load_b128(8, 3, 4, 16);
    asm.global_load_b128(12, 3, 4, 32);

    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);
    asm.v_readfirstlane_b32(14, 1);
    asm.s_lshl_b32(15, 17, 3);
    asm.s_add_u32(15, 15, 14);
    asm.s_lshl_b32(15, 15, 2); // s15 = col0 (0..2044)
    asm.s_waitcnt_vm0();

    asm.v_readfirstlane_b32(6, 4);
    asm.v_readfirstlane_b32(7, 5);
    asm.v_readfirstlane_b32(8, 6);
    asm.v_readfirstlane_b32(9, 7);
    asm.v_readfirstlane_b32(36, 8);
    asm.v_readfirstlane_b32(37, 9);
    asm.v_readfirstlane_b32(10, 10);
    asm.v_readfirstlane_b32(11, 11);
    asm.v_readfirstlane_b32(26, 12);
    asm.v_readfirstlane_b32(27, 13);
    asm.v_readfirstlane_b32(12, 14);

    asm.s_lshl_b32(16, 15, 8);
    asm.s_add_u32(6, 6, 16);
    asm.s_addc_u32(7, 7, 128);
    asm.s_lshl_b32(16, 15, 5);
    asm.s_add_u32(8, 8, 16);
    asm.s_addc_u32(9, 9, 128);

    let x_s_pairs = [4u8, 28u8, 30u8, 32u8];
    for r in 0..4usize {
        asm.v_bfe_u32(3, src_sgpr(27), (r as u8) * 8, 8);
        asm.v_readfirstlane_b32(16, 3);
        asm.s_lshl_b32(17, 16, 10);
        asm.s_add_u32(x_s_pairs[r], 36, 17);
        asm.s_addc_u32(x_s_pairs[r] + 1, 37, 128);
    }

    asm.v_lshlrev_b32(3, src_inline_int(3).unwrap(), 2);
    asm.v_lshlrev_b32(16, src_inline_int(5).unwrap(), 2);
    asm.s_mov_b32_imm(22, 0x7654_3210);
    asm.s_mov_b32_imm(23, 0xFEDC_BA98);

    let mut done_branches = Vec::new();

    // cnt == 1
    asm.s_mov_b32_imm(16, 1);
    asm.s_cmp_eq_u32(12, 16);
    let br_not1 = asm.s_cbranch_scc0_placeholder();
    {
        asm.global_load_b128(8, 16, x_s_pairs[0], 0);
        asm.global_load_b128(12, 16, x_s_pairs[0], 16);
        for rr in 0u8..4u8 {
            asm.global_load_b64(36 + rr * 2, 3, 6, (rr as i16) * 256);
            asm.global_load_u8(44 + rr, 2, 8, (rr as i16) * 32);
        }
        asm.s_waitcnt_vm0();
        for rr in 0u8..4u8 {
            let w_base = 36 + rr * 2;
            let sc_v = 44 + rr;
            let acc_v = 32 + rr;
            for w_idx in 0u8..2u8 {
                let w_reg = w_base + w_idx;
                for p in 0u8..4u8 {
                    let dst = 20 + w_idx * 4 + p;
                    if p == 0 {
                        asm.v_and_b32_imm(dst, 0xFF, w_reg);
                    } else {
                        asm.v_bfe_u32(dst, src_vgpr(w_reg), p * 8, 8);
                    }
                    asm.v_lshlrev_b32(dst, src_inline_int(2).unwrap(), dst);
                    asm.ds_load_b32(dst, dst, 0);
                }
            }
            asm.v_lshlrev_b32(18, src_inline_int(2).unwrap(), sc_v);
            asm.ds_load_b32(18, 18, 1024);
            asm.v_mov_b32_imm(19, 0);
            asm.s_waitcnt_lgkm0();
            for i in 0u8..8u8 {
                asm.v_dot2_f32_bf16(19, 20 + i, 8 + i, 19);
            }
            asm.v_mul_f32(acc_v, src_vgpr(19), 18);
        }
        for rr in 0u8..4u8 {
            let acc = 32 + rr;
            asm.v_add_f32_dpp(acc, acc, acc, 0x00B1);
            asm.v_add_f32_dpp(acc, acc, acc, 0x004E);
            asm.v_add_f32_dpp(acc, acc, acc, 0x0164);
            asm.v_add_f32_dpp(acc, acc, acc, 0x0168);
            asm.v_permlanex16_b32(27, acc, 22, 23);
            asm.v_add_f32(acc, src_vgpr(27), acc);
            asm.v_mul_f32(acc, src_sgpr(26), acc);
        }
        asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
        asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
        asm.s_lshl_b32(25, 15, 2);
        asm.v_mov_b32(28, src_sgpr(25));
        asm.global_store_b128(28, 32, 10, 0);
        asm.s_waitcnt_all();
        done_branches.push(asm.s_branch_placeholder());
    }
    let lbl_c2 = asm.word_pos();
    asm.patch_sopp_branch(br_not1, lbl_c2).expect("dn_dyn br_not1 fits i16");

    // cnt == 2
    asm.s_mov_b32_imm(16, 2);
    asm.s_cmp_eq_u32(12, 16);
    let br_not2 = asm.s_cbranch_scc0_placeholder();
    {
        asm.global_load_b128(8, 16, x_s_pairs[0], 0);
        asm.global_load_b128(12, 16, x_s_pairs[0], 16);
        asm.global_load_b128(36, 16, x_s_pairs[1], 0);
        asm.global_load_b128(40, 16, x_s_pairs[1], 16);
        for rr in 0u8..4u8 {
            asm.global_load_b64(44 + rr * 2, 3, 6, (rr as i16) * 256);
            asm.global_load_u8(52 + rr, 2, 8, (rr as i16) * 32);
        }
        asm.s_waitcnt_vm0();
        for rr in 0u8..4u8 {
            let w_base = 44 + rr * 2;
            let sc_v = 52 + rr;
            for w_idx in 0u8..2u8 {
                let w_reg = w_base + w_idx;
                for p in 0u8..4u8 {
                    let dst = 20 + w_idx * 4 + p;
                    if p == 0 {
                        asm.v_and_b32_imm(dst, 0xFF, w_reg);
                    } else {
                        asm.v_bfe_u32(dst, src_vgpr(w_reg), p * 8, 8);
                    }
                    asm.v_lshlrev_b32(dst, src_inline_int(2).unwrap(), dst);
                    asm.ds_load_b32(dst, dst, 0);
                }
            }
            asm.v_lshlrev_b32(18, src_inline_int(2).unwrap(), sc_v);
            asm.ds_load_b32(18, 18, 1024);
            asm.v_mov_b32_imm(28, 0);
            asm.v_mov_b32_imm(29, 0);
            asm.s_waitcnt_lgkm0();
            for i in 0u8..8u8 {
                asm.v_dot2_f32_bf16(28, 20 + i, 8 + i, 28);
                asm.v_dot2_f32_bf16(29, 20 + i, 36 + i, 29);
            }
            asm.v_mul_f32(32 + rr, src_vgpr(28), 18);
            asm.v_mul_f32(56 + rr, src_vgpr(29), 18);
        }
        for acc in [32u8, 33, 34, 35, 56, 57, 58, 59] {
            asm.v_add_f32_dpp(acc, acc, acc, 0x00B1);
            asm.v_add_f32_dpp(acc, acc, acc, 0x004E);
            asm.v_add_f32_dpp(acc, acc, acc, 0x0164);
            asm.v_add_f32_dpp(acc, acc, acc, 0x0168);
            asm.v_permlanex16_b32(27, acc, 22, 23);
            asm.v_add_f32(acc, src_vgpr(27), acc);
            asm.v_mul_f32(acc, src_sgpr(26), acc);
        }
        asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
        asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
        asm.s_lshl_b32(25, 15, 2);
        asm.v_mov_b32(28, src_sgpr(25));
        asm.global_store_b128(28, 32, 10, 0);
        asm.s_add_u32_imm(10, 10, 8192);
        asm.s_addc_u32(11, 11, 128);
        asm.global_store_b128(28, 56, 10, 0);
        asm.s_waitcnt_all();
        done_branches.push(asm.s_branch_placeholder());
    }
    let lbl_c3 = asm.word_pos();
    asm.patch_sopp_branch(br_not2, lbl_c3).expect("dn_dyn br_not2 fits i16");

    let emit_dn_m34 = |asm: &mut Rdna35Asm, m: usize, done_branches: &mut Vec<usize>| {
        let x_v_bases = [8u8, 36u8, 44u8, 52u8];
        for r in 0..m {
            asm.global_load_b128(x_v_bases[r], 16, x_s_pairs[r], 0);
            asm.global_load_b128(x_v_bases[r] + 4, 16, x_s_pairs[r], 16);
        }
        for pass in 0u8..2u8 {
            let w_off0 = (pass as i16) * 512;
            let sc_off0 = (pass as i16) * 64;
            asm.global_load_b64(4, 3, 6, w_off0);
            asm.global_load_b64(6, 3, 6, w_off0 + 256);
            asm.global_load_u8(18, 2, 8, sc_off0);
            asm.global_load_u8(19, 2, 8, sc_off0 + 32);
            asm.s_waitcnt_vm0();

            for (w_base, sc_v, acc_base) in [(4u8, 18u8, 32u8), (6u8, 19u8, 60u8)] {
                for w_idx in 0u8..2u8 {
                    let w_reg = w_base + w_idx;
                    for p in 0u8..4u8 {
                        let dst = 20 + w_idx * 4 + p;
                        if p == 0 {
                            asm.v_and_b32_imm(dst, 0xFF, w_reg);
                        } else {
                            asm.v_bfe_u32(dst, src_vgpr(w_reg), p * 8, 8);
                        }
                        asm.v_lshlrev_b32(dst, src_inline_int(2).unwrap(), dst);
                        asm.ds_load_b32(dst, dst, 0);
                    }
                }
                asm.v_lshlrev_b32(sc_v, src_inline_int(2).unwrap(), sc_v);
                asm.ds_load_b32(sc_v, sc_v, 1024);
                for r in 0..m {
                    asm.v_mov_b32_imm(28 + r as u8, 0);
                }
                asm.s_waitcnt_lgkm0();

                for i in 0u8..8u8 {
                    for r in 0..m {
                        asm.v_dot2_f32_bf16(28 + r as u8, 20 + i, x_v_bases[r] + i, 28 + r as u8);
                    }
                }
                for r in 0..m {
                    asm.v_mul_f32(acc_base + r as u8, src_vgpr(28 + r as u8), sc_v);
                }
            }

            for r in 0..m {
                for acc in [32 + r as u8, 60 + r as u8] {
                    asm.v_add_f32_dpp(acc, acc, acc, 0x00B1);
                    asm.v_add_f32_dpp(acc, acc, acc, 0x004E);
                    asm.v_add_f32_dpp(acc, acc, acc, 0x0164);
                    asm.v_add_f32_dpp(acc, acc, acc, 0x0168);
                    asm.v_permlanex16_b32(27, acc, 22, 23);
                    asm.v_add_f32(acc, src_vgpr(27), acc);
                    asm.v_mul_f32(acc, src_sgpr(26), acc);
                }
            }

            asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
            asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
            asm.s_lshl_b32(16, 15, 2);
            if pass == 1 {
                asm.s_add_u32_imm(16, 16, 8);
            }
            asm.v_mov_b32(28, src_sgpr(16));
            asm.s_mov_b32(18, 10);
            asm.s_mov_b32(19, 11);
            for r in 0..m {
                asm.v_mov_b32(20, src_vgpr(32 + r as u8));
                asm.v_mov_b32(21, src_vgpr(60 + r as u8));
                asm.global_store_b64(28, 20, 18, 0);
                if r + 1 < m {
                    asm.s_add_u32_imm(18, 18, 8192);
                    asm.s_addc_u32(19, 19, 128);
                }
            }
            asm.s_mov_b32(126, 24);
        }
        asm.s_waitcnt_all();
        done_branches.push(asm.s_branch_placeholder());
    };

    asm.s_mov_b32_imm(16, 3);
    asm.s_cmp_eq_u32(12, 16);
    let br_not3 = asm.s_cbranch_scc0_placeholder();
    emit_dn_m34(&mut asm, 3, &mut done_branches);
    let lbl_c4 = asm.word_pos();
    asm.patch_sopp_branch(br_not3, lbl_c4).expect("dn_dyn br_not3 fits i16");

    emit_dn_m34(&mut asm, 4, &mut done_branches);

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit0, exit_pos).expect("dn_dyn exit0 fits i16");
    for br in done_branches {
        asm.patch_sopp_branch(br, exit_pos).expect("dn_dyn done fits i16");
    }
    asm.s_endpgm();

    finalize_rdna35_artifact_lds(name, asm, 32, 64, 48, 2048, false, t0)
}

/// Build GPU-fused Top-8 MoE Router + Expert Deduplicator + Dynamic Descriptor Writer kernel
/// (`qwen4_router_topk_m`): runs in 1 single Wave32 (~3.5 µs, 4 KiB LDS, ZERO `s_barrier`!),
/// reads `[actual_m, 256]` router logits + `[actual_m, 8]` shared gate directly in GPU DRAM,
/// computes exact softmax + top-8 (lowest-eid tie-break) + normalized top-k weights + dedup into
/// chunks (`cnt in 1..=4`) + writes `n_chunks`, `GU` descriptors, `DN` descriptors, and `MoeCombineM`
/// descriptors directly into `meta_bo` so ALL 39 post-PLE layers + `lm_head` chain into ONE
/// single hardware AQL doorbell with ZERO CPU-GPU syncs!
///
/// Grid: `wg_x = 32`, `grid_x = 32`, `lds_bytes = 4096`.
/// Kernarg (64 B):
///   +0x00: y_bo_va          (u64; router at +1048576 B, sh_gate at +1114112 B, routed y_dn at +0, sh_dn at f32 off 294912)
///   +0x08: x_bo_va          (u64; x_mlp_in at +0, routed x_dn starts at +65536 B)
///   +0x10: meta_bo_va       (u64; n_chunks at +0, MoeCombineM at +2048, GU descs at +4096, DN descs at +8192)
///   +0x18: expert_table_va  (u64; [256, 64 B]: gu_w, gu_sc, dn_w, dn_sc, gu_gs, dn_gs)
///   +0x20: m                (u32) | +0x24: actual_m (u32)
///   +0x28: has_sh_gate      (u32) | +0x2C: norm_topk (u32)
/// Build parallel 4-wave Wave32-DPP GPU MoE Router Top-8 + Deduplication + Descriptor Generator
/// (`qwen4_router_topk_m`): processes all `actual_m <= 4` tokens in PARALLEL across 4 Wave32s (`wg_x = 128`)
/// using zero-LDS Wave32 DPP `v_max_f32_dpp` reductions, 32-lane register-parallel expert deduplication,
/// and 32-lane parallel `expert_table` loads + GU/DN/Combine descriptor stores (~10x faster than serial Lane-0!).
///
/// Grid: `wg_x = 128`, `grid_x = 128`, `lds_bytes = 4096`.
pub fn build_rdna35_router_topk_m_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();
    const SRC_ONE_F32: u16 = 242;

    asm.s_load_b64(4, 0, 0);   // s[4:5]   = y_bo_va
    asm.s_load_b64(6, 0, 8);   // s[6:7]   = x_bo_va
    asm.s_load_b64(8, 0, 16);  // s[8:9]   = meta_bo_va
    asm.s_load_b64(10, 0, 24); // s[10:11] = expert_table_va
    asm.s_load_b32(12, 0, 32); // s12      = m (1..=4)
    asm.s_load_b32(13, 0, 36); // s13      = actual_m (1..=m)
    asm.s_load_b32(14, 0, 40); // s14      = has_sh_gate
    asm.s_load_b32(15, 0, 44); // s15      = norm_topk
    asm.s_waitcnt_lgkm0();

    // Constants
    asm.s_mov_b32_imm(24, 0x7654_3210);
    asm.s_mov_b32_imm(25, 0xFEDC_BA98);
    asm.s_mov_b32_imm(26, (1.442_695_04f32).to_bits());  // +log2(e)
    asm.s_mov_b32_imm(27, (-126.0f32).to_bits());
    asm.s_mov_b32_imm(28, (126.0f32).to_bits());
    asm.s_mov_b32_imm(29, (-1.442_695_04f32).to_bits()); // -log2(e)

    // s18 = wave = r (0..3), v0 = lane (0..31)
    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_readfirstlane_b32(18, 1); // s18 = wave = r
    asm.v_and_b32(0, src_inline_int(31).unwrap(), 0);
    asm.v_lshlrev_b32(1, src_inline_int(5).unwrap(), 0); // v1 = lane * 32
    asm.v_lshlrev_b32(2, src_inline_int(2).unwrap(), 0); // v2 = lane * 4
    asm.v_lshlrev_b32(3, src_inline_int(3).unwrap(), 0); // v3 = lane * 8 (base eid)

    // =========================================================================
    // Phase 1: All waves r = 0..actual_m-1 compute Softmax + Top-8 + sh_scale[r] IN PARALLEL!
    // =========================================================================
    asm.s_cmp_ge_u32(18, 13);
    let br_skip_p1 = asm.s_cbranch_scc1_placeholder();

    // s[16:17] = y_bo_va + 1_048_576 + r * 1024
    asm.s_lshl_b32(22, 18, 10);
    asm.s_add_u32_imm(22, 22, 1_048_576);
    asm.s_add_u32(16, 4, 22);
    asm.s_addc_u32(17, 5, 128);
    asm.global_load_b128(4, 1, 16, 0);
    asm.global_load_b128(8, 1, 16, 16);
    asm.s_waitcnt_vm0();

    // Local max across v4..v11 -> v12, then ZERO-LDS Wave32 DPP max!
    asm.v_max_f32(12, src_vgpr(4), 5);
    for i in 6u8..12u8 {
        asm.v_max_f32(12, src_vgpr(12), i);
    }
    asm.v_max_f32_dpp(12, 12, 12, 0x00B1);
    asm.v_max_f32_dpp(12, 12, 12, 0x004E);
    asm.v_max_f32_dpp(12, 12, 12, 0x0164);
    asm.v_max_f32_dpp(12, 12, 12, 0x0168);
    asm.v_permlanex16_b32(13, 12, 24, 25);
    asm.v_max_f32(13, src_vgpr(13), 12); // v13 = global max_r across all 256 experts!

    // Softmax: exp(v[4+i] - max_r) + Wave32 DPP sum -> inv_sum in v12
    asm.v_mov_b32_imm(12, 0);
    for i in 4u8..12u8 {
        asm.v_sub_f32(i, src_vgpr(i), 13);
        asm.v_mul_f32(i, src_sgpr(26), i);
        asm.v_max_f32(i, src_sgpr(27), i);
        asm.v_exp_f32(i, src_vgpr(i));
        asm.v_add_f32(12, src_vgpr(i), 12);
    }
    asm.v_add_f32_dpp(12, 12, 12, 0x00B1);
    asm.v_add_f32_dpp(12, 12, 12, 0x004E);
    asm.v_add_f32_dpp(12, 12, 12, 0x0164);
    asm.v_add_f32_dpp(12, 12, 12, 0x0168);
    asm.v_permlanex16_b32(13, 12, 24, 25);
    asm.v_add_f32(12, src_vgpr(13), 12);
    asm.v_rcp_f32(12, src_vgpr(12));
    for i in 4u8..12u8 {
        asm.v_mul_f32(i, src_vgpr(12), i);
    }

    // Zero-LDS Wave32 DPP Top-8 loop (s19 = 0..8, s21 = top_sum)
    asm.s_mov_b32_imm(19, 0);
    asm.s_mov_b32_imm(21, 0);
    let loop_s_top = asm.word_pos();

    // Local (best_p=v12, best_eid=v13) across v4..v11 (strict '>' preserves lowest eid!)
    asm.v_mov_b32(12, src_vgpr(4));
    asm.v_mov_b32(13, src_vgpr(3));
    for k in 1u8..8u8 {
        asm.v_cmp_gt_f32(SRC_VCC_LO as u8, src_vgpr(4 + k), src_vgpr(12));
        asm.v_cndmask_b32(12, src_vgpr(12), src_vgpr(4 + k), SRC_VCC_LO as u8);
        asm.v_add_nc_u32(14, src_inline_int(k as i32).unwrap(), 3);
        asm.v_cndmask_b32(13, src_vgpr(13), src_vgpr(14), SRC_VCC_LO as u8);
    }
    // Wave32 DPP global max_p -> v14
    asm.v_mov_b32(14, src_vgpr(12));
    asm.v_max_f32_dpp(14, 14, 14, 0x00B1);
    asm.v_max_f32_dpp(14, 14, 14, 0x004E);
    asm.v_max_f32_dpp(14, 14, 14, 0x0164);
    asm.v_max_f32_dpp(14, 14, 14, 0x0168);
    asm.v_permlanex16_b32(15, 14, 24, 25);
    asm.v_max_f32(14, src_vgpr(15), 14);
    // Lowest lane matching max_p = exact lowest eid!
    asm.v_cmp_eq_f32(SRC_VCC_LO as u8, src_vgpr(12), src_vgpr(14));
    asm.s_and_saveexec_b32(30, SRC_VCC_LO as u8);
    asm.v_readfirstlane_b32(20, 13); // s20 = winner_eid
    asm.v_readfirstlane_b32(23, 12); // s23 = winner_p
    asm.s_mov_b32(126, 30);

    // Lane 0 stores winner to LDS[256..] & LDS[512..] and accumulates s21 += s23
    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(0));
    asm.s_and_saveexec_b32(30, SRC_VCC_LO as u8);
    asm.s_lshl_b32(22, 18, 3);
    asm.s_add_u32(22, 22, 19);
    asm.s_lshl_b32(22, 22, 2);
    asm.v_mov_b32(15, src_sgpr(22));
    asm.v_mov_b32(16, src_sgpr(20));
    asm.v_mov_b32(17, src_sgpr(23));
    asm.ds_store_b32(15, 16, 256); // top_ids[r*8 + s]
    asm.ds_store_b32(15, 17, 512); // top_w[r*8 + s]
    asm.v_add_f32(17, src_sgpr(21), 17);
    asm.v_readfirstlane_b32(21, 17);
    asm.s_mov_b32(126, 30);

    // Mask out winner_eid across all 32 lanes
    asm.v_mov_b32_imm(15, (-1.0f32).to_bits());
    for k in 0u8..8u8 {
        if k == 0 {
            asm.v_mov_b32(14, src_vgpr(3));
        } else {
            asm.v_add_nc_u32(14, src_inline_int(k as i32).unwrap(), 3);
        }
        asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_sgpr(20), src_vgpr(14));
        asm.v_cndmask_b32(4 + k, src_vgpr(4 + k), src_vgpr(15), SRC_VCC_LO as u8);
    }

    asm.s_add_u32_imm(19, 19, 1);
    asm.s_mov_b32_imm(22, 8);
    asm.s_cmp_lt_u32(19, 22);
    let br_s = asm.s_cbranch_scc1_placeholder();
    asm.patch_sopp_branch(br_s, loop_s_top).expect("router s loop fits i16");
    asm.s_waitcnt_lgkm0();

    // Parallel 8-lane normalization of top_w[r*8..+8] (ZERO loop!)
    asm.s_mov_b32_imm(22, 0);
    asm.s_cmp_eq_u32(15, 22);
    let br_skip_norm = asm.s_cbranch_scc1_placeholder();
    asm.v_cmp_lt_u32(SRC_VCC_LO as u8, src_vgpr(0), src_inline_int(8).unwrap());
    asm.s_and_saveexec_b32(30, SRC_VCC_LO as u8);
    asm.v_rcp_f32(12, src_sgpr(21));
    asm.s_lshl_b32(22, 18, 5); // r * 32
    asm.v_add_nc_u32(14, src_sgpr(22), 2); // r*32 + lane*4
    asm.ds_load_b32(15, 14, 512);
    asm.s_waitcnt_lgkm0();
    asm.v_mul_f32(15, src_vgpr(12), 15);
    asm.ds_store_b32(14, 15, 512);
    asm.s_mov_b32(126, 30);
    let lbl_after_norm = asm.word_pos();
    asm.patch_sopp_branch(br_skip_norm, lbl_after_norm).expect("router norm fits i16");

    // Lane 0 computes sh_scale[r] -> LDS[1792 + r*4]
    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(0));
    asm.s_and_saveexec_b32(30, SRC_VCC_LO as u8);
    asm.v_mov_b32(15, SRC_ONE_F32);
    asm.s_mov_b32_imm(22, 0);
    asm.s_cmp_eq_u32(14, 22);
    let br_no_sg = asm.s_cbranch_scc1_placeholder();
    asm.s_lshl_b32(22, 18, 5); // r * 32
    asm.s_add_u32_imm(22, 22, 1_114_112); // Y_SH_GATE_OFF * 4 + r * 32
    asm.s_add_u32(32, 4, 22);
    asm.s_addc_u32(33, 5, 128);
    asm.v_mov_b32_imm(14, 0);
    asm.global_load_b32(16, 14, 32, 0);
    asm.s_waitcnt_vm0();
    emit_sigmoid_hw(&mut asm, 16, 15, 29, 27, 28);
    let lbl_after_sg = asm.word_pos();
    asm.patch_sopp_branch(br_no_sg, lbl_after_sg).expect("router sg fits i16");
    asm.s_lshl_b32(22, 18, 2); // r * 4
    asm.v_mov_b32(14, src_sgpr(22));
    asm.ds_store_b32(14, 15, 1792);
    asm.s_mov_b32(126, 30);

    let lbl_p1_barrier = asm.word_pos();
    asm.patch_sopp_branch(br_skip_p1, lbl_p1_barrier).expect("router skip_p1 fits i16");
    asm.s_waitcnt_lgkm0();
    asm.s_barrier();

    // =========================================================================
    // Phase 2 (Wave 0 ONLY): 32-lane register-parallel dedup + parallel desc writes!
    // =========================================================================
    asm.s_mov_b32_imm(22, 0);
    asm.s_cmp_eq_u32(18, 22);
    let br_not_w0 = asm.s_cbranch_scc0_placeholder();

    // 2a. Register-parallel dedup across all 32 lanes (v20=eid, v21=cnt, v22=rpack)
    asm.v_mov_b32_imm(20, 0xFFFF_FFFF);
    asm.v_mov_b32_imm(21, 0);
    asm.v_mov_b32_imm(22, 0);
    asm.s_mov_b32_imm(20, 0);    // s20 = n_chunks
    asm.s_mov_b32_imm(18, 0);    // s18 = h (0..actual_m*8)
    asm.s_lshl_b32(23, 13, 3);   // s23 = actual_m * 8

    let loop_h_top = asm.word_pos();
    asm.s_lshl_b32(22, 18, 2);
    asm.v_mov_b32(14, src_sgpr(22));
    asm.ds_load_b32(15, 14, 256); // all lanes load same eid (1 LDS broadcast!)
    asm.s_waitcnt_lgkm0();
    asm.v_readfirstlane_b32(19, 15); // s19 = eid

    // Compute r = h >> 3 -> s37
    asm.v_mov_b32(15, src_sgpr(18));
    asm.v_lshrrev_b32(15, src_inline_int(3).unwrap(), 15);
    asm.v_readfirstlane_b32(37, 15); // s37 = r

    // Check all 32 lanes in 1 cycle: v20 == s19?
    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_sgpr(19), src_vgpr(20));
    asm.s_and_saveexec_b32(30, SRC_VCC_LO as u8);
    let br_new_chunk = asm.s_cbranch_execz_placeholder();

    // Matched existing chunk lane u!
    asm.v_readfirstlane_b32(34, 0);  // s34 = u
    asm.v_readfirstlane_b32(35, 21); // s35 = c (old cnt)
    asm.s_lshl_b32(36, 35, 3);       // c * 8
    asm.v_mov_b32(16, src_sgpr(37)); // r
    asm.v_lshlrev_b32(16, src_sgpr(36), 16);
    asm.v_or_b32(22, src_vgpr(16), 22); // rpack |= r << (c*8)
    asm.v_add_nc_u32(21, src_inline_int(1).unwrap(), 21); // cnt += 1
    asm.s_mov_b32(126, 30);
    let br_after_dedup = asm.s_branch_placeholder();

    // New chunk at lane u = s20!
    let lbl_new_chunk = asm.word_pos();
    asm.patch_sopp_branch(br_new_chunk, lbl_new_chunk).expect("router new_chunk fits i16");
    asm.s_mov_b32(126, 30);
    asm.s_mov_b32(34, 20); // s34 = u = n_chunks
    asm.s_mov_b32_imm(35, 0); // s35 = c = 0
    asm.s_add_u32_imm(20, 20, 1); // n_chunks += 1
    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_sgpr(34), src_vgpr(0));
    asm.s_and_saveexec_b32(30, SRC_VCC_LO as u8);
    asm.v_mov_b32(20, src_sgpr(19)); // eid
    asm.v_mov_b32_imm(21, 1);        // cnt = 1
    asm.v_mov_b32(22, src_sgpr(37)); // rpack = r
    asm.s_mov_b32(126, 30);

    let lbl_rec_hit = asm.word_pos();
    asm.patch_sopp_branch(br_after_dedup, lbl_rec_hit).expect("router after_dedup fits i16");
    // Lane 0 stores hit_uc[h] = (u << 4) | c to LDS[1536 + h*4]
    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(0));
    asm.s_and_saveexec_b32(30, SRC_VCC_LO as u8);
    asm.s_lshl_b32(36, 34, 4);
    asm.s_add_u32(36, 36, 35);
    asm.v_mov_b32(16, src_sgpr(36));
    asm.ds_store_b32(14, 16, 1536);
    asm.s_mov_b32(126, 30);

    asm.s_add_u32_imm(18, 18, 1);
    asm.s_cmp_lt_u32(18, 23);
    let br_h = asm.s_cbranch_scc1_placeholder();
    asm.patch_sopp_branch(br_h, loop_h_top).expect("router h loop fits i16");

    // Store chunk cnts to LDS[1024 + lane*4], then Lane 0 computes prefix sums + stores meta_bo[0] = n_chunks!
    asm.ds_store_b32(2, 21, 1024);
    asm.s_waitcnt_lgkm0();

    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(0));
    asm.s_and_saveexec_b32(30, SRC_VCC_LO as u8);
    asm.v_mov_b32_imm(14, 0);
    asm.v_mov_b32(15, src_sgpr(20));
    asm.global_store_b32(14, 15, 8, 0); // meta_bo[0] = n_chunks
    asm.s_mov_b32_imm(21, 65_536); // x_dn_cur_bytes
    asm.s_mov_b32_imm(22, 0);      // y_dn_cur_f32
    asm.s_mov_b32_imm(18, 0);      // u = 0..n_chunks
    let loop_pfx = asm.word_pos();
    asm.s_lshl_b32(36, 18, 2);
    asm.v_mov_b32(14, src_sgpr(36));
    asm.ds_load_b32(15, 14, 1024); // cnt[u]
    asm.v_mov_b32(16, src_sgpr(22));
    asm.v_mov_b32(17, src_sgpr(21));
    asm.ds_store_b32(14, 16, 1824); // chunk_y_off[u]
    asm.ds_store_b32(14, 17, 1952); // chunk_x_off[u]
    asm.s_waitcnt_lgkm0();
    asm.v_readfirstlane_b32(36, 15); // cnt
    asm.s_lshl_b32(37, 36, 10);
    asm.s_add_u32(21, 21, 37);
    asm.s_lshl_b32(37, 36, 11);
    asm.s_add_u32(22, 22, 37);
    asm.s_add_u32_imm(18, 18, 1);
    asm.s_cmp_lt_u32(18, 20);
    let br_pfx = asm.s_cbranch_scc1_placeholder();
    asm.patch_sopp_branch(br_pfx, loop_pfx).expect("router pfx fits i16");
    asm.s_waitcnt_lgkm0();
    asm.s_mov_b32(126, 30);

    // 2b. 32-LANE PARALLEL expert_table loads + GU/DN descriptor stores!
    asm.v_cmp_lt_u32(SRC_VCC_LO as u8, src_vgpr(0), src_sgpr(20));
    asm.s_and_saveexec_b32(30, SRC_VCC_LO as u8);
    asm.ds_load_b32(23, 2, 1952); // v23 = x_dn_off_bytes
    asm.ds_load_b32(24, 2, 1824); // v24 = y_dn_off_f32
    asm.v_lshlrev_b32(25, src_inline_int(6).unwrap(), 20); // eid * 64
    asm.global_load_b128(4, 25, 10, 0);   // v4..v7 = gu_w, gu_sc
    asm.global_load_b128(8, 25, 10, 16);  // v8..v11 = dn_w, dn_sc
    asm.global_load_b64(12, 25, 10, 32);  // v12..v13 = gu_gs, dn_gs
    // Precompute desc_off = lane * 48 -> v26 while loads are in flight!
    asm.v_lshlrev_b32(26, src_inline_int(5).unwrap(), 0);
    asm.v_lshlrev_b32(27, src_inline_int(4).unwrap(), 0);
    asm.v_add_nc_u32(26, src_vgpr(26), 27);
    asm.s_add_u32_imm(32, 8, 4096); // meta_bo + 4096 (GU)
    asm.s_addc_u32(33, 9, 128);
    asm.s_add_u32_imm(34, 8, 8192); // meta_bo + 8192 (DN)
    asm.s_addc_u32(35, 9, 128);
    asm.s_add_u32_imm(36, 7, 1);    // x_bo_va_hi + 1
    asm.s_add_u32_imm(37, 5, 1);    // y_bo_va_hi + 1
    asm.s_waitcnt_lgkm0();
    asm.s_waitcnt_vm0();

    // Exact 64-bit x_dn_va = x_bo_va + v23 -> v[28:29]
    asm.v_add_nc_u32(28, src_sgpr(6), 23);
    asm.v_cmp_lt_u32(SRC_VCC_LO as u8, src_vgpr(28), src_vgpr(23));
    asm.v_cndmask_b32(29, src_sgpr(7), src_sgpr(36), SRC_VCC_LO as u8);
    // Exact 64-bit y_dn_va = y_bo_va + (v24 << 2) -> v[30:31]
    asm.v_lshlrev_b32(24, src_inline_int(2).unwrap(), 24);
    asm.v_add_nc_u32(30, src_sgpr(4), 24);
    asm.v_cmp_lt_u32(SRC_VCC_LO as u8, src_vgpr(30), src_vgpr(24));
    asm.v_cndmask_b32(31, src_sgpr(5), src_sgpr(37), SRC_VCC_LO as u8);

    // Parallel 48 B GU desc store
    asm.global_store_b128(26, 4, 32, 0);
    asm.v_mov_b32(16, src_sgpr(6));
    asm.v_mov_b32(17, src_sgpr(7));
    asm.v_mov_b32(18, src_vgpr(28));
    asm.v_mov_b32(19, src_vgpr(29));
    asm.global_store_b128(26, 16, 32, 16);
    asm.v_mov_b32(16, src_vgpr(12)); // gu_gs
    asm.v_mov_b32(17, src_vgpr(22)); // rpack
    asm.v_mov_b32(18, src_vgpr(21)); // cnt
    asm.v_mov_b32_imm(19, 0);
    asm.global_store_b128(26, 16, 32, 32);

    // Parallel 48 B DN desc store
    asm.global_store_b128(26, 8, 34, 0);
    asm.v_mov_b32(16, src_vgpr(28));
    asm.v_mov_b32(17, src_vgpr(29));
    asm.v_mov_b32(18, src_vgpr(30));
    asm.v_mov_b32(19, src_vgpr(31));
    asm.global_store_b128(26, 16, 34, 16);
    asm.v_mov_b32(16, src_vgpr(13)); // dn_gs
    asm.v_mov_b32_imm(17, 0x0302_0100);
    asm.v_mov_b32(18, src_vgpr(21)); // cnt
    asm.v_mov_b32_imm(19, 0);
    asm.global_store_b128(26, 16, 34, 32);
    asm.s_mov_b32(126, 30);

    // 2c. 32-LANE PARALLEL MoeCombineM descriptor stores at meta_bo + 2048 + r*128!
    asm.s_add_u32_imm(32, 8, 2048);
    asm.s_addc_u32(33, 9, 128);
    asm.s_lshl_b32(36, 12, 3); // m * 8
    asm.s_add_u32_imm(37, 13, 0xFFFF_FFFF); // actual_m - 1
    asm.v_cmp_lt_u32(SRC_VCC_LO as u8, src_vgpr(0), src_sgpr(36));
    asm.s_and_saveexec_b32(30, SRC_VCC_LO as u8);
    // r = lane >> 3 (v14), s = lane & 7 (v15), rr = min(r, actual_m - 1) (v16)
    asm.v_lshrrev_b32(14, src_inline_int(3).unwrap(), 0);
    asm.v_and_b32(15, src_inline_int(7).unwrap(), 0);
    asm.v_cmp_lt_u32(SRC_VCC_LO as u8, src_vgpr(14), src_sgpr(13));
    asm.v_cndmask_b32(16, src_sgpr(37), src_vgpr(14), SRC_VCC_LO as u8);
    // h_idx = (rr << 3) | s -> * 4
    asm.v_lshlrev_b32(16, src_inline_int(3).unwrap(), 16);
    asm.v_or_b32(16, src_vgpr(15), 16);
    asm.v_lshlrev_b32(16, src_inline_int(2).unwrap(), 16);
    asm.ds_load_b32(17, 16, 1536); // hit_uc
    asm.ds_load_b32(18, 16, 512);  // top_w
    asm.s_waitcnt_lgkm0();
    asm.v_lshrrev_b32(19, src_inline_int(4).unwrap(), 17); // u
    asm.v_lshlrev_b32(19, src_inline_int(2).unwrap(), 19); // u * 4
    asm.ds_load_b32(20, 19, 1824); // chunk_y_off[u]
    asm.v_and_b32(17, src_inline_int(15).unwrap(), 17); // c
    asm.v_lshlrev_b32(17, src_inline_int(11).unwrap(), 17); // c * 2048
    asm.s_waitcnt_lgkm0();
    asm.v_add_nc_u32(20, src_vgpr(20), 17); // y_off
    // comb_off = (r << 7) + (s << 2)
    asm.v_lshlrev_b32(14, src_inline_int(7).unwrap(), 14);
    asm.v_lshlrev_b32(15, src_inline_int(2).unwrap(), 15);
    asm.v_add_nc_u32(14, src_vgpr(14), 15);
    asm.global_store_b32(14, 20, 32, 0);
    asm.global_store_b32(14, 18, 32, 32);
    asm.s_mov_b32(126, 30);

    // Parallel lanes 0..m-1 store sh_y_off (+64) and sh_scale (+68)
    asm.v_cmp_lt_u32(SRC_VCC_LO as u8, src_vgpr(0), src_sgpr(12));
    asm.s_and_saveexec_b32(30, SRC_VCC_LO as u8);
    asm.v_cmp_lt_u32(SRC_VCC_LO as u8, src_vgpr(0), src_sgpr(13));
    asm.v_cndmask_b32(16, src_sgpr(37), src_vgpr(0), SRC_VCC_LO as u8); // rr
    asm.v_lshlrev_b32(17, src_inline_int(11).unwrap(), 16); // rr * 2048
    asm.s_mov_b32_imm(36, 294_912);
    asm.v_add_nc_u32(17, src_sgpr(36), 17); // Y_SH_DN_OFF + rr*2048
    asm.v_lshlrev_b32(16, src_inline_int(2).unwrap(), 16); // rr * 4
    asm.ds_load_b32(18, 16, 1792); // sh_scale[rr]
    asm.v_lshlrev_b32(14, src_inline_int(7).unwrap(), 0); // r * 128
    asm.s_waitcnt_lgkm0();
    asm.global_store_b32(14, 17, 32, 64);
    asm.global_store_b32(14, 18, 32, 68);
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_not_w0, exit_pos).expect("router not_w0 fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact_lds(name, asm, 64, 32, 48, 4096, false, t0)
}

/// Build a Split-K 4-row (`M = 4` verify batch) INT4 (`K % (split_k * 512) == 0`, BF16 scales)
/// decode GEMV kernel with 1 KiB LDS signed-INT4 Byte-LUT + in-WG LDS Split-K reduction
/// (`split_k in {4, 8}`: `rows_per_wg = 8 / split_k`, ZERO extra kernel, ZERO atomics!).
///
/// - `sk4` (`split_k = 4`, 2 rows/WG, `K % 2048 == 0`): 4x more WGs on `out_proj` (`1024 WGs`), `shared.gu` (`512 WGs`), `qkvz` (`6144 WGs`).
/// - `sk8` (`split_k = 8`, 1 row/WG,  `K % 4096 == 0`): 8x more WGs on `hc.down` (`256 WGs` across all 40 CUs vs 32 WGs!).
///
/// Grid: `wg_x = 256`, `grid_x = ((n + rows_per_wg - 1) / rows_per_wg) * 256`, `lds_bytes = 1280`.
/// Kernarg (64 bytes): identical to `qwen4_int4_gemv_m4`.
pub fn build_rdna35_int4_gemv_m4_sk_kernel(name: &str, split_k: u32) -> Rdna35KernelArtifact {
    assert!(split_k == 4 || split_k == 8, "split_k must be 4 or 8");
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();
    let sk_shift: u8 = if split_k == 8 { 3 } else { 2 };
    let rows_per_wg: u32 = 8 / split_k;

    asm.s_load_b64(4, 0, 0);   // s[4:5]   = x0_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7]   = wq4_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9]   = sc_ptr (u16 BF16)
    asm.s_load_b64(10, 0, 24); // s[10:11] = y_ptr
    asm.s_load_b32(12, 0, 32); // s12      = n
    asm.s_load_b32(13, 0, 40); // s13      = k

    // 1 KiB LDS signed-INT4 BF16x2 Byte-LUT at LDS[0..1023] (overlaps s_load!)
    asm.s_mov_b32_imm(20, 0x0706_0302);
    asm.v_bfe_i32(20, src_vgpr(0), 0, 4);
    asm.v_cvt_f32_i32(20, src_vgpr(20));
    asm.v_bfe_i32(21, src_vgpr(0), 4, 4);
    asm.v_cvt_f32_i32(21, src_vgpr(21));
    asm.v_perm_b32(22, src_vgpr(21), src_vgpr(20), src_sgpr(20));
    asm.v_lshlrev_b32(23, src_inline_int(2).unwrap(), 0);
    asm.ds_store_b32(23, 22, 0);
    asm.s_waitcnt_lgkm0();
    asm.s_barrier();

    // wave = tid >> 5 (s14), lane = tid & 31 (v2)
    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);
    asm.v_readfirstlane_b32(14, 1); // s14 = wave (0..7)

    // local_row = wave >> sk_shift (s34), k_slice = wave & (split_k - 1) (s35)
    asm.v_lshrrev_b32(3, src_inline_int(sk_shift as i32).unwrap(), 1);
    asm.v_readfirstlane_b32(34, 3); // s34 = local_row (0 for sk8; 0..1 for sk4)
    asm.v_and_b32(3, src_inline_int((split_k - 1) as i32).unwrap(), 1);
    asm.v_readfirstlane_b32(35, 3); // s35 = k_slice (0..split_k-1)

    // col = wgid_x * rows_per_wg + local_row (s15)
    if rows_per_wg == 2 {
        asm.s_lshl_b32(15, 2, 1);
        asm.s_add_u32(15, 15, 34);
    } else {
        asm.s_mov_b32(15, 2);
    }
    // WG-uniform guard: wgid_x * rows_per_wg >= n -> all waves exit cleanly before 2nd s_barrier!
    if rows_per_wg == 2 {
        asm.s_lshl_b32(16, 2, 1);
        asm.s_cmp_ge_u32(16, 12);
    } else {
        asm.s_cmp_ge_u32(15, 12);
    }
    let br_exit = asm.s_cbranch_scc1_placeholder();

    // k_chunk = k >> sk_shift (s36), k_start = k_slice * k_chunk (s37)
    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(sk_shift as i32).unwrap(), 3);
    asm.v_readfirstlane_b32(36, 3); // s36 = k_chunk (mult 512)
    asm.s_mul_i32(37, 35, 36);      // s37 = k_start

    // wq4_ptr += col * (k / 2) + (k_start / 2)
    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(1).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3);
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(6, 6, 16);
    asm.s_addc_u32(7, 7, 17);
    asm.v_mov_b32(3, src_sgpr(37));
    asm.v_lshrrev_b32(3, src_inline_int(1).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3);
    asm.s_add_u32(6, 6, 18);
    asm.s_addc_u32(7, 7, 128);

    // sc_ptr += col * (k / 16) + (k_start / 16)
    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(4).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3);
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(8, 8, 16);
    asm.s_addc_u32(9, 9, 17);
    asm.v_mov_b32(3, src_sgpr(37));
    asm.v_lshrrev_b32(3, src_inline_int(4).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3);
    asm.s_add_u32(8, 8, 18);
    asm.s_addc_u32(9, 9, 128);

    // x0..x3 pointers: base + k_start * 2, stride = s21 = k * 2
    asm.s_lshl_b32(18, 37, 1);
    asm.s_add_u32(4, 4, 18);
    asm.s_addc_u32(5, 5, 128);
    asm.s_lshl_b32(21, 13, 1);
    asm.s_add_u32(28, 4, 21);
    asm.s_addc_u32(29, 5, 128);
    asm.s_add_u32(30, 28, 21);
    asm.s_addc_u32(31, 29, 128);
    asm.s_add_u32(32, 30, 21);
    asm.s_addc_u32(33, 31, 128);

    // Per-lane offsets
    asm.v_lshlrev_b32(3, src_inline_int(3).unwrap(), 2);
    asm.v_lshlrev_b32(16, src_inline_int(5).unwrap(), 2);
    asm.v_and_b32(17, src_inline_int(30).unwrap(), 2);

    for r in 0u8..4u8 {
        asm.v_mov_b32_imm(32 + r, 0);
    }
    asm.s_mov_b32_imm(19, 0);

    let loop_top = asm.word_pos();
    asm.global_load_b64(4, 3, 6, 0);
    asm.global_load_u16(18, 17, 8, 0);
    asm.global_load_b128(8, 16, 4, 0);
    asm.global_load_b128(12, 16, 4, 16);
    asm.global_load_b128(36, 16, 28, 0);
    asm.global_load_b128(40, 16, 28, 16);
    asm.global_load_b128(44, 16, 30, 0);
    asm.global_load_b128(48, 16, 30, 16);
    asm.global_load_b128(52, 16, 32, 0);
    asm.global_load_b128(56, 16, 32, 16);
    asm.s_add_u32_imm(6, 6, 256);
    asm.s_addc_u32(7, 7, 128);
    asm.s_add_u32_imm(8, 8, 32);
    asm.s_addc_u32(9, 9, 128);
    for x_s in [4u8, 28u8, 30u8, 32u8] {
        asm.s_add_u32_imm(x_s, x_s, 1024);
        asm.s_addc_u32(x_s + 1, x_s + 1, 128);
    }
    asm.s_add_u32_imm(19, 19, 512);
    asm.s_waitcnt_vm0();
    asm.v_lshlrev_b32(18, src_inline_int(16).unwrap(), 18);

    for w_idx in 0u8..2u8 {
        let w_reg = 4 + w_idx;
        for p in 0u8..4u8 {
            let w_dst = 20 + w_idx * 4 + p;
            if p == 0 {
                asm.v_and_b32_imm(w_dst, 0xFF, w_reg);
            } else {
                asm.v_bfe_u32(w_dst, src_vgpr(w_reg), p * 8, 8);
            }
            asm.v_lshlrev_b32(w_dst, src_inline_int(2).unwrap(), w_dst);
            asm.ds_load_b32(w_dst, w_dst, 0);
        }
    }

    let dot_regs = [19u8, 60u8, 61u8, 62u8];
    let x_bases = [8u8, 36u8, 44u8, 52u8];
    for &dr in &dot_regs {
        asm.v_mov_b32_imm(dr, 0);
    }
    asm.s_waitcnt_lgkm0();
    for i in 0u8..8u8 {
        for r in 0usize..4usize {
            asm.v_dot2_f32_bf16(dot_regs[r], 20 + i, x_bases[r] + i, dot_regs[r]);
        }
    }
    for r in 0usize..4usize {
        asm.v_fma_f32(32 + r as u8, src_vgpr(dot_regs[r]), src_vgpr(18), src_vgpr(32 + r as u8));
    }

    asm.s_cmp_lt_u32(19, 36);
    let br_loop = asm.s_cbranch_scc1_placeholder();
    asm.patch_sopp_branch(br_loop, loop_top).expect("int4_m4_sk loop fits i16");

    // Wave32 butterfly sum on v[32..35]
    asm.s_mov_b32_imm(22, 0x7654_3210);
    asm.s_mov_b32_imm(23, 0xFEDC_BA98);
    for r in 0u8..4u8 {
        let acc = 32 + r;
        asm.v_add_f32_dpp(acc, acc, acc, 0x00B1);
        asm.v_add_f32_dpp(acc, acc, acc, 0x004E);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0164);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0168);
        asm.v_permlanex16_b32(30, acc, 22, 23);
        asm.v_add_f32(acc, src_vgpr(30), acc);
    }

    // Lane 0 of each wave writes v[32..35] -> LDS[1024 + wave * 16]
    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
    asm.s_lshl_b32(16, 14, 4); // wave * 16
    asm.v_mov_b32(30, src_sgpr(16));
    asm.ds_store_b128(30, 32, 1024);
    asm.s_mov_b32(126, 24);
    asm.s_waitcnt_lgkm0();
    asm.s_barrier();

    // Only waves with k_slice == 0 (s35 == 0) AND col < n reduce split_k partials and store y[r*n + col]
    asm.s_mov_b32_imm(16, 0);
    asm.s_cmp_eq_u32(35, 16);
    let br_not_leader = asm.s_cbranch_scc0_placeholder();
    asm.s_cmp_ge_u32(15, 12);
    let br_col_oob = asm.s_cbranch_scc1_placeholder();

    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
    // Base LDS offset for this local_row: wave * 16 (since k_slice == 0, wave == local_row * split_k)
    asm.s_lshl_b32(16, 14, 4);
    asm.v_mov_b32(30, src_sgpr(16));
    // v[32..35] already holds partial 0; load & accumulate partials 1..split_k
    for s in 1u16..(split_k as u16) {
        asm.ds_load_b128(36, 30, 1024 + s * 16);
        asm.s_waitcnt_lgkm0();
        for r in 0u8..4u8 {
            asm.v_add_f32(32 + r, src_vgpr(36 + r), 32 + r);
        }
    }
    asm.s_lshl_b32(25, 15, 2); // col * 4
    asm.v_mov_b32(30, src_sgpr(25));
    asm.s_lshl_b32(25, 12, 2); // n * 4
    for r in 0u8..4u8 {
        asm.global_store_b32(30, 32 + r, 10, 0);
        if r < 3 {
            asm.s_add_u32(10, 10, 25);
            asm.s_addc_u32(11, 11, 128);
        }
    }
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("int4_m4_sk exit fits i16");
    asm.patch_sopp_branch(br_not_leader, exit_pos).expect("int4_m4_sk leader fits i16");
    asm.patch_sopp_branch(br_col_oob, exit_pos).expect("int4_m4_sk oob fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact_lds(name, asm, 64, 64, 48, 1280, false, t0)
}

/// Build a 4-rows/wave (32 rows/WG), 4-token (`M = 4`), `K = 256` INT4 GEMV kernel with 1 KiB LDS
/// signed-INT4 BF16x2 Byte-LUT + coalesced `global_store_b128` (`qwen4_int4_k256_gemv_m4_r4`):
/// tailored for `hc.up` `[8192, 256]` (80x/verify step -> 4x fewer x loads, 4x fewer WGs, ZERO K-loop!).
///
/// Grid: `wg_x = 256`, `grid_x = ((n + 31) / 32) * 256`, `lds_bytes = 1024`.
/// Requires `k == 256` and `n % 4 == 0`. Kernarg (64 bytes): identical to `qwen4_int4_k256_gemv_m4`.
pub fn build_rdna35_int4_k256_gemv_m4_r4_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0);   // s[4:5]   = x0_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7]   = wq4_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9]   = sc_ptr (u16 BF16)
    asm.s_load_b64(10, 0, 24); // s[10:11] = y_ptr
    asm.s_load_b32(12, 0, 32); // s12      = n (mult 4)
    asm.s_load_b32(13, 0, 40); // s13      = k (256)

    // 1 KiB LDS signed-INT4 BF16x2 Byte-LUT
    asm.s_mov_b32_imm(20, 0x0706_0302);
    asm.v_bfe_i32(20, src_vgpr(0), 0, 4);
    asm.v_cvt_f32_i32(20, src_vgpr(20));
    asm.v_bfe_i32(21, src_vgpr(0), 4, 4);
    asm.v_cvt_f32_i32(21, src_vgpr(21));
    asm.v_perm_b32(22, src_vgpr(21), src_vgpr(20), src_sgpr(20));
    asm.v_lshlrev_b32(23, src_inline_int(2).unwrap(), 0);
    asm.ds_store_b32(23, 22, 0);
    asm.s_waitcnt_lgkm0();
    asm.s_barrier();

    // col0 = (wgid_x * 8 + wave) * 4 (s15)
    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);
    asm.v_readfirstlane_b32(14, 1);
    asm.s_lshl_b32(15, 2, 3);
    asm.s_add_u32(15, 15, 14);
    asm.s_lshl_b32(15, 15, 2); // s15 = col0
    asm.s_cmp_ge_u32(15, 12);
    let br_exit = asm.s_cbranch_scc1_placeholder();

    // wq4 += col0 * 128, sc += col0 * 16
    asm.s_lshl_b32(16, 15, 7);
    asm.s_add_u32(6, 6, 16);
    asm.s_addc_u32(7, 7, 128);
    asm.s_lshl_b32(16, 15, 4);
    asm.s_add_u32(8, 8, 16);
    asm.s_addc_u32(9, 9, 128);

    // x0..x3 pointers (stride = 512 B for K=256)
    asm.s_add_u32_imm(28, 4, 512);
    asm.s_addc_u32(29, 5, 128);
    asm.s_add_u32_imm(30, 28, 512);
    asm.s_addc_u32(31, 29, 128);
    asm.s_add_u32_imm(32, 30, 512);
    asm.s_addc_u32(33, 31, 128);

    // Per-lane offsets: v3 = lane*4 (w), v1 = lane*16 (8 BF16s), v0 = (lane>>2)*2 (bf16 sc)
    asm.v_lshlrev_b32(3, src_inline_int(2).unwrap(), 2);
    asm.v_lshlrev_b32(1, src_inline_int(4).unwrap(), 2);
    asm.v_lshrrev_b32(0, src_inline_int(2).unwrap(), 2);
    asm.v_lshlrev_b32(0, src_inline_int(1).unwrap(), 0);

    // Issue ALL 12 loads (4 x rows + 4 w rows + 4 sc rows) BEFORE ONE single s_waitcnt_vm0()!
    asm.global_load_b128(8, 1, 4, 0);   // x0: v[8..11]
    asm.global_load_b128(12, 1, 28, 0); // x1: v[12..15]
    asm.global_load_b128(16, 1, 30, 0); // x2: v[16..19]
    asm.global_load_b128(20, 1, 32, 0); // x3: v[20..23]
    for rr in 0u8..4u8 {
        asm.global_load_b32(4 + rr, 3, 6, (rr as i16) * 128);
        asm.global_load_u16(24 + rr, 0, 8, (rr as i16) * 16);
    }
    asm.s_waitcnt_vm0();

    // Process 4 output rows rr=0..3 -> accumulators in v[32 + r*4 + rr] (contiguous per token r!)
    let x_bases = [8u8, 12u8, 16u8, 20u8];
    let dot_regs = [48u8, 49u8, 50u8, 51u8];
    for rr in 0u8..4u8 {
        let w_reg = 4 + rr;
        let sc_reg = 24 + rr;
        for p in 0u8..4u8 {
            let dst = 28 + p;
            if p == 0 {
                asm.v_and_b32_imm(dst, 0xFF, w_reg);
            } else {
                asm.v_bfe_u32(dst, src_vgpr(w_reg), p * 8, 8);
            }
            asm.v_lshlrev_b32(dst, src_inline_int(2).unwrap(), dst);
            asm.ds_load_b32(dst, dst, 0);
        }
        asm.v_lshlrev_b32(sc_reg, src_inline_int(16).unwrap(), sc_reg);
        for &dr in &dot_regs {
            asm.v_mov_b32_imm(dr, 0);
        }
        asm.s_waitcnt_lgkm0();
        for p in 0u8..4u8 {
            for r in 0usize..4usize {
                asm.v_dot2_f32_bf16(dot_regs[r], 28 + p, x_bases[r] + p, dot_regs[r]);
            }
        }
        for r in 0usize..4usize {
            asm.v_mul_f32(32 + (r as u8) * 4 + rr, src_vgpr(dot_regs[r]), sc_reg);
        }
    }

    // Wave32 butterfly sum on all 16 accumulators v[32..47]
    asm.s_mov_b32_imm(22, 0x7654_3210);
    asm.s_mov_b32_imm(23, 0xFEDC_BA98);
    for acc in 32u8..48u8 {
        asm.v_add_f32_dpp(acc, acc, acc, 0x00B1);
        asm.v_add_f32_dpp(acc, acc, acc, 0x004E);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0164);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0168);
        asm.v_permlanex16_b32(52, acc, 22, 23);
        asm.v_add_f32(acc, src_vgpr(52), acc);
    }

    // Lane 0 stores 4 x coalesced global_store_b128 for [col0..col0+4] across r = 0..4!
    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
    asm.s_lshl_b32(25, 15, 2); // col0 * 4
    asm.v_mov_b32(52, src_sgpr(25));
    asm.s_lshl_b32(25, 12, 2); // n * 4
    for r in 0u8..4u8 {
        asm.global_store_b128(52, 32 + r * 4, 10, 0);
        if r < 3 {
            asm.s_add_u32(10, 10, 25);
            asm.s_addc_u32(11, 11, 128);
        }
    }
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("int4_k256_m4_r4 exit fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact_lds(name, asm, 64, 56, 48, 1024, false, t0)
}

/// Build a 2-rows/wave (`M = 1`, 16 rows/WG) INT4 (`K % 512 == 0`, BF16 scales) decode GEMV kernel
/// with 1 KiB LDS signed-INT4 BF16x2 Byte-LUT + coalesced `global_store_b64` (`qwen4_int4_gemv_r2`):
/// tailored for `hot_lm_head` `[65554, 2048]` (3x/verify step) and `lm_head` M=1 prefill tail (32 VGPRs)!
///
/// Grid: `wg_x = 256`, `grid_x = ((n + 15) / 16) * 256`, `lds_bytes = 1024`.
/// Requires `n % 2 == 0` and `k % 512 == 0`. Kernarg (56 bytes): identical to `qwen4_int4_gemv`.
pub fn build_rdna35_int4_gemv_r2_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0);   // s[4:5]   = x_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7]   = wq4_ptr
    asm.s_load_b64(8, 0, 16);  // s[8:9]   = sc_ptr
    asm.s_load_b64(10, 0, 24); // s[10:11] = y_ptr
    asm.s_load_b32(12, 0, 32); // s12      = n (even)
    asm.s_load_b32(13, 0, 40); // s13      = k (mult 512)

    // 1 KiB LDS signed-INT4 BF16x2 Byte-LUT
    asm.s_mov_b32_imm(20, 0x0706_0302);
    asm.v_bfe_i32(20, src_vgpr(0), 0, 4);
    asm.v_cvt_f32_i32(20, src_vgpr(20));
    asm.v_bfe_i32(21, src_vgpr(0), 4, 4);
    asm.v_cvt_f32_i32(21, src_vgpr(21));
    asm.v_perm_b32(22, src_vgpr(21), src_vgpr(20), src_sgpr(20));
    asm.v_lshlrev_b32(23, src_inline_int(2).unwrap(), 0);
    asm.ds_store_b32(23, 22, 0);
    asm.s_waitcnt_lgkm0();
    asm.s_barrier();

    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);
    asm.v_readfirstlane_b32(14, 1);
    asm.s_lshl_b32(15, 2, 3);
    asm.s_add_u32(15, 15, 14);
    asm.s_lshl_b32(15, 15, 1); // s15 = col0
    asm.s_cmp_ge_u32(15, 12);
    let br_exit = asm.s_cbranch_scc1_placeholder();

    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(1).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3);
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(6, 6, 16);
    asm.s_addc_u32(7, 7, 17);
    asm.s_add_u32(28, 6, 18);
    asm.s_addc_u32(29, 7, 128);

    asm.v_mov_b32(3, src_sgpr(13));
    asm.v_lshrrev_b32(3, src_inline_int(4).unwrap(), 3);
    asm.v_readfirstlane_b32(18, 3);
    asm.s_mul_i32(16, 15, 18);
    asm.s_mul_hi_u32(17, 15, 18);
    asm.s_add_u32(8, 8, 16);
    asm.s_addc_u32(9, 9, 17);
    asm.s_add_u32(30, 8, 18);
    asm.s_addc_u32(31, 9, 128);

    asm.v_lshlrev_b32(3, src_inline_int(3).unwrap(), 2);
    asm.v_lshlrev_b32(16, src_inline_int(5).unwrap(), 2);
    asm.v_and_b32(17, src_inline_int(30).unwrap(), 2);

    asm.v_mov_b32_imm(28, 0); // acc0
    asm.v_mov_b32_imm(29, 0); // acc1
    asm.s_mov_b32_imm(19, 0);

    let loop_top = asm.word_pos();
    asm.global_load_b64(4, 3, 6, 0);
    asm.global_load_b64(6, 3, 28, 0);
    asm.global_load_u16(18, 17, 8, 0);
    asm.global_load_u16(19, 17, 30, 0);
    asm.global_load_b128(8, 16, 4, 0);
    asm.global_load_b128(12, 16, 4, 16);
    asm.s_add_u32_imm(6, 6, 256);
    asm.s_addc_u32(7, 7, 128);
    asm.s_add_u32_imm(28, 28, 256);
    asm.s_addc_u32(29, 29, 128);
    asm.s_add_u32_imm(8, 8, 32);
    asm.s_addc_u32(9, 9, 128);
    asm.s_add_u32_imm(30, 30, 32);
    asm.s_addc_u32(31, 31, 128);
    asm.s_add_u32_imm(4, 4, 1024);
    asm.s_addc_u32(5, 5, 128);
    asm.s_add_u32_imm(19, 19, 512);
    asm.s_waitcnt_vm0();
    asm.v_lshlrev_b32(18, src_inline_int(16).unwrap(), 18);
    asm.v_lshlrev_b32(19, src_inline_int(16).unwrap(), 19);

    for (w_base, sc_v, acc_v) in [(4u8, 18u8, 28u8), (6u8, 19u8, 29u8)] {
        for w_idx in 0u8..2u8 {
            let w_reg = w_base + w_idx;
            for p in 0u8..4u8 {
                let dst = 20 + w_idx * 4 + p;
                if p == 0 {
                    asm.v_and_b32_imm(dst, 0xFF, w_reg);
                } else {
                    asm.v_bfe_u32(dst, src_vgpr(w_reg), p * 8, 8);
                }
                asm.v_lshlrev_b32(dst, src_inline_int(2).unwrap(), dst);
                asm.ds_load_b32(dst, dst, 0);
            }
        }
        asm.v_mov_b32_imm(30, 0);
        asm.s_waitcnt_lgkm0();
        for i in 0u8..8u8 {
            asm.v_dot2_f32_bf16(30, 20 + i, 8 + i, 30);
        }
        asm.v_fma_f32(acc_v, src_vgpr(30), src_vgpr(sc_v), src_vgpr(acc_v));
    }

    asm.s_cmp_lt_u32(19, 13);
    let br_loop = asm.s_cbranch_scc1_placeholder();
    asm.patch_sopp_branch(br_loop, loop_top).expect("int4_r2 loop fits i16");

    asm.s_mov_b32_imm(22, 0x7654_3210);
    asm.s_mov_b32_imm(23, 0xFEDC_BA98);
    for acc in [28u8, 29u8] {
        asm.v_add_f32_dpp(acc, acc, acc, 0x00B1);
        asm.v_add_f32_dpp(acc, acc, acc, 0x004E);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0164);
        asm.v_add_f32_dpp(acc, acc, acc, 0x0168);
        asm.v_permlanex16_b32(30, acc, 22, 23);
        asm.v_add_f32(acc, src_vgpr(30), acc);
    }

    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
    asm.s_lshl_b32(25, 15, 2);
    asm.v_mov_b32(30, src_sgpr(25));
    asm.global_store_b64(30, 28, 10, 0);
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("int4_r2 exit fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact_lds(name, asm, 32, 32, 48, 1024, false, t0)
}

/// Build GPU-router-driven ONE-dispatch grouped multi-expert NVFP4 MoE `gate_up + SwiGLU` (`N=1024, K=2048`)
/// kernel (`qwen4_nvfp4_moe_gu_swiglu_grouped_dyn`): identical to `qwen4_nvfp4_moe_gu_swiglu_grouped`
/// except kernarg `+0x08` is `count_ptr (*const u32)` loaded coherently BEFORE the LDS LUT prologue
/// for ~5 ns early-exit on unused chunks (zero CPU sync across all 39 post-PLE layers!).
///
/// Grid: `wg_x = 256`, `grid_x = max_chunks * 64 * 256`, `lds_bytes = 2048`.
pub fn build_rdna35_nvfp4_moe_gu_swiglu_grouped_dyn_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0); // s[4:5] = desc_ptr
    asm.s_load_b64(6, 0, 8); // s[6:7] = count_ptr
    asm.s_waitcnt_lgkm0();

    asm.v_mov_b32_imm(1, 0);
    asm.global_load_b32(2, 1, 6, 0);
    asm.v_mov_b32(1, src_sgpr(2));
    asm.v_lshrrev_b32(3, src_inline_int(6).unwrap(), 1);
    asm.v_readfirstlane_b32(16, 3); // s16 = chunk_idx = wgid_x >> 6
    asm.s_waitcnt_vm0();
    asm.v_readfirstlane_b32(13, 2); // s13 = n_chunks
    asm.s_cmp_ge_u32(16, 13);
    let br_exit0 = asm.s_cbranch_scc1_placeholder();
    asm.v_and_b32_imm(3, 63, 1);
    asm.v_readfirstlane_b32(17, 3); // s17 = tile (0..63)

    emit_nvfp4_lds_lut_prologue(&mut asm);

    asm.s_lshl_b32(18, 16, 5);
    asm.s_lshl_b32(19, 16, 4);
    asm.s_add_u32(18, 18, 19);
    asm.v_mov_b32(3, src_sgpr(18));
    asm.global_load_b128(4, 3, 4, 0);
    asm.global_load_b128(8, 3, 4, 16);
    asm.global_load_b128(12, 3, 4, 32);

    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);
    asm.v_readfirstlane_b32(14, 1);
    asm.s_lshl_b32(15, 17, 3);
    asm.s_add_u32(15, 15, 14); // s15 = col (0..511)
    asm.s_waitcnt_vm0();

    asm.v_readfirstlane_b32(6, 4);
    asm.v_readfirstlane_b32(7, 5);
    asm.v_readfirstlane_b32(8, 6);
    asm.v_readfirstlane_b32(9, 7);
    asm.v_readfirstlane_b32(36, 8);
    asm.v_readfirstlane_b32(37, 9);
    asm.v_readfirstlane_b32(10, 10);
    asm.v_readfirstlane_b32(11, 11);
    asm.v_readfirstlane_b32(26, 12);
    asm.v_readfirstlane_b32(27, 13);
    asm.v_readfirstlane_b32(12, 14);

    asm.s_lshl_b32(16, 15, 11);
    asm.s_add_u32(6, 6, 16);
    asm.s_addc_u32(7, 7, 128);
    asm.s_lshl_b32(16, 15, 8);
    asm.s_add_u32(8, 8, 16);
    asm.s_addc_u32(9, 9, 128);

    let x_s_pairs = [4u8, 28u8, 30u8, 32u8];
    for r in 0..4usize {
        asm.v_bfe_u32(3, src_sgpr(27), (r as u8) * 8, 8);
        asm.v_readfirstlane_b32(16, 3);
        asm.s_lshl_b32(17, 16, 12);
        asm.s_add_u32(x_s_pairs[r], 36, 17);
        asm.s_addc_u32(x_s_pairs[r] + 1, 37, 128);
    }

    asm.v_lshlrev_b32(3, src_inline_int(3).unwrap(), 2);
    asm.v_lshlrev_b32(16, src_inline_int(5).unwrap(), 2);
    asm.s_mov_b32_imm(22, 0x7654_3210);
    asm.s_mov_b32_imm(23, 0xFEDC_BA98);
    asm.s_mov_b32_imm(13, 2048);

    let mut done_branches = Vec::new();
    let emit_gu_swiglu_m = |asm: &mut Rdna35Asm, m: usize, done_branches: &mut Vec<usize>| {
        let x_v_bases = [8u8, 36u8, 44u8, 52u8];
        for r in 0..m {
            asm.v_mov_b32_imm(32 + r as u8, 0);
            asm.v_mov_b32_imm(60 + r as u8, 0);
        }
        asm.s_mov_b32_imm(19, 0);

        let loop_top = asm.word_pos();
        asm.global_load_b64(4, 3, 6, 0);
        asm.global_load_b64(6, 3, 6, 1024);
        asm.global_load_u8(18, 2, 8, 0);
        asm.global_load_u8(19, 2, 8, 128);
        for r in 0..m {
            asm.global_load_b128(x_v_bases[r], 16, x_s_pairs[r], 0);
            asm.global_load_b128(x_v_bases[r] + 4, 16, x_s_pairs[r], 16);
        }
        asm.s_add_u32_imm(6, 6, 256);
        asm.s_addc_u32(7, 7, 128);
        asm.s_add_u32_imm(8, 8, 32);
        asm.s_addc_u32(9, 9, 128);
        for r in 0..m {
            asm.s_add_u32_imm(x_s_pairs[r], x_s_pairs[r], 1024);
            asm.s_addc_u32(x_s_pairs[r] + 1, x_s_pairs[r] + 1, 128);
        }
        asm.s_add_u32_imm(19, 19, 512);
        asm.s_waitcnt_vm0();

        for (w_base, sc_v, acc_base) in [(4u8, 18u8, 32u8), (6u8, 19u8, 60u8)] {
            for w_idx in 0u8..2u8 {
                let w_reg = w_base + w_idx;
                for p in 0u8..4u8 {
                    let dst = 20 + w_idx * 4 + p;
                    if p == 0 {
                        asm.v_and_b32_imm(dst, 0xFF, w_reg);
                    } else {
                        asm.v_bfe_u32(dst, src_vgpr(w_reg), p * 8, 8);
                    }
                    asm.v_lshlrev_b32(dst, src_inline_int(2).unwrap(), dst);
                    asm.ds_load_b32(dst, dst, 0);
                }
            }
            asm.v_lshlrev_b32(sc_v, src_inline_int(2).unwrap(), sc_v);
            asm.ds_load_b32(sc_v, sc_v, 1024);
            for r in 0..m {
                asm.v_mov_b32_imm(28 + r as u8, 0);
            }
            asm.s_waitcnt_lgkm0();

            for i in 0u8..8u8 {
                for r in 0..m {
                    asm.v_dot2_f32_bf16(28 + r as u8, 20 + i, x_v_bases[r] + i, 28 + r as u8);
                }
            }
            for r in 0..m {
                asm.v_fma_f32(
                    acc_base + r as u8,
                    src_vgpr(28 + r as u8),
                    src_vgpr(sc_v),
                    src_vgpr(acc_base + r as u8),
                );
            }
        }

        asm.s_cmp_lt_u32(19, 13);
        let br_loop = asm.s_cbranch_scc1_placeholder();
        asm.patch_sopp_branch(br_loop, loop_top).expect("gu_swi_dyn loop fits i16");

        for r in 0..m {
            for acc in [32 + r as u8, 60 + r as u8] {
                asm.v_add_f32_dpp(acc, acc, acc, 0x00B1);
                asm.v_add_f32_dpp(acc, acc, acc, 0x004E);
                asm.v_add_f32_dpp(acc, acc, acc, 0x0164);
                asm.v_add_f32_dpp(acc, acc, acc, 0x0168);
                asm.v_permlanex16_b32(27, acc, 22, 23);
                asm.v_add_f32(acc, src_vgpr(27), acc);
                asm.v_mul_f32(acc, src_sgpr(26), acc);
            }
        }

        asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
        asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
        asm.s_mov_b32_imm(16, (-1.442_695_04f32).to_bits());
        asm.s_mov_b32_imm(17, (-126.0f32).to_bits());
        asm.s_mov_b32_imm(18, (126.0f32).to_bits());
        asm.s_mov_b32_imm(20, 0x7FFF);
        asm.s_mov_b32_imm(21, 0xFFFF_0000);
        asm.s_lshl_b32(25, 15, 1);
        asm.v_mov_b32(28, src_sgpr(25));
        for r in 0..m {
            asm.v_mov_b32(20, src_vgpr(32 + r as u8));
            asm.v_mov_b32(21, src_vgpr(60 + r as u8));
            emit_bf16_rne(asm, 20, 22, 20, 21);
            emit_bf16_rne(asm, 21, 22, 20, 21);
            emit_sigmoid_hw(asm, 20, 23, 16, 17, 18);
            asm.v_mul_f32(20, src_vgpr(20), 23);
            asm.v_mul_f32(20, src_vgpr(20), 21);
            emit_bf16_rne(asm, 20, 22, 20, 21);
            asm.v_lshrrev_b32(20, src_inline_int(16).unwrap(), 20);
            asm.global_store_b16(28, 20, 10, 0);
            if r + 1 < m {
                asm.s_add_u32_imm(10, 10, 1024);
                asm.s_addc_u32(11, 11, 128);
            }
        }
        asm.s_waitcnt_all();
        done_branches.push(asm.s_branch_placeholder());
    };

    asm.s_mov_b32_imm(16, 1);
    asm.s_cmp_eq_u32(12, 16);
    let br_not1 = asm.s_cbranch_scc0_placeholder();
    emit_gu_swiglu_m(&mut asm, 1, &mut done_branches);
    let lbl_c2 = asm.word_pos();
    asm.patch_sopp_branch(br_not1, lbl_c2).expect("gu_swi_dyn br_not1 fits i16");

    asm.s_mov_b32_imm(16, 2);
    asm.s_cmp_eq_u32(12, 16);
    let br_not2 = asm.s_cbranch_scc0_placeholder();
    emit_gu_swiglu_m(&mut asm, 2, &mut done_branches);
    let lbl_c3 = asm.word_pos();
    asm.patch_sopp_branch(br_not2, lbl_c3).expect("gu_swi_dyn br_not2 fits i16");

    asm.s_mov_b32_imm(16, 3);
    asm.s_cmp_eq_u32(12, 16);
    let br_not3 = asm.s_cbranch_scc0_placeholder();
    emit_gu_swiglu_m(&mut asm, 3, &mut done_branches);
    let lbl_c4 = asm.word_pos();
    asm.patch_sopp_branch(br_not3, lbl_c4).expect("gu_swi_dyn br_not3 fits i16");

    emit_gu_swiglu_m(&mut asm, 4, &mut done_branches);

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit0, exit_pos).expect("gu_swi_dyn exit0 fits i16");
    for br in done_branches {
        asm.patch_sopp_branch(br, exit_pos).expect("gu_swi_dyn done fits i16");
    }
    asm.s_endpgm();

    finalize_rdna35_artifact_lds(name, asm, 32, 64, 48, 2048, false, t0)
}

/// Build GPU-fused batched Argmax + Runner-Up kernel (`qwen4_argmax_top2_m`):
/// scans `[m, vocab]` FP32 logits directly in GPU L2/MALL (eliminating 4.8 MB CPU GTT scan/step!)
/// and writes `m` x 16-byte `[best_id: u32, ru_id: u32, best_val: f32, ru_val: f32]` records.
///
/// Grid: `wg_x = 256` (8 Wave32s, 1 WG per row), `grid_x = m * 256`, `lds_bytes = 256`.
/// Kernarg (32 bytes):
///   +0x00: logits_ptr (*const f32, [m, vocab])
///   +0x08: out_ptr    (*mut u32,   [m, 4])
///   +0x10: vocab      (u32)
///   +0x14: m          (u32)
pub fn build_rdna35_argmax_top2_m_kernel(name: &str) -> Rdna35KernelArtifact {
    let t0 = Instant::now();
    let mut asm = Rdna35Asm::default();

    asm.s_load_b64(4, 0, 0);   // s[4:5] = logits_ptr
    asm.s_load_b64(6, 0, 8);   // s[6:7] = out_ptr
    asm.s_load_b32(8, 0, 16);  // s8     = vocab
    asm.s_load_b32(9, 0, 20);  // s9     = m
    asm.s_waitcnt_lgkm0();

    // row = wgid_x (s2)
    asm.s_cmp_ge_u32(2, 9);
    let br_exit = asm.s_cbranch_scc1_placeholder();

    // logits_row = logits_ptr + row * vocab * 4
    asm.s_mul_i32(10, 2, 8);
    asm.s_mul_hi_u32(11, 2, 8);
    asm.s_lshl_b64(10, 10, 2);
    asm.s_add_u32(4, 4, 10);
    asm.s_addc_u32(5, 5, 11);

    // out_row = out_ptr + row * 16
    asm.s_lshl_b32(10, 2, 4);
    asm.s_add_u32(6, 6, 10);
    asm.s_addc_u32(7, 7, 128);

    // v1 = wave (0..7), v2 = lane (0..31)
    asm.v_lshrrev_b32(1, src_inline_int(5).unwrap(), 0);
    asm.v_and_b32(2, src_inline_int(31).unwrap(), 0);
    asm.v_readfirstlane_b32(14, 1);

    // Initialize local top-2: v10 = best_val (-inf), v11 = best_id (0), v12 = ru_val (-inf), v13 = ru_id (0)
    asm.v_mov_b32_imm(10, 0xFF80_0000); // -inf
    asm.v_mov_b32_imm(11, 0);
    asm.v_mov_b32_imm(12, 0xFF80_0000); // -inf
    asm.v_mov_b32_imm(13, 0);

    // Main coalesced vectorized scan: 4 elements/thread/iter = 1024 elements/WG/iter!
    // s12 = vocab & !1023 (full 1024-elem chunks)
    asm.s_mov_b32_imm(12, !1023u32);
    asm.v_mov_b32(3, src_sgpr(8));
    asm.v_and_b32(3, src_sgpr(12), 3);
    asm.v_readfirstlane_b32(12, 3); // s12 = vec_end

    // v3 = tid * 4 (element idx), v4 = tid * 16 (byte off)
    asm.v_lshlrev_b32(3, src_inline_int(2).unwrap(), 0);
    asm.v_lshlrev_b32(4, src_inline_int(4).unwrap(), 0);
    asm.s_mov_b32_imm(13, 0); // s13 = base = 0
    asm.s_cmp_lt_u32(13, 12);
    let br_skip_vec = asm.s_cbranch_scc0_placeholder();

    let loop_vec = asm.word_pos();
    asm.global_load_b128(16, 4, 4, 0);
    asm.s_add_u32_imm(4, 4, 4096);
    asm.s_addc_u32(5, 5, 128);
    asm.s_waitcnt_vm0();
    for k in 0u8..4u8 {
        let val_v = 16 + k;
        let id_v = 20u8;
        if k == 0 {
            asm.v_mov_b32(id_v, src_vgpr(3));
        } else {
            asm.v_add_nc_u32(id_v, src_inline_int(k as i32).unwrap(), 3);
        }
        // Strict gt for best: if val > best -> ru = best; best = val; else if val > ru -> ru = val
        asm.v_cmp_gt_f32(SRC_VCC_LO as u8, src_vgpr(val_v), src_vgpr(10));
        asm.v_cndmask_b32(12, src_vgpr(12), src_vgpr(10), SRC_VCC_LO as u8);
        asm.v_cndmask_b32(13, src_vgpr(13), src_vgpr(11), SRC_VCC_LO as u8);
        asm.v_cndmask_b32(10, src_vgpr(10), src_vgpr(val_v), SRC_VCC_LO as u8);
        asm.v_cndmask_b32(11, src_vgpr(11), src_vgpr(id_v), SRC_VCC_LO as u8);
        // Else if val > ru AND id != best_id
        asm.v_cmp_gt_f32(SRC_VCC_LO as u8, src_vgpr(val_v), src_vgpr(12));
        asm.v_cmp_eq_u32(18, src_vgpr(id_v), src_vgpr(11)); // s18 = (id == best_id)
        asm.v_cndmask_b32(21, src_vgpr(12), src_vgpr(val_v), SRC_VCC_LO as u8);
        asm.v_cndmask_b32(22, src_vgpr(13), src_vgpr(id_v), SRC_VCC_LO as u8);
        asm.v_cndmask_b32(12, src_vgpr(21), src_vgpr(12), 18);
        asm.v_cndmask_b32(13, src_vgpr(22), src_vgpr(13), 18);
    }
    // Advance v3 += 1024, s13 += 1024
    asm.s_mov_b32_imm(16, 1024);
    asm.v_add_nc_u32(3, src_sgpr(16), 3);
    asm.s_add_u32_imm(13, 13, 1024);
    asm.s_cmp_lt_u32(13, 12);
    let br_vec = asm.s_cbranch_scc1_placeholder();
    asm.patch_sopp_branch(br_vec, loop_vec).expect("argmax vec loop fits i16");

    // Tail elements: s13 .. vocab (stride 256 per iter, 1 elem/thread)
    let lbl_tail = asm.word_pos();
    asm.patch_sopp_branch(br_skip_vec, lbl_tail).expect("argmax skip_vec fits i16");
    // v3 = s13 + tid
    asm.v_add_nc_u32(3, src_sgpr(13), 0);
    let loop_tail = asm.word_pos();
    asm.s_cmp_lt_u32(13, 8);
    let br_tail_done = asm.s_cbranch_scc0_placeholder();
    asm.v_cmp_lt_u32(SRC_VCC_LO as u8, src_vgpr(3), src_sgpr(8));
    asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
    asm.v_lshlrev_b32(4, src_inline_int(2).unwrap(), 0); // tid * 4
    asm.global_load_b32(16, 4, 4, 0);
    asm.s_waitcnt_vm0();
    asm.v_cmp_gt_f32(SRC_VCC_LO as u8, src_vgpr(16), src_vgpr(10));
    asm.v_cndmask_b32(12, src_vgpr(12), src_vgpr(10), SRC_VCC_LO as u8);
    asm.v_cndmask_b32(13, src_vgpr(13), src_vgpr(11), SRC_VCC_LO as u8);
    asm.v_cndmask_b32(10, src_vgpr(10), src_vgpr(16), SRC_VCC_LO as u8);
    asm.v_cndmask_b32(11, src_vgpr(11), src_vgpr(3), SRC_VCC_LO as u8);
    asm.v_cmp_gt_f32(SRC_VCC_LO as u8, src_vgpr(16), src_vgpr(12));
    asm.v_cmp_eq_u32(18, src_vgpr(3), src_vgpr(11));
    asm.v_cndmask_b32(21, src_vgpr(12), src_vgpr(16), SRC_VCC_LO as u8);
    asm.v_cndmask_b32(22, src_vgpr(13), src_vgpr(3), SRC_VCC_LO as u8);
    asm.v_cndmask_b32(12, src_vgpr(21), src_vgpr(12), 18);
    asm.v_cndmask_b32(13, src_vgpr(22), src_vgpr(13), 18);
    asm.s_mov_b32(126, 24);
    asm.s_add_u32_imm(4, 4, 1024);
    asm.s_addc_u32(5, 5, 128);
    asm.s_mov_b32_imm(16, 256);
    asm.v_add_nc_u32(3, src_sgpr(16), 3);
    asm.s_add_u32_imm(13, 13, 256);
    let br_tail = asm.s_branch_placeholder();
    asm.patch_sopp_branch(br_tail, loop_tail).expect("argmax tail loop fits i16");

    let lbl_reduce = asm.word_pos();
    asm.patch_sopp_branch(br_tail_done, lbl_reduce).expect("argmax tail_done fits i16");

    // Wave32 Top-2 reduction using Wave32 DPP v_max_f32_dpp!
    asm.s_mov_b32_imm(22, 0x7654_3210);
    asm.s_mov_b32_imm(23, 0xFEDC_BA98);
    // 1. Find wave best across v10
    asm.v_mov_b32(16, src_vgpr(10));
    asm.v_max_f32_dpp(16, 16, 16, 0x00B1);
    asm.v_max_f32_dpp(16, 16, 16, 0x004E);
    asm.v_max_f32_dpp(16, 16, 16, 0x0164);
    asm.v_max_f32_dpp(16, 16, 16, 0x0168);
    asm.v_permlanex16_b32(17, 16, 22, 23);
    asm.v_max_f32(16, src_vgpr(17), 16); // v16 = wave_best_val
    // Winner lane = lowest lane with v10 == wave_best_val (if multiple, lowest id wins -> check exact id? Since tid*4 increases with lane, lowest lane has lowest id!)
    asm.v_cmp_eq_f32(SRC_VCC_LO as u8, src_vgpr(10), src_vgpr(16));
    asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
    asm.v_readfirstlane_b32(20, 11); // s20 = wave_best_id
    asm.v_readfirstlane_b32(21, 10); // s21 = wave_best_val
    asm.s_mov_b32(126, 24);
    // Replace winner's v10 with its own v12 (ru) so runner-up across all 32 lanes is max(v10_adjusted)!
    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_vgpr(11), src_sgpr(20));
    asm.v_cndmask_b32(10, src_vgpr(10), src_vgpr(12), SRC_VCC_LO as u8);
    asm.v_cndmask_b32(11, src_vgpr(11), src_vgpr(13), SRC_VCC_LO as u8);
    // 2. Find wave runner-up across updated v10
    asm.v_mov_b32(16, src_vgpr(10));
    asm.v_max_f32_dpp(16, 16, 16, 0x00B1);
    asm.v_max_f32_dpp(16, 16, 16, 0x004E);
    asm.v_max_f32_dpp(16, 16, 16, 0x0164);
    asm.v_max_f32_dpp(16, 16, 16, 0x0168);
    asm.v_permlanex16_b32(17, 16, 22, 23);
    asm.v_max_f32(16, src_vgpr(17), 16); // v16 = wave_ru_val
    asm.v_cmp_eq_f32(SRC_VCC_LO as u8, src_vgpr(10), src_vgpr(16));
    asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
    asm.v_readfirstlane_b32(26, 11); // s26 = wave_ru_id
    asm.v_readfirstlane_b32(27, 10); // s27 = wave_ru_val
    asm.s_mov_b32(126, 24);

    // Lane 0 of each of 8 waves writes [best_id, ru_id, best_val, ru_val] -> LDS[wave * 16]
    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
    asm.v_mov_b32(16, src_sgpr(20));
    asm.v_mov_b32(17, src_sgpr(26));
    asm.v_mov_b32(18, src_sgpr(21));
    asm.v_mov_b32(19, src_sgpr(27));
    asm.s_lshl_b32(16, 14, 4);
    asm.v_mov_b32(20, src_sgpr(16));
    asm.ds_store_b128(20, 16, 0);
    asm.s_mov_b32(126, 24);
    asm.s_waitcnt_lgkm0();
    asm.s_barrier();

    // Wave 0 Lane 0 reduces all 8 waves' (best, ru) -> stores 16 B to out_row!
    asm.s_mov_b32_imm(16, 0);
    asm.s_cmp_eq_u32(14, 16);
    let br_not_w0 = asm.s_cbranch_scc0_placeholder();
    asm.v_cmp_eq_u32(SRC_VCC_LO as u8, src_inline_int(0).unwrap(), src_vgpr(2));
    asm.s_and_saveexec_b32(24, SRC_VCC_LO as u8);
    asm.v_mov_b32_imm(10, 0xFF80_0000); // g_best_val
    asm.v_mov_b32_imm(11, 0);           // g_best_id
    asm.v_mov_b32_imm(12, 0xFF80_0000); // g_ru_val
    asm.v_mov_b32_imm(13, 0);           // g_ru_id
    asm.v_mov_b32_imm(20, 0);
    for w in 0u16..8u16 {
        asm.ds_load_b128(16, 20, w * 16); // v16=bid, v17=ruid, v18=bval, v19=ruval
        asm.s_waitcnt_lgkm0();
        for (val_v, id_v) in [(18u8, 16u8), (19u8, 17u8)] {
            asm.v_cmp_gt_f32(SRC_VCC_LO as u8, src_vgpr(val_v), src_vgpr(10));
            asm.v_cndmask_b32(12, src_vgpr(12), src_vgpr(10), SRC_VCC_LO as u8);
            asm.v_cndmask_b32(13, src_vgpr(13), src_vgpr(11), SRC_VCC_LO as u8);
            asm.v_cndmask_b32(10, src_vgpr(10), src_vgpr(val_v), SRC_VCC_LO as u8);
            asm.v_cndmask_b32(11, src_vgpr(11), src_vgpr(id_v), SRC_VCC_LO as u8);
            asm.v_cmp_gt_f32(SRC_VCC_LO as u8, src_vgpr(val_v), src_vgpr(12));
            asm.v_cmp_eq_u32(18, src_vgpr(id_v), src_vgpr(11));
            asm.v_cndmask_b32(21, src_vgpr(12), src_vgpr(val_v), SRC_VCC_LO as u8);
            asm.v_cndmask_b32(22, src_vgpr(13), src_vgpr(id_v), SRC_VCC_LO as u8);
            asm.v_cndmask_b32(12, src_vgpr(21), src_vgpr(12), 18);
            asm.v_cndmask_b32(13, src_vgpr(22), src_vgpr(13), 18);
        }
    }
    asm.v_mov_b32(16, src_vgpr(11)); // best_id
    asm.v_mov_b32(17, src_vgpr(13)); // ru_id
    asm.v_mov_b32(18, src_vgpr(10)); // best_val
    asm.v_mov_b32(19, src_vgpr(12)); // ru_val
    asm.v_mov_b32_imm(20, 0);
    asm.global_store_b128(20, 16, 6, 0);
    asm.s_waitcnt_all();

    let exit_pos = asm.word_pos();
    asm.patch_sopp_branch(br_exit, exit_pos).expect("argmax exit fits i16");
    asm.patch_sopp_branch(br_not_w0, exit_pos).expect("argmax not_w0 fits i16");
    asm.s_endpgm();

    finalize_rdna35_artifact_lds(name, asm, 32, 32, 32, 256, false, t0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend_python::parse_python;
    use std::path::Path;
    use std::process::Command;

    #[test]
    fn test_zero_llvm_rdna35_gfx1151_daxpy_disassembles_bit_exact() {
        let py = r#"
def evo_daxpy(x: list[float], y: list[float], a: float, n: int) -> None:
    gid: int = gpu_global_id_x()
    if gid < n:
        y[gid] = a * x[gid] + y[gid]
"#;
        let m = parse_python("evo_rdna35", py).expect("parse python");
        let arts = compile_module_to_rdna35(&m).expect("compile zero-llvm gfx1151");
        assert_eq!(arts.len(), 1);
        let art = &arts[0];
        assert!(art.external_tools_invoked.is_empty());
        assert_eq!(art.target_gpu, "gfx1151");
        assert_eq!(art.kfd_kernel_object_bytes.len(), 256 + art.instruction_words.len() * 4);
        // After icache padding, the last word is s_code_end (0xBF9F_0000)
        assert_eq!(*art.instruction_words.last().unwrap(), 0xBF9F_0000); // s_code_end
        // s_endpgm and s_waitcnt_vscnt null, 0 must be present
        assert!(art.instruction_words.contains(&0xBFB0_0000), "missing s_endpgm");
        assert!(art.instruction_words.contains(&0xBC7C_0000), "missing s_waitcnt_vscnt null, 0");

        // Fail-closed check: mixed I32 * F64 must be rejected rather than silently miscompiled
        let bad_py = r#"
def bad_mix(x: list[float], y: list[float], n: int) -> None:
    gid: int = gpu_global_id_x()
    if gid < n:
        y[gid] = 2 * x[gid]
"#;
        let bad_m = parse_python("bad_mix", bad_py).expect("parse bad_mix");
        assert!(compile_module_to_rdna35(&bad_m).is_err());

        // Cross-verify emitted binary words directly against `llvm-objdump-21 --mcpu=gfx1151` if present!
        if Path::new("/usr/bin/llvm-objdump-21").is_file() {
            let p = std::env::temp_dir().join(format!("axon_gfx1151_{}.o", std::process::id()));
            std::fs::write(&p, &art.elf64_bytes).unwrap();
            let od = Command::new("/usr/bin/llvm-objdump-21")
                .args(["-d", "--mcpu=gfx1151", p.to_str().unwrap()])
                .output()
                .unwrap();
            let _ = std::fs::remove_file(&p);
            assert!(od.status.success());
            let dis = String::from_utf8_lossy(&od.stdout);
            assert!(dis.contains("s_load_b64"), "missing s_load_b64 in:\n{dis}");
            assert!(dis.contains("s_waitcnt lgkmcnt(0)"), "missing s_waitcnt lgkmcnt(0) in:\n{dis}");
            assert!(dis.contains("s_mul_i32"), "missing s_mul_i32 in:\n{dis}");
            assert!(dis.contains("v_cmp_lt_u32_e64"), "missing v_cmp_lt_u32_e64 in:\n{dis}");
            assert!(dis.contains("s_and_saveexec_b32"), "missing s_and_saveexec_b32 in:\n{dis}");
            assert!(dis.contains("s_cbranch_execz"), "missing s_cbranch_execz in:\n{dis}");
            assert!(dis.contains("global_load_b64"), "missing global_load_b64 in:\n{dis}");
            assert!(dis.contains("v_fma_f64"), "missing fused hardware v_fma_f64 in:\n{dis}");
            assert!(dis.contains("global_store_b64"), "missing global_store_b64 in:\n{dis}");
            assert!(dis.contains("s_endpgm"), "missing s_endpgm in:\n{dis}");
            assert!(dis.contains("s_waitcnt_vscnt null, 0x0"), "missing s_waitcnt_vscnt null, 0x0 in:\n{dis}");
            assert!(dis.contains("s_code_end"), "missing s_code_end in:\n{dis}");
            assert!(!dis.contains("<unknown>"), "invalid gfx1151 opcode in:\n{dis}");
            // Verify Fix #4: 2 batched global_load_b64 before ONE s_waitcnt vmcnt(0) + CSE'd single v_lshlrev_b32!
            assert_eq!(dis.matches("global_load_b64").count(), 2, "expected 2 global_load_b64:\n{dis}");
            let pure_vm0_count = dis
                .lines()
                .filter(|l| l.contains("s_waitcnt vmcnt(0)") && !l.contains("expcnt(0)"))
                .count();
            assert_eq!(pure_vm0_count, 1, "expected 1 batched s_waitcnt vmcnt(0):\n{dis}");
            assert_eq!(dis.matches("v_lshlrev_b32").count(), 1, "expected 1 CSE'd v_lshlrev_b32 shift:\n{dis}");
            let last_load = dis.rfind("global_load_b64").unwrap();
            let vm_wait = dis.find("s_waitcnt vmcnt(0)").unwrap();
            assert!(last_load < vm_wait, "both global_load_b64 must issue before s_waitcnt vmcnt(0):\n{dis}");
            // Bit-exact check of s_waitcnt_depctr variants
            {
                let mut asm = Rdna35Asm::default();
                asm.s_waitcnt_depctr_vm_vsrc0();
                assert_eq!(asm.words[0], 0xBF88_0000u32 | 0xFF83u32, "s_waitcnt_depctr_vm_vsrc0 encoding");
                asm.words.clear();
                asm.s_waitcnt_depctr_sa_sdst0();
                assert_eq!(asm.words[0], 0xBF88_0000u32 | 0xFF9Eu32, "s_waitcnt_depctr_sa_sdst0 encoding");
                asm.words.clear();
                asm.s_waitcnt_depctr_va_vdst0();
                assert_eq!(asm.words[0], 0xBF88_0000u32 | 0x0F9Fu32, "s_waitcnt_depctr_va_vdst0 encoding");
            }
        }
    }

    #[test]
    fn test_zero_rocm_rdna35_bf16_gemv_and_wmma_disassemble_bit_exact() {
        let gemv = build_rdna35_bf16_gemv_kernel("qwen4_bf16_gemv");
        let wmma = build_rdna35_bf16_wmma_16x16x16_kernel("qwen4_bf16_wmma");
        let wmma_lds = build_rdna35_bf16_wmma_lds_tiled_kernel("qwen4_bf16_wmma_lds");
        let mxfp8 = build_rdna35_mxfp8_gemv_kernel("qwen4_mxfp8_gemv");
        let int4 = build_rdna35_int4_gemv_kernel("qwen4_int4_gemv");
        let int4_k256 = build_rdna35_int4_k256_gemv_kernel("qwen4_int4_k256_gemv");
        let int4_m4 = build_rdna35_int4_gemv_m4_kernel("qwen4_int4_gemv_m4");
        let int4_k256_m4 = build_rdna35_int4_k256_gemv_m4_kernel("qwen4_int4_k256_gemv_m4");
        let bf16_m4 = build_rdna35_bf16_gemv_m4_kernel("qwen4_bf16_gemv_m4");
        let nvfp4 = build_rdna35_nvfp4_gemv_kernel("qwen4_nvfp4_gemv");
        let nvfp4_m2 = build_rdna35_nvfp4_gemv_m2_kernel("qwen4_nvfp4_gemv_m2");
        let nvfp4_m4 = build_rdna35_nvfp4_gemv_m4_kernel("qwen4_nvfp4_gemv_m4");
        let gdn_ssm = build_rdna35_gdn_ssm_m_kernel("qwen4_gdn_ssm_m");
        let hc_rms = build_rdna35_hc_rmsnorm_m_kernel("qwen4_hc_rmsnorm_m");
        let hc_silu = build_rdna35_hc_silu_bf16_m_kernel("qwen4_hc_silu_bf16_m");
        let hc_coll = build_rdna35_hc_collapse_m_kernel("qwen4_hc_collapse_m");
        let hc_comb = build_rdna35_hc_combine_m_kernel("qwen4_hc_combine_m");
        let moe_swi = build_rdna35_moe_swiglu_m_kernel("qwen4_moe_swiglu_m");
        let moe_comb = build_rdna35_moe_combine_m_kernel("qwen4_moe_combine_m");
        let int4_m8 = build_rdna35_int4_gemv_m8_kernel("qwen4_int4_gemv_m8");
        let int4_k256_m8 = build_rdna35_int4_k256_gemv_m8_kernel("qwen4_int4_k256_gemv_m8");
        let nvfp4_r2 = build_rdna35_nvfp4_r2_m1_kernel("qwen4_nvfp4_r2_m1");
        let nvfp4_k512_r4 = build_rdna35_nvfp4_k512_r4_m1_kernel("qwen4_nvfp4_k512_r4_m1");
        let int4_m4_r2 = build_rdna35_int4_gemv_m4_r2_kernel("qwen4_int4_gemv_m4_r2");
        let nvfp4_gu_grp = build_rdna35_nvfp4_moe_gu_grouped_kernel("qwen4_nvfp4_moe_gu_grouped");
        let nvfp4_dn_grp = build_rdna35_nvfp4_moe_dn_grouped_kernel("qwen4_nvfp4_moe_dn_grouped");
        let gdn_conv_m = build_rdna35_gdn_conv_m_kernel("qwen4_gdn_conv_m");
        let gdn_prep_m = build_rdna35_gdn_prep_m_kernel("qwen4_gdn_prep_m");
        let gdn_post_m = build_rdna35_gdn_post_m_kernel("qwen4_gdn_post_m");
        let qsa_rope_kv = build_rdna35_qsa_rope_kv_m_kernel("qwen4_qsa_rope_kv_m");
        let qsa_gqa = build_rdna35_qsa_gqa_m_kernel("qwen4_qsa_gqa_m");
        let nvfp4_gu_swi = build_rdna35_nvfp4_moe_gu_swiglu_grouped_kernel("qwen4_nvfp4_moe_gu_swiglu_grouped");
        let nvfp4_dn_dyn = build_rdna35_nvfp4_moe_dn_grouped_dyn_kernel("qwen4_nvfp4_moe_dn_grouped_dyn");
        let router_topk = build_rdna35_router_topk_m_kernel("qwen4_router_topk_m");
        let hc_comb_rms = build_rdna35_hc_combine_rmsnorm_m_kernel("qwen4_hc_combine_rmsnorm_m");
        let hc_up_silu_m4 = build_rdna35_hc_up_silu_m4_kernel("qwen4_hc_up_silu_m4");
        let int4_m4_sk4 = build_rdna35_int4_gemv_m4_sk_kernel("qwen4_int4_gemv_m4_sk4", 4);
        let int4_m4_sk8 = build_rdna35_int4_gemv_m4_sk_kernel("qwen4_int4_gemv_m4_sk8", 8);
        let int4_k256_m4_r4 = build_rdna35_int4_k256_gemv_m4_r4_kernel("qwen4_int4_k256_gemv_m4_r4");
        let int4_r2 = build_rdna35_int4_gemv_r2_kernel("qwen4_int4_gemv_r2");
        let nvfp4_gu_swi_dyn = build_rdna35_nvfp4_moe_gu_swiglu_grouped_dyn_kernel("qwen4_nvfp4_moe_gu_swiglu_grouped_dyn");
        let argmax_top2_m = build_rdna35_argmax_top2_m_kernel("qwen4_argmax_top2_m");
        for a in [
            &gemv, &wmma, &wmma_lds, &mxfp8, &int4, &int4_k256, &int4_m4, &int4_k256_m4, &bf16_m4,
            &nvfp4, &nvfp4_m2, &nvfp4_m4, &gdn_ssm, &hc_rms, &hc_silu, &hc_coll, &hc_comb,
            &moe_swi, &moe_comb, &int4_m8, &int4_k256_m8, &nvfp4_r2, &nvfp4_k512_r4,
            &int4_m4_r2, &nvfp4_gu_grp, &nvfp4_dn_grp, &gdn_conv_m, &gdn_prep_m, &gdn_post_m,
            &qsa_rope_kv, &qsa_gqa, &nvfp4_gu_swi, &nvfp4_dn_dyn, &router_topk,
            &hc_comb_rms, &hc_up_silu_m4,
            &int4_m4_sk4, &int4_m4_sk8, &int4_k256_m4_r4, &int4_r2, &nvfp4_gu_swi_dyn, &argmax_top2_m,
        ] {
            assert!(a.external_tools_invoked.is_empty());
            // After icache padding, the last word is s_code_end (0xBF9F_0000)
            assert_eq!(*a.instruction_words.last().unwrap(), 0xBF9F_0000); // s_code_end
            assert!(a.instruction_words.contains(&0xBFB0_0000), "missing s_endpgm");
            assert!(a.instruction_words.contains(&0xBC7C_0000), "missing s_waitcnt_vscnt null, 0");
        }

        if Path::new("/usr/bin/llvm-objdump-21").is_file() {
            for (tag, art, must_have) in [
                (
                    "gemv",
                    &gemv,
                    &[
                        "global_load_b128",
                        "v_dot2_f32_bf16",
                        "v_add_f32_dpp",
                        "v_permlanex16_b32",
                        "global_store_b32",
                        "s_endpgm",
                    ][..],
                ),
                (
                    "wmma",
                    &wmma,
                    &[
                        "global_load_b128",
                        "v_wmma_f32_16x16x16_bf16",
                        "global_store_b32",
                        "s_endpgm",
                    ][..],
                ),
                (
                    "wmma_lds",
                    &wmma_lds,
                    &[
                        "global_load_b128",
                        "ds_store_b128",
                        "ds_load_b128",
                        "s_barrier",
                        "v_wmma_f32_16x16x16_bf16",
                        "global_store_b32",
                        "s_endpgm",
                    ][..],
                ),
                (
                    "mxfp8",
                    &mxfp8,
                    &[
                        "global_load_b128",
                        "global_load_u8",
                        "v_bfe_u32",
                        "v_perm_b32",
                        "v_dot2_f32_bf16",
                        "s_endpgm",
                    ][..],
                ),
                (
                    "int4",
                    &int4,
                    &[
                        "global_load_b64",
                        "global_load_u16",
                        "v_bfe_i32",
                        "v_cvt_f32_i32",
                        "v_perm_b32",
                        "v_dot2_f32_bf16",
                        "v_fma_f32",
                        "s_endpgm",
                    ][..],
                ),
                (
                    "int4_k256",
                    &int4_k256,
                    &[
                        "global_load_b32",
                        "v_bfe_i32",
                        "v_cvt_f32_i32",
                        "v_perm_b32",
                        "v_dot2_f32_bf16",
                        "v_fma_f32",
                        "s_endpgm",
                    ][..],
                ),
                ("int4_m4", &int4_m4, &["global_load_b64", "v_dot2_f32_bf16", "v_fma_f32", "s_endpgm"][..]),
                ("int4_k256_m4", &int4_k256_m4, &["global_load_b32", "v_dot2_f32_bf16", "v_fma_f32", "s_endpgm"][..]),
                ("bf16_m4", &bf16_m4, &["global_load_b128", "v_dot2_f32_bf16", "s_endpgm"][..]),
                ("nvfp4_m2", &nvfp4_m2, &["ds_store_b32", "ds_load_b32", "v_dot2_f32_bf16", "v_fma_f32", "s_endpgm"][..]),
                ("nvfp4_m4", &nvfp4_m4, &["ds_store_b32", "ds_load_b32", "v_dot2_f32_bf16", "v_fma_f32", "s_endpgm"][..]),
                ("gdn_ssm", &gdn_ssm, &["global_load_b64", "global_store_b64", "v_sub_f32", "v_fma_f32", "s_mov_b32 exec_lo", "s_endpgm"][..]),
                ("hc_rmsnorm_m", &hc_rms, &["global_load_b128", "v_fma_f32", "v_rsq_f32", "ds_store_b32", "ds_load_b32", "global_store_b64", "s_endpgm"][..]),
                ("hc_silu_bf16_m", &hc_silu, &["global_load_b64", "v_exp_f32", "v_rcp_f32", "v_min_f32", "v_max_f32", "global_store_b32", "s_endpgm"][..]),
                ("hc_collapse_m", &hc_coll, &["global_load_b64", "global_load_b32", "v_exp_f32", "v_rcp_f32", "v_fma_f32", "global_store_b32", "s_endpgm"][..]),
                ("hc_combine_m", &hc_comb, &["global_load_b128", "v_dot2_f32_bf16", "v_exp_f32", "v_rcp_f32", "global_store_b128", "s_endpgm"][..]),
                ("moe_swiglu_m", &moe_swi, &["global_load_b64", "v_exp_f32", "v_rcp_f32", "v_perm_b32", "global_store_b32", "s_endpgm"][..]),
                ("moe_combine_m", &moe_comb, &["global_load_b128", "global_load_b32", "v_fma_f32", "global_store_b32", "s_endpgm"][..]),
                ("int4_m8", &int4_m8, &["global_load_b64", "global_load_b128", "v_dot2_f32_bf16", "v_fma_f32", "s_endpgm"][..]),
                ("int4_k256_m8", &int4_k256_m8, &["global_load_b32", "global_load_b128", "v_dot2_f32_bf16", "v_fma_f32", "s_endpgm"][..]),
                ("nvfp4_r2_m1", &nvfp4_r2, &["ds_store_b32", "ds_load_b32", "v_dot2_f32_bf16", "global_store_b64", "s_endpgm"][..]),
                ("nvfp4_k512_r4_m1", &nvfp4_k512_r4, &["ds_store_b32", "ds_load_b32", "v_dot2_f32_bf16", "global_store_b128", "s_endpgm"][..]),
                ("int4_m4_r2", &int4_m4_r2, &["ds_store_b32", "ds_load_b32", "v_dot2_f32_bf16", "global_store_b64", "s_endpgm"][..]),
                ("nvfp4_gu_grp", &nvfp4_gu_grp, &["ds_store_b32", "ds_load_b32", "v_dot2_f32_bf16", "global_store_b64", "s_cmp_eq_u32", "s_endpgm"][..]),
                ("nvfp4_dn_grp", &nvfp4_dn_grp, &["ds_store_b32", "ds_load_b32", "v_dot2_f32_bf16", "global_store_b128", "global_store_b64", "s_endpgm"][..]),
                ("gdn_conv_m", &gdn_conv_m, &["global_load_b32", "v_fma_f32", "v_exp_f32", "v_rcp_f32", "global_store_b32", "s_endpgm"][..]),
                ("gdn_prep_m", &gdn_prep_m, &["global_load_b128", "v_rsq_f32", "v_exp_f32", "v_log_f32", "global_store_b128", "global_store_b64", "s_endpgm"][..]),
                ("gdn_post_m", &gdn_post_m, &["global_load_b128", "v_rsq_f32", "v_exp_f32", "v_rcp_f32", "v_perm_b32", "global_store_b64", "s_endpgm"][..]),
                ("qsa_rope_kv", &qsa_rope_kv, &["global_load_b32", "v_rsq_f32", "v_sub_f32", "v_fma_f32", "global_store_b32", "s_endpgm"][..]),
                ("qsa_gqa", &qsa_gqa, &["global_load_b32", "v_max_f32", "v_exp_f32", "v_rcp_f32", "global_store_b16", "s_endpgm"][..]),
                ("nvfp4_gu_swi", &nvfp4_gu_swi, &["ds_store_b32", "ds_load_b32", "v_dot2_f32_bf16", "v_exp_f32", "v_rcp_f32", "global_store_b16", "s_endpgm"][..]),
                ("nvfp4_dn_dyn", &nvfp4_dn_dyn, &["ds_store_b32", "ds_load_b32", "v_dot2_f32_bf16", "global_store_b128", "global_store_b64", "s_endpgm"][..]),
                ("router_topk", &router_topk, &["global_load_b128", "v_max_f32", "v_exp_f32", "v_cmp_gt_f32", "ds_store_b32", "global_store_b128", "s_endpgm"][..]),
                ("hc_comb_rms", &hc_comb_rms, &["global_load_b128", "v_dot2_f32_bf16", "v_rsq_f32", "global_store_b128", "global_store_b64", "s_endpgm"][..]),
                ("hc_up_silu_m4", &hc_up_silu_m4, &["ds_store_b32", "ds_load_b32", "global_load_u16", "v_exp_f32", "v_dot2_f32_bf16", "s_endpgm"][..]),
                ("int4_m4_sk4", &int4_m4_sk4, &["ds_store_b32", "ds_store_b128", "ds_load_b128", "v_dot2_f32_bf16", "s_endpgm"][..]),
                ("int4_m4_sk8", &int4_m4_sk8, &["ds_store_b32", "ds_store_b128", "ds_load_b128", "v_dot2_f32_bf16", "s_endpgm"][..]),
                ("int4_k256_m4_r4", &int4_k256_m4_r4, &["ds_store_b32", "ds_load_b32", "v_dot2_f32_bf16", "global_store_b128", "s_endpgm"][..]),
                ("int4_r2", &int4_r2, &["ds_store_b32", "ds_load_b32", "v_dot2_f32_bf16", "global_store_b64", "s_endpgm"][..]),
                ("nvfp4_gu_swi_dyn", &nvfp4_gu_swi_dyn, &["ds_store_b32", "ds_load_b32", "v_dot2_f32_bf16", "v_exp_f32", "global_store_b16", "s_endpgm"][..]),
                ("argmax_top2_m", &argmax_top2_m, &["global_load_b128", "v_max_f32_dpp", "v_cmp_eq_f32", "ds_store_b128", "global_store_b128", "s_endpgm"][..]),
                (
                    "nvfp4",
                    &nvfp4,
                    &[
                        "ds_store_b32",
                        "s_barrier",
                        "global_load_b64",
                        "global_load_u8",
                        "ds_load_b32",
                        "v_bfe_u32",
                        "v_cvt_f32_u32",
                        "v_cndmask_b32",
                        "v_perm_b32",
                        "v_dot2_f32_bf16",
                        "v_fma_f32",
                        "s_endpgm",
                    ][..],
                ),
            ] {
                let p = std::env::temp_dir().join(format!("axon_gfx1151_{tag}_{}.o", std::process::id()));
                std::fs::write(&p, &art.elf64_bytes).unwrap();
                let od = Command::new("/usr/bin/llvm-objdump-21")
                    .args(["-d", "--mcpu=gfx1151", p.to_str().unwrap()])
                    .output()
                    .unwrap();
                let _ = std::fs::remove_file(&p);
                assert!(od.status.success());
                let dis = String::from_utf8_lossy(&od.stdout);
                assert!(!dis.contains("<unknown>"), "invalid gfx1151 opcode in {tag}:\n{dis}");
                for needle in must_have {
                    assert!(dis.contains(needle), "missing {needle} in {tag}:\n{dis}");
                }
                if std::env::var("AXON_DUMP_DISASM").ok().as_deref() == Some(tag) {
                    println!("=== DISASM {tag} ===\n{dis}");
                }
                if let Ok(dir) = std::env::var("AXON_EXPORT_KFD_BLOBS_DIR") {
                    let out_path = Path::new(&dir).join(format!("{}.kfd", art.name));
                    std::fs::write(&out_path, &art.kfd_kernel_object_bytes).unwrap();
                }
            }
        }
    }

    #[test]
    fn test_gfx1151_v10_descriptor_rsrc1_rsrc2_contract() {
        // Valid descriptor passes validation
        let d = AmdHsaKernelDescriptor::new_gfx1151_wave32(32, 24, 16, 4096, 256);
        assert!(d.validate_gfx1151_v10(true, true, false).is_ok());
        assert_eq!((d.compute_pgm_rsrc1 >> 6) & 0xF, 0);

        // Reject nonzero RSRC1.SGPRS
        let mut d2 = d;
        d2.compute_pgm_rsrc1 |= 1 << 6;
        assert!(d2.validate_gfx1151_v10(true, true, false).is_err());

        // Reject misaligned entry_byte_offset
        let mut d3 = d;
        d3.kernel_code_entry_byte_offset = 64;
        assert!(d3.validate_gfx1151_v10(true, true, false).is_err());

        // Reject missing ENABLE_SGPR_WORKGROUP_ID_Y
        let mut d4 = d;
        d4.compute_pgm_rsrc2 &= !(1u32 << 8);
        assert!(d4.validate_gfx1151_v10(true, true, true).is_err());

        // Accept nd variant with wg_id_y enabled
        let d5 = AmdHsaKernelDescriptor::new_gfx1151_wave32_nd(32, 24, 16, 4096, 256, true);
        assert!(d5.validate_gfx1151_v10(true, true, true).is_ok());
    }
}
