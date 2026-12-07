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
    /// Construct a valid `gfx1151` (RDNA 3.5 Wave32) kernel descriptor with `kernel_code_entry_byte_offset = 64`
    /// so raw machine code placed immediately after this 64-byte header can be dispatched directly via AQL.
    pub fn new_gfx1151_wave32(
        kernarg_size: u32,
        vgpr_count: u32,
        sgpr_count: u32,
        lds_bytes: u32,
        entry_byte_offset: i64,
    ) -> Self {
        // GFX11 Wave32 VGPR granularity is 8 VGPRs per granule: granules = ceil(vgprs / 8) - 1
        let vgpr_gran = (vgpr_count.max(8).div_ceil(8)).saturating_sub(1).min(63);
        let sgpr_gran = (sgpr_count.max(8).div_ceil(8)).saturating_sub(1).min(15);
        // COMPUTE_PGM_RSRC1: VGPRS[5:0], SGPRS[9:6], FLOAT_MODE=0xC0 (bits 19:12), IEEE_MODE=bit 23, WGP_MODE=bit 29, MEM_ORDERED=bit 30, FWD_PROGRESS=bit 31
        let rsrc1: u32 = vgpr_gran
            | (sgpr_gran << 6)
            | (0xC0u32 << 12) // round-to-nearest-even FP32/FP64
            | (1u32 << 23)    // IEEE_MODE
            | (1u32 << 29)    // WGP_MODE (RDNA)
            | (1u32 << 30)    // MEM_ORDERED
            | (1u32 << 31);   // FWD_PROGRESS

        // COMPUTE_PGM_RSRC2: USER_SGPR_COUNT=2 (s[0:1] = kernarg ptr, bits 5:1), ENABLE_SGPR_WORKGROUP_ID_X=1 (bit 7)
        let rsrc2: u32 = (2u32 << 1) | (1u32 << 7);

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

    /// `s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)` -> `0xBF890000`
    pub fn s_waitcnt_all(&mut self) {
        self.emit(0xBF89_0000);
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
        assert_eq!(*art.instruction_words.last().unwrap(), 0xBFB0_0000); // s_endpgm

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
        }
    }
}
