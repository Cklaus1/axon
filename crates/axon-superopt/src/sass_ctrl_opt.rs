//! Pure-Rust NVIDIA Blackwell (`sm_120`) / Hopper (`sm_90`) / Ampere (`sm_80`) ELF `.cubin`
//! 128-bit SASS Control-Code Decoder, Analyzer & Binary Patcher (`axon-superopt`).
//!
//! Every 128-bit SASS instruction word (`lo: u64`, `hi: u64`) since Volta (`sm_70`) embeds a
//! 23-bit scheduling control word in the upper bits of `hi` (`bits [127:105]`, i.e. `hi >> 41`):
//!   - `[44:41]` (4 bits): Stall count (`0..=15` cycles before warp scheduler checks next issue)
//!   - `[45]`    (1 bit):  Yield flag (0 = yield hint, 1 = keep issuing same warp)
//!   - `[48:46]` (3 bits): Write dependency scoreboard (`0..=5` = `SB0..SB5`, `7` = none)
//!   - `[51:49]` (3 bits): Read dependency scoreboard (`0..=5` = `SB0..SB5`, `7` = none)
//!   - `[57:52]` (6 bits): Wait dependency barrier bitmask (`SB0..SB5`)
//!   - `[61:58]` (4 bits): Operand reuse cache flags (`R0..R3`)
//!   - `[63:62]` (2 bits): Extended scheduler field (barrier-exemption `EXEMPT` / warp priority)
//!
//! ZERO external binary tools (`objdump`/`readelf`) required: parses ELF64 `.cubin` section
//! headers directly in Rust, inspects every `.text.<kernel>` section, and produces candidate
//! control-code-patched `.cubin` images ready for live GPU 0 ABBA + `WrongAcc == 0` verification.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Decoded 23-bit SASS scheduling control word from `hi >> 41` of a 128-bit SASS instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SassControlCode {
    /// Fixed-latency stall count (`0..=15`).
    pub stall: u8,
    /// Yield bit (`false` = yield to other warps, `true` = no-yield / keep issue).
    pub no_yield: bool,
    /// Write scoreboard (`0..=5` = SB0..SB5, `7` = none).
    pub write_barrier: u8,
    /// Read scoreboard (`0..=5` = SB0..SB5, `7` = none).
    pub read_barrier: u8,
    /// 6-bit wait mask (`bit i` waits on `SBi`).
    pub wait_mask: u8,
    /// 4-bit operand register-cache reuse flags.
    pub reuse_flags: u8,
    /// 2-bit extended scheduling field (barrier exemption / warp priority).
    pub sched_ext: u8,
}

impl SassControlCode {
    /// Decode the 23-bit control field from the upper 64-bit half (`hi`) of a 128-bit SASS word.
    pub fn from_hi_word(hi: u64) -> Self {
        let ctrl = (hi >> 41) as u32;
        Self {
            stall: (ctrl & 0x0F) as u8,
            no_yield: ((ctrl >> 4) & 0x01) != 0,
            write_barrier: ((ctrl >> 5) & 0x07) as u8,
            read_barrier: ((ctrl >> 8) & 0x07) as u8,
            wait_mask: ((ctrl >> 11) & 0x3F) as u8,
            reuse_flags: ((ctrl >> 17) & 0x0F) as u8,
            sched_ext: ((ctrl >> 21) & 0x03) as u8,
        }
    }

    /// V12 (ABI & Parameter Contract) safety verification matching Axon Metal v0.4.
    /// Returns `Ok(())` if all control-code fields are within legal ranges, `Err` with
    /// human-readable violation descriptions otherwise.
    pub fn validate_v12(&self) -> Result<(), String> {
        let mut violations: Vec<String> = Vec::new();
        if self.stall > 15 {
            violations.push(format!("stall={} exceeds max 15", self.stall));
        }
        if self.write_barrier == 6 || self.write_barrier > 7 {
            violations.push(format!("write_barrier={} is reserved (>5 and !=7)", self.write_barrier));
        }
        if self.read_barrier == 6 || self.read_barrier > 7 {
            violations.push(format!("read_barrier={} is reserved (>5 and !=7)", self.read_barrier));
        }
        if self.wait_mask > 0x3F {
            violations.push(format!("wait_mask=0x{:02X} exceeds 6-bit mask 0x3F", self.wait_mask));
        }
        if self.reuse_flags > 0x0F {
            violations.push(format!("reuse_flags=0x{:02X} exceeds 4-bit reuse cache 0x0F", self.reuse_flags));
        }
        if self.sched_ext > 0x03 {
            violations.push(format!("sched_ext=0x{:02X} exceeds 2-bit field 0x03", self.sched_ext));
        }
        if violations.is_empty() {
            Ok(())
        } else {
            Err(violations.join("; "))
        }
    }

    /// Re-encode this 23-bit control word back into `hi`, preserving all lower 41 instruction bits.
    pub fn apply_to_hi_word(self, hi: u64) -> u64 {
        let low41 = hi & ((1u64 << 41) - 1);
        let ctrl: u64 = ((self.stall & 0x0F) as u64)
            | ((u64::from(self.no_yield)) << 4)
            | (((self.write_barrier & 0x07) as u64) << 5)
            | (((self.read_barrier & 0x07) as u64) << 8)
            | (((self.wait_mask & 0x3F) as u64) << 11)
            | (((self.reuse_flags & 0x0F) as u64) << 17)
            | (((self.sched_ext & 0x03) as u64) << 21);
        low41 | (ctrl << 41)
    }
}

/// One parsed `.text.<kernel>` ELF64 section inside an NVIDIA `.cubin` binary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CubinKernelSection {
    pub name: String,
    pub file_offset: usize,
    pub byte_size: usize,
    pub instruction_count: usize,
    pub mean_stall: f64,
    pub zero_wait_insns: usize,
    pub reuse_tagged_insns: usize,
    pub sched_ext_nonzero_insns: usize,
}

/// Complete pure-Rust audit of an ELF64 `.cubin` binary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CubinAudit {
    pub cubin_bytes: usize,
    pub cubin_sha256: String,
    pub e_machine: u16,
    pub e_flags: u32,
    pub sm_arch: u32,
    pub kernels: Vec<CubinKernelSection>,
}

/// Scheduling control-code mutation strategy for Blackwell `sm_120` binary superoptimization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SassCtrlStrategy {
    /// Toggle yield bit (`no_yield = false`) on high-stall instructions (`stall >= 4`) to improve latency hiding.
    YieldOnLongStall,
    /// Keep warp issuing (`no_yield = true`) on tight ALU chains (`stall <= 2`, no barrier wait).
    NoYieldTightAlu,
    /// Enable barrier-exemption / priority bit (`sched_ext = 1`) on independent instructions waiting on no barrier.
    SchedExtOnIndependent,
    /// Reduce conservative stall count by 1 (min 1) on non-barrier instructions (must be gated by `WrongAcc == 0`!).
    TightenStallByOne,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SassPatchReport {
    pub strategy: SassCtrlStrategy,
    pub kernel_name: String,
    pub instructions_patched: usize,
    pub total_instructions: usize,
    pub original_sha256: String,
    pub patched_sha256: String,
}

fn read_u16_le(b: &[u8], off: usize) -> Option<u16> {
    let s: [u8; 2] = b.get(off..off + 2)?.try_into().ok()?;
    Some(u16::from_le_bytes(s))
}

fn read_u32_le(b: &[u8], off: usize) -> Option<u32> {
    let s: [u8; 4] = b.get(off..off + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(s))
}

fn read_u64_le(b: &[u8], off: usize) -> Option<u64> {
    let s: [u8; 8] = b.get(off..off + 8)?.try_into().ok()?;
    Some(u64::from_le_bytes(s))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(64);
    for b in Sha256::digest(bytes) {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Parse an ELF64 NVIDIA `.cubin` binary in pure Rust and inspect every `.text.*` SASS kernel section.
pub fn audit_cubin_sass(cubin: &[u8]) -> Result<CubinAudit, String> {
    if cubin.len() < 64 || &cubin[0..4] != b"\x7fELF" {
        return Err("not a valid ELF binary".into());
    }
    if cubin[4] != 2 || cubin[5] != 1 {
        return Err("expected ELF64 little-endian cubin".into());
    }
    let e_machine = read_u16_le(cubin, 18).ok_or("truncated e_machine")?;
    let e_shoff = read_u64_le(cubin, 40).ok_or("truncated e_shoff")? as usize;
    let e_flags = read_u32_le(cubin, 48).ok_or("truncated e_flags")?;
    let e_shentsize = read_u16_le(cubin, 58).ok_or("truncated e_shentsize")? as usize;
    let e_shnum = read_u16_le(cubin, 60).ok_or("truncated e_shnum")? as usize;
    let e_shstrndx = read_u16_le(cubin, 62).ok_or("truncated e_shstrndx")? as usize;

    if e_shoff == 0 || e_shnum == 0 || e_shentsize < 64 || e_shstrndx >= e_shnum {
        return Err("cubin missing section headers".into());
    }
    let shstr_hdr = e_shoff
        .checked_add(e_shstrndx.checked_mul(e_shentsize).ok_or("shstr_hdr overflow")?)
        .ok_or("shstr_hdr overflow")?;
    let shstr_off = read_u64_le(cubin, shstr_hdr + 24).ok_or("bad shstrtab off")? as usize;
    let shstr_sz = read_u64_le(cubin, shstr_hdr + 32).ok_or("bad shstrtab size")? as usize;
    let shstr_end = shstr_off.checked_add(shstr_sz).ok_or("shstrtab overflow")?;
    let shstr = cubin
        .get(shstr_off..shstr_end)
        .ok_or("shstrtab out of bounds")?;

    let mut kernels = Vec::new();
    for idx in 0..e_shnum {
        let sh = e_shoff
            .checked_add(idx.checked_mul(e_shentsize).ok_or("sh overflow")?)
            .ok_or("sh overflow")?;
        let sh_name_off = read_u32_le(cubin, sh).ok_or("bad sh_name")? as usize;
        let sh_type = read_u32_le(cubin, sh + 4).ok_or("bad sh_type")?;
        let sh_off = read_u64_le(cubin, sh + 24).ok_or("bad sh_offset")? as usize;
        let sh_size = read_u64_le(cubin, sh + 32).ok_or("bad sh_size")? as usize;

        if sh_type != 1 /* SHT_PROGBITS */ || sh_name_off >= shstr.len() {
            continue;
        }
        let name_end = shstr[sh_name_off..]
            .iter()
            .position(|&c| c == 0)
            .map(|p| sh_name_off + p)
            .unwrap_or(shstr.len());
        let name = String::from_utf8_lossy(&shstr[sh_name_off..name_end]).to_string();
        if !name.starts_with(".text.") || sh_size < 16 || sh_size % 16 != 0 {
            continue;
        }
        let sh_end = sh_off.checked_add(sh_size).ok_or("section overflow")?;
        let sec = cubin
            .get(sh_off..sh_end)
            .ok_or("kernel text section out of bounds")?;
        let n_insns = sh_size / 16;
        let mut stall_sum = 0u64;
        let mut zero_wait = 0usize;
        let mut reuse_cnt = 0usize;
        let mut ext_cnt = 0usize;
        for i in 0..n_insns {
            let hi = read_u64_le(sec, i * 16 + 8).unwrap_or(0);
            let cc = SassControlCode::from_hi_word(hi);
            stall_sum += u64::from(cc.stall);
            if cc.wait_mask == 0 {
                zero_wait += 1;
            }
            if cc.reuse_flags != 0 {
                reuse_cnt += 1;
            }
            if cc.sched_ext != 0 {
                ext_cnt += 1;
            }
        }
        kernels.push(CubinKernelSection {
            name,
            file_offset: sh_off,
            byte_size: sh_size,
            instruction_count: n_insns,
            mean_stall: (stall_sum as f64) / (n_insns.max(1) as f64),
            zero_wait_insns: zero_wait,
            reuse_tagged_insns: reuse_cnt,
            sched_ext_nonzero_insns: ext_cnt,
        });
    }

    // CUDA <=12.7 packs SM in low byte (`e_flags & 0xFF`); CUDA 12.8+ Blackwell (`sm_100+`) packs SM in `(e_flags >> 8) & 0xFF` (e.g. 0x06007802 -> 0x78 = 120).
    let low_sm = e_flags & 0xFF;
    let sm_arch = if low_sm >= 30 {
        low_sm
    } else {
        (e_flags >> 8) & 0xFF
    };

    Ok(CubinAudit {
        cubin_bytes: cubin.len(),
        cubin_sha256: sha256_hex(cubin),
        e_machine,
        e_flags,
        sm_arch,
        kernels,
    })
}

/// V12 static verification of every 128-bit SASS instruction in a `.cubin`.
///
/// Runs `SassControlCode::validate_v12()` on every instruction in every `.text.*` kernel
/// section, and additionally rejects a trailing instruction that leaves `reuse_flags != 0`
/// (dangling operand-reuse cache at section end — the reuse slot has no successor consumer).
///
/// Returns `Ok(total_insns_verified)` on success, or `Err(violations)` with one
/// human-readable message per violation.
pub fn verify_cubin_v12_control_codes(cubin: &[u8]) -> Result<usize, Vec<String>> {
    let audit = audit_cubin_sass(cubin).map_err(|e| vec![format!("audit_cubin_sass: {e}")])?;
    let mut violations: Vec<String> = Vec::new();
    let mut total_verified: usize = 0;

    for k in &audit.kernels {
        let sec_end = match k
            .file_offset
            .checked_add(k.byte_size)
        {
            Some(v) => v,
            None => {
                violations.push(format!("kernel {} section offset overflow", k.name));
                continue;
            }
        };
        let sec = match cubin.get(k.file_offset..sec_end) {
            Some(s) => s,
            None => {
                violations.push(format!("kernel {} section out of bounds", k.name));
                continue;
            }
        };

        for i in 0..k.instruction_count {
            let hi_off = i * 16 + 8;
            let hi = match read_u64_le(sec, hi_off) {
                Some(v) => v,
                None => {
                    violations.push(format!("kernel {} insn {} hi word out of bounds", k.name, i));
                    continue;
                }
            };
            let cc = SassControlCode::from_hi_word(hi);
            if let Err(msg) = cc.validate_v12() {
                violations.push(format!(
                    "kernel {} insn {} V12: {}",
                    k.name, i, msg
                ));
            }
            // Trailing-instruction check: dangling operand reuse at section end.
            if i + 1 == k.instruction_count && cc.reuse_flags != 0 {
                violations.push(format!(
                    "kernel {} insn {} V12: trailing instruction leaves reuse_flags=0x{:02X} != 0 (dangling operand reuse at section end)",
                    k.name, i, cc.reuse_flags
                ));
            }
            total_verified += 1;
        }
    }

    if violations.is_empty() {
        Ok(total_verified)
    } else {
        Err(violations)
    }
}

/// Apply a deterministic 23-bit SASS control-code rewrite strategy to a `.cubin` in memory.
/// Never alters any opcode or operand bits (lower 105 bits of every 128-bit instruction are bit-identical!).
pub fn patch_cubin_control_codes(
    cubin: &[u8],
    strategy: SassCtrlStrategy,
    kernel_filter: Option<&str>,
) -> Result<(Vec<u8>, Vec<SassPatchReport>), String> {
    let audit = audit_cubin_sass(cubin)?;
    let orig_sha = audit.cubin_sha256.clone();
    let mut patched = cubin.to_vec();
    let mut reports = Vec::new();

    for k in &audit.kernels {
        if let Some(f) = kernel_filter {
            if !k.name.contains(f) {
                continue;
            }
        }
        let mut n_patched = 0usize;
        for i in 0..k.instruction_count {
            let hi_off = k.file_offset + i * 16 + 8;
            let hi = read_u64_le(&patched, hi_off).ok_or("oob hi_off")?;
            let orig_cc = SassControlCode::from_hi_word(hi);
            let mut new_cc = orig_cc;

            match strategy {
                SassCtrlStrategy::YieldOnLongStall => {
                    if orig_cc.stall >= 4 && orig_cc.no_yield {
                        new_cc.no_yield = false;
                    }
                }
                SassCtrlStrategy::NoYieldTightAlu => {
                    if orig_cc.stall <= 2 && orig_cc.wait_mask == 0 && !orig_cc.no_yield {
                        new_cc.no_yield = true;
                    }
                }
                SassCtrlStrategy::SchedExtOnIndependent => {
                    if orig_cc.wait_mask == 0
                        && orig_cc.write_barrier == 7
                        && orig_cc.read_barrier == 7
                        && orig_cc.sched_ext == 0
                    {
                        new_cc.sched_ext = 1;
                    }
                }
                SassCtrlStrategy::TightenStallByOne => {
                    if orig_cc.stall >= 2
                        && orig_cc.wait_mask == 0
                        && orig_cc.write_barrier == 7
                        && orig_cc.read_barrier == 7
                    {
                        new_cc.stall = orig_cc.stall - 1;
                    }
                }
            }

            if new_cc != orig_cc {
                // V12 fail-closed gate: reject any patch that produces an illegal control word.
                new_cc.validate_v12().map_err(|msg| {
                    format!(
                        "V12 fail-closed: patched control code for kernel {} insn {} is invalid: {}",
                        k.name, i, msg
                    )
                })?;
                // Hard invariant: control-code strategies MUST NOT alter hardware dependency
                // barriers or operand-reuse flags — only scheduling hints (stall, yield, sched_ext).
                assert!(
                    new_cc.write_barrier == orig_cc.write_barrier
                        && new_cc.read_barrier == orig_cc.read_barrier
                        && new_cc.wait_mask == orig_cc.wait_mask
                        && new_cc.reuse_flags == orig_cc.reuse_flags,
                    "control-code strategy violated barrier/reuse invariant: orig={:?} new={:?}",
                    orig_cc, new_cc
                );
                let new_hi = new_cc.apply_to_hi_word(hi);
                // Hard invariant: lower 41 bits of `hi` (opcode/operand bits) MUST be untouched!
                debug_assert_eq!(new_hi & ((1u64 << 41) - 1), hi & ((1u64 << 41) - 1));
                patched[hi_off..hi_off + 8].copy_from_slice(&new_hi.to_le_bytes());
                n_patched += 1;
            }
        }
        reports.push(SassPatchReport {
            strategy,
            kernel_name: k.name.clone(),
            instructions_patched: n_patched,
            total_instructions: k.instruction_count,
            original_sha256: orig_sha.clone(),
            patched_sha256: sha256_hex(&patched),
        });
    }

    Ok((patched, reports))
}

// ============================================================================
// Wave F4: Telemetry-Guided SASS Schedule Selection
// ============================================================================

/// GPU hardware stall telemetry counters (sampled from Nsight Compute or similar).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct SassStallTelemetry {
    pub long_scoreboard_pct: f64,
    pub short_scoreboard_pct: f64,
    pub lds_bank_conflict_pct: f64,
    pub math_pipe_throttle_pct: f64,
    pub reg_spill_bytes: u32,
    pub occupancy_pct: f64,
}

/// Map stall telemetry to prioritized SASS control-code strategies.
/// Always deduplicates while preserving priority order.
pub fn propose_strategies_from_telemetry(t: &SassStallTelemetry) -> Vec<SassCtrlStrategy> {
    let mut candidates: Vec<SassCtrlStrategy> = Vec::new();

    if t.long_scoreboard_pct >= 20.0 || t.occupancy_pct < 50.0 {
        candidates.push(SassCtrlStrategy::YieldOnLongStall);
        candidates.push(SassCtrlStrategy::SchedExtOnIndependent);
    } else if t.short_scoreboard_pct >= 15.0 {
        candidates.push(SassCtrlStrategy::TightenStallByOne);
        candidates.push(SassCtrlStrategy::NoYieldTightAlu);
    } else if t.math_pipe_throttle_pct >= 20.0 {
        candidates.push(SassCtrlStrategy::NoYieldTightAlu);
        candidates.push(SassCtrlStrategy::TightenStallByOne);
    } else {
        // Default/neutral fallback.
        candidates.push(SassCtrlStrategy::YieldOnLongStall);
        candidates.push(SassCtrlStrategy::NoYieldTightAlu);
    }

    // Deduplicate preserving order.
    let mut seen = std::collections::HashSet::new();
    candidates.retain(|s| seen.insert(*s));
    candidates
}

/// Telemetry-guided cubin patching: picks the primary strategy from telemetry,
/// runs `patch_cubin_control_codes`, and enforces V12 fail-closed verification.
pub fn patch_cubin_telemetry_guided(
    cubin: &[u8],
    telemetry: &SassStallTelemetry,
    kernel_filter: Option<&str>,
) -> Result<(SassCtrlStrategy, Vec<u8>, Vec<SassPatchReport>), String> {
    let strategies = propose_strategies_from_telemetry(telemetry);
    let primary = strategies
        .first()
        .copied()
        .ok_or("no strategies proposed from telemetry")?;

    let (patched, reports) = patch_cubin_control_codes(cubin, primary, kernel_filter)?;

    // V12 fail-closed gate.
    verify_cubin_v12_control_codes(&patched)
        .map_err(|violations| format!("V12 post-patch verification failed: {}", violations.join("; ")))?;

    Ok((primary, patched, reports))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn test_sass_control_code_roundtrip_bit_exact() {
        let base_lo41: u64 = 0x1AB_CDEF_1234 & ((1u64 << 41) - 1);
        let cc = SassControlCode {
            stall: 5,
            no_yield: true,
            write_barrier: 2,
            read_barrier: 7,
            wait_mask: 0b001011,
            reuse_flags: 0b0101,
            sched_ext: 2,
        };
        let hi = cc.apply_to_hi_word(base_lo41);
        assert_eq!(hi & ((1u64 << 41) - 1), base_lo41);
        assert_eq!(SassControlCode::from_hi_word(hi), cc);
    }

    #[test]
    fn test_audit_and_patch_real_sm120_cubin_if_ptxas_available() {
        let Some(ptxas) = std::env::var("AXON_PTXAS")
            .ok()
            .map(std::path::PathBuf::from)
            .filter(|p| p.is_file())
            .or_else(|| {
                ["/usr/local/cuda/bin/ptxas", "/usr/bin/ptxas"]
                    .iter()
                    .map(std::path::PathBuf::from)
                    .find(|p| p.is_file())
            }) else {
            return;
        };
        let ptx = r#"
.version 8.7
.target sm_120
.address_size 64
.visible .entry sass_opt_probe(
    .param .u64 p_out,
    .param .u64 p_n
) {
    .reg .b64 %rd<8>;
    .reg .pred %p<2>;
    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_n];
    mov.s64 %rd3, 0;
    mov.s64 %rd4, 0;
$L_loop:
    setp.lt.s64 %p1, %rd3, %rd2;
    @!%p1 bra $L_done;
    mul.lo.s64 %rd5, %rd3, 3;
    add.s64 %rd4, %rd4, %rd5;
    add.s64 %rd3, %rd3, 1;
    bra $L_loop;
$L_done:
    st.global.s64 [%rd1], %rd4;
    ret;
}
"#;
        let pid = std::process::id();
        let ptx_p = std::env::temp_dir().join(format!("axon_sass_probe_{pid}.ptx"));
        let cubin_p = std::env::temp_dir().join(format!("axon_sass_probe_{pid}.cubin"));
        std::fs::write(&ptx_p, ptx).unwrap();
        let out = Command::new(ptxas)
            .args([
                "--gpu-name",
                "sm_120",
                "-O3",
                ptx_p.to_str().unwrap(),
                "-o",
                cubin_p.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "ptxas failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let cubin = std::fs::read(&cubin_p).unwrap();
        let _ = std::fs::remove_file(&ptx_p);
        let _ = std::fs::remove_file(&cubin_p);

        let audit = audit_cubin_sass(&cubin).expect("audit real sm_120 cubin");
        assert_eq!(audit.e_machine, 190, "expected EM_CUDA (190)");
        assert_eq!(audit.sm_arch, 120, "expected sm_120 Blackwell cubin");
        assert!(
            audit.kernels.iter().any(|k| k.name == ".text.sass_opt_probe" && k.instruction_count >= 4),
            "expected .text.sass_opt_probe kernel in cubin, got {:?}",
            audit.kernels
        );

        let (patched, reports) =
            patch_cubin_control_codes(&cubin, SassCtrlStrategy::SchedExtOnIndependent, None)
                .expect("patch sm_120 cubin");
        assert_eq!(patched.len(), cubin.len());
        assert!(!reports.is_empty());
        assert!(
            reports[0].instructions_patched >= 1,
            "expected >=1 SASS instruction patched, got {:?}",
            reports[0]
        );
    }

    #[test]
    fn test_validate_v12_rejects_write_barrier_6() {
        let cc = SassControlCode {
            stall: 1, no_yield: false, write_barrier: 6, read_barrier: 7,
            wait_mask: 0, reuse_flags: 0, sched_ext: 0,
        };
        let r = cc.validate_v12();
        assert!(r.is_err());
        assert!(r.unwrap_err().contains("write_barrier"));
    }

    #[test]
    fn test_validate_v12_rejects_read_barrier_6() {
        let cc = SassControlCode {
            stall: 1, no_yield: false, write_barrier: 7, read_barrier: 6,
            wait_mask: 0, reuse_flags: 0, sched_ext: 0,
        };
        let r = cc.validate_v12();
        assert!(r.is_err());
        assert!(r.unwrap_err().contains("read_barrier"));
    }

    #[test]
    fn test_validate_v12_rejects_stall_16() {
        let cc = SassControlCode {
            stall: 16, no_yield: false, write_barrier: 7, read_barrier: 7,
            wait_mask: 0, reuse_flags: 0, sched_ext: 0,
        };
        assert!(cc.validate_v12().is_err());
    }

    #[test]
    fn test_validate_v12_rejects_wait_mask_0x40() {
        let cc = SassControlCode {
            stall: 1, no_yield: false, write_barrier: 7, read_barrier: 7,
            wait_mask: 0x40, reuse_flags: 0, sched_ext: 0,
        };
        assert!(cc.validate_v12().is_err());
    }

    #[test]
    fn test_validate_v12_accepts_valid_barriers() {
        for wb in 0..=5u8 {
            let cc = SassControlCode {
                stall: 0, no_yield: false, write_barrier: wb, read_barrier: 7,
                wait_mask: 0x3F, reuse_flags: 0x0F, sched_ext: 3,
            };
            assert!(cc.validate_v12().is_ok(), "wb={wb} should pass");
        }
        // barrier == 7 (no barrier) is always valid
        let cc = SassControlCode {
            stall: 15, no_yield: true, write_barrier: 7, read_barrier: 7,
            wait_mask: 0, reuse_flags: 0, sched_ext: 0,
        };
        assert!(cc.validate_v12().is_ok());
    }

    #[test]
    fn test_wave_f4_telemetry_guided_sass_strategies() {
        // Long scoreboard dominates -> YieldOnLongStall first
        let t = SassStallTelemetry {
            long_scoreboard_pct: 25.0,
            occupancy_pct: 80.0,
            ..Default::default()
        };
        let strategies = propose_strategies_from_telemetry(&t);
        assert_eq!(strategies[0], SassCtrlStrategy::YieldOnLongStall);

        // Short scoreboard -> TightenStallByOne first
        let t = SassStallTelemetry {
            short_scoreboard_pct: 20.0,
            occupancy_pct: 80.0,
            ..Default::default()
        };
        let strategies = propose_strategies_from_telemetry(&t);
        assert_eq!(strategies[0], SassCtrlStrategy::TightenStallByOne);

        // Math pipe throttle -> NoYieldTightAlu first
        let t = SassStallTelemetry {
            math_pipe_throttle_pct: 30.0,
            occupancy_pct: 80.0,
            ..Default::default()
        };
        let strategies = propose_strategies_from_telemetry(&t);
        assert_eq!(strategies[0], SassCtrlStrategy::NoYieldTightAlu);

        // V12 validation on synthetic control word
        let cc = SassControlCode {
            stall: 1,
            no_yield: true,
            write_barrier: 7,
            read_barrier: 7,
            wait_mask: 0,
            reuse_flags: 0,
            sched_ext: 0,
        };
        assert!(cc.validate_v12().is_ok());
    }
}
