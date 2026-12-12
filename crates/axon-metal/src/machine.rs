//! Declarative Machine File (`axon.metal.machine/1`) & Static-vs-Runtime Capacity Admission (`V13`).

use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::ir::{Residency, TargetArch};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemType {
    Wb,
    Wc,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InterconnectRule {
    pub from: String,
    pub to: String,
    pub zero_copy: bool,
}

fn default_max_regs_per_cta() -> u32 {
    0
}

fn default_doorbell_memtype() -> MemType {
    MemType::Wc
}

/// Declarative silicon descriptor (`axon.metal.machine/1`) verified statically by `V13`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MachineFile {
    pub schema: String,
    pub node: String,
    pub isa: TargetArch,
    pub features: Vec<String>,
    pub wave_size: u32,
    pub max_vgpr_per_wave: u32,
    pub vgpr_granule: u32,
    pub max_sgpr_per_wave: u32,
    #[serde(default = "default_max_regs_per_cta")]
    pub max_regs_per_cta: u32,
    pub waves_per_simd: u32,
    pub lds_bytes_per_wg: u32,
    pub lds_banks: u32,
    pub bank_bytes: u32,
    pub tmem_bytes_per_cta: u32,
    pub ring_memtype: MemType,
    #[serde(default = "default_doorbell_memtype")]
    pub doorbell_memtype: MemType,
    pub kfd_cwsr_bytes: u32,
    pub kfd_ctl_stack_bytes: u32,
    pub kfd_debug_bytes: u32,
    pub interconnects: Vec<InterconnectRule>,
}

impl MachineFile {
    pub fn has_feature(&self, feat: &str) -> bool {
        self.features.iter().any(|f| f == feat)
    }

    pub fn supports_zero_copy(&self, src: &Residency, dst: &Residency) -> bool {
        let s = src.domain_key();
        let d = dst.domain_key();
        if s == d {
            return true;
        }
        self.interconnects
            .iter()
            .any(|ic| ic.zero_copy && ((ic.from == s && ic.to == d) || (ic.from == d && ic.to == s)))
    }

    /// Number of lanes per bank-conflict transaction phase for a given per-lane access width in bytes.
    pub fn phase_lanes(&self, access_bytes: u32) -> usize {
        match access_bytes {
            0..=4 => self.wave_size as usize,
            5..=8 => (self.wave_size / 2).max(1) as usize,
            _ => (self.wave_size / 4).max(1) as usize,
        }
    }

    /// Round register demand up to hardware allocation granule.
    pub fn round_vgprs(&self, count: u32) -> u32 {
        let g = self.vgpr_granule.max(1);
        count.div_ceil(g) * g
    }

    /// Check whether a workgroup/CTA of `threads_per_wg` threads using `rounded_vgprs`
    /// registers per lane fits within `max_regs_per_cta` (`V13`).
    pub fn cta_regs_fit(&self, rounded_vgprs: u32, threads_per_wg: u32) -> bool {
        if self.max_regs_per_cta == 0 {
            return true;
        }
        let ws = self.wave_size.max(1);
        let waves = threads_per_wg.max(1).div_ceil(ws);
        rounded_vgprs.saturating_mul(waves).saturating_mul(ws) <= self.max_regs_per_cta
    }

    pub fn x86_64_avx2() -> Self {
        Self {
            schema: "axon.metal.machine/1".into(),
            node: "host_x86_64_avx2".into(),
            isa: TargetArch::X86_64,
            features: vec!["cmov".into(), "avx2".into(), "fma".into(), "bmi2".into()],
            wave_size: 1,
            max_vgpr_per_wave: 16,
            vgpr_granule: 1,
            max_sgpr_per_wave: 16,
            max_regs_per_cta: 0,
            waves_per_simd: 1,
            lds_bytes_per_wg: 0,
            lds_banks: 1,
            bank_bytes: 8,
            tmem_bytes_per_cta: 0,
            ring_memtype: MemType::Wb,
            doorbell_memtype: MemType::Wb,
            kfd_cwsr_bytes: 0,
            kfd_ctl_stack_bytes: 0,
            kfd_debug_bytes: 0,
            interconnects: vec![],
        }
    }

    pub fn evo_strix_halo_gfx1151() -> Self {
        Self {
            schema: "axon.metal.machine/1".into(),
            node: "evo_strix_halo_gfx1151".into(),
            isa: TargetArch::Gfx1151,
            features: vec![
                "wave32".into(),
                "wmma_f16".into(),
                "uma_coherent_gtt".into(),
                "vscnt".into(),
            ],
            wave_size: 32,
            max_vgpr_per_wave: 256,
            vgpr_granule: 8,
            max_sgpr_per_wave: 106,
            max_regs_per_cta: 49_152,
            waves_per_simd: 16,
            lds_bytes_per_wg: 65_536,
            lds_banks: 32,
            bank_bytes: 4,
            tmem_bytes_per_cta: 0,
            ring_memtype: MemType::Wc,
            doorbell_memtype: MemType::Wc,
            kfd_cwsr_bytes: 19_185_664,
            kfd_ctl_stack_bytes: 16_384,
            kfd_debug_bytes: 24_576,
            interconnects: vec![InterconnectRule {
                from: "cpu_dram".into(),
                to: "gpu_gtt".into(),
                zero_copy: true,
            }],
        }
    }

    /// Workstation Blackwell `sm_120` (RTX PRO 6000 / RTX 5090): mma.sync + TMA + mbarrier,
    /// explicitly NO `tcgen05` and NO `tmem`!
    pub fn rtx_pro_6000_sm120() -> Self {
        Self {
            schema: "axon.metal.machine/1".into(),
            node: "rtx_pro_6000_sm120".into(),
            isa: TargetArch::Sm120,
            features: vec!["mma_sync".into(), "tma".into(), "mbarrier".into(), "fp4_block_scale".into()],
            wave_size: 32,
            max_vgpr_per_wave: 255,
            vgpr_granule: 8,
            max_sgpr_per_wave: 64,
            max_regs_per_cta: 65_536,
            waves_per_simd: 16,
            lds_bytes_per_wg: 101_376,
            lds_banks: 32,
            bank_bytes: 4,
            tmem_bytes_per_cta: 0,
            ring_memtype: MemType::Wc,
            doorbell_memtype: MemType::Wc,
            kfd_cwsr_bytes: 0,
            kfd_ctl_stack_bytes: 0,
            kfd_debug_bytes: 0,
            interconnects: vec![InterconnectRule {
                from: "cpu_dram".into(),
                to: "gpu_vram".into(),
                zero_copy: false,
            }],
        }
    }

    /// Datacenter Blackwell `sm_100a` (B200 / GB200): full `tcgen05` + `tmem` (256 KiB/CTA).
    pub fn blackwell_b200_sm100a() -> Self {
        Self {
            schema: "axon.metal.machine/1".into(),
            node: "blackwell_b200_sm100a".into(),
            isa: TargetArch::Sm100a,
            features: vec![
                "mma_sync".into(),
                "tma".into(),
                "mbarrier".into(),
                "tcgen05".into(),
                "tmem".into(),
            ],
            wave_size: 32,
            max_vgpr_per_wave: 255,
            vgpr_granule: 8,
            max_sgpr_per_wave: 64,
            max_regs_per_cta: 65_536,
            waves_per_simd: 16,
            lds_bytes_per_wg: 233_472,
            lds_banks: 32,
            bank_bytes: 4,
            tmem_bytes_per_cta: 262_144,
            ring_memtype: MemType::Wc,
            doorbell_memtype: MemType::Wc,
            kfd_cwsr_bytes: 0,
            kfd_ctl_stack_bytes: 0,
            kfd_debug_bytes: 0,
            interconnects: vec![InterconnectRule {
                from: "cpu_dram".into(),
                to: "gpu_vram".into(),
                zero_copy: false,
            }],
        }
    }

    pub fn for_target(target: TargetArch) -> Self {
        match target {
            TargetArch::X86_64 => Self::x86_64_avx2(),
            TargetArch::Gfx1151 => Self::evo_strix_halo_gfx1151(),
            TargetArch::Sm120 => Self::rtx_pro_6000_sm120(),
            TargetArch::Sm100a => Self::blackwell_b200_sm100a(),
        }
    }

    /// `OnceLock`-cached static preset for each `TargetArch` variant (zero allocation after first call).
    pub fn for_target_ref(target: TargetArch) -> &'static Self {
        match target {
            TargetArch::X86_64 => {
                static CACHE: OnceLock<MachineFile> = OnceLock::new();
                CACHE.get_or_init(|| Self::x86_64_avx2())
            }
            TargetArch::Gfx1151 => {
                static CACHE: OnceLock<MachineFile> = OnceLock::new();
                CACHE.get_or_init(|| Self::evo_strix_halo_gfx1151())
            }
            TargetArch::Sm120 => {
                static CACHE: OnceLock<MachineFile> = OnceLock::new();
                CACHE.get_or_init(|| Self::rtx_pro_6000_sm120())
            }
            TargetArch::Sm100a => {
                static CACHE: OnceLock<MachineFile> = OnceLock::new();
                CACHE.get_or_init(|| Self::blackwell_b200_sm100a())
            }
        }
    }

    pub fn admit_dispatch(
        &self,
        summary: &StaticResourceSummary,
        live_isa: TargetArch,
        grid_dim: [u32; 3],
        wg_dim: [u32; 3],
        dynamic_shared_bytes: u32,
        bo_handles_verified: usize,
        kfd_cwsr_backing_bytes: u32,
    ) -> DispatchAdmissionReceipt {
        let reject = |reason: &str| DispatchAdmissionReceipt {
            schema: "axon.metal.dispatch_admission/1".into(),
            live_node: self.node.clone(),
            live_isa,
            grid_dim,
            wg_dim,
            dynamic_shared_bytes,
            bo_handles_verified,
            kfd_cwsr_backing_bytes,
            admitted: false,
            reject_reason: Some(reason.to_string()),
        };
        // a) ISA mismatch
        if live_isa != self.isa {
            return reject(&format!(
                "ISA mismatch: live_isa={:?} != machine isa={:?}",
                live_isa, self.isa
            ));
        }
        // b) Zero launch dimension
        if grid_dim.contains(&0) || wg_dim.contains(&0) {
            return reject("zero launch dimension: grid_dim and wg_dim must all be > 0");
        }
        // c) CTA register overflow
        let threads_per_wg = wg_dim[0].saturating_mul(wg_dim[1]).saturating_mul(wg_dim[2]);
        if !self.cta_regs_fit(summary.rounded_vgprs, threads_per_wg) {
            return reject(&format!(
                "CTA register overflow: rounded_vgprs={} threads_per_wg={} max_regs_per_cta={}",
                summary.rounded_vgprs, threads_per_wg, self.max_regs_per_cta
            ));
        }
        // d) LDS/shared memory overflow
        if summary.lds_bytes.saturating_add(dynamic_shared_bytes) > self.lds_bytes_per_wg {
            return reject(&format!(
                "LDS overflow: lds_bytes={} + dynamic_shared_bytes={} > lds_bytes_per_wg={}",
                summary.lds_bytes, dynamic_shared_bytes, self.lds_bytes_per_wg
            ));
        }
        // e) TMEM overflow
        if summary.tmem_bytes > self.tmem_bytes_per_cta {
            return reject(&format!(
                "TMEM overflow: tmem_bytes={} > tmem_bytes_per_cta={}",
                summary.tmem_bytes, self.tmem_bytes_per_cta
            ));
        }
        // f) Required features
        for feat in &summary.required_features {
            if !self.has_feature(feat) {
                return reject(&format!("missing required feature: {feat}"));
            }
        }
        // g) KFD CWSR backing
        if self.kfd_cwsr_bytes > 0 && kfd_cwsr_backing_bytes < self.kfd_cwsr_bytes {
            return reject(&format!(
                "insufficient KFD CWSR backing: {} < required {}",
                kfd_cwsr_backing_bytes, self.kfd_cwsr_bytes
            ));
        }
        DispatchAdmissionReceipt {
            schema: "axon.metal.dispatch_admission/1".into(),
            live_node: self.node.clone(),
            live_isa,
            grid_dim,
            wg_dim,
            dynamic_shared_bytes,
            bo_handles_verified,
            kfd_cwsr_backing_bytes,
            admitted: true,
            reject_reason: None,
        }
    }

    pub fn from_preset(name: &str) -> Option<Self> {
        match name {
            "x86_64" | "host_x86_64_avx2" => Some(Self::x86_64_avx2()),
            "gfx1151" | "evo" | "evo_strix_halo_gfx1151" => Some(Self::evo_strix_halo_gfx1151()),
            "sm_120" | "rtx_pro_6000_sm120" => Some(Self::rtx_pro_6000_sm120()),
            "sm_100a" | "blackwell_b200_sm100a" => Some(Self::blackwell_b200_sm100a()),
            _ => None,
        }
    }

    /// `OnceLock`-cached variant of `from_preset` — returns `&'static Self` after first call (zero allocation).
    pub fn from_preset_ref(name: &str) -> Option<&'static Self> {
        match name {
            "x86_64" | "host_x86_64_avx2" => {
                static CACHE: OnceLock<MachineFile> = OnceLock::new();
                Some(CACHE.get_or_init(|| Self::x86_64_avx2()))
            }
            "gfx1151" | "evo" | "evo_strix_halo_gfx1151" => {
                static CACHE: OnceLock<MachineFile> = OnceLock::new();
                Some(CACHE.get_or_init(|| Self::evo_strix_halo_gfx1151()))
            }
            "sm_120" | "rtx_pro_6000_sm120" => {
                static CACHE: OnceLock<MachineFile> = OnceLock::new();
                Some(CACHE.get_or_init(|| Self::rtx_pro_6000_sm120()))
            }
            "sm_100a" | "blackwell_b200_sm100a" => {
                static CACHE: OnceLock<MachineFile> = OnceLock::new();
                Some(CACHE.get_or_init(|| Self::blackwell_b200_sm100a()))
            }
            _ => None,
        }
    }
}

/// Compile-time artifact resource requirements (checked by `V13` against `MachineFile`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StaticResourceSummary {
    pub rounded_vgprs: u32,
    pub sgprs: u32,
    pub lds_bytes: u32,
    pub tmem_bytes: u32,
    pub kernarg_bytes: u32,
    pub required_features: Vec<String>,
}

/// Runtime Dispatch Admission Receipt — explicitly separated from static `MachineFile`
/// so compile-time metadata is never confused with live BO/queue/CWSR allocation authority.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DispatchAdmissionReceipt {
    pub schema: String,
    pub live_node: String,
    pub live_isa: TargetArch,
    pub grid_dim: [u32; 3],
    pub wg_dim: [u32; 3],
    pub dynamic_shared_bytes: u32,
    pub bo_handles_verified: usize,
    pub kfd_cwsr_backing_bytes: u32,
    pub admitted: bool,
    pub reject_reason: Option<String>,
}
