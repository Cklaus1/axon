//! Layer-3 Exo-inspired decoupled `schedule` directives with explicit preconditions,
//! mandatory `V1–V15` re-verification, and parametric Stage-2 boundary length generation (§7.2, §10).

use serde::{Deserialize, Serialize};

use crate::error::{MetalError, Result};
use crate::ir::{AddrSpace, MetalKernel, MetalModule};
use crate::layout::LayoutSpec;
use crate::machine::MachineFile;
use crate::verify::{verify_module_strict, VerifyReport};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "directive", rename_all = "snake_case")]
pub enum ScheduleDirective {
    Tile {
        loop_var: String,
        factor: u32,
        emit_tail: bool,
    },
    StageMem {
        buf: String,
        space: AddrSpace,
        layout: LayoutSpec,
    },
    DoubleBuffer {
        buf: String,
        stages: u32,
        war_free_proven: bool,
    },
    UnrollDualAccum {
        loop_var: String,
        factor: u32,
        is_fp_reduction: bool,
    },
    WarpSpecialize {
        producer_warps: u32,
        consumer_warps: u32,
        bar_id: u8,
    },
}

/// Result of applying a Layer-3 schedule: includes the updated `MetalModule`, the mandatory
/// post-lowering `V1–V15` verification report, and parametric Stage-2 fuzz lengths (`k*s ± {0,1,2}`).
#[derive(Debug, Clone)]
pub struct ScheduledArtifact {
    pub module: MetalModule,
    pub verify_report: VerifyReport,
    pub parametric_lengths: Vec<usize>,
}

/// Check preconditions of `directives` against `kernel`, apply deterministic resource/layout
/// updates, and ALWAYS re-verify the resulting module from scratch with `V1–V15`.
pub fn apply_schedule_and_verify(
    module: &MetalModule,
    kernel_name: &str,
    directives: &[ScheduleDirective],
    machine: &MachineFile,
) -> Result<ScheduledArtifact> {
    let mut next = module.clone();
    let k = next
        .kernels
        .iter_mut()
        .find(|k| k.name == kernel_name)
        .ok_or_else(|| MetalError::SchedulePrecondition(format!("kernel `{kernel_name}` not found")))?;

    // Wave 4A: Track per-buffer staged byte footprint for per-buffer DoubleBuffer
    let mut staged_bufs: std::collections::HashMap<String, (AddrSpace, u32)> =
        std::collections::HashMap::new();

    for d in directives {
        check_and_apply_directive(k, d, machine, &mut staged_bufs)?;
    }

    // Layer-3 schedules are UNTRUSTED: always re-verify with V1–V15!
    let verify_report = verify_module_strict(&next, Some(machine), false)?;
    let parametric_lengths = parametric_fuzz_lengths(directives);

    Ok(ScheduledArtifact {
        module: next,
        verify_report,
        parametric_lengths,
    })
}

fn check_and_apply_directive(k: &mut MetalKernel, d: &ScheduleDirective, machine: &MachineFile, staged_bufs: &mut std::collections::HashMap<String, (AddrSpace, u32)>) -> Result<()> {
    match d {
        ScheduleDirective::Tile { factor, emit_tail, .. } => {
            if *factor == 0 {
                return Err(MetalError::SchedulePrecondition("tile factor must be >= 1".into()));
            }
            if !*emit_tail && !factor.is_power_of_two() {
                return Err(MetalError::SchedulePrecondition(
                    "non-power-of-two tile without emit_tail requires explicit divisibility proof".into(),
                ));
            }
            Ok(())
        }
        ScheduleDirective::StageMem { buf, space, layout } => {
            layout.validate()?;
            let elems = layout.cosize()?;
            // Look up exact element width from matching kernel parameter (conservative 8B if staging a synthetic tile)
            let elem_bytes: u64 = k
                .params
                .iter()
                .find(|p| p.name == *buf)
                .map(|p| match p.ty.strip_secret() {
                    crate::ir::MetalType::Ptr { elem, .. } | crate::ir::MetalType::Scalar(elem) => {
                        elem.byte_size().max(1) as u64
                    }
                    other => other.byte_size().max(1) as u64,
                })
                .unwrap_or(8);
            let stage_bytes = elems
                .checked_mul(elem_bytes)
                .and_then(|b| u32::try_from(b).ok())
                .ok_or_else(|| MetalError::SchedulePrecondition("stage_mem byte size overflow".into()))?;
            match space {
                AddrSpace::Lds | AddrSpace::Shared => {
                    k.lds_bytes = k.lds_bytes.saturating_add(stage_bytes);
                }
                AddrSpace::Tmem => {
                    k.tmem_bytes = k.tmem_bytes.saturating_add(stage_bytes);
                }
                _ => {
                    return Err(MetalError::SchedulePrecondition(format!(
                        "stage_mem target space {space:?} must be lds, shared, or tmem"
                    )));
                }
            }
            staged_bufs.insert(buf.clone(), (*space, stage_bytes));
            Ok(())
        }
        ScheduleDirective::DoubleBuffer { buf, stages, war_free_proven } => {
            if *stages < 2 {
                return Err(MetalError::SchedulePrecondition("double_buffer requires stages >= 2".into()));
            }
            if !*war_free_proven {
                return Err(MetalError::SchedulePrecondition(
                    "double_buffer precondition failed: WAR/aliasing freedom must be proven before pipelining".into(),
                ));
            }
            // Wave 4A: per-buffer staged footprint instead of blindly multiplying whole-kernel bytes
            if let Some((sp, base_bytes)) = staged_bufs.get(buf) {
                let extra = base_bytes.saturating_mul(*stages - 1);
                match sp {
                    AddrSpace::Lds | AddrSpace::Shared => {
                        k.lds_bytes = k.lds_bytes.saturating_add(extra);
                    }
                    AddrSpace::Tmem => {
                        k.tmem_bytes = k.tmem_bytes.saturating_add(extra);
                    }
                    _ => {}
                }
            } else {
                // Backwards-compatible fallback for callers not using StageMem
                k.lds_bytes = k.lds_bytes.saturating_mul(*stages);
            }
            Ok(())
        }
        ScheduleDirective::UnrollDualAccum { factor, is_fp_reduction, .. } => {
            if *factor < 2 {
                return Err(MetalError::SchedulePrecondition("unroll factor must be >= 2".into()));
            }
            if *is_fp_reduction && (!k.fast_math || k.domain.is_none()) {
                return Err(MetalError::SchedulePrecondition(
                    "UnrollDualAccum on FP reduction reassociates rounding: requires `fast_math = true` and explicit `@domain(...)`".into(),
                ));
            }
            Ok(())
        }
        ScheduleDirective::WarpSpecialize {
            producer_warps,
            consumer_warps,
            bar_id,
        } => {
            if *producer_warps == 0 || *consumer_warps == 0 || *bar_id > 7 {
                return Err(MetalError::SchedulePrecondition(
                    "warp_specialize requires >=1 producer warp, >=1 consumer warp, and bar_id in 0..=7".into(),
                ));
            }
            // Wave 4A: V13 CTA aggregate register budget for warp-specialized producer+consumer warps
            let total_threads = producer_warps
                .saturating_add(*consumer_warps)
                .saturating_mul(machine.wave_size);
            let vgpr_demand = k.vgpr_limit.unwrap_or(64);
            let rounded = machine.round_vgprs(vgpr_demand);
            if !machine.cta_regs_fit(rounded, total_threads) {
                return Err(MetalError::SchedulePrecondition(format!(
                    "warp_specialize CTA register budget exceeded: {} rounded VGPRs * {} threads = {} > max_regs_per_cta ({})",
                    rounded, total_threads,
                    rounded.saturating_mul(total_threads),
                    machine.max_regs_per_cta
                )));
            }
            Ok(())
        }
    }
}

/// Derive Stage-2 parametric boundary corpus lengths `k * s ± {0, 1, 2}` from tile, unroll,
/// and pipeline stage factors so off-by-one epilogue drain bugs never escape `WrongAcc == 0` (§10).
pub fn parametric_fuzz_lengths(directives: &[ScheduleDirective]) -> Vec<usize> {
    let mut lengths: Vec<usize> = vec![0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 131];
    let mut factors: Vec<usize> = Vec::new();
    let mut stages: Vec<usize> = vec![1];
    for d in directives {
        match d {
            ScheduleDirective::Tile { factor, .. }
            | ScheduleDirective::UnrollDualAccum { factor, .. } => {
                factors.push(*factor as usize);
            }
            ScheduleDirective::DoubleBuffer { stages: s, .. } => {
                stages.push(*s as usize);
            }
            _ => {}
        }
    }
    for &f in &factors {
        for &s in &stages {
            let base = f.saturating_mul(s);
            for delta in [-2isize, -1, 0, 1, 2] {
                let v = (base as isize) + delta;
                if v >= 0 {
                    lengths.push(v as usize);
                }
            }
            let two_base = base.saturating_mul(2);
            for delta in [-1isize, 0, 1] {
                let v = (two_base as isize) + delta;
                if v >= 0 {
                    lengths.push(v as usize);
                }
            }
        }
    }
    lengths.sort_unstable();
    lengths.dedup();
    lengths
}

/// Dreamer #1 AVX-512 tile + dual-accumulator schedule factory.
pub fn dreamed_avx512_tile_schedule(
    loop_var: &str,
    tile_factor: u32,
    unroll_factor: u32,
    is_fp_reduction: bool,
) -> Vec<ScheduleDirective> {
    let mut directives = vec![ScheduleDirective::Tile {
        loop_var: loop_var.to_string(),
        factor: tile_factor.max(1),
        emit_tail: true,
    }];
    if unroll_factor >= 2 {
        directives.push(ScheduleDirective::UnrollDualAccum {
            loop_var: loop_var.to_string(),
            factor: unroll_factor,
            is_fp_reduction,
        });
    }
    directives
}

/// Evaluate each candidate schedule through mandatory V1-V15 verification,
/// score valid artifacts, and return the winner.
pub fn select_best_verified_schedule(
    module: &MetalModule,
    kernel_name: &str,
    candidates: &[Vec<ScheduleDirective>],
    machine: &MachineFile,
) -> Result<(usize, ScheduledArtifact)> {
    if candidates.is_empty() {
        return Err(MetalError::SchedulePrecondition(
            "select_best_verified_schedule called with empty candidates".into(),
        ));
    }
    let mut best: Option<(i64, usize, ScheduledArtifact)> = None;
    for (idx, directives) in candidates.iter().enumerate() {
        match apply_schedule_and_verify(module, kernel_name, directives, machine) {
            Ok(artifact) => {
                let base = artifact.parametric_lengths.len() as i64;
                let tile_bonus: i64 = directives
                    .iter()
                    .filter_map(|d| match d {
                        ScheduleDirective::Tile { factor, .. } => Some(*factor as i64),
                        ScheduleDirective::UnrollDualAccum { factor, .. } => Some(*factor as i64),
                        _ => None,
                    })
                    .sum::<i64>()
                    / 2;
                let lds_bytes = artifact
                    .module
                    .kernels
                    .iter()
                    .find(|k| k.name == kernel_name)
                    .map(|k| k.lds_bytes as i64)
                    .unwrap_or(0);
                let score = base + tile_bonus - (lds_bytes / 1024);
                if best.as_ref().is_none_or(|(best_score, _, _)| score > *best_score) {
                    best = Some((score, idx, artifact));
                }
            }
            Err(_) => continue,
        }
    }
    best.map(|(_, idx, artifact)| (idx, artifact))
        .ok_or_else(|| {
            MetalError::SchedulePrecondition(
                "no candidate schedule passed V1-V15 verification".into(),
            )
        })
}

#[cfg(test)]
mod dreamer_schedule_tests {
    use super::*;

    #[test]
    fn test_dreamed_avx512_tile_schedule_and_boundary_fuzz_lengths() {
        let sched = dreamed_avx512_tile_schedule("k", 64, 4, false);
        assert_eq!(sched.len(), 2);
        let lens = parametric_fuzz_lengths(&sched);
        for boundary in [62usize, 63, 64, 65, 66, 127, 128, 129] {
            assert!(
                lens.contains(&boundary),
                "missing off-by-one boundary length {boundary} in {lens:?}"
            );
        }
    }

    #[test]
    fn test_select_best_verified_schedule_rejects_empty_and_invalid() {
        let machine = MachineFile::x86_64_avx2();
        let empty_mod = MetalModule {
            schema: "axon.metal.ir/1".into(),
            name: "empty".into(),
            kernels: vec![],
        };
        assert!(select_best_verified_schedule(&empty_mod, "k", &[], &machine).is_err());
        let bad_only = vec![vec![ScheduleDirective::Tile {
            loop_var: "k".into(),
            factor: 0,
            emit_tail: true,
        }]];
        assert!(select_best_verified_schedule(&empty_mod, "k", &bad_only, &machine).is_err());
    }
}
