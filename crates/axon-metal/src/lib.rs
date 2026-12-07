//! Axon Metal v0.3 — Complete 4-Phase Implementation:
//!   - Phase 1: Canonical `axon.metal.ir/1` SSA-DAG (`ir.rs`), `axon.metal.machine/1` (`machine.rs`),
//!     CuTe Layout Algebra (`layout.rs`), `MetalOpSpec`/ISLE (`spec.rs`), Static Verifier `V1–V15` (`verify.rs`)
//!   - Phase 2: Surface `@metal` parser (`parse.rs`), Layer-3 Exo `schedule` lowering (`schedule.rs`),
//!     Layer-2 `std::metal::tile` (`std_tile.rs`), and `PolyIR` bridge (`lower.rs`)
//!   - Phase 3: Zero-LLVM Multi-Target Emitters (`emit.rs`: `x86_64`, `gfx1151`, `sm_120`, `sm_100a`)
//!   - Phase 4: Helion heuristics, RSI DAG mutators, `refines` `WrongAcc==0` + ABBA gate (`rsi.rs`)

pub mod emit;
pub mod error;
pub mod ir;
pub mod layout;
pub mod lower;
pub mod machine;
pub mod parse;
pub mod rsi;
pub mod schedule;
pub mod spec;
pub mod std_tile;
pub mod verify;

pub use emit::{emit_metal_gfx1151, emit_metal_ptx, emit_metal_x86_64, MetalPtxArtifact, MetalRdna35Artifact, MetalX86Emission};
pub use error::{MetalError, Result};
pub use ir::{
    AddrSpace, CmpOp, MemOrder, MemScope, MetalAbi, MetalKernel, MetalModule, MetalNode, MetalOp,
    MetalParam, MetalType, PinSpec, RegClass, Residency, ScalarType, SchedMeta, TargetArch,
    TokenKind, METAL_IR_SCHEMA,
};
pub use layout::{verify_phase_bank_conflicts, BankConflictReport, LayoutSpec, Swizzle};
pub use lower::lower_poly_to_metal;
pub use machine::{DispatchAdmissionReceipt, InterconnectRule, MachineFile, MemType, StaticResourceSummary};
pub use parse::parse_metal_source;
pub use rsi::{mutate_and_verify, promote_refines_i64_x86_64, select_heuristic_schedule, MetalReceipt, RsiMutation};
pub use schedule::{apply_schedule_and_verify, parametric_fuzz_lengths, ScheduleDirective, ScheduledArtifact};
pub use spec::{lower_memory_model, select_op_spec, MetalOpSpec};
pub use verify::{verify_module, verify_module_strict, RuleId, VerifyDiagnostic, VerifyReport};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_phase1_cute_swizzle_bijectivity_and_phase_bank_conflicts() {
        // Valid CuTe swizzle B=3, M=2, S=3 (|S| >= B) must be a bijection on 0..1024
        let sw = Swizzle::new(3, 2, 3);
        assert!(sw.is_bijective());
        let mut seen = std::collections::HashSet::new();
        for off in 0..1024u64 {
            let mapped = sw.apply(off).unwrap();
            assert!(seen.insert(mapped), "collision at off={off} -> {mapped}");
        }
        // Invalid swizzle |S| < B must be rejected fail-closed!
        let bad = Swizzle::new(3, 2, 2);
        assert!(!bad.is_bijective());
        assert!(bad.apply(0).is_err());

        // Phase-aware bank conflict check: 32 lanes striding by 4B = 1-way (conflict-free)
        let stride4: Vec<u64> = (0..32).map(|l| l * 4).collect();
        let rep_ok = verify_phase_bank_conflicts(&stride4, 32, 4, 32);
        assert!(rep_ok.conflict_free);
        assert_eq!(rep_ok.max_way_conflict, 1);

        // 32 lanes striding by 128B (all hit bank 0 with distinct words) = 32-way conflict!
        let stride128: Vec<u64> = (0..32).map(|l| l * 128).collect();
        let rep_bad = verify_phase_bank_conflicts(&stride128, 32, 4, 32);
        assert!(!rep_bad.conflict_free);
        assert_eq!(rep_bad.max_way_conflict, 32);

        // Broadcast (all 32 lanes read exact same word 0) = free (conflict-free)!
        let bcast = vec![0u64; 32];
        assert!(verify_phase_bank_conflicts(&bcast, 32, 4, 32).conflict_free);
    }

    #[test]
    fn test_phase1_v13_sm120_rejects_tmem_tcgen05_while_sm100a_admits() {
        let make_tmem_mod = |target: TargetArch| {
            let mut m = MetalModule::new("bw_tmem");
            m.kernels.push(MetalKernel {
                name: "gemm_tcgen05".into(),
                is_kernel: true,
                target,
                abi: MetalAbi::PtxKernel,
                wave_size: 32,
                features: vec!["tcgen05".into()],
                refines: None,
                fast_math: false,
                domain: None,
                constant_time: false,
                machine: None,
                no_frame: false,
                vgpr_limit: None,
                sgpr_limit: None,
                lds_bytes: 32_768,
                tmem_bytes: 65_536,
                params: vec![
                    MetalParam {
                        name: "a".into(),
                        ty: std_tile::alloc_shared(AddrSpace::Shared, ScalarType::F16, 16, 16, Some(Swizzle::new(3, 3, 3))),
                        class: RegClass::Sgpr,
                        pin: None,
                    },
                    MetalParam {
                        name: "b".into(),
                        ty: std_tile::alloc_shared(AddrSpace::Shared, ScalarType::F16, 16, 16, Some(Swizzle::new(3, 3, 3))),
                        class: RegClass::Sgpr,
                        pin: None,
                    },
                    MetalParam {
                        name: "acc".into(),
                        ty: std_tile::tmem_tile_128x256_sm100a(ScalarType::F32),
                        class: RegClass::Tile,
                        pin: None,
                    },
                ],
                ret_type: MetalType::Scalar(ScalarType::Void),
                body: vec![MetalNode::new(
                    "mma0",
                    MetalOp::Tcgen05Mma { a: "a".into(), b: "b".into(), acc_tmem: "acc".into() },
                )
                .with_ty(MetalType::Scalar(ScalarType::Void), RegClass::Tile)],
            });
            m
        };

        // Workstation Blackwell `sm_120` MUST reject `tmem`/`tcgen05` via V13!
        let m120 = make_tmem_mod(TargetArch::Sm120);
        let rep120 = verify_module(&m120, Some(&MachineFile::rtx_pro_6000_sm120()), false);
        assert!(!rep120.passed);
        assert!(rep120.diagnostics.iter().any(|d| d.rule == RuleId::V13));

        // Datacenter Blackwell `sm_100a` MUST admit it and emit valid PTX 8.7!
        let m100 = make_tmem_mod(TargetArch::Sm100a);
        let ptx = emit_metal_ptx(&m100, Some(&MachineFile::blackwell_b200_sm100a())).expect("sm_100a ptx");
        assert!(ptx.ptx_text.contains(".target sm_100a"));
        assert!(ptx.ptx_text.contains("tcgen05.mma"));
        assert!(ptx.external_tools_invoked.is_empty());
    }

    #[test]
    fn test_phase1_v4_v6_v10_v11_v15_fail_closed_diagnostics() {
        // 1. V4 RAW hazard: read pending async load before await
        let src_raw = r#"
@metal(target = "gfx1151", abi = "amdhsa_wave32", wave = 32)
kernel bad_raw(x: ptr<global, f64> @kernarg(0), y: ptr<global, f64> @kernarg(8), n: sgpr<u64> @kernarg(16)) {
    let gid: vgpr<u64> = gid_x();
    mask (gid < n) {
        let off: vgpr<u64> = index<f64>(gid);
        let (xv, t0) = load.global.async<f64>(x, off);
        let st = store.global<f64>(y, off, xv);
        await(t0, st);
    }
}
"#;
        let m_raw = parse_metal_source("bad_raw", src_raw).unwrap();
        let r_raw = verify_module(&m_raw, None, false);
        assert!(!r_raw.passed);
        assert!(r_raw.diagnostics.iter().any(|d| d.rule == RuleId::V4));

        // 2. V11 AQL out-of-order doorbell without publish_header
        let mut m_aql = MetalModule::new("bad_aql");
        m_aql.kernels.push(MetalKernel {
            name: "bad_ring".into(),
            is_kernel: false,
            target: TargetArch::X86_64,
            abi: MetalAbi::SysV64,
            wave_size: 1,
            features: vec![],
            refines: None,
            fast_math: false,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: true,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![MetalParam {
                name: "wptr".into(),
                ty: MetalType::Scalar(ScalarType::U64),
                class: RegClass::Gp,
                pin: None,
            }],
            ret_type: MetalType::Scalar(ScalarType::Void),
            body: vec![
                MetalNode::new("r0", MetalOp::AqlReserveSlot { queue: "q0".into(), ticket: 1 })
                    .with_token("t_slot", TokenKind::AqlSlot { queue: "q0".into(), ticket: 1 }),
                MetalNode::new(
                    "db",
                    MetalOp::DoorbellRing64 {
                        queue: "q0".into(),
                        ticket: 1,
                        pub_tok: "t_slot".into(), // Wrong token kind!
                        new_wptr: "wptr".into(),
                    },
                ),
            ],
        });
        let r_aql = verify_module(&m_aql, None, false);
        assert!(!r_aql.passed);
        assert!(r_aql.diagnostics.iter().any(|d| d.rule == RuleId::V11));

        // 3. V15 constant-time rejects FP secret & secret-dependent branch
        let src_ct = r#"
@metal(target = "x86_64", abi = "sysv64", constant_time = true, no_frame = true)
fn bad_ct(sec: secret<gp<f64>>) -> gp<f64> {
    return sec;
}
"#;
        let m_ct = parse_metal_source("bad_ct", src_ct).unwrap();
        let r_ct = verify_module(&m_ct, None, true);
        assert!(!r_ct.passed);
        assert!(r_ct.diagnostics.iter().any(|d| d.rule == RuleId::V15));
    }

    #[test]
    fn test_phase2_3_4_parse_emit_jit_collatz_step_and_abba_promotion() {
        let src = r#"
@metal(target = "x86_64", abi = "sysv64", features = ["cmov"], no_frame = true, refines = collatz_step)
fn collatz_step_metal(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let half: gp<i64> = sar(x, 1);
    let odd: gp<i64> = lea_affine(x, 3, 1);
    let is_even = test_zero(x, 1);
    let res: gp<i64> = select(is_even, half, odd);
    return res;
}
"#;
        let m = parse_metal_source("collatz_metal", src).expect("parse @metal");
        let receipt = promote_refines_i64_x86_64(
            &m,
            "collatz_step_metal",
            |x| if (x & 1) == 0 { x >> 1 } else { x.wrapping_mul(3).wrapping_add(1) },
            &[27, 28, 97, 1024, -1024, -3],
            50_000,
            0.0,
        )
        .expect("collatz_step_metal refines promotion");

        assert_eq!(receipt.schema, "axon.metal.receipt/1");
        assert_eq!(receipt.wrong_acc, 0);
        assert!(receipt.promoted);
        assert!(receipt.external_tools_invoked.is_empty());
        assert_eq!(receipt.dag_sha256.len(), 64);
        assert_ne!(
            receipt.dag_sha256,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "dag_sha256 must not be empty-slice hash"
        );
        // Verify full axon.metal.ir/1 JSON round-trip!
        let json_txt = serde_json::to_string(&m).expect("serialize MetalModule");
        let rt: MetalModule = serde_json::from_str(&json_txt).expect("deserialize MetalModule");
        assert_eq!(rt.dag_sha256(), receipt.dag_sha256);
        assert_eq!(receipt.binary_sha256.len(), 64);
    }

    #[test]
    fn test_phase2_3_4_poly_bridge_rdna35_v10_rsi_mutation_and_schedule_preconditions() {
        let py = "\
def evo_daxpy(x: list[float], y: list[float], a: float, n: int) -> None:
    gid: int = gpu_global_id_x()
    if gid < n:
        y[gid] = a * x[gid] + y[gid]
";
        let poly = axon_polyglot::parse_python("evo_bridge", py).expect("parse py");
        let (metal_mod, rep) = lower_poly_to_metal(&poly, TargetArch::Gfx1151, None).expect("lower to metal");
        assert!(rep.passed);

        // Apply RSI BatchAsyncLoads + FuseMulAddToFma and verify V1-V15 passes on mutant!
        let (batched, b_hits) = mutate_and_verify(&metal_mod, &RsiMutation::BatchAsyncLoads, None).expect("batch loads");
        assert!(b_hits >= 1, "expected 2 async loads to batch into 1 merged await");
        let (fused, f_hits) = mutate_and_verify(&batched, &RsiMutation::FuseMulAddToFma, None).expect("fuse fma");
        assert!(f_hits >= 1, "expected mul+add to fuse into fma");

        // Emit V10-compliant RDNA 3.5 KFD blob (256B entry + vscnt drain + 64B s_code_end pad)
        let arts = emit_metal_gfx1151(&fused, None).expect("emit gfx1151");
        assert_eq!(arts.len(), 1);
        let art = &arts[0];
        assert_eq!(art.entry_byte_offset, 256);
        assert!(art.has_vscnt_drain);
        assert!(art.has_code_end_pad);
        assert!(art.code_words.contains(&emit::GFX11_S_WAITCNT_VSCNT_NULL_0));
        assert!(art.code_words.contains(&emit::GFX11_S_ENDPGM));
        assert!(art.external_tools_invoked.is_empty());

        // Schedule precondition test: FP UnrollDualAccum MUST fail without fast_math+domain
        let bad_sched = vec![ScheduleDirective::UnrollDualAccum {
            loop_var: "k".into(),
            factor: 2,
            is_fp_reduction: true,
        }];
        assert!(apply_schedule_and_verify(
            &fused,
            "evo_daxpy",
            &bad_sched,
            &MachineFile::evo_strix_halo_gfx1151()
        )
        .is_err());

        // Helion heuristic schedule MUST pass V1-V15 + produce parametric fuzz lengths covering k*s ± {0,1,2}
        let evo = MachineFile::evo_strix_halo_gfx1151();
        let h_sched = select_heuristic_schedule(TargetArch::Gfx1151, &evo, 128);
        let sched_art = apply_schedule_and_verify(&fused, "evo_daxpy", &h_sched, &evo).expect("heuristic schedule");
        assert!(sched_art.verify_report.passed);
        assert!(sched_art.parametric_lengths.contains(&64));
        assert!(sched_art.parametric_lengths.contains(&63));
        assert!(sched_art.parametric_lengths.contains(&65));
    }
}
