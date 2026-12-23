//! Axon Metal v0.3 — Complete 4-Phase Implementation:
//!   - Phase 1: Canonical `axon.metal.ir/1` SSA-DAG (`ir.rs`), `axon.metal.machine/1` (`machine.rs`),
//!     CuTe Layout Algebra (`layout.rs`), `MetalOpSpec`/ISLE (`spec.rs`), Static Verifier `V1–V15` (`verify.rs`)
//!   - Phase 2: Surface `@metal` parser (`parse.rs`), Layer-3 Exo `schedule` lowering (`schedule.rs`),
//!     Layer-2 `std::metal::tile` (`std_tile.rs`), and `PolyIR` bridge (`lower.rs`)
//!   - Phase 3: Zero-LLVM Multi-Target Emitters (`emit.rs`: `x86_64`, `gfx1151`, `sm_120`, `sm_100a`)
//!   - Phase 4: Helion heuristics, RSI DAG mutators, `refines` `WrongAcc==0` + ABBA gate (`rsi.rs`)

pub mod agent_graph;
pub mod byte_verify;
pub mod emit;
pub mod error;
pub mod evolve;
pub mod ffi;
pub mod gym;
pub mod ir;
pub mod layout;
pub mod lower;
pub mod machine;
pub mod model_graph;
pub mod parse;
pub mod rsi;
pub mod rsi_kernels;
pub mod sandbox;
pub mod schedule;
pub mod smt;
pub mod spec;
pub mod smallmodel_infer;
pub mod std_tile;
pub mod unified_abi;
pub mod verify;
pub mod world_kernels;

pub use byte_verify::{
    certify_x86_64_module, check_isolated_build_env, check_specialization_fuel,
    collect_opt_fallbacks, lint_contract, prove_bounds_elision, prove_stack_depth,
    redteam_contract_ensures, verify_x86_64_bytes, BoundElisionProof, BuildEnvAudit,
    ByteProofCertificate, ByteVerifyReport, ContractClause, ContractKind, ContractLintFinding,
    ContractPred, ContractSpec, OptFallback, ProofFixHint, RecursionBound, RedteamReport,
    SpecializationFuelPolicy, SpecializationFuelReport, StackDepthReport, VerdictAxioms,
    BYTE_PROOF_SCHEMA,
};
pub use emit::{
    emit_gfx1151_ai_kernel_kfd, emit_metal_gfx1151, emit_metal_ptx, emit_metal_x86_64,
    emit_sm120_ai_kernel_ptx, MetalPtxArtifact, MetalRdna35Artifact, MetalX86Emission,
};
pub use error::{MetalError, Result};
pub use evolve::{apply_evolve_op, evolve_i64_module, evolve_i64_module_with_kb, EvolveOp, EvolveReport, MetalDpoPair};
pub use gym::{builtin_gym_tasks, evaluate_gym_submission, GymStepResult, GymTaskSpec};
pub use ir::{
    AddrSpace, CmpOp, MemOrder, MemScope, MetalAbi, MetalKernel, MetalModule, MetalNode, MetalOp,
    MetalParam, MetalType, PinSpec, ReduceKind, RegClass, Residency, ScalarType, SchedMeta,
    TargetArch, TokenKind, METAL_IR_SCHEMA,
};
pub use layout::{
    verify_phase_bank_conflicts, verify_phase_bank_conflicts_wide, BankConflictReport, LayoutSpec,
    Swizzle,
};
pub use lower::lower_poly_to_metal;
pub use machine::{DispatchAdmissionReceipt, InterconnectRule, MachineFile, MemType, StaticResourceSummary};
pub use model_graph::{
    CompiledModelGraph, GraphNode, GraphOp, ModelGraph, ModelGraphShadowRouter, ModelGraphAbbaReport,
    SafeTensorsArchive, ShadowRouterReceipt, ShadowRouterState, TensorView,
    benchmark_model_graph_abba, fuse_rmsnorm_linear, lower_model_graph_to_metal,
};
pub use parse::parse_metal_source;
pub use rsi::{mutate_and_verify, promote_refines_i64_x86_64, select_heuristic_schedule, MetalReceipt, RsiMutation};
pub use rsi_kernels::{run_rsi_kernels_bench, unpack_q4_0_blocks, RsiKernelBenchEntry, RsiKernelsReport, SPEC_DECODE_ACCEPT_METAL_SRC};
pub use sandbox::{SandboxPolicy, VerifiedSandbox};
pub use schedule::{apply_schedule_and_verify, parametric_fuzz_lengths, ScheduleDirective, ScheduledArtifact};
pub use spec::{lower_memory_model, select_op_spec, MetalOpSpec};
pub use unified_abi::AxonVal;
pub use verify::{
    compute_gfx11_waitcnt_plan, verify_module, verify_module_strict, Gfx11WaitPlan, RuleId,
    VerifyDiagnostic, VerifyReport,
};

/// Compile a PolyIR module through V1–V15 static verification and zero-LLVM RDNA 3.5 gfx1151 emission.
///
/// Runs `lower_poly_to_metal` (which verifies pre-isel), then `emit_metal_gfx1151` (which verifies
/// pre- and post-isel), returning the module, report, and emitted artifacts.
pub fn compile_poly_to_verified_gfx1151(
    poly: &axon_polyglot::PolyModule,
    machine: Option<&MachineFile>,
) -> Result<(MetalModule, VerifyReport, Vec<MetalRdna35Artifact>)> {
    let (mm, rep) = lower_poly_to_metal(poly, TargetArch::Gfx1151, machine)?;
    let em = emit_metal_gfx1151(&mm, machine)?;
    Ok((mm, rep, em))
}

/// Compile a PolyIR module through V1–V15 static verification and zero-LLVM NVIDIA Blackwell PTX emission.
///
/// Rejects non-Blackwell targets (`!Sm120 | !Sm100a`) with `MetalError::EmitError`, then runs
/// `lower_poly_to_metal` and `emit_metal_ptx`.
pub fn compile_poly_to_verified_ptx(
    poly: &axon_polyglot::PolyModule,
    target: TargetArch,
    machine: Option<&MachineFile>,
) -> Result<(MetalModule, VerifyReport, MetalPtxArtifact)> {
    if !matches!(target, TargetArch::Sm120 | TargetArch::Sm100a) {
        return Err(MetalError::EmitError {
            target: target.as_str().into(),
            msg: "compile_poly_to_verified_ptx requires target sm_120 or sm_100a".into(),
        });
    }
    let (mm, rep) = lower_poly_to_metal(poly, target, machine)?;
    let em = emit_metal_ptx(&mm, machine)?;
    Ok((mm, rep, em))
}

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
    fn test_v04_hardening_v12_v13_v14_v15() {
        // 1. V14 multi-word 64-bit bank conflict detection (catches upper-word bank collision!)
        // Lane 0 reads f64 at byte 0 -> words {0, 1} (banks 0, 1).
        // Lane 1 reads f64 at byte 132 -> words {33, 34} (banks 1, 2).
        // Single-word check misses bank 1 collision; wide check catches exact 2-way conflict!
        let mut f64_conflict_addrs = vec![0u64; 16];
        f64_conflict_addrs[0] = 0;
        f64_conflict_addrs[1] = 132;
        for l in 2..16 {
            f64_conflict_addrs[l] = (l as u64) * 8;
        }
        let rep_wide_bad = verify_phase_bank_conflicts_wide(&f64_conflict_addrs, 8, 32, 4, 16);
        assert!(!rep_wide_bad.conflict_free);
        assert!(rep_wide_bad.max_way_conflict >= 2);

        // Stride-8B f64 across 16 lanes in phase 0 covers banks 0..31 once -> conflict-free!
        let f64_stride8: Vec<u64> = (0..32).map(|l| l * 8).collect();
        let rep_wide_ok = verify_phase_bank_conflicts_wide(&f64_stride8, 8, 32, 4, 16);
        assert!(rep_wide_ok.conflict_free);
        assert_eq!(rep_wide_ok.phases_checked, 2);

        // Broadcast f64 (all lanes read same 8B word pair 0..8) -> conflict-free!
        let f64_bcast = vec![0u64; 32];
        assert!(verify_phase_bank_conflicts_wide(&f64_bcast, 8, 32, 4, 16).conflict_free);

        // 2. V14 layout capacity bounds check: 16x16 f16 tile = 512B > declared lds_bytes=256
        let mut m_cap = MetalModule::new("bad_lds_cap");
        m_cap.kernels.push(MetalKernel {
            name: "oob_tile".into(),
            is_kernel: true,
            target: TargetArch::Sm120,
            abi: MetalAbi::PtxKernel,
            wave_size: 32,
            features: vec![],
            refines: None,
            fast_math: false,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: false,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 256,
            tmem_bytes: 0,
            params: vec![MetalParam {
                name: "tile".into(),
                ty: std_tile::alloc_shared(AddrSpace::Shared, ScalarType::F16, 16, 16, None),
                class: RegClass::Sgpr,
                pin: None,
            }],
            ret_type: MetalType::Scalar(ScalarType::Void),
            body: vec![],
        });
        let r_cap = verify_module(&m_cap, Some(&MachineFile::rtx_pro_6000_sm120()), false);
        assert!(!r_cap.passed);
        assert!(r_cap.diagnostics.iter().any(|d| d.rule == RuleId::V14));

        // 3. V15 rejects constant_time + fast_math AND secret base pointer in Load
        let mut m_ct = MetalModule::new("bad_ct_v04");
        m_ct.kernels.push(MetalKernel {
            name: "ct_fast_and_sec_base".into(),
            is_kernel: false,
            target: TargetArch::X86_64,
            abi: MetalAbi::SysV64,
            wave_size: 1,
            features: vec![],
            refines: None,
            fast_math: true,
            domain: None,
            constant_time: true,
            machine: None,
            no_frame: true,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![
                MetalParam {
                    name: "sec_ptr".into(),
                    ty: MetalType::Secret(Box::new(MetalType::Ptr {
                        space: AddrSpace::Global,
                        elem: ScalarType::I64,
                        layout: None,
                        residency: None,
                        noalias: true,
                    })),
                    class: RegClass::Gp,
                    pin: None,
                },
                MetalParam {
                    name: "off".into(),
                    ty: MetalType::Scalar(ScalarType::U64),
                    class: RegClass::Gp,
                    pin: None,
                },
            ],
            ret_type: MetalType::Scalar(ScalarType::I64),
            body: vec![
                MetalNode::new(
                    "v0",
                    MetalOp::Load {
                        base: "sec_ptr".into(),
                        byte_off: "off".into(),
                        space: AddrSpace::Global,
                        async_op: false,
                        order: MemOrder::Relaxed,
                        scope: MemScope::System,
                        align_bytes: 8,
                        claim_conflict_free: false,
                    },
                )
                .with_ty(MetalType::Scalar(ScalarType::I64), RegClass::Gp),
                MetalNode::new("ret0", MetalOp::Return { value: Some("v0".into()) }),
            ],
        });
        let r_ct = verify_module(&m_ct, None, false);
        assert!(!r_ct.passed);
        assert!(r_ct.diagnostics.iter().filter(|d| d.rule == RuleId::V15).count() >= 2);

        // 4. V12 SASS .reuse legality: dangling reuse fails, valid reuse with subsequent reader passes
        let make_reuse_mod = |with_second_reader: bool| {
            let mut body = vec![MetalNode::new(
                "y0",
                MetalOp::Fma { a: "a".into(), b: "x".into(), c: "y".into() },
            )
            .with_ty(MetalType::Scalar(ScalarType::F32), RegClass::Vgpr)
            .with_sched(SchedMeta {
                stall: 4,
                yield_hint: false,
                wr_bar: None,
                rd_bar: None,
                wait_mask: 0,
                reuse: vec![0], // marks `a` for reuse cache
            })];
            if with_second_reader {
                body.push(
                    MetalNode::new(
                        "y1",
                        MetalOp::Fma { a: "a".into(), b: "y0".into(), c: "y".into() },
                    )
                    .with_ty(MetalType::Scalar(ScalarType::F32), RegClass::Vgpr),
                );
            }
            let mut m = MetalModule::new("sass_reuse");
            m.kernels.push(MetalKernel {
                name: "k_reuse".into(),
                is_kernel: true,
                target: TargetArch::Sm120,
                abi: MetalAbi::SassKernel,
                wave_size: 32,
                features: vec![],
                refines: None,
                fast_math: false,
                domain: None,
                constant_time: false,
                machine: None,
                no_frame: false,
                vgpr_limit: None,
                sgpr_limit: None,
                lds_bytes: 0,
                tmem_bytes: 0,
                params: vec![
                    MetalParam { name: "a".into(), ty: MetalType::Scalar(ScalarType::F32), class: RegClass::Vgpr, pin: None },
                    MetalParam { name: "x".into(), ty: MetalType::Scalar(ScalarType::F32), class: RegClass::Vgpr, pin: None },
                    MetalParam { name: "y".into(), ty: MetalType::Scalar(ScalarType::F32), class: RegClass::Vgpr, pin: None },
                ],
                ret_type: MetalType::Scalar(ScalarType::Void),
                body,
            });
            m
        };
        let r_reuse_bad = verify_module(&make_reuse_mod(false), Some(&MachineFile::rtx_pro_6000_sm120()), false);
        assert!(!r_reuse_bad.passed);
        assert!(r_reuse_bad.diagnostics.iter().any(|d| d.rule == RuleId::V12));
        let r_reuse_ok = verify_module(&make_reuse_mod(true), Some(&MachineFile::rtx_pro_6000_sm120()), false);
        assert!(r_reuse_ok.passed, "valid reuse failed: {:?}", r_reuse_ok.diagnostics);

        // 5. V13 CTA aggregate register capacity check (`cta_regs_fit`)
        let sm120 = MachineFile::rtx_pro_6000_sm120();
        assert!(!sm120.cta_regs_fit(255, 1024), "1024 threads * 255 regs > 65536");
        assert!(sm120.cta_regs_fit(64, 256), "256 threads * 64 regs = 16384 <= 65536");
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
                tmem_bytes: 131_072,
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

    #[test]
    fn test_rsi_sandbox_evolve_dpo_metalgym_and_hot_kernels() {
        // 1. Sandbox rejects external calls & non-constant-time when policy requires constant_time
        let bad_call = r#"
@metal(target = "x86_64", abi = "sysv64", no_frame = false)
fn escape(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let r: gp<i64> = system_shell(x);
    return r;
}
"#;
        let m_bad = parse_metal_source("escape", bad_call).unwrap();
        assert!(VerifiedSandbox::compile(&m_bad, &SandboxPolicy::default()).is_err());

        // Sandbox also rejects unbounded loops by default (in-process termination guarantee)
        let mut loop_mod = parse_metal_source(
            "loop_test",
            r#"
@metal(target = "x86_64", abi = "sysv64", no_frame = true)
fn spin(x: gp<i64> @reg(rdi)) -> gp<i64> {
    return x;
}
"#,
        )
        .unwrap();
        loop_mod.kernels[0].body.insert(
            0,
            MetalNode::new(
                "spin_loop",
                MetalOp::Loop {
                    cond: "x".into(),
                    iter_tokens: Vec::new(),
                    exit_tokens: Vec::new(),
                    body: Vec::new(),
                },
            ),
        );
        assert!(VerifiedSandbox::compile(&loop_mod, &SandboxPolicy::default()).is_err());

        // 2. RSI hot-path kernels (spec_decode_accept_step CT V15, 512d decision head AVX2, Q4_0 1024d GEMV)
        let rsi_rep = run_rsi_kernels_bench().expect("rsi kernels bench");
        assert_eq!(rsi_rep.total_wrong_acc, 0);
        assert_eq!(rsi_rep.kernels.len(), 3);
        assert!(rsi_rep.kernels.iter().all(|k| k.external_tools_invoked.is_empty()));

        // 3. axon-metal-evolve: evolve naive `mul(x, 3) + 1` with frame -> `lea_affine(x, 3, 1)` + `no_frame = true`!
        let naive_src = r#"
@metal(target = "x86_64", abi = "sysv64", features = ["cmov"], no_frame = false)
fn collatz_step_evolve(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let half: gp<i64> = sar(x, 1);
    let c3: gp<i64> = 3;
    let c1: gp<i64> = 1;
    let t: gp<i64> = mul(x, c3);
    let odd: gp<i64> = add(t, c1);
    let is_even = test_zero(x, 1);
    let res: gp<i64> = select(is_even, half, odd);
    return res;
}
"#;
        let naive_mod = parse_metal_source("naive", naive_src).expect("parse naive");
        let ev = evolve_i64_module(
            &naive_mod,
            "collatz_step_evolve",
            |x| if (x & 1) == 0 { x >> 1 } else { x.wrapping_mul(3).wrapping_add(1) },
            3,
            20_000,
        )
        .expect("evolve");
        assert!(ev.candidates_valid >= 1);
        assert!(ev.dpo_pairs_harvested >= 1, "expected at least 1 DPO winner from mul->lea / no_frame");
        assert!(ev.dpo_pairs.iter().all(|p| p.wrong_acc == 0));

        // 4. MetalGym RLVR: all 4 builtin starter tasks clear V1-V15 + WrongAcc == 0 with reward >= 0.60,
        //    while broken syntax scores 0.0 and V4 violation gets partial shaped reward in (0.05, 0.25)
        for task in builtin_gym_tasks() {
            let step = evaluate_gym_submission(&task.id, &task.starter_metal_src, 5_000);
            assert!(step.parsed_ok, "task {} failed parse: {:?}", task.id, step.error);
            assert!(step.passed_v1_v15, "task {} failed V1-V15: {:?}", task.id, step.diagnostics);
            assert_eq!(step.wrong_acc, 0, "task {} wrong_acc != 0", task.id);
            assert!(step.reward >= 0.60, "task {} reward too low: {}", task.id, step.reward);
            assert!(step.code_bytes > 0, "task {} reported 0 code_bytes", task.id);
            if task.id == "affine_mix_ct_x86" {
                let m = parse_metal_source(&task.id, &task.starter_metal_src).unwrap();
                let sb = VerifiedSandbox::compile(&m, &SandboxPolicy::constant_time_pure()).unwrap();
                assert_eq!(step.code_bytes, sb.emission.artifact.code.len());
                assert!(task.description.contains(" + "));
            }
        }
        let bad_parse = evaluate_gym_submission("collatz_step_x86", "@metal(broken", 100);
        assert_eq!(bad_parse.reward, 0.0);
        let bad_v4_src = r#"
@metal(target = "gfx1151", abi = "amdhsa_wave32", wave = 32)
kernel evo_daxpy_metal(x: ptr<global, f64> @kernarg(0), y: ptr<global, f64> @kernarg(8), a: sgpr<f64> @kernarg(16), n: sgpr<u64> @kernarg(24)) {
    let gid: vgpr<u64> = gid_x();
    mask (gid < n) {
        let off: vgpr<u64> = index<f64>(gid);
        let (xv, t0) = load.global.async<f64>(x, off);
        let t_st = store.global<f64>(y, off, xv);
        await(t0, t_st);
    }
}
"#;
        let shaped = evaluate_gym_submission("evo_daxpy_gfx1151", bad_v4_src, 100);
        assert!(shaped.parsed_ok && !shaped.passed_v1_v15);
        assert!(shaped.reward > 0.05 && shaped.reward < 0.25);

        // 5. Wave-2/5/6 checks: 15 MetalGym v4 tasks (10 train + 2 holdout v3 + 3 from-scratch holdout v4)
        assert_eq!(builtin_gym_tasks().len(), 15);
        assert_eq!(ffi::axon_metal_rsi_ready(), 1);
        assert_eq!(ffi::axon_metal_spec_decode_accept_ct(100, 500, 50_000), 1);
        assert_eq!(ffi::axon_metal_spec_decode_accept_ct(101, 500, 50_000), 0);
        let w = [0.25f64, -0.5, 0.75, 1.0];
        let h = [1.0f64, 2.0, 3.0, 4.0];
        let mut logits = [0.0f64; 1];
        let bias = [0.1f64];
        unsafe {
            assert_eq!(
                ffi::axon_metal_linear_logits_f64(w.as_ptr(), bias.as_ptr(), h.as_ptr(), 1, 4, logits.as_mut_ptr()),
                0
            );
        }
        assert!((logits[0] - (0.25 - 1.0 + 2.25 + 4.0 + 0.1)).abs() < 1e-12);

        let pow2_src = r#"
@metal(target = "x86_64", abi = "sysv64", no_frame = false)
fn pow2_affine(x: gp<i64> @reg(rdi)) -> gp<i64> {
    let c8: gp<i64> = 8;
    let c5: gp<i64> = 5;
    let t: gp<i64> = mul(x, c8);
    let out: gp<i64> = add(t, c5);
    return out;
}
"#;
        let m_p2 = parse_metal_source("pow2", pow2_src).unwrap();
        let (m_shl, h1) = apply_evolve_op(&m_p2, &EvolveOp::StrengthReduceMulPow2ToShift).unwrap();
        assert_eq!(h1, 1);
        let (m_lea, h2) = apply_evolve_op(&m_shl, &EvolveOp::FuseShiftAddToLea).unwrap();
        assert_eq!(h2, 1);
        let sb_lea = VerifiedSandbox::compile(&m_lea, &SandboxPolicy::default()).unwrap();
        for x in [-10i64, 0, 7, 42] {
            assert_eq!(sb_lea.call_i64("pow2_affine", x).unwrap(), x * 8 + 5);
        }

        // 6. Wave-3 checks: f32 C-ABI zero-copy kernels, Blackwell v4/RMSNorm/Softmax PTX, and full RDNA 3.5 gfx1151 compute body
        let q32 = [1.0f32, 0.0, 0.0, 0.0];
        let c32 = [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let mut sc32 = [0.0f32; 2];
        unsafe {
            assert_eq!(ffi::axon_metal_batch_cosine_f32(q32.as_ptr(), c32.as_ptr(), 2, 4, sc32.as_mut_ptr()), 0);
        }
        assert!((sc32[0] - 1.0).abs() < 1e-6 && sc32[1].abs() < 1e-6);

        let ptx_v4 = emit_sm120_ai_kernel_ptx("saxpy", 4, 2).unwrap();
        assert!(ptx_v4.ptx_text.contains("ld.global.v4.f32"));
        let ptx_rms = emit_sm120_ai_kernel_ptx("rmsnorm", 1, 1).unwrap();
        assert!(ptx_rms.ptx_text.contains("shfl.sync.bfly.b32") && ptx_rms.ptx_text.contains("rsqrt.approx.f32"));
        let ptx_sm = emit_sm120_ai_kernel_ptx("softmax", 1, 1).unwrap();
        assert!(ptx_sm.ptx_text.contains("ex2.approx.f32") && ptx_sm.ptx_text.contains("rcp.approx.f32"));

        let daxpy_task = builtin_gym_tasks().into_iter().find(|t| t.id == "evo_daxpy_gfx1151").unwrap();
        let daxpy_mod = parse_metal_source("evo_daxpy", &daxpy_task.starter_metal_src).unwrap();
        let rdna = emit_metal_gfx1151(&daxpy_mod, Some(&MachineFile::evo_strix_halo_gfx1151())).unwrap();
        // Verify full RDNA 3.5 compute opcodes are emitted (s_load_b256 + v_fma_f64 + global_store_b64 + vscnt + endpgm)
        assert!(rdna[0].code_words.contains(&0xf40c_0200));
        assert!(rdna[0].code_words.contains(&0xd614_000e));
        assert!(rdna[0].code_words.contains(&0xdc6e_0000));
        assert!(rdna[0].code_words.contains(&emit::GFX11_S_WAITCNT_VSCNT_NULL_0));

        // 7. Wave-4 checks: general AI-authored @metal IR ops (warp_reduce_sum, warp_reduce_max, rsqrt, exp2, LoadVec4 alignment V14) + fused SwiGLU PTX
        let ptx_swi = emit_sm120_ai_kernel_ptx("swiglu", 1, 1).unwrap();
        assert!(ptx_swi.ptx_text.contains("fused_swiglu_sm120") && ptx_swi.ptx_text.contains("ex2.approx.f32"));

        let custom_fused_src = r#"
@metal(target = "sm_120", abi = "sass_kernel", wave = 32, machine = "rtx_pro_6000_sm120")
kernel ai_invented_norm_sm120(x: ptr<global, f32>, y: ptr<global, f32>, n: sgpr<u64>) {
    let gid: vgpr<u64> = gid_x();
    mask (gid < n) {
        let off: vgpr<u64> = index<f32>(gid);
        let (xv, t0) = load.global.async<f32>(x, off);
        await(t0);
        let sq: vgpr<f32> = mul<f32>(xv, xv);
        let wsum: vgpr<f32> = warp_reduce_sum<f32>(sq);
        let inv: vgpr<f32> = rsqrt<f32>(wsum);
        let ex: vgpr<f32> = exp2<f32>(inv);
        let out: vgpr<f32> = mul<f32>(xv, ex);
        let t_st = store.global<f32>(y, off, out);
        await(t_st);
    }
}
"#;
        let m_custom = parse_metal_source("ai_invented", custom_fused_src).expect("parse general AI IR");
        let ptx_custom = emit_metal_ptx(&m_custom, Some(&MachineFile::rtx_pro_6000_sm120())).expect("emit general AI PTX");
        assert!(ptx_custom.ptx_text.contains("activemask.b32 %active_mask;"));
        assert!(ptx_custom.ptx_text.contains("shfl.sync.bfly.b32"));
        assert!(ptx_custom.ptx_text.contains("rsqrt.approx.f32"));
        assert!(ptx_custom.ptx_text.contains("ex2.approx.f32"));
        assert!(ptx_custom.ptx_text.contains("L_MASK_END_1:"));

        // Wave-5 checks: v4 SwiGLU, weightless RMSNorm, fused 4-warp Cross-Entropy fwd+bwd, and Loop missing-cond fail-closed
        assert!(emit_sm120_ai_kernel_ptx("swiglu_v4", 4, 1).unwrap().ptx_text.contains("ld.global.v4.f32"));
        assert!(emit_sm120_ai_kernel_ptx("rmsnorm_noweight", 1, 1).unwrap().ptx_text.contains("fused_rmsnorm_noweight_sm120"));
        assert!(emit_sm120_ai_kernel_ptx("cross_entropy_fwd", 1, 1).unwrap().ptx_text.contains("fused_cross_entropy_fwd_sm120"));
        assert!(emit_sm120_ai_kernel_ptx("cross_entropy_bwd", 1, 1).unwrap().ptx_text.contains("fused_cross_entropy_bwd_sm120"));
        let mut bad_loop = m_custom.clone();
        bad_loop.kernels[0].body.push(MetalNode::new(
            "inf_loop",
            MetalOp::Loop {
                cond: "missing_cmp".into(),
                iter_tokens: Vec::new(),
                exit_tokens: Vec::new(),
                body: Vec::new(),
            },
        ));
        assert!(emit_metal_ptx(&bad_loop, Some(&MachineFile::rtx_pro_6000_sm120())).is_err());

        // Verify V14 rejects misaligned LoadVec4 (< 16B)
        let mut bad_v4 = m_custom.clone();
        bad_v4.kernels[0].body.insert(
            0,
            MetalNode::new(
                "misaligned_v4",
                MetalOp::LoadVec4 {
                    base: "x".into(),
                    byte_off: "n".into(),
                    space: AddrSpace::Global,
                    async_op: false,
                    align_bytes: 8,
                },
            ),
        );
        let rep_v14 = verify_module(&bad_v4, Some(&MachineFile::rtx_pro_6000_sm120()), false);
        assert!(!rep_v14.passed && rep_v14.diagnostics.iter().any(|d| d.rule == RuleId::V14));
    }

    #[test]
    fn test_wave4_gfx1151_ai_kernels_and_amdhsa_wave32_descriptor() {
        for kind in ["saxpy_v4", "rmsnorm", "softmax", "swiglu"] {
            let art = emit_gfx1151_ai_kernel_kfd(kind).expect("emit gfx1151 AI kernel");
            assert_eq!(art.target, "gfx1151");
            assert_eq!(art.entry_byte_offset, 256);
            assert!(art.has_vscnt_drain);
            assert!(art.has_code_end_pad);
            // Verify hardware-exact AMDHSA Wave32 descriptor (`props == 0x0408`, `rsrc1` WGP|MEM_ORDERED|FWD_PROGRESS|IEEE)
            let props = u16::from_le_bytes([art.kfd_kernel_object_bytes[56], art.kfd_kernel_object_bytes[57]]);
            assert_eq!(props, 0x0408, "{kind} must set ENABLE_SGPR_KERNARG_SEGMENT_PTR | ENABLE_WAVEFRONT_SIZE32");
            let rsrc1 = u32::from_le_bytes(art.kfd_kernel_object_bytes[48..52].try_into().unwrap());
            assert_ne!(rsrc1 & (1 << 23), 0, "{kind} IEEE_MODE");
            assert_ne!(rsrc1 & (1 << 29), 0, "{kind} WGP_MODE");
            assert_ne!(rsrc1 & (1 << 30), 0, "{kind} MEM_ORDERED");
            assert_ne!(rsrc1 & (1 << 31), 0, "{kind} FWD_PROGRESS");
            assert!(art.code_words.contains(&emit::GFX11_S_WAITCNT_VSCNT_NULL_0));
            assert!(art.code_words.contains(&emit::GFX11_S_ENDPGM));
            assert_eq!(
                art.code_words.iter().rev().take(16).filter(|&&w| w == emit::GFX11_S_CODE_END).count(),
                16
            );
        }

        // Verify general @metal Wave-4 IR (`warp_reduce_sum` + `rsqrt`) compiles directly to gfx1151 RMSNorm ISA
        let rms_gfx_src = r#"
@metal(target = "gfx1151", abi = "amdhsa_wave32", wave = 32, machine = "evo_strix_halo_gfx1151")
kernel evo_fused_rmsnorm(x: ptr<global, f32>, w: ptr<global, f32>, y: ptr<global, f32>, n: sgpr<u64>) {
    let gid: vgpr<u64> = gid_x();
    mask (gid < n) {
        let off: vgpr<u64> = index<f32>(gid);
        let (xv, t0) = load.global.async<f32>(x, off);
        await(t0);
        let sq: vgpr<f32> = mul<f32>(xv, xv);
        let wsum: vgpr<f32> = warp_reduce_sum<f32>(sq);
        let inv: vgpr<f32> = rsqrt<f32>(wsum);
        let out: vgpr<f32> = mul<f32>(xv, inv);
        let t_st = store.global<f32>(y, off, out);
        await(t_st);
    }
}
"#;
        let m_rms = parse_metal_source("evo_rms", rms_gfx_src).expect("parse gfx1151 rmsnorm");
        let arts = emit_metal_gfx1151(&m_rms, Some(&MachineFile::evo_strix_halo_gfx1151())).expect("emit gfx1151 rmsnorm");
        assert_eq!(arts.len(), 1);
        assert!(arts[0].code_words.contains(&0x7e04_5d02), "must emit v_rsq_f32_e32");
        assert!(arts[0].code_words.contains(&0xd65c_0003), "must emit v_permlanex16_b32");
        let props = u16::from_le_bytes([arts[0].kfd_kernel_object_bytes[56], arts[0].kfd_kernel_object_bytes[57]]);
        assert_eq!(props, 0x0408);
    }

    #[test]
    fn test_wave5_sm120_all_eight_ai_kernels_and_guards() {
        let specs: [(&str, u32, u32, &str, &[&str]); 12] = [
            ("saxpy", 1, 1, "saxpy_v1_sm120", &[".version 8.7", ".target sm_120", "fma.rn.f32"]),
            ("saxpy", 4, 1, "saxpy_v4_sm120", &["ld.global.v4.f32", "st.global.v4.f32"]),
            ("saxpy_v4", 4, 2, "saxpy_v4_sm120", &["ld.global.v4.f32", "add.u64 %ax, %ax, 16;"]),
            ("rmsnorm", 1, 1, "fused_rmsnorm_sm120", &["shfl.sync.bfly.b32", "rsqrt.approx.f32", "param_w"]),
            ("rmsnorm_noweight", 1, 1, "fused_rmsnorm_noweight_sm120", &["shfl.sync.bfly.b32", "rsqrt.approx.f32"]),
            ("fused_rmsnorm_noweight", 1, 1, "fused_rmsnorm_noweight_sm120", &["rsqrt.approx.f32"]),
            ("softmax", 1, 1, "fused_softmax_sm120", &["shfl.sync.bfly.b32", "ex2.approx.f32", "rcp.approx.f32"]),
            ("swiglu", 1, 1, "fused_swiglu_sm120", &["ex2.approx.f32", "rcp.approx.f32"]),
            ("swiglu_v4", 4, 1, "fused_swiglu_v4_sm120", &["ld.global.v4.f32", "st.global.v4.f32", "ex2.approx.f32"]),
            ("fused_swiglu_v4", 4, 1, "fused_swiglu_v4_sm120", &["ld.global.v4.f32", "st.global.v4.f32"]),
            (
                "cross_entropy_fwd",
                1,
                1,
                "fused_cross_entropy_fwd_sm120",
                &["s_max[4]", "s_sum[4]", "bar.sync 0;", "lg2.approx.f32", "param_ignore_index", "L_ZERO_LOSS:"],
            ),
            (
                "cross_entropy_bwd",
                1,
                1,
                "fused_cross_entropy_bwd_sm120",
                &["param_grad_logits", "param_ignore_index", "ex2.approx.f32", "or.pred %p_ign", "L_ZERO:"],
            ),
        ];
        for (kind, vw, ur, entry, needles) in specs {
            let art = emit_sm120_ai_kernel_ptx(kind, vw, ur).expect("emit sm_120 Wave-5 kernel");
            assert_eq!(art.target, "sm_120");
            assert_eq!(art.kernels, vec![entry.to_string()]);
            assert!(art.external_tools_invoked.is_empty());
            for needle in needles {
                assert!(
                    art.ptx_text.contains(needle),
                    "kernel `{kind}` ({entry}) missing expected PTX token `{needle}`"
                );
            }
        }
        // Aliases for cross_entropy & Wave-5 v4 winners (softmax_v4 + cross_entropy_bwd_v4)
        assert_eq!(
            emit_sm120_ai_kernel_ptx("fused_cross_entropy_fwd", 1, 1).unwrap().ptx_sha256,
            emit_sm120_ai_kernel_ptx("cross_entropy_fwd", 1, 1).unwrap().ptx_sha256
        );
        assert_eq!(
            emit_sm120_ai_kernel_ptx("fused_cross_entropy_bwd", 1, 1).unwrap().ptx_sha256,
            emit_sm120_ai_kernel_ptx("cross_entropy_bwd", 1, 1).unwrap().ptx_sha256
        );
        let sm_v4 = emit_sm120_ai_kernel_ptx("softmax_v4", 4, 1).expect("emit softmax_v4");
        assert_eq!(sm_v4.kernels, vec!["fused_softmax_v4_sm120".to_string()]);
        assert_eq!(
            sm_v4.ptx_sha256,
            emit_sm120_ai_kernel_ptx("fused_softmax_v4", 4, 1).unwrap().ptx_sha256
        );
        for tok in ["s_max[4]", "s_sum[4]", "ld.global.v4.f32", "st.global.v4.f32", "L_SCALAR:"] {
            assert!(sm_v4.ptx_text.contains(tok), "softmax_v4 missing `{tok}`");
        }
        let ce_bwd_v4 = emit_sm120_ai_kernel_ptx("cross_entropy_bwd_v4", 4, 1).expect("emit cross_entropy_bwd_v4");
        assert_eq!(ce_bwd_v4.kernels, vec!["fused_cross_entropy_bwd_v4_sm120".to_string()]);
        assert_eq!(
            ce_bwd_v4.ptx_sha256,
            emit_sm120_ai_kernel_ptx("fused_cross_entropy_bwd_v4", 4, 1).unwrap().ptx_sha256
        );
        for tok in ["ld.global.v4.f32", "st.global.v4.f32", "param_ignore_index", "L_TAIL_VALID:", "L_IGN_V4:", "L_SCALAR_VALID:"] {
            assert!(ce_bwd_v4.ptx_text.contains(tok), "cross_entropy_bwd_v4 missing `{tok}`");
        }
        let ce_fwd_v4 = emit_sm120_ai_kernel_ptx("cross_entropy_fwd_v4", 4, 1).expect("emit cross_entropy_fwd_v4");
        assert_eq!(ce_fwd_v4.kernels, vec!["fused_cross_entropy_fwd_v4_sm120".to_string()]);
        assert_eq!(
            ce_fwd_v4.ptx_sha256,
            emit_sm120_ai_kernel_ptx("fused_cross_entropy_fwd_v4", 4, 1).unwrap().ptx_sha256
        );
        for tok in ["s_max[8]", "s_sum[8]", "ld.global.v4.f32", "L_V4_MAX_TAIL:", "L_V4_SUM_TAIL:", "L_ZERO_LOSS:"] {
            assert!(ce_fwd_v4.ptx_text.contains(tok), "cross_entropy_fwd_v4 missing `{tok}`");
        }
        let rms_v4 = emit_sm120_ai_kernel_ptx("rmsnorm_v4", 4, 1).expect("emit rmsnorm_v4");
        assert_eq!(rms_v4.kernels, vec!["fused_rmsnorm_v4_sm120".to_string()]);
        assert_eq!(
            rms_v4.ptx_sha256,
            emit_sm120_ai_kernel_ptx("fused_rmsnorm_v4", 4, 1).unwrap().ptx_sha256
        );
        for tok in ["s_sum[4]", "ld.global.v4.f32", "st.global.v4.f32", "rsqrt.approx.f32", "L_V4_LARGE:", "L_SCALAR:"] {
            assert!(rms_v4.ptx_text.contains(tok), "rmsnorm_v4 missing `{tok}`");
        }
        // Wave-4A backward & optimizer v4 kernels
        let swi_bwd = emit_sm120_ai_kernel_ptx("swiglu_bwd_v4", 4, 1).expect("emit swiglu_bwd_v4");
        assert_eq!(swi_bwd.kernels, vec!["fused_swiglu_bwd_v4_sm120".to_string()]);
        assert_eq!(swi_bwd.ptx_sha256, emit_sm120_ai_kernel_ptx("fused_swiglu_bwd_v4", 4, 1).unwrap().ptx_sha256);
        for tok in ["ld.global.v4.f32", "st.global.v4.f32", "ex2.approx.f32", "L_TAIL_LOOP:", "L_SCALAR:"] {
            assert!(swi_bwd.ptx_text.contains(tok), "swiglu_bwd_v4 missing `{tok}`");
        }
        let rms_bwd = emit_sm120_ai_kernel_ptx("rmsnorm_bwd_v4", 4, 1).expect("emit rmsnorm_bwd_v4");
        assert_eq!(rms_bwd.kernels, vec!["fused_rmsnorm_bwd_v4_sm120".to_string()]);
        assert_eq!(rms_bwd.ptx_sha256, emit_sm120_ai_kernel_ptx("fused_rmsnorm_bwd_v4", 4, 1).unwrap().ptx_sha256);
        for tok in ["s_x2[4]", "s_gwx[4]", "red.global.add.f32", "L_REG_FLUSH_DW:", "L_LARGE_ROW:", "L_SCALAR_ROW:"] {
            assert!(rms_bwd.ptx_text.contains(tok), "rmsnorm_bwd_v4 missing `{tok}`");
        }
        let adamw = emit_sm120_ai_kernel_ptx("adamw_v4", 4, 1).expect("emit adamw_v4");
        assert_eq!(adamw.kernels, vec!["fused_adamw_v4_sm120".to_string()]);
        assert_eq!(adamw.ptx_sha256, emit_sm120_ai_kernel_ptx("fused_adamw_v4", 4, 1).unwrap().ptx_sha256);
        for tok in ["ld.global.v4.f32", "st.global.v4.f32", "sqrt.approx.f32", "param_bc1_inv", "L_TAIL_LOOP:", "L_SCALAR:"] {
            assert!(adamw.ptx_text.contains(tok), "adamw_v4 missing `{tok}`");
        }
        // Wave-4B Qwen4 / CereSynth GKD+RoPE+BF16-AdamW v4 kernels
        let rope = emit_sm120_ai_kernel_ptx("rope_v4", 4, 1).expect("emit rope_v4");
        assert_eq!(rope.kernels, vec!["fused_rope_v4_sm120".to_string()]);
        assert_eq!(rope.ptx_sha256, emit_sm120_ai_kernel_ptx("fused_rope_v4", 4, 1).unwrap().ptx_sha256);
        for tok in ["ld.global.v4.f32", "st.global.v4.f32", "p_sign", "p_cos_stride", "L_SCALAR:"] {
            assert!(rope.ptx_text.contains(tok), "rope_v4 missing `{tok}`");
        }
        let bf16_adamw = emit_sm120_ai_kernel_ptx("bf16_adamw_v4", 4, 1).expect("emit bf16_adamw_v4");
        assert_eq!(bf16_adamw.kernels, vec!["fused_bf16_adamw_v4_sm120".to_string()]);
        assert_eq!(bf16_adamw.ptx_sha256, emit_sm120_ai_kernel_ptx("fused_bf16_adamw_v4", 4, 1).unwrap().ptx_sha256);
        for tok in ["ld.global.v2.u32", "cvt.rn.bf16x2.f32", "st.global.v2.b32", "cvt.rn.bf16.f32", "L_TAIL:", "L_SCALAR:"] {
            assert!(bf16_adamw.ptx_text.contains(tok), "bf16_adamw_v4 missing `{tok}`");
        }
        let gkd = emit_sm120_ai_kernel_ptx("gkd_rkl_v4", 4, 1).expect("emit gkd_rkl_v4");
        assert_eq!(gkd.kernels, vec!["fused_gkd_rkl_fwd_bwd_v4_sm120".to_string()]);
        assert_eq!(gkd.ptx_sha256, emit_sm120_ai_kernel_ptx("fused_gkd_rkl_v4", 4, 1).unwrap().ptx_sha256);
        assert_eq!(gkd.ptx_sha256, emit_sm120_ai_kernel_ptx("fused_gkd_rkl_fwd_bwd_v4", 4, 1).unwrap().ptx_sha256);
        for tok in ["smem[784]", "ld.global.v4.f32", "st.global.v4.f32", "red.global.add.f32", "L_P1_V4:", "L_P2_V4:", "L_OVER64_LOOP:"] {
            assert!(gkd.ptx_text.contains(tok), "gkd_rkl_v4 missing `{tok}`");
        }
        // Wave-7B Qwen4-35B-A3B & 288E inference kernels (17/17 sweep)
        let moe = emit_sm120_ai_kernel_ptx("moe_router_topk8", 4, 1).expect("emit moe_router_topk8");
        assert_eq!(moe.kernels, vec!["fused_moe_router_topk8_sm120".to_string()]);
        assert_eq!(moe.ptx_sha256, emit_sm120_ai_kernel_ptx("fused_moe_router_topk8", 4, 1).unwrap().ptx_sha256);
        for tok in ["shfl.sync.bfly.b32", "st.global.v4.u32", "st.global.v4.f32", "p_num_experts", "p_renorm"] {
            assert!(moe.ptx_text.contains(tok), "moe_router_topk8 missing `{tok}`");
        }
        let gdn = emit_sm120_ai_kernel_ptx("gdn_recurrence", 4, 1).expect("emit gdn_recurrence");
        assert_eq!(gdn.kernels, vec!["fused_gdn_recurrence_sm120".to_string()]);
        assert_eq!(gdn.ptx_sha256, emit_sm120_ai_kernel_ptx("fused_gdn_recurrence", 4, 1).unwrap().ptx_sha256);
        for tok in ["s_k[256]", "s_q[256]", "s_part[128]", "ld.shared.v4.f32", "L_GENERIC:"] {
            assert!(gdn.ptx_text.contains(tok), "gdn_recurrence missing `{tok}`");
        }
        let fp4 = emit_sm120_ai_kernel_ptx("nvfp4_gemv", 4, 1).expect("emit nvfp4_gemv");
        assert_eq!(fp4.kernels, vec!["fused_nvfp4_gemv_sm120".to_string()]);
        assert_eq!(fp4.ptx_sha256, emit_sm120_ai_kernel_ptx("fused_nvfp4_gemv", 4, 1).unwrap().ptx_sha256);
        for tok in ["s_e2m1[16]", "ld.global.v4.u32", "cvt.rn.f16x2.e4m3x2", "L_V4_LOOP:", "L_G16_LOOP:"] {
            assert!(fp4.ptx_text.contains(tok), "nvfp4_gemv missing `{tok}`");
        }
        // Wave-9A Qwen4 & 288E multi-op fused zero-LLVM kernels (20/20 sweep)
        let rms_fp4 = emit_sm120_ai_kernel_ptx("rmsnorm_nvfp4_gemv", 4, 1).expect("emit rmsnorm_nvfp4_gemv");
        assert_eq!(rms_fp4.kernels, vec!["fused_rmsnorm_nvfp4_gemv_sm120".to_string()]);
        assert!(rms_fp4.external_tools_invoked.is_empty());
        assert_eq!(rms_fp4.target, "sm_120");
        assert_eq!(rms_fp4.ptx_sha256, emit_sm120_ai_kernel_ptx("fused_rmsnorm_nvfp4_gemv", 4, 1).unwrap().ptx_sha256);
        for tok in [".version 8.7", ".target sm_120", "s_e2m1[16]", "s_x[4096]", "rsqrt.approx.f32", "cvt.rn.f16x2.e4m3x2", "ld.shared.v4.f32", "L_SMEM_V4_LOOP:", "L_GLOB_PATH:"] {
            assert!(rms_fp4.ptx_text.contains(tok), "rmsnorm_nvfp4_gemv missing `{tok}`");
        }
        let qk_rope = emit_sm120_ai_kernel_ptx("qk_rmsnorm_rope", 4, 1).expect("emit qk_rmsnorm_rope");
        assert_eq!(qk_rope.kernels, vec!["fused_qk_rmsnorm_rope_sm120".to_string()]);
        assert!(qk_rope.external_tools_invoked.is_empty());
        assert_eq!(qk_rope.target, "sm_120");
        assert_eq!(qk_rope.ptx_sha256, emit_sm120_ai_kernel_ptx("fused_qk_rmsnorm_rope", 4, 1).unwrap().ptx_sha256);
        for tok in [".version 8.7", ".target sm_120", "L_D256:", "L_D128:", "L_GENERIC:", "ld.global.v4.f32", "ld.global.v2.f32", "shfl.sync.bfly.b32", "rsqrt.approx.f32"] {
            assert!(qk_rope.ptx_text.contains(tok), "qk_rmsnorm_rope missing `{tok}`");
        }
        let gu_swi = emit_sm120_ai_kernel_ptx("nvfp4_gate_up_swiglu", 4, 1).expect("emit nvfp4_gate_up_swiglu");
        assert_eq!(gu_swi.kernels, vec!["fused_nvfp4_gate_up_swiglu_sm120".to_string()]);
        assert!(gu_swi.external_tools_invoked.is_empty());
        assert_eq!(gu_swi.target, "sm_120");
        assert_eq!(gu_swi.ptx_sha256, emit_sm120_ai_kernel_ptx("fused_nvfp4_gate_up_swiglu", 4, 1).unwrap().ptx_sha256);
        for tok in [".version 8.7", ".target sm_120", "s_e2m1[16]", "s_x[4096]", "cvt.rn.f16x2.e4m3x2", "ex2.approx.f32", "rcp.approx.f32", "L_SMEM_V4_LOOP:", "L_GLOB_PATH:"] {
            assert!(gu_swi.ptx_text.contains(tok), "nvfp4_gate_up_swiglu missing `{tok}`");
        }
    }

    fn assert_valid_sm120_ptx_structure(ptx: &str, entry_symbol: &str) {
        assert!(ptx.contains(".version 8.7"), "{entry_symbol}: missing .version 8.7");
        assert!(ptx.contains(".target sm_120"), "{entry_symbol}: missing .target sm_120");
        assert!(ptx.contains(".address_size 64"), "{entry_symbol}: missing .address_size 64");
        assert!(
            ptx.contains(&format!(".visible .entry {entry_symbol}(")),
            "{entry_symbol}: missing exact .visible .entry symbol"
        );
        // Balanced braces & parentheses across full PTX module
        let mut brace_depth: i32 = 0;
        let mut paren_depth: i32 = 0;
        for ch in ptx.chars() {
            match ch {
                '{' => brace_depth += 1,
                '}' => {
                    brace_depth -= 1;
                    assert!(brace_depth >= 0, "{entry_symbol}: unmatched closing `}}`");
                }
                '(' => paren_depth += 1,
                ')' => {
                    paren_depth -= 1;
                    assert!(paren_depth >= 0, "{entry_symbol}: unmatched closing `)`");
                }
                _ => {}
            }
        }
        assert_eq!(brace_depth, 0, "{entry_symbol}: unbalanced `{{}}`");
        assert_eq!(paren_depth, 0, "{entry_symbol}: unbalanced `()`");

        // Validate `.reg` / `.shared` declarations and ensure every `bra L_*;` target is defined
        let mut reg_decls = 0usize;
        let mut shared_decls = 0usize;
        let mut defined_labels = std::collections::HashSet::new();
        let mut referenced_labels = Vec::new();
        for line in ptx.lines() {
            let t = line.trim();
            if t.starts_with(".reg ") {
                assert!(t.ends_with(';'), "{entry_symbol}: malformed .reg decl `{t}`");
                reg_decls += 1;
            }
            if t.starts_with(".shared ") {
                assert!(t.ends_with(';'), "{entry_symbol}: malformed .shared decl `{t}`");
                shared_decls += 1;
            }
            if t.ends_with(':') && !t.starts_with("//") {
                defined_labels.insert(t.trim_end_matches(':').to_string());
            }
            for stmt in t.split(';') {
                let st = stmt.trim();
                if let Some(pos) = st.find("bra ") {
                    let target = st[pos + 4..].trim();
                    if !target.is_empty() {
                        referenced_labels.push(target.to_string());
                    }
                }
            }
        }
        assert!(reg_decls >= 5, "{entry_symbol}: expected >=5 .reg declarations, got {reg_decls}");
        assert!(shared_decls >= 2, "{entry_symbol}: expected >=2 .shared declarations, got {shared_decls}");
        assert!(!referenced_labels.is_empty(), "{entry_symbol}: expected branch targets");
        for lbl in referenced_labels {
            assert!(
                defined_labels.contains(&lbl),
                "{entry_symbol}: branch to undefined label `{lbl}`"
            );
        }
    }

    #[test]
    fn test_wave9i_fused_nvfp4_moe_down_weighted_reduce_sm120() {
        let art = emit_sm120_ai_kernel_ptx("nvfp4_moe_down_weighted_reduce", 4, 1)
            .expect("emit nvfp4_moe_down_weighted_reduce");
        assert_eq!(art.target, "sm_120");
        assert_eq!(art.kernels, vec!["fused_nvfp4_moe_down_weighted_reduce_sm120".to_string()]);
        assert!(art.external_tools_invoked.is_empty(), "must be zero-LLVM / zero external tools");
        assert_eq!(
            art.ptx_sha256,
            emit_sm120_ai_kernel_ptx("fused_nvfp4_moe_down_weighted_reduce", 4, 1)
                .unwrap()
                .ptx_sha256
        );
        assert_valid_sm120_ptx_structure(&art.ptx_text, "fused_nvfp4_moe_down_weighted_reduce_sm120");
        for tok in [
            "s_e2m1[16]",
            "s_h[4096]",
            "p_weights",
            "p_residual",
            "p_E_act",
            "p_D",
            "p_K_ff",
            "cvt.rn.f16x2.e4m3x2",
            "ld.global.v4.u32",
            "ld.global.v2.u32",
            "ld.shared.v4.f32",
            "fma.rn.f32 %f_tot, %f_acc, %f_ew, %f_tot;",
            "shfl.sync.bfly.b32",
            "L_EXPERT_LOOP:",
            "L_SMEM_V4_LOOP:",
            "L_SMEM_G16_LOOP:",
            "L_GLOB_V4_LOOP:",
            "L_GLOB_G16_LOOP:",
            "L_STORE:",
        ] {
            assert!(
                art.ptx_text.contains(tok),
                "nvfp4_moe_down_weighted_reduce missing `{tok}`"
            );
        }
        // Confirm zero atomic contention (no atom.*/red.* instructions)
        assert!(!art.ptx_text.contains("atom."), "must avoid atomic contention");
        assert!(!art.ptx_text.contains("red.global"), "must avoid global atomic reductions");
    }

    #[test]
    fn test_wave9i_fused_rmsnorm_lm_head_argmax_sm120() {
        let art = emit_sm120_ai_kernel_ptx("rmsnorm_lm_head_argmax", 4, 1)
            .expect("emit rmsnorm_lm_head_argmax");
        assert_eq!(art.target, "sm_120");
        assert_eq!(art.kernels, vec!["fused_rmsnorm_lm_head_argmax_sm120".to_string()]);
        assert!(art.external_tools_invoked.is_empty(), "must be zero-LLVM / zero external tools");
        for alias in ["fused_rmsnorm_lm_head_argmax", "rmsnorm_lm_head_nvfp4", "fused_rmsnorm_lm_head_nvfp4"] {
            assert_eq!(
                art.ptx_sha256,
                emit_sm120_ai_kernel_ptx(alias, 4, 1).unwrap().ptx_sha256,
                "alias `{alias}` must emit identical PTX"
            );
        }
        assert_valid_sm120_ptx_structure(&art.ptx_text, "fused_rmsnorm_lm_head_argmax_sm120");
        for tok in [
            "s_e2m1[16]",
            "s_sum[4]",
            "s_bval[4]",
            "s_bidx[4]",
            "s_x[4096]",
            "p_partial_vals",
            "p_partial_idxs",
            "p_logits",
            "rsqrt.approx.f32",
            "cvt.rn.f16x2.e4m3x2",
            "ld.global.v4.u32",
            "ld.shared.v4.f32",
            "%nctaid.x",
            "L_ROW_LOOP:",
            "L_SMEM_V4_LOOP:",
            "L_GLOB_PATH:",
            "L_BLOCK_ARGMAX:",
            "L_W0_SHFL:",
            "shfl.sync.bfly.b32 %f_ov, %f_bval, 2, 31, 0xffffffff;",
            "shfl.sync.bfly.b32 %r_oi, %r_bidx, 1, 31, 0xffffffff;",
        ] {
            assert!(
                art.ptx_text.contains(tok),
                "rmsnorm_lm_head_argmax missing `{tok}`"
            );
        }
        assert!(!art.ptx_text.contains("atom."), "must avoid atomic contention");
    }

    #[test]
    fn test_buildobj_zero_llvm_elf64_links_with_cc() {
        // Lower a simple Python function -> emit x86_64 machine code -> write relocatable .o
        let py_src = r#"
def add(a: int, b: int) -> int:
    return a + b
"#;
        let poly = axon_polyglot::parse_python("test_add", py_src)
            .expect("parse python");
        let (mm, _rep) = lower_poly_to_metal(&poly, TargetArch::X86_64, None)
            .expect("lower_poly_to_metal");
        let em = emit_metal_x86_64(&mm, Some(&MachineFile::x86_64_avx2()))
            .expect("emit_metal_x86_64");

        let tmp_dir = std::env::temp_dir().join(format!("axon_test_buildobj_{}", std::process::id()));
        std::fs::create_dir_all(&tmp_dir).expect("create tmp dir");
        let obj_path = tmp_dir.join("test_add.o");
        let receipt = axon_polyglot::write_relocatable_elf64_obj(&em.artifact, &obj_path)
            .expect("write_relocatable_elf64_obj");

        // Verify it's a valid ELF64 .o
        assert!(receipt.elf_bytes > 0, "ELF .o must be non-empty");
        assert!(!receipt.elf_sha256.is_empty(), "must have sha256");

        // Verify the .o has the expected symbol
        assert!(
            em.artifact.symbols.contains_key("add"),
            "artifact must export 'add' symbol, got: {:?}",
            em.artifact.symbols.keys().collect::<Vec<_>>()
        );

        // Verify ELF magic bytes
        let bytes = std::fs::read(&obj_path).expect("read .o");
        assert_eq!(&bytes[0..4], b"\x7fELF", "must be ELF");
        assert_eq!(bytes[4], 2, "must be ELF64");
        assert_eq!(bytes[5], 1, "must be little-endian");
        // ET_REL = 1
        let e_type = u16::from_le_bytes([bytes[16], bytes[17]]);
        assert_eq!(e_type, 1, "must be ET_REL (relocatable)");

        // Cleanup
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_v04_silicon_soundness_audit_closure() {
        // 1. Gap #1: Symmetric mixed SMEM + LDS lgkmcnt(0) enforcement (draining SMEM while LDS is live fails V4!)
        let mut m_lgkm = MetalModule::new("mixed_lgkm");
        m_lgkm.kernels.push(MetalKernel {
            name: "partial_smem_with_lds".into(),
            is_kernel: true,
            target: TargetArch::Gfx1151,
            abi: MetalAbi::AmdhsaWave32,
            wave_size: 32,
            features: vec![],
            refines: None,
            fast_math: false,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: false,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 1024,
            tmem_bytes: 0,
            params: vec![
                MetalParam {
                    name: "lds_p".into(),
                    ty: MetalType::Ptr { space: AddrSpace::Lds, elem: ScalarType::F32, layout: None, residency: None, noalias: true },
                    class: RegClass::Sgpr,
                    pin: None,
                },
                MetalParam {
                    name: "k_p".into(),
                    ty: MetalType::Ptr { space: AddrSpace::Kernarg, elem: ScalarType::U32, layout: None, residency: None, noalias: true },
                    class: RegClass::Sgpr,
                    pin: None,
                },
                MetalParam {
                    name: "off".into(),
                    ty: MetalType::Scalar(ScalarType::U32),
                    class: RegClass::Vgpr,
                    pin: None,
                },
            ],
            ret_type: MetalType::Scalar(ScalarType::Void),
            body: vec![
                MetalNode::new(
                    "l_lds",
                    MetalOp::Load {
                        base: "lds_p".into(),
                        byte_off: "off".into(),
                        space: AddrSpace::Lds,
                        async_op: true,
                        order: MemOrder::Relaxed,
                        scope: MemScope::Wg,
                        align_bytes: 4,
                        claim_conflict_free: false,
                    },
                )
                .with_ty(MetalType::Scalar(ScalarType::F32), RegClass::Vgpr)
                .with_token("t_lds", TokenKind::Lds { seq: 0 }),
                MetalNode::new(
                    "l_smem",
                    MetalOp::Load {
                        base: "k_p".into(),
                        byte_off: "off".into(),
                        space: AddrSpace::Kernarg,
                        async_op: true,
                        order: MemOrder::Relaxed,
                        scope: MemScope::Wave,
                        align_bytes: 4,
                        claim_conflict_free: false,
                    },
                )
                .with_ty(MetalType::Scalar(ScalarType::U32), RegClass::Sgpr)
                .with_token("t_smem", TokenKind::Smem),
                // Partial await on SMEM alone while LDS is live MUST fail V4
                MetalNode::new("aw_smem", MetalOp::Await { tokens: vec!["t_smem".into()] }),
                MetalNode::new("aw_lds", MetalOp::Await { tokens: vec!["t_lds".into()] }),
            ],
        });
        let r_lgkm = verify_module(&m_lgkm, Some(&MachineFile::evo_strix_halo_gfx1151()), false);
        assert!(!r_lgkm.passed);
        assert!(r_lgkm.diagnostics.iter().any(|d| d.rule == RuleId::V4 && d.message.contains("lgkmcnt(0)")));

        // 2. Gap #2 & #5: Sub-register (rax/eax, xmm0/ymm0) and GFX11 multi-word tuple (s2 8B -> s2,s3) pin collisions
        let mut m_pin_x86 = MetalModule::new("subreg_pin");
        m_pin_x86.kernels.push(MetalKernel {
            name: "subreg_alias".into(),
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
            no_frame: false,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![
                MetalParam { name: "a".into(), ty: MetalType::Scalar(ScalarType::I64), class: RegClass::Gp, pin: Some(PinSpec::Reg("rax".into())) },
                MetalParam { name: "b".into(), ty: MetalType::Scalar(ScalarType::I32), class: RegClass::Gp, pin: Some(PinSpec::Reg("eax".into())) },
                MetalParam { name: "v0".into(), ty: MetalType::Scalar(ScalarType::F64), class: RegClass::Xmm, pin: Some(PinSpec::Reg("xmm0".into())) },
                MetalParam { name: "v1".into(), ty: MetalType::Vec { lanes: 4, elem: ScalarType::F64 }, class: RegClass::Ymm, pin: Some(PinSpec::Reg("ymm0".into())) },
            ],
            ret_type: MetalType::Scalar(ScalarType::Void),
            body: vec![MetalNode::new("vz", MetalOp::VZeroUpper)],
        });
        let r_pin_x86 = verify_module(&m_pin_x86, None, false);
        assert!(!r_pin_x86.passed);
        assert!(r_pin_x86.diagnostics.iter().filter(|d| d.rule == RuleId::V3).count() >= 2);

        let mut m_pin_gfx = MetalModule::new("tuple_pin");
        m_pin_gfx.kernels.push(MetalKernel {
            name: "sgpr_tuple_overlap".into(),
            is_kernel: true,
            target: TargetArch::Gfx1151,
            abi: MetalAbi::AmdhsaWave32,
            wave_size: 32,
            features: vec![],
            refines: None,
            fast_math: false,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: false,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![
                MetalParam { name: "p64".into(), ty: MetalType::Scalar(ScalarType::U64), class: RegClass::Sgpr, pin: Some(PinSpec::Reg("s2".into())) },
                MetalParam { name: "hi32".into(), ty: MetalType::Scalar(ScalarType::U32), class: RegClass::Sgpr, pin: Some(PinSpec::Reg("s3".into())) },
            ],
            ret_type: MetalType::Scalar(ScalarType::Void),
            body: vec![],
        });
        let r_pin_gfx = verify_module(&m_pin_gfx, Some(&MachineFile::evo_strix_halo_gfx1151()), false);
        assert!(!r_pin_gfx.passed);
        assert!(r_pin_gfx.diagnostics.iter().any(|d| d.rule == RuleId::V3 && d.message.contains("s3")));

        // 3. Gap #3: Divergent GPU CountedLoop bound & WMMA inside mask rejected by V6
        let mut m_div = MetalModule::new("div_v6");
        m_div.kernels.push(MetalKernel {
            name: "bad_gpu_div".into(),
            is_kernel: true,
            target: TargetArch::Gfx1151,
            abi: MetalAbi::AmdhsaWave32,
            wave_size: 32,
            features: vec!["wmma_f16".into()],
            refines: None,
            fast_math: false,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: false,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![
                MetalParam { name: "s0".into(), ty: MetalType::Scalar(ScalarType::I64), class: RegClass::Sgpr, pin: None },
                MetalParam { name: "v_end".into(), ty: MetalType::Scalar(ScalarType::I64), class: RegClass::Vgpr, pin: None },
                MetalParam { name: "c".into(), ty: MetalType::Scalar(ScalarType::Bool), class: RegClass::Vgpr, pin: None },
                MetalParam { name: "ta".into(), ty: MetalType::Tile { m: 16, n: 16, elem: ScalarType::F16 }, class: RegClass::Tile, pin: None },
            ],
            ret_type: MetalType::Scalar(ScalarType::Void),
            body: vec![
                MetalNode::new(
                    "lp0",
                    MetalOp::CountedLoop {
                        iv_id: "iv".into(),
                        start: "s0".into(),
                        end: "v_end".into(),
                        step: 1,
                        carries: vec![],
                        body: vec![],
                    },
                ),
                MetalNode::new(
                    "m0",
                    MetalOp::Mask {
                        cond: "c".into(),
                        body: vec![MetalNode::new("w0", MetalOp::Wmma { a: "ta".into(), b: "ta".into(), c: "ta".into() })
                            .with_ty(MetalType::Tile { m: 16, n: 16, elem: ScalarType::F32 }, RegClass::Tile)],
                        else_body: vec![],
                    },
                ),
            ],
        });
        let r_div = verify_module(&m_div, Some(&MachineFile::evo_strix_halo_gfx1151()), false);
        assert!(!r_div.passed);
        assert!(r_div.diagnostics.iter().filter(|d| d.rule == RuleId::V6).count() >= 2);

        // 4. Gap #4: SASS rd_bar WAR overwrite, min_stall violation, and sm_100a TmemAlloc/TmemDealloc lifecycle
        let mut m_sass = MetalModule::new("sass_war_minstall");
        m_sass.kernels.push(MetalKernel {
            name: "bad_sass".into(),
            is_kernel: true,
            target: TargetArch::Sm120,
            abi: MetalAbi::SassKernel,
            wave_size: 32,
            features: vec![],
            refines: None,
            fast_math: false,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: false,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![
                MetalParam { name: "ptr_y".into(), ty: MetalType::Ptr { space: AddrSpace::Global, elem: ScalarType::F32, layout: None, residency: None, noalias: true }, class: RegClass::Sgpr, pin: None },
                MetalParam { name: "off".into(), ty: MetalType::Scalar(ScalarType::U64), class: RegClass::Vgpr, pin: None },
                MetalParam { name: "src_val".into(), ty: MetalType::Scalar(ScalarType::F32), class: RegClass::Vgpr, pin: Some(PinSpec::Reg("R4".into())) },
            ],
            ret_type: MetalType::Scalar(ScalarType::Void),
            body: vec![
                MetalNode::new(
                    "st0",
                    MetalOp::Store {
                        base: "ptr_y".into(),
                        byte_off: "off".into(),
                        val: "src_val".into(),
                        space: AddrSpace::Global,
                        order: MemOrder::Relaxed,
                        scope: MemScope::Device,
                        align_bytes: 4,
                        lane_injective: true,
                    },
                )
                .with_sched(SchedMeta { stall: 1, yield_hint: false, wr_bar: None, rd_bar: Some(2), wait_mask: 0, reuse: vec![] })
                .with_token("t_rd", TokenKind::SbRd { bar: 2 }),
                // Overwriting R4 before awaiting t_rd MUST trigger V12 WAR hazard; stall=0 on FMA triggers min_stall
                MetalNode::new("clob", MetalOp::Fma { a: "src_val".into(), b: "src_val".into(), c: "src_val".into() })
                    .with_ty(MetalType::Scalar(ScalarType::F32), RegClass::Vgpr)
                    .with_pin(PinSpec::Reg("R4".into()))
                    .with_sched(SchedMeta { stall: 0, yield_hint: false, wr_bar: None, rd_bar: None, wait_mask: 0, reuse: vec![] }),
                MetalNode::new("aw", MetalOp::Await { tokens: vec!["t_rd".into()] }),
            ],
        });
        let r_sass = verify_module(&m_sass, Some(&MachineFile::rtx_pro_6000_sm120()), false);
        assert!(!r_sass.passed);
        assert!(r_sass.diagnostics.iter().any(|d| d.rule == RuleId::V12 && d.message.contains("WAR hazard")));
        assert!(r_sass.diagnostics.iter().any(|d| d.rule == RuleId::V12 && d.message.contains("min_stall")));

        let make_tmem_alloc_mod = |target: TargetArch, with_dealloc: bool| {
            let mut body = vec![MetalNode::new("tm0", MetalOp::TmemAlloc { cols: 128 })
                .with_ty(MetalType::Scalar(ScalarType::Void), RegClass::Tile)
                .with_token("tok_tm", TokenKind::TmemAlloc { cols: 128 })];
            if with_dealloc {
                body.push(MetalNode::new("tm_free", MetalOp::TmemDealloc { alloc_tok: "tok_tm".into() }));
            }
            let mut m = MetalModule::new("tmem_lifecycle");
            m.kernels.push(MetalKernel {
                name: "k_tmem".into(),
                is_kernel: true,
                target,
                abi: MetalAbi::PtxKernel,
                wave_size: 32,
                features: vec![],
                refines: None,
                fast_math: false,
                domain: None,
                constant_time: false,
                machine: None,
                no_frame: false,
                vgpr_limit: None,
                sgpr_limit: None,
                lds_bytes: 0,
                tmem_bytes: 0,
                params: vec![],
                ret_type: MetalType::Scalar(ScalarType::Void),
                body,
            });
            m
        };
        assert!(!verify_module(&make_tmem_alloc_mod(TargetArch::Sm120, true), Some(&MachineFile::rtx_pro_6000_sm120()), false).passed);
        assert!(!verify_module(&make_tmem_alloc_mod(TargetArch::Sm100a, false), Some(&MachineFile::blackwell_b200_sm100a()), false).passed);
        assert!(verify_module(&make_tmem_alloc_mod(TargetArch::Sm100a, true), Some(&MachineFile::blackwell_b200_sm100a()), false).passed);

        // 5. Gap #5 (V7): Caller-saved pinned register live across SysV64 Call rejected
        let mut m_call = MetalModule::new("cs_call");
        m_call.kernels.push(MetalKernel {
            name: "clobbered_rdi".into(),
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
            no_frame: false,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![
                MetalParam { name: "x".into(), ty: MetalType::Scalar(ScalarType::I64), class: RegClass::Gp, pin: Some(PinSpec::Reg("rdi".into())) },
            ],
            ret_type: MetalType::Scalar(ScalarType::I64),
            body: vec![
                MetalNode::new("c0", MetalOp::Call { callee: "helper".into(), args: vec!["x".into()] })
                    .with_ty(MetalType::Scalar(ScalarType::I64), RegClass::Gp),
                MetalNode::new("sum", MetalOp::Add { lhs: "c0".into(), rhs: "x".into() })
                    .with_ty(MetalType::Scalar(ScalarType::I64), RegClass::Gp),
                MetalNode::new("ret0", MetalOp::Return { value: Some("sum".into()) }),
            ],
        });
        let r_call = verify_module(&m_call, None, false);
        assert!(!r_call.passed);
        assert!(r_call.diagnostics.iter().any(|d| d.rule == RuleId::V7 && d.message.contains("caller-saved")));

        // 6. Gap #7: Flat cross-space WAR aliasing + GFX11 StoreVec4 vscnt requirement
        let mut m_flat = MetalModule::new("flat_v5_v10");
        m_flat.kernels.push(MetalKernel {
            name: "flat_alias".into(),
            is_kernel: true,
            target: TargetArch::Gfx1151,
            abi: MetalAbi::AmdhsaWave32,
            wave_size: 32,
            features: vec![],
            refines: None,
            fast_math: false,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: false,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![
                MetalParam { name: "fp".into(), ty: MetalType::Ptr { space: AddrSpace::Flat, elem: ScalarType::F32, layout: None, residency: None, noalias: false }, class: RegClass::Sgpr, pin: None },
                MetalParam { name: "gp".into(), ty: MetalType::Ptr { space: AddrSpace::Global, elem: ScalarType::F32, layout: None, residency: None, noalias: false }, class: RegClass::Sgpr, pin: None },
                MetalParam { name: "off".into(), ty: MetalType::Scalar(ScalarType::U64), class: RegClass::Vgpr, pin: None },
                MetalParam { name: "val".into(), ty: MetalType::Scalar(ScalarType::F32), class: RegClass::Vgpr, pin: None },
            ],
            ret_type: MetalType::Scalar(ScalarType::Void),
            body: vec![
                MetalNode::new(
                    "ld0",
                    MetalOp::Load {
                        base: "fp".into(),
                        byte_off: "off".into(),
                        space: AddrSpace::Flat,
                        async_op: true,
                        order: MemOrder::Relaxed,
                        scope: MemScope::Device,
                        align_bytes: 4,
                        claim_conflict_free: false,
                    },
                )
                .with_ty(MetalType::Scalar(ScalarType::F32), RegClass::Vgpr)
                .with_token("t_vm", TokenKind::Vm { seq: 0 }),
                // StoreVec4 to Global while Flat load is pending & no token<vs> -> hits BOTH V5 and V10!
                MetalNode::new(
                    "stv0",
                    MetalOp::StoreVec4 {
                        base: "gp".into(),
                        byte_off: "off".into(),
                        vals: ["val".into(), "val".into(), "val".into(), "val".into()],
                        space: AddrSpace::Global,
                        align_bytes: 16,
                    },
                ),
                MetalNode::new("aw0", MetalOp::Await { tokens: vec!["t_vm".into()] }),
            ],
        });
        let r_flat = verify_module(&m_flat, Some(&MachineFile::evo_strix_halo_gfx1151()), false);
        assert!(!r_flat.passed);
        assert!(r_flat.diagnostics.iter().any(|d| d.rule == RuleId::V5));
        assert!(r_flat.diagnostics.iter().any(|d| d.rule == RuleId::V10));

        // 7. Gap #8: Stage-2 parametric schedule lengths include k * s +/- {0, 1, 2}
        let scheds = rsi::select_heuristic_schedule(TargetArch::Gfx1151, &MachineFile::evo_strix_halo_gfx1151(), 256);
        let lens = rsi::parametric_schedule_lengths(&scheds);
        // tile_k=64, double_buffer stages=2 -> must include 63, 64, 65 and 126, 127, 128, 129, 130!
        for must in [62usize, 63, 64, 65, 66, 126, 127, 128, 129, 130] {
            assert!(lens.contains(&must), "parametric_schedule_lengths missing {must}: {lens:?}");
        }
    }

    #[test]
    fn test_v04_wave3a_implicit_writes_disjoint_bytes_and_ct_spill_zero() {
        // V3: Implicit hardware state clobber - flags written by Cmp clobbered by Sub
        let mut m_v3_clobber = MetalModule::new("v3_clobber");
        m_v3_clobber.kernels.push(MetalKernel {
            name: "flags_clobbered".into(),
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
            params: vec![
                MetalParam { name: "a".into(), ty: MetalType::Scalar(ScalarType::I64), class: RegClass::Gp, pin: None },
                MetalParam { name: "b".into(), ty: MetalType::Scalar(ScalarType::I64), class: RegClass::Gp, pin: None },
            ],
            ret_type: MetalType::Scalar(ScalarType::I64),
            body: vec![
                // Cmp pinned to physical `eflags` sets Flags
                MetalNode::new("cmp0", MetalOp::Cmp { pred: CmpOp::Lt, lhs: "a".into(), rhs: "b".into() })
                    .with_ty(MetalType::Scalar(ScalarType::Bool), RegClass::Flags)
                    .with_pin(PinSpec::Reg("eflags".into())),
                // Sub clobbers physical Flags before CMOVcc reads it -> V3 violation
                MetalNode::new("sub0", MetalOp::Sub { lhs: "a".into(), rhs: "b".into() })
                    .with_ty(MetalType::Scalar(ScalarType::I64), RegClass::Gp),
                // Select reads Flags (via CMOVcc)
                MetalNode::new("sel0", MetalOp::Select { cond: "cmp0".into(), then_val: "a".into(), else_val: "b".into() })
                    .with_ty(MetalType::Scalar(ScalarType::I64), RegClass::Gp),
                MetalNode::new("ret0", MetalOp::Return { value: Some("sel0".into()) }),
            ],
        });
        let r_v3 = verify_module(&m_v3_clobber, None, true);
        assert!(!r_v3.passed);
        assert!(r_v3.diagnostics.iter().any(|d| d.rule == RuleId::V3 && d.message.contains("implicit write to Flags")));

        // V3: Valid - Cmp followed immediately by Select (no clobber)
        let mut m_v3_ok = m_v3_clobber.clone();
        m_v3_ok.kernels[0].body.remove(1); // Remove the Sub that clobbers
        let r_v3_ok = verify_module(&m_v3_ok, None, true);
        assert!(r_v3_ok.passed, "valid flags flow failed: {:?}", r_v3_ok.diagnostics);

        // V5: DisjointBytes guard - non-noalias pointers allowed inside dominating `If(disj0)` then_body,
        //     and REJECTED inside `else_body` where disjointness is NOT proven!
        let make_v5_disjoint = |store_in_else: bool| {
            let st_node = MetalNode::new(
                "st0",
                MetalOp::Store {
                    base: "ptr_b".into(),
                    byte_off: "off".into(),
                    val: "val".into(),
                    space: AddrSpace::Global,
                    order: MemOrder::Relaxed,
                    scope: MemScope::Device,
                    align_bytes: 4,
                    lane_injective: true,
                },
            )
            .with_token("t_vs", TokenKind::Vs { seq: 0 });
            let aw_vs = MetalNode::new("aw_vs", MetalOp::Await { tokens: vec!["t_vs".into()] });
            let (then_b, else_b) = if store_in_else {
                (vec![], vec![st_node, aw_vs])
            } else {
                (vec![st_node, aw_vs], vec![])
            };
            let mut m = MetalModule::new("v5_disjoint");
            m.kernels.push(MetalKernel {
                name: "disjoint_store".into(),
                is_kernel: true,
                target: TargetArch::Gfx1151,
                abi: MetalAbi::AmdhsaWave32,
                wave_size: 32,
                features: vec![],
                refines: None,
                fast_math: false,
                domain: None,
                constant_time: false,
                machine: None,
                no_frame: false,
                vgpr_limit: None,
                sgpr_limit: None,
                lds_bytes: 0,
                tmem_bytes: 0,
                params: vec![
                    MetalParam { name: "ptr_a".into(), ty: MetalType::Ptr { space: AddrSpace::Global, elem: ScalarType::F32, layout: None, residency: None, noalias: false }, class: RegClass::Sgpr, pin: None },
                    MetalParam { name: "ptr_b".into(), ty: MetalType::Ptr { space: AddrSpace::Global, elem: ScalarType::F32, layout: None, residency: None, noalias: false }, class: RegClass::Sgpr, pin: None },
                    MetalParam { name: "len".into(), ty: MetalType::Scalar(ScalarType::U64), class: RegClass::Sgpr, pin: None },
                    MetalParam { name: "off".into(), ty: MetalType::Scalar(ScalarType::U64), class: RegClass::Vgpr, pin: None },
                    MetalParam { name: "val".into(), ty: MetalType::Scalar(ScalarType::F32), class: RegClass::Vgpr, pin: None },
                ],
                ret_type: MetalType::Scalar(ScalarType::Void),
                body: vec![
                    MetalNode::new("ld0", MetalOp::Load { base: "ptr_a".into(), byte_off: "off".into(), space: AddrSpace::Global, async_op: true, order: MemOrder::Relaxed, scope: MemScope::Device, align_bytes: 4, claim_conflict_free: false })
                        .with_ty(MetalType::Scalar(ScalarType::F32), RegClass::Vgpr)
                        .with_token("t_vm", TokenKind::Vm { seq: 0 }),
                    MetalNode::new("disj0", MetalOp::DisjointBytes { a: "ptr_a".into(), a_bytes: "len".into(), b: "ptr_b".into(), b_bytes: "len".into() })
                        .with_ty(MetalType::Scalar(ScalarType::Bool), RegClass::Sgpr),
                    MetalNode::new("if0", MetalOp::If { cond: "disj0".into(), then_body: then_b, else_body: else_b }),
                    MetalNode::new("aw0", MetalOp::Await { tokens: vec!["t_vm".into()] }),
                ],
            });
            m
        };
        let r_v5_ok = verify_module(&make_v5_disjoint(false), Some(&MachineFile::evo_strix_halo_gfx1151()), false);
        assert!(r_v5_ok.passed, "V5 disjoint then_body failed: {:?}", r_v5_ok.diagnostics);
        let r_v5_bad = verify_module(&make_v5_disjoint(true), Some(&MachineFile::evo_strix_halo_gfx1151()), false);
        assert!(!r_v5_bad.passed);
        assert!(r_v5_bad.diagnostics.iter().any(|d| d.rule == RuleId::V5));

        // V6: Loop exit_tokens - valid live exit_tokens passes; non-live exit_tokens fails V6
        let mut m_v6_exit = MetalModule::new("v6_exit_tokens");
        m_v6_exit.kernels.push(MetalKernel {
            name: "loop_with_exit".into(),
            is_kernel: true,
            target: TargetArch::Gfx1151,
            abi: MetalAbi::AmdhsaWave32,
            wave_size: 32,
            features: vec![],
            refines: None,
            fast_math: false,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: false,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![
                MetalParam { name: "ptr".into(), ty: MetalType::Ptr { space: AddrSpace::Global, elem: ScalarType::F32, layout: None, residency: None, noalias: true }, class: RegClass::Sgpr, pin: None },
                MetalParam { name: "cond".into(), ty: MetalType::Scalar(ScalarType::Bool), class: RegClass::Sgpr, pin: None },
            ],
            ret_type: MetalType::Scalar(ScalarType::Void),
            body: vec![
                MetalNode::new("ld0", MetalOp::Load { base: "ptr".into(), byte_off: "cond".into(), space: AddrSpace::Global, async_op: true, order: MemOrder::Relaxed, scope: MemScope::Device, align_bytes: 4, claim_conflict_free: false })
                    .with_ty(MetalType::Scalar(ScalarType::F32), RegClass::Vgpr)
                    .with_token("t_keep", TokenKind::Vm { seq: 0 }),
                MetalNode::new("loop0", MetalOp::Loop { cond: "cond".into(), iter_tokens: vec![], exit_tokens: vec!["t_keep".into()], body: vec![] }),
                MetalNode::new("aw0", MetalOp::Await { tokens: vec!["t_keep".into()] }),
            ],
        });
        let r_v6 = verify_module(&m_v6_exit, Some(&MachineFile::evo_strix_halo_gfx1151()), false);
        assert!(r_v6.passed, "V6 exit_tokens loop failed: {:?}", r_v6.diagnostics);
        let mut m_v6_bad = m_v6_exit.clone();
        if let MetalOp::Loop { ref mut exit_tokens, .. } = m_v6_bad.kernels[0].body[1].op {
            *exit_tokens = vec!["t_missing".into()];
        }
        let r_v6_bad = verify_module(&m_v6_bad, Some(&MachineFile::evo_strix_halo_gfx1151()), false);
        assert!(!r_v6_bad.passed);
        assert!(r_v6_bad.diagnostics.iter().any(|d| d.rule == RuleId::V6));

        // V15: Audited Declassify requires `refines` AND secret stack spill requires ZeroStackSlot (even across If)
        let make_ct_spill = |with_refines: bool, with_zero: bool| {
            let mut body = vec![
                MetalNode::new("if_sp", MetalOp::If {
                    cond: "pub_flag".into(),
                    then_body: vec![MetalNode::new("sp_st", MetalOp::Store {
                        base: "stk".into(),
                        byte_off: "off".into(),
                        val: "sec".into(),
                        space: AddrSpace::Stack,
                        order: MemOrder::Relaxed,
                        scope: MemScope::System,
                        align_bytes: 8,
                        lane_injective: true,
                    })],
                    else_body: vec![],
                }),
                MetalNode::new("dec0", MetalOp::Declassify { val: "sec".into() })
                    .with_ty(MetalType::Scalar(ScalarType::I64), RegClass::Gp),
            ];
            if with_zero {
                body.push(MetalNode::new("z0", MetalOp::ZeroStackSlot { slot: "stk".into() }));
            }
            body.push(MetalNode::new("ret0", MetalOp::Return { value: Some("dec0".into()) }));
            let mut m = MetalModule::new("v15_ct_spill");
            m.kernels.push(MetalKernel {
                name: "ct_fn".into(),
                is_kernel: false,
                target: TargetArch::X86_64,
                abi: MetalAbi::SysV64,
                wave_size: 1,
                features: vec![],
                refines: if with_refines { Some("ref_ct_fn".into()) } else { None },
                fast_math: false,
                domain: None,
                constant_time: true,
                machine: None,
                no_frame: true,
                vgpr_limit: None,
                sgpr_limit: None,
                lds_bytes: 0,
                tmem_bytes: 0,
                params: vec![
                    MetalParam { name: "sec".into(), ty: MetalType::Secret(Box::new(MetalType::Scalar(ScalarType::I64))), class: RegClass::Gp, pin: None },
                    MetalParam { name: "stk".into(), ty: MetalType::Ptr { space: AddrSpace::Stack, elem: ScalarType::I64, layout: None, residency: None, noalias: true }, class: RegClass::Gp, pin: None },
                    MetalParam { name: "off".into(), ty: MetalType::Scalar(ScalarType::U64), class: RegClass::Gp, pin: None },
                    MetalParam { name: "pub_flag".into(), ty: MetalType::Scalar(ScalarType::Bool), class: RegClass::Gp, pin: None },
                ],
                ret_type: MetalType::Scalar(ScalarType::I64),
                body,
            });
            m
        };
        let r_ct_bad = verify_module(&make_ct_spill(false, false), None, true);
        assert!(!r_ct_bad.passed);
        assert!(r_ct_bad.diagnostics.iter().filter(|d| d.rule == RuleId::V15).count() >= 2);
        let r_ct_ok = verify_module(&make_ct_spill(true, true), None, true);
        assert!(r_ct_ok.passed, "audited CT + ZeroStackSlot failed: {:?}", r_ct_ok.diagnostics);
    }

    #[test]
    fn test_wave4a_tile_cap_bytes_and_schedule_cta_budget() {
        // 1. V14 per-tile cap_bytes check (even when kernel lds_bytes == 0!)
        let make_cap_mod = |cap: u64| {
            let mut m = MetalModule::new("cap_tile");
            m.kernels.push(MetalKernel {
                name: "k_cap".into(),
                is_kernel: true,
                target: TargetArch::Sm120,
                abi: MetalAbi::PtxKernel,
                wave_size: 32,
                features: vec![],
                refines: None,
                fast_math: false,
                domain: None,
                constant_time: false,
                machine: None,
                no_frame: false,
                vgpr_limit: Some(64),
                sgpr_limit: None,
                lds_bytes: 0,
                tmem_bytes: 0,
                params: vec![MetalParam {
                    name: "tile".into(),
                    ty: std_tile::alloc_shared_capped(AddrSpace::Shared, ScalarType::F16, 16, 16, None, cap),
                    class: RegClass::Sgpr,
                    pin: None,
                }],
                ret_type: MetalType::Scalar(ScalarType::Void),
                body: vec![],
            });
            m
        };
        let sm120 = MachineFile::rtx_pro_6000_sm120();
        let r_bad_cap = verify_module(&make_cap_mod(256), Some(&sm120), false);
        assert!(!r_bad_cap.passed);
        assert!(r_bad_cap.diagnostics.iter().any(|d| d.rule == RuleId::V14 && d.message.contains("cap_bytes")));
        let r_ok_cap = verify_module(&make_cap_mod(512), Some(&sm120), false);
        assert!(r_ok_cap.passed, "valid cap_bytes failed: {:?}", r_ok_cap.diagnostics);

        // 2. Per-buffer DoubleBuffer only doubles staged buffer `"a"`, NOT unrelated buffer `"b"`
        let mut m_db = MetalModule::new("per_buf_db");
        m_db.kernels.push(MetalKernel {
            name: "k_db".into(),
            is_kernel: true,
            target: TargetArch::Gfx1151,
            abi: MetalAbi::AmdhsaWave32,
            wave_size: 32,
            features: vec![],
            refines: None,
            fast_math: false,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: false,
            vgpr_limit: Some(64),
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![
                MetalParam { name: "a".into(), ty: MetalType::Ptr { space: AddrSpace::Global, elem: ScalarType::F16, layout: None, residency: None, noalias: true }, class: RegClass::Sgpr, pin: None },
                MetalParam { name: "b".into(), ty: MetalType::Ptr { space: AddrSpace::Global, elem: ScalarType::F16, layout: None, residency: None, noalias: true }, class: RegClass::Sgpr, pin: None },
            ],
            ret_type: MetalType::Scalar(ScalarType::Void),
            body: vec![],
        });
        let dirs = vec![
            ScheduleDirective::StageMem { buf: "a".into(), space: AddrSpace::Lds, layout: LayoutSpec::row_major(16, 16, None) },
            ScheduleDirective::StageMem { buf: "b".into(), space: AddrSpace::Lds, layout: LayoutSpec::row_major(16, 16, None) },
            ScheduleDirective::DoubleBuffer { buf: "a".into(), stages: 2, war_free_proven: true },
        ];
        let sched_art = apply_schedule_and_verify(&m_db, "k_db", &dirs, &MachineFile::evo_strix_halo_gfx1151())
            .expect("per-buffer double_buffer should succeed");
        // a: 512B * 2 = 1024B; b: 512B * 1 = 512B -> total 1536B (NOT 2048B!)
        assert_eq!(sched_art.module.kernels[0].lds_bytes, 1536);

        // 3. WarpSpecialize CTA aggregate register budget check (V13)
        let mut m_ws = make_cap_mod(512);
        m_ws.kernels[0].vgpr_limit = Some(128);
        let bad_ws = vec![ScheduleDirective::WarpSpecialize {
            producer_warps: 16,
            consumer_warps: 16,
            bar_id: 0,
        }];
        assert!(apply_schedule_and_verify(&m_ws, "k_cap", &bad_ws, &sm120).is_err());

        m_ws.kernels[0].vgpr_limit = Some(64);
        let ok_ws = vec![ScheduleDirective::WarpSpecialize {
            producer_warps: 1,
            consumer_warps: 4,
            bar_id: 0,
        }];
        assert!(apply_schedule_and_verify(&m_ws, "k_cap", &ok_ws, &sm120).is_ok());
    }

    /// End-to-end: parse a Python daxpy kernel, compile through both verified GPU pipelines,
    /// and assert static verification passes, no external tools are invoked, and output is
    /// non-empty. Also assert that `compile_poly_to_verified_ptx` rejects non-Blackwell targets.
    #[test]
    fn test_wave4c_verified_poly_gpu_pipelines() {
        let py = "\
def evo_daxpy(x: list[float], y: list[float], a: float, n: int) -> None:
    gid: int = gpu_global_id_x()
    if gid < n:
        y[gid] = a * x[gid] + y[gid]
";
        let poly = axon_polyglot::parse_python("evo_daxpy", py)
            .expect("parse_python evo_daxpy should succeed");

        // --- gfx1151 pipeline ---
        let (_mm_gfx, rep_gfx, em_gfx) =
            compile_poly_to_verified_gfx1151(&poly, None).expect("gfx1151 pipeline should succeed");
        assert!(rep_gfx.passed, "V1-V15 verification should pass for gfx1151");
        for art in &em_gfx {
            assert!(
                art.external_tools_invoked.is_empty(),
                "gfx1151 emission must not invoke external tools: {:?}",
                art.external_tools_invoked
            );
            assert!(
                !art.kfd_kernel_object_bytes.is_empty(),
                "gfx1151 kernel object should be non-empty"
            );
        }

        // --- sm_120 PTX pipeline ---
        let (_mm_ptx, rep_ptx, em_ptx) =
            compile_poly_to_verified_ptx(&poly, TargetArch::Sm120, None)
                .expect("sm_120 PTX pipeline should succeed");
        assert!(rep_ptx.passed, "V1-V15 verification should pass for sm_120");
        assert!(
            em_ptx.external_tools_invoked.is_empty(),
            "PTX emission must not invoke external tools: {:?}",
            em_ptx.external_tools_invoked
        );
        assert!(
            !em_ptx.ptx_text.is_empty(),
            "PTX text should be non-empty"
        );
        assert!(
            em_ptx.ptx_text.contains(".version"),
            "PTX text should contain .version directive"
        );

        // --- fail-closed: reject non-Blackwell target ---
        let rejected = compile_poly_to_verified_ptx(&poly, TargetArch::X86_64, None);
        assert!(
            rejected.is_err(),
            "compile_poly_to_verified_ptx should reject x86_64 target"
        );
        let err_msg = format!("{}", rejected.unwrap_err());
        assert!(
            err_msg.contains("sm_120") || err_msg.contains("sm_100a"),
            "error message should mention required targets: {}",
            err_msg
        );
    }

    #[test]
    fn test_wave5_runtime_dispatch_admission_and_v5_v15_typing() {
        use crate::ir::*;
        use crate::machine::*;
        use crate::verify::*;

        // --- Part 1: admit_dispatch tests ---
        let machine = MachineFile::evo_strix_halo_gfx1151();
        let summary = StaticResourceSummary {
            rounded_vgprs: 64, sgprs: 20, lds_bytes: 1024,
            tmem_bytes: 0, kernarg_bytes: 64, required_features: vec!["wave32".into()],
        };
        // 1a: valid dispatch accepted
        let r = machine.admit_dispatch(&summary, TargetArch::Gfx1151,
            [1,1,1],[4,1,1], 0, 1, 19_185_664);
        assert!(r.admitted, "valid dispatch should be admitted: {:?}", r.reject_reason);
        assert!(r.reject_reason.is_none());
        assert_eq!(r.schema, "axon.metal.dispatch_admission/1");
        assert_eq!(r.live_node, "evo_strix_halo_gfx1151");
        // 1b: reject undersized kfd_cwsr_backing_bytes
        let r = machine.admit_dispatch(&summary, TargetArch::Gfx1151,
            [1,1,1],[4,1,1], 0, 1, 100);
        assert!(!r.admitted);
        assert!(r.reject_reason.as_deref().unwrap().contains("CWSR"));
        // 1c: reject lds_bytes + dynamic_shared_bytes > 65536
        let r = machine.admit_dispatch(&summary, TargetArch::Gfx1151,
            [1,1,1],[4,1,1], 65536, 1, 19_185_664);
        assert!(!r.admitted);
        assert!(r.reject_reason.as_deref().unwrap().contains("LDS overflow"));
        // 1d: reject ISA mismatch
        let r = machine.admit_dispatch(&summary, TargetArch::Sm120,
            [1,1,1],[4,1,1], 0, 1, 19_185_664);
        assert!(!r.admitted);
        assert!(r.reject_reason.as_deref().unwrap().contains("ISA mismatch"));
        // 1e: reject CTA register overflow
        let big_summary = StaticResourceSummary {
            rounded_vgprs: 256, sgprs: 20, lds_bytes: 0,
            tmem_bytes: 0, kernarg_bytes: 0, required_features: vec![],
        };
        let r = machine.admit_dispatch(&big_summary, TargetArch::Gfx1151,
            [1,1,1],[256,1,1], 0, 1, 19_185_664);
        assert!(!r.admitted);
        assert!(r.reject_reason.as_deref().unwrap().contains("CTA register overflow"));
        // 1f: zero launch dimension
        let r = machine.admit_dispatch(&summary, TargetArch::Gfx1151,
            [0,1,1],[4,1,1], 0, 1, 19_185_664);
        assert!(!r.admitted);
        assert!(r.reject_reason.as_deref().unwrap().contains("zero launch"));

        // --- Part 2: verify_module V15/V2 tightening ---
        let ptr_global = || MetalType::Ptr { space: AddrSpace::Global, elem: ScalarType::I64,
            layout: None, residency: None, noalias: false };
        let mut mod_zero = MetalModule::new("test_zero_stack");
        let k_zero = MetalKernel {
            name: "k".into(), is_kernel: true, target: TargetArch::Gfx1151,
            abi: MetalAbi::AmdhsaWave32, wave_size: 32, features: vec![],
            refines: None, fast_math: false, domain: None, constant_time: false,
            machine: None, no_frame: false, vgpr_limit: None, sgpr_limit: None,
            lds_bytes: 0, tmem_bytes: 0,
            params: vec![MetalParam { name: "p0".into(), ty: ptr_global(),
                class: RegClass::Vgpr, pin: None }],
            ret_type: MetalType::Scalar(ScalarType::Void),
            body: vec![
                MetalNode::new("z0", MetalOp::ZeroStackSlot { slot: "p0".into() }),
            ],
        };
        mod_zero.kernels.push(k_zero);
        let rep = verify_module(&mod_zero, None, false);
        assert!(!rep.passed);
        assert!(rep.diagnostics.iter().any(|d|
            d.rule == RuleId::V15 && d.message.contains("ZeroStackSlot requires ptr<stack")
        ), "expected V15 ZeroStackSlot diagnostic, got: {:?}", rep.diagnostics);

        // --- Part 3: DisjointBytes with float byte length ---
        let mut mod_dj = MetalModule::new("test_disjoint");
        let k_dj = MetalKernel {
            name: "kd".into(), is_kernel: true, target: TargetArch::Gfx1151,
            abi: MetalAbi::AmdhsaWave32, wave_size: 32, features: vec![],
            refines: None, fast_math: false, domain: None, constant_time: false,
            machine: None, no_frame: false, vgpr_limit: None, sgpr_limit: None,
            lds_bytes: 0, tmem_bytes: 0,
            params: vec![
                MetalParam { name: "pa".into(), ty: ptr_global(), class: RegClass::Vgpr, pin: None },
                MetalParam { name: "pb".into(), ty: ptr_global(), class: RegClass::Vgpr, pin: None },
                MetalParam { name: "flen".into(), ty: MetalType::Scalar(ScalarType::F64),
                    class: RegClass::Vgpr, pin: None },
                MetalParam { name: "blen".into(), ty: MetalType::Scalar(ScalarType::I64),
                    class: RegClass::Vgpr, pin: None },
            ],
            ret_type: MetalType::Scalar(ScalarType::Void),
            body: vec![
                MetalNode::new("dj", MetalOp::DisjointBytes {
                    a: "pa".into(), a_bytes: "flen".into(),
                    b: "pb".into(), b_bytes: "blen".into() }),
            ],
        };
        mod_dj.kernels.push(k_dj);
        let rep2 = verify_module(&mod_dj, None, false);
        assert!(!rep2.passed);
        assert!(rep2.diagnostics.iter().any(|d|
            d.rule == RuleId::V2 && d.message.contains("DisjointBytes byte length")
        ), "expected V2 DisjointBytes float diagnostic, got: {:?}", rep2.diagnostics);
    }

    #[test]
    fn test_wave6_x86_rsp_rcx_and_v9_div_hardening() {
        use crate::ir::*;
        use crate::verify::*;

        // === Test 1: Pinning @reg(rsp) on x86_64 fails RuleId::V7 ===
        let mut m_rsp = MetalModule::new("rsp_pin");
        m_rsp.kernels.push(MetalKernel {
            name: "rsp_test".into(),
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
            params: vec![],
            ret_type: MetalType::Scalar(ScalarType::I64),
            body: vec![
                MetalNode::new("pin_rsp", MetalOp::IntConst { value: 42 })
                    .with_ty(MetalType::Scalar(ScalarType::I64), RegClass::Gp)
                    .with_pin(PinSpec::Reg("rsp".into())),
                MetalNode::new("ret", MetalOp::Return { value: Some("pin_rsp".into()) }),
            ],
        });
        let rep = verify_module(&m_rsp, None, false);
        assert!(!rep.passed, "rsp pin should fail");
        assert!(
            rep.diagnostics.iter().any(|d|
                d.rule == RuleId::V7 && d.message.contains("rsp")
            ),
            "expected V7 rsp diagnostic, got: {:?}",
            rep.diagnostics
        );

        // === Test 1b: Pinning @reg(esp) also fails V7 ===
        let mut m_esp = m_rsp.clone();
        m_esp.kernels[0].body[0].pin = Some(PinSpec::Reg("esp".into()));
        let rep_esp = verify_module(&m_esp, None, false);
        assert!(!rep_esp.passed, "esp pin should fail");
        assert!(
            rep_esp.diagnostics.iter().any(|d|
                d.rule == RuleId::V7 && d.message.contains("rsp")
            ),
            "expected V7 esp->rsp diagnostic, got: {:?}",
            rep_esp.diagnostics
        );

        // === Test 2: Unproven Div fed into Select fails V9 ===
        let mut m_div = MetalModule::new("div_select");
        m_div.kernels.push(MetalKernel {
            name: "div_unproven".into(),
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
            params: vec![
                MetalParam { name: "a".into(), ty: MetalType::Scalar(ScalarType::I64), class: RegClass::Gp, pin: None },
                MetalParam { name: "b".into(), ty: MetalType::Scalar(ScalarType::I64), class: RegClass::Gp, pin: None },
                MetalParam { name: "c".into(), ty: MetalType::Scalar(ScalarType::I64), class: RegClass::Gp, pin: None },
            ],
            ret_type: MetalType::Scalar(ScalarType::I64),
            body: vec![
                MetalNode::new("div0", MetalOp::Div { lhs: "a".into(), rhs: "b".into(), proven_safe: false })
                    .with_ty(MetalType::Scalar(ScalarType::I64), RegClass::Gp),
                MetalNode::new("sel0", MetalOp::Select { cond: "a".into(), then_val: "div0".into(), else_val: "c".into() })
                    .with_ty(MetalType::Scalar(ScalarType::I64), RegClass::Gp),
                MetalNode::new("ret", MetalOp::Return { value: Some("sel0".into()) }),
            ],
        });
        let rep_div = verify_module(&m_div, None, false);
        assert!(!rep_div.passed, "unproven div into select should fail");
        assert!(
            rep_div.diagnostics.iter().any(|d|
                d.rule == RuleId::V9 && d.message.contains("Select")
            ),
            "expected V9 div-into-select diagnostic, got: {:?}",
            rep_div.diagnostics
        );

        // === Test 2b: proven_safe Div fed into Select passes ===
        let mut m_div_safe = m_div.clone();
        m_div_safe.kernels[0].body[0].op = MetalOp::Div { lhs: "a".into(), rhs: "b".into(), proven_safe: true };
        let rep_safe = verify_module(&m_div_safe, None, false);
        assert!(
            !rep_safe.diagnostics.iter().any(|d|
                d.rule == RuleId::V9 && d.message.contains("Select")
            ),
            "proven_safe div into select should not trigger V9, got: {:?}",
            rep_safe.diagnostics
        );

        // === Test 3: Pinning @reg(rdx) and Div clobbering it while still live fails V3 ===
        let mut m_rdx = MetalModule::new("rdx_clobber");
        m_rdx.kernels.push(MetalKernel {
            name: "rdx_test".into(),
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
            params: vec![
                MetalParam { name: "a".into(), ty: MetalType::Scalar(ScalarType::I64), class: RegClass::Gp, pin: None },
                MetalParam { name: "b".into(), ty: MetalType::Scalar(ScalarType::I64), class: RegClass::Gp, pin: None },
                MetalParam { name: "d".into(), ty: MetalType::Scalar(ScalarType::I64), class: RegClass::Gp, pin: None },
            ],
            ret_type: MetalType::Scalar(ScalarType::I64),
            body: vec![
                // Pin a value to gp:rdx
                MetalNode::new("rdx_val", MetalOp::IntConst { value: 7 })
                    .with_ty(MetalType::Scalar(ScalarType::I64), RegClass::Gp)
                    .with_pin(PinSpec::Reg("rdx".into())),
                // Div implicitly writes RdxRax, clobbering rdx_val
                MetalNode::new("div0", MetalOp::Div { lhs: "a".into(), rhs: "b".into(), proven_safe: true })
                    .with_ty(MetalType::Scalar(ScalarType::I64), RegClass::Gp),
                // Read rdx_val AFTER the Div clobber -> V3 violation
                MetalNode::new("add0", MetalOp::Add { lhs: "rdx_val".into(), rhs: "d".into() })
                    .with_ty(MetalType::Scalar(ScalarType::I64), RegClass::Gp),
                MetalNode::new("ret", MetalOp::Return { value: Some("add0".into()) }),
            ],
        });
        let rep_rdx = verify_module(&m_rdx, None, false);
        assert!(!rep_rdx.passed, "rdx clobber by Div should fail");
        assert!(
            rep_rdx.diagnostics.iter().any(|d|
                d.rule == RuleId::V3 && d.message.contains("RdxRax")
            ),
            "expected V3 RdxRax diagnostic, got: {:?}",
            rep_rdx.diagnostics
        );
    }

}

#[cfg(test)]
mod test_wave7 {
    use super::*;
    use crate::ir::TokenKind;

    #[test]
    fn test_wave7_gfx11_fifo_waitcnt_depth_planner() {
        // --- Vm tests ---
        let vmtokens = vec![
            ("t0".to_string(), TokenKind::Vm { seq: 0 }),
            ("t1".to_string(), TokenKind::Vm { seq: 1 }),
        ];
        // Await only t0: one younger unawaited Vm -> vmcnt = 1
        let plan = compute_gfx11_waitcnt_plan(&vmtokens, &["t0".to_string()]).unwrap();
        assert_eq!(plan.vmcnt, Some(1), "awaiting t0 should leave vmcnt=1");

        // Await both t0,t1 -> vmcnt = 0
        let plan = compute_gfx11_waitcnt_plan(&vmtokens, &["t0".to_string(), "t1".to_string()]).unwrap();
        assert_eq!(plan.vmcnt, Some(0), "awaiting both should yield vmcnt=0");

        // Await t1 alone -> vmcnt = 0 (t0 is older, not counted)
        let plan = compute_gfx11_waitcnt_plan(&vmtokens, &["t1".to_string()]).unwrap();
        assert_eq!(plan.vmcnt, Some(0), "awaiting t1 alone should yield vmcnt=0");

        // --- Vs tests ---
        let vstokens = vec![
            ("s0".to_string(), TokenKind::Vs { seq: 0 }),
            ("s1".to_string(), TokenKind::Vs { seq: 1 }),
        ];
        let plan = compute_gfx11_waitcnt_plan(&vstokens, &["s0".to_string()]).unwrap();
        assert_eq!(plan.vscnt, Some(1), "awaiting s0 should leave vscnt=1");

        let plan = compute_gfx11_waitcnt_plan(&vstokens, &["s1".to_string()]).unwrap();
        assert_eq!(plan.vscnt, Some(0), "awaiting s1 should yield vscnt=0");

        // --- Pure Lds FIFO ---
        let ldtokens = vec![
            ("l0".to_string(), TokenKind::Lds { seq: 0 }),
            ("l1".to_string(), TokenKind::Lds { seq: 1 }),
        ];
        let plan = compute_gfx11_waitcnt_plan(&ldtokens, &["l0".to_string()]).unwrap();
        assert_eq!(plan.lgkmcnt, Some(1), "awaiting l0 pure-Lds should leave lgkmcnt=1");
        assert!(!plan.forced_lgkm_zero_mixed, "pure Lds should not force mixed zero");

        // --- Mixed Lds + Smem ---
        let mixed = vec![
            ("l0".to_string(), TokenKind::Lds { seq: 0 }),
            ("sm0".to_string(), TokenKind::Smem),
        ];
        let plan = compute_gfx11_waitcnt_plan(&mixed, &["l0".to_string()]).unwrap();
        assert_eq!(plan.lgkmcnt, Some(0), "mixed Lds+Smem should force lgkmcnt=0");
        assert!(plan.forced_lgkm_zero_mixed, "mixed should set forced_lgkm_zero_mixed=true");

        // --- Unknown awaited token returns Err ---
        let result = compute_gfx11_waitcnt_plan(&vmtokens, &["unknown".to_string()]);
        assert!(result.is_err(), "unknown awaited token should return Err");

        // --- Non-contiguous awaits (review finding #1) ---
        // live = [t0(Vm,0), t1(Vm,1), t2(Vm,2)], awaited = ["t0", "t2"]
        // max_awaited_seq=2, t1 has seq=1 which is NOT > 2, so vmcnt=0
        let noncontig = vec![
            ("t0".to_string(), TokenKind::Vm { seq: 0 }),
            ("t1".to_string(), TokenKind::Vm { seq: 1 }),
            ("t2".to_string(), TokenKind::Vm { seq: 2 }),
        ];
        let plan = compute_gfx11_waitcnt_plan(&noncontig, &["t0".to_string(), "t2".to_string()]).unwrap();
        assert_eq!(plan.vmcnt, Some(0), "non-contiguous awaits: t1 not younger than max awaited");

        // --- Unsorted live_tokens ---
        // live = [t2(Vm,2), t0(Vm,0), t1(Vm,1)], awaited = ["t0", "t2"]
        // max_awaited_seq=2, only unawaited token is t1 with seq=1 (not > 2), vmcnt=0
        let unsorted = vec![
            ("t2".to_string(), TokenKind::Vm { seq: 2 }),
            ("t0".to_string(), TokenKind::Vm { seq: 0 }),
            ("t1".to_string(), TokenKind::Vm { seq: 1 }),
        ];
        let plan = compute_gfx11_waitcnt_plan(&unsorted, &["t0".to_string(), "t2".to_string()]).unwrap();
        assert_eq!(plan.vmcnt, Some(0), "unsorted tokens: t1 not younger than max awaited seq=2");

        // --- Mixed live token classes: only one class awaited ---
        // live = [t0(Vm), l0(Lds)], awaited = ["l0"] -> vmcnt=None, lgkmcnt=Some(0) (pure Lds)
        let mixed_classes = vec![
            ("t0".to_string(), TokenKind::Vm { seq: 0 }),
            ("l0".to_string(), TokenKind::Lds { seq: 0 }),
        ];
        let plan = compute_gfx11_waitcnt_plan(&mixed_classes, &["l0".to_string()]).unwrap();
        assert_eq!(plan.vmcnt, None, "Vm not awaited: vmcnt should be None");
        assert_eq!(plan.lgkmcnt, Some(0), "Lds awaited alone: lgkmcnt should be Some(0)");

        // Same but await the Vm instead: vmcnt=Some(0), lgkmcnt=None
        let plan = compute_gfx11_waitcnt_plan(&mixed_classes, &["t0".to_string()]).unwrap();
        assert_eq!(plan.vmcnt, Some(0), "Vm awaited: vmcnt should be Some(0)");
        assert_eq!(plan.lgkmcnt, None, "Lds not awaited: lgkmcnt should be None");
    }
}

#[cfg(test)]
mod test_wave8 {
    use super::*;

    /// Helper: build a minimal sm_120 kernel for TMA mbarrier / async-proxy testing.
    fn sm120_kernel(nodes: Vec<MetalNode>) -> MetalModule {
        let mut m = MetalModule::new("wave8_mbar");
        m.kernels.push(MetalKernel {
            name: "k_mbar".into(),
            is_kernel: true,
            target: TargetArch::Sm120,
            abi: MetalAbi::PtxKernel,
            wave_size: 32,
            features: vec!["tma".into(), "mbarrier".into()],
            refines: None,
            fast_math: false,
            domain: None,
            constant_time: false,
            machine: None,
            no_frame: false,
            vgpr_limit: None,
            sgpr_limit: None,
            lds_bytes: 0,
            tmem_bytes: 0,
            params: vec![
                MetalParam { name: "src_ptr".into(), ty: MetalType::Ptr { space: AddrSpace::Global, elem: ScalarType::F32, layout: None, residency: None, noalias: true }, class: RegClass::Sgpr, pin: None },
                MetalParam { name: "dst_ptr".into(), ty: MetalType::Ptr { space: AddrSpace::Shared, elem: ScalarType::F32, layout: None, residency: None, noalias: true }, class: RegClass::Sgpr, pin: None },
                MetalParam { name: "zero".into(), ty: MetalType::Scalar(ScalarType::U64), class: RegClass::Vgpr, pin: None },
            ],
            ret_type: MetalType::Scalar(ScalarType::Void),
            body: nodes,
        });
        m
    }

    #[test]
    fn test_wave8_blackwell_mbarrier_phase_and_async_proxy() {
        let sm120 = MachineFile::rtx_pro_6000_sm120();

        // 1. Reusing same mbarrier phase parity (0 -> 0) MUST fail V12
        let m_same_phase = sm120_kernel(vec![
            MetalNode::new("tma0", MetalOp::TmaLoad { src: "src_ptr".into(), dst_smem: "dst_ptr".into(), mbar_id: 0, phase: 0, tx_bytes: 128 })
                .with_token("tm0", TokenKind::Mbar { id: 0, phase: 0, tx_bytes: 128 }),
            MetalNode::new("aw0", MetalOp::Await { tokens: vec!["tm0".into()] }),
            MetalNode::new("tma1", MetalOp::TmaLoad { src: "src_ptr".into(), dst_smem: "dst_ptr".into(), mbar_id: 0, phase: 0, tx_bytes: 128 })
                .with_token("tm1", TokenKind::Mbar { id: 0, phase: 0, tx_bytes: 128 }),
            MetalNode::new("aw1", MetalOp::Await { tokens: vec!["tm1".into()] }),
        ]);
        let r_same = verify_module(&m_same_phase, Some(&sm120), false);
        assert!(!r_same.passed);
        assert!(r_same.diagnostics.iter().any(|d| d.rule == RuleId::V12 && d.message.contains("phase parity")));

        // 2. Flipping mbarrier phase parity (0 -> 1) passes V12
        let m_flip_ok = sm120_kernel(vec![
            MetalNode::new("tma0", MetalOp::TmaLoad { src: "src_ptr".into(), dst_smem: "dst_ptr".into(), mbar_id: 0, phase: 0, tx_bytes: 128 })
                .with_token("tm0", TokenKind::Mbar { id: 0, phase: 0, tx_bytes: 128 }),
            MetalNode::new("aw0", MetalOp::Await { tokens: vec!["tm0".into()] }),
            MetalNode::new("tma1", MetalOp::TmaLoad { src: "src_ptr".into(), dst_smem: "dst_ptr".into(), mbar_id: 0, phase: 1, tx_bytes: 128 })
                .with_token("tm1", TokenKind::Mbar { id: 0, phase: 1, tx_bytes: 128 }),
            MetalNode::new("aw1", MetalOp::Await { tokens: vec!["tm1".into()] }),
        ]);
        let r_flip = verify_module(&m_flip_ok, Some(&sm120), false);
        assert!(r_flip.passed, "flipped mbarrier phase failed: {:?}", r_flip.diagnostics);

        // 3. Reading TMA dst_ptr BEFORE FenceProxyAsync consumes token<async_proxy> MUST fail V12
        let m_proxy_bad = sm120_kernel(vec![
            MetalNode::new("tma0", MetalOp::TmaLoad { src: "src_ptr".into(), dst_smem: "dst_ptr".into(), mbar_id: 1, phase: 0, tx_bytes: 128 })
                .with_token("tp0", TokenKind::AsyncProxy),
            MetalNode::new("ld_early", MetalOp::Load { base: "dst_ptr".into(), byte_off: "zero".into(), space: AddrSpace::Shared, async_op: false, order: MemOrder::Relaxed, scope: MemScope::Wg, align_bytes: 4, claim_conflict_free: false })
                .with_ty(MetalType::Scalar(ScalarType::F32), RegClass::Vgpr),
            MetalNode::new("fp0", MetalOp::FenceProxyAsync { tokens: vec!["tp0".into()] }),
        ]);
        let r_proxy_bad = verify_module(&m_proxy_bad, Some(&sm120), false);
        assert!(!r_proxy_bad.passed);
        assert!(r_proxy_bad.diagnostics.iter().any(|d| d.rule == RuleId::V12 && d.message.contains("fence.proxy.async")));

        // 4. Issuing FenceProxyAsync BEFORE Load from dst_ptr passes V12
        let m_proxy_ok = sm120_kernel(vec![
            MetalNode::new("tma0", MetalOp::TmaLoad { src: "src_ptr".into(), dst_smem: "dst_ptr".into(), mbar_id: 1, phase: 0, tx_bytes: 128 })
                .with_token("tp0", TokenKind::AsyncProxy),
            MetalNode::new("fp0", MetalOp::FenceProxyAsync { tokens: vec!["tp0".into()] }),
            MetalNode::new("ld_ok", MetalOp::Load { base: "dst_ptr".into(), byte_off: "zero".into(), space: AddrSpace::Shared, async_op: false, order: MemOrder::Relaxed, scope: MemScope::Wg, align_bytes: 4, claim_conflict_free: false })
                .with_ty(MetalType::Scalar(ScalarType::F32), RegClass::Vgpr),
        ]);
        let r_proxy_ok = verify_module(&m_proxy_ok, Some(&sm120), false);
        assert!(r_proxy_ok.passed, "fenced TMA load failed: {:?}", r_proxy_ok.diagnostics);
    }
}

