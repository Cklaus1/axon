pub mod crate_superopt;
pub mod error;
pub mod frontend_axon;
pub mod frontend_c;
pub mod frontend_cil;
pub mod frontend_cpp;
pub mod frontend_go;
pub mod frontend_gpu_kernel;
pub mod frontend_jvm;
pub mod frontend_python;
pub mod frontend_rust;
pub mod frontend_sql;
pub mod frontend_ts;
pub mod full_program;
pub mod ir;
pub mod kfd_aql;
pub mod llvm_emit;
pub mod loader;
pub mod lto;
pub mod meta_bridge;
pub mod meta_build_driver;
pub mod native_c_pp;
pub mod native_elf64;
pub mod native_magic_div;
pub mod native_ptx;
pub mod native_rdna35;
pub mod native_ssa;
pub mod native_x86_64;
pub mod nvptx_emit;
pub mod tier3a_outline;
pub mod tier3b_closed_world;
pub mod tier3c1_raii_crate;
pub mod tier3c2_protocol_fastpath;
pub mod tier3c3_async_sm;
pub mod tier3c4_dyn_runtime;

pub use crate_superopt::{
    find_crate_root, find_workspace_root, optimize_crate_function_inplace,
    optimize_crate_function_inplace_with_extra, synthesize_crate_rust_candidates,
    CrateCandidateReport, CrateSuperoptOutcome,
};
pub use error::{PolyglotError, Result};
pub use frontend_axon::{parse_axon_file_to_poly_module, parse_axon_to_poly_module};
pub use frontend_c::{compile_c_to_bitcode, parse_c_signatures};
pub use frontend_cil::{
    encode_cil_binary_container, lower_cil_method, parse_cil_bytes, parse_cil_il_text,
    CilMethodSpec,
};
pub use frontend_cpp::{
    compile_cpp_to_bitcode, compile_cpp_to_llvm_ir, normalize_cpp_subset_to_c,
    parse_cpp_to_poly_module,
};
pub use frontend_go::{outline_go_hot_regions, parse_go};
pub use frontend_gpu_kernel::{
    detect_gpu_kernel_dialect, lower_gpu_kernel_all_targets, parse_gpu_kernel,
    synthesize_cpu_fallback_module, GpuKernelDialect, PortableGpuArtifacts,
};
pub use frontend_jvm::parse_jvm_class_bytes;
pub use frontend_python::parse_python;
pub use frontend_rust::{
    compile_rust_to_bitcode, compile_rust_to_llvm21_bitcode, parse_rust_signatures,
    sanitize_llvm23_ir_for_llvm21, synthesize_rust_cabi_trampolines,
};
pub use frontend_sql::{parse_sql_to_poly_module, ParsedSqlQuery, SqlAggKind};
pub use frontend_ts::parse_typescript;
pub use full_program::{
    compile_c_program, compile_python_program, compile_rust_workspace, compile_typescript_program,
    discover_c_project_in_dir, resolve_cargo_manifest, FullProgramOptions, FullProgramReceipt,
};
pub use ir::{
    BinOp, CapabilityTier, EnumDef, EnumVariant, Expr, ExternDecl, MatchArm, Param, PolyFunction,
    PolyModule, PolyType, SourceLang, Stmt, StructDef, StructField, UnaryOp,
};
pub use llvm_emit::emit_llvm_ir;
pub use loader::NativeLibrary;
pub use lto::{
    default_llvm_profdata_path, discover_rlibs_in_dir, InlineReport, LtoArtifact, LtoConfig,
    LtoMode, LtoPipeline, SourceUnit,
};
pub use meta_bridge::lower_semantic_module_json;
pub use tier3a_outline::{
    outline_python_hot_regions, outline_ts_hot_regions, wrap_function_with_deopt_guards,
    OutlineDisposition, OutlinePlan, OutlinedFnReport,
};
pub use tier3b_closed_world::{
    fuse_iterator_pipeline, lower_rust_iterator_fn_to_c, lower_stackless_generator,
    monomorphize_template, GenericFnTemplate, IterSource, IterStage, IterTerminal,
    IteratorPipeline, LoweredRustIterKernel, StacklessGeneratorSpec,
};
pub use tier3c1_raii_crate::{
    classify_tier3c1_signature, generate_raii_vec_f32_harness, optimize_tier3c1_auto,
    optimize_tier3c1_bytes_vec, optimize_tier3c1_mut_f32, optimize_tier3c1_vec_f32,
    run_tier3c1_vec_f32_differential_abba, synthesize_tier3c1_bytes_vec_candidates,
    synthesize_tier3c1_mut_f32_candidates, synthesize_tier3c1_vec_f32_candidates,
    Tier3C1AbbaReport, Tier3C1Family, Tier3C1SuperoptOutcome,
};
pub use tier3c2_protocol_fastpath::{
    canonicalize_json_keys, extract_balanced_json_object_swar, scan_sse_data_frames_swar,
    swar_find_any2, swar_find_any3, swar_find_byte, AsciiClassLut,
};
pub use tier3c3_async_sm::{lower_async_task_to_poll_sm, AsyncStep, AsyncTaskSpec};
pub use tier3c4_dyn_runtime::{
    emit_tier3c4_dyn_runtime_c, AxonDynVal, DYN_TAG_BOOL, DYN_TAG_DICT, DYN_TAG_ERR,
    DYN_TAG_FLOAT, DYN_TAG_INT, DYN_TAG_LIST, DYN_TAG_NULL,
};
pub use meta_build_driver::{
    gc_cache, inspect_cache, BuildUnitSpec, CacheGcReport, CacheStats, MetaBuildDriver,
    MetaBuildGraph, MetaBuildNode, MetaBuildReceipt, MetaExecStep, SuperoptBuildOptions,
};
pub use nvptx_emit::{
    compile_module_to_ptx, emit_nvptx_llvm_ir, verify_ptx_with_ptxas, PtxArtifact,
    PtxVerificationStats,
};
pub use native_c_pp::{parse_c_to_poly_module, preprocess_c};
pub use native_elf64::{
    build_relocatable_elf64_obj_bytes, build_static_elf64_bytes, write_relocatable_elf64_obj,
    write_static_elf64, ZeroLegacyReceipt,
};
pub use native_ptx::{emit_direct_ptx, DirectPtxArtifact};
pub use native_rdna35::{
    build_rdna35_bf16_gemv_kernel, build_rdna35_bf16_wmma_16x16x16_kernel,
    build_rdna35_bf16_wmma_lds_tiled_kernel, build_rdna35_int4_gemv_kernel,
    build_rdna35_bf16_gemv_m4_kernel, build_rdna35_int4_gemv_m4_kernel,
    build_rdna35_int4_k256_gemv_kernel, build_rdna35_int4_k256_gemv_m4_kernel,
    build_rdna35_gdn_ssm_m_kernel, build_rdna35_mxfp8_gemv_kernel, build_rdna35_nvfp4_gemv_kernel,
    build_rdna35_nvfp4_gemv_m2_kernel, build_rdna35_nvfp4_gemv_m4_kernel, compile_module_to_rdna35,
    AmdHsaKernelDescriptor, Rdna35Asm, Rdna35KernelArtifact,
};
pub use native_magic_div::{signed_magic_i64, SignedMagic64};
pub use native_ssa::{
    abba_superopt_i64_modules, egraph_optimize_pure_int_expr, lower_poly_to_ssa, run_ssa_gvn_dce,
    AbbaSuperoptReceipt, ExprEGraph, SsaFunction,
};
pub use native_x86_64::{
    compile_module_to_x86_64, optimize_poly_module, NativeJitModule, NativeX86Artifact,
};
pub use kfd_aql::{
    format_gfx_target_version, parse_kfd_node_properties, probe_kfd_gpus,
    submit_aql_packet_and_ring_doorbell, HsaAmdSignal, HsaKernelDispatchPacket, KfdGpuNode,
    KfdProbeReport,
};
