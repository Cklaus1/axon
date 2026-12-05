pub mod error;
pub mod frontend_c;
pub mod frontend_python;
pub mod frontend_rust;
pub mod frontend_ts;
pub mod ir;
pub mod llvm_emit;
pub mod loader;
pub mod lto;
pub mod meta_bridge;
pub mod tier3a_outline;
pub mod tier3b_closed_world;

pub use error::{PolyglotError, Result};
pub use frontend_c::{compile_c_to_bitcode, parse_c_signatures};
pub use frontend_python::parse_python;
pub use frontend_rust::{
    compile_rust_to_bitcode, parse_rust_signatures, synthesize_rust_cabi_trampolines,
};
pub use frontend_ts::parse_typescript;
pub use ir::{
    BinOp, CapabilityTier, EnumDef, EnumVariant, Expr, ExternDecl, MatchArm, Param, PolyFunction,
    PolyModule, PolyType, SourceLang, Stmt, StructDef, StructField, UnaryOp,
};
pub use llvm_emit::emit_llvm_ir;
pub use loader::NativeLibrary;
pub use lto::{InlineReport, LtoArtifact, LtoConfig, LtoPipeline, SourceUnit};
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
