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

pub use error::{PolyglotError, Result};
pub use frontend_c::{compile_c_to_bitcode, parse_c_signatures};
pub use frontend_python::parse_python;
pub use frontend_rust::{
    compile_rust_to_bitcode, parse_rust_signatures, synthesize_rust_cabi_trampolines,
};
pub use frontend_ts::parse_typescript;
pub use ir::{
    BinOp, CapabilityTier, Expr, ExternDecl, Param, PolyFunction, PolyModule, PolyType, SourceLang,
    Stmt, StructDef, StructField, UnaryOp,
};
pub use llvm_emit::emit_llvm_ir;
pub use loader::NativeLibrary;
pub use lto::{InlineReport, LtoArtifact, LtoConfig, LtoPipeline, SourceUnit};
pub use meta_bridge::lower_semantic_module_json;
