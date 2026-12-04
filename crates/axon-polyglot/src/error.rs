use thiserror::Error;

#[derive(Debug, Error)]
pub enum PolyglotError {
    #[error("lex error in {lang} at line {line}, col {col}: {msg}")]
    LexError {
        lang: String,
        line: usize,
        col: usize,
        msg: String,
    },

    #[error("parse error in {lang} at line {line}, col {col}: {msg}")]
    ParseError {
        lang: String,
        line: usize,
        col: usize,
        msg: String,
    },

    #[error("type error in function '{function}': {msg}")]
    TypeError { function: String, msg: String },

    #[error("LLVM IR codegen error: {0}")]
    CodegenError(String),

    #[error("toolchain command '{cmd}' failed (exit={code:?}): {stderr}")]
    ToolchainError {
        cmd: String,
        code: Option<i32>,
        stderr: String,
    },

    #[error("LTO link error: {0}")]
    LinkError(String),

    #[error("native library loader error: {0}")]
    LoadError(String),

    #[error("I/O error: {0}")]
    IoError(#[from] std::io::Error),

    #[error("JSON serialization error: {0}")]
    JsonError(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, PolyglotError>;
