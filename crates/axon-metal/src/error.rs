use thiserror::Error;

use crate::verify::VerifyDiagnostic;

#[derive(Debug, Error)]
pub enum MetalError {
    #[error("parse error at line {line}, col {col}: {msg}")]
    ParseError { line: usize, col: usize, msg: String },

    #[error("static verifier rejected module with {0} diagnostic(s)")]
    VerificationFailed(usize, Vec<VerifyDiagnostic>),

    #[error("schedule precondition failed: {0}")]
    SchedulePrecondition(String),

    #[error("layout error: {0}")]
    LayoutError(String),

    #[error("emission error ({target}): {msg}")]
    EmitError { target: String, msg: String },

    #[error("refines equivalence failed (wrong_acc={wrong_acc}): {msg}")]
    EquivalenceFailed { wrong_acc: usize, msg: String },

    #[error("polyglot bridge error: {0}")]
    Polyglot(#[from] axon_polyglot::PolyglotError),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, MetalError>;
