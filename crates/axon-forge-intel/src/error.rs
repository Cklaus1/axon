//! The crate error type shared by every module (FI-1).
//!
//! "Refuses" in `tasks/forge-intel-spec.md` means: one of these values, no
//! partial output, and the next valid call succeeds. The variants separate the
//! layer that refused, because a caller reacts differently to each: a
//! [`ForgeError::Schema`] refusal means the bytes are not the contract at all,
//! a [`ForgeError::Semantic`] refusal means a schema-valid document breaks a
//! rule the prose adds.

use std::fmt;

use serde_json::{json, Value};

/// The result type of every fallible function in this crate.
pub type Result<T> = std::result::Result<T, ForgeError>;

/// Every refusal this crate can return.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ForgeError {
    /// The text is not strict canonical-profile JSON: a duplicate key, a float,
    /// an unsafe integer, excess depth or size, or malformed input
    /// (`axon_canonical::parse_value` refused it).
    Json(String),
    /// Schema layer: the document is not what the PKG schema accepts.
    Schema {
        /// The contract kind, for example `forge-primitive-manifest`.
        kind: &'static str,
        /// Where, as `$`, `$.a.b` or `$.a[0].b`.
        path: String,
        /// What was found and what the schema requires.
        message: String,
    },
    /// Semantic layer: the document is schema-valid and breaks a rule that the
    /// prose requires and the schema does not carry.
    Semantic {
        /// The contract kind.
        kind: &'static str,
        /// Where, in the same form as [`ForgeError::Schema::path`].
        path: String,
        /// The rule that failed.
        message: String,
    },
    /// An operation refused its input. `field` names the offending input.
    Refused {
        /// The operation, for example `strategy.map` or `pathway.rewrite`.
        operation: &'static str,
        /// The input field or argument that caused the refusal.
        field: String,
        /// Why.
        reason: String,
    },
    /// The operation needs a model host or another owner (spec section 4) and
    /// is not computed by this build.
    HostRequired {
        /// The operation.
        operation: &'static str,
        /// What is missing, with the `FI-9x` row that owns it.
        reason: String,
    },
    /// A child process could not be run to an outcome the caller can use.
    Process(String),
    /// A file or directory operation failed (the CLI and the harnesses only).
    Io(String),
    /// The command line was malformed.
    Usage(String),
}

impl ForgeError {
    /// A schema-layer refusal.
    pub fn schema(kind: &'static str, path: impl Into<String>, message: impl Into<String>) -> Self {
        ForgeError::Schema {
            kind,
            path: path.into(),
            message: message.into(),
        }
    }

    /// A semantic-layer refusal.
    pub fn semantic(
        kind: &'static str,
        path: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        ForgeError::Semantic {
            kind,
            path: path.into(),
            message: message.into(),
        }
    }

    /// An operation refusal naming the offending field.
    pub fn refused(
        operation: &'static str,
        field: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        ForgeError::Refused {
            operation,
            field: field.into(),
            reason: reason.into(),
        }
    }

    /// A "host required" refusal.
    pub fn host_required(operation: &'static str, reason: impl Into<String>) -> Self {
        ForgeError::HostRequired {
            operation,
            reason: reason.into(),
        }
    }

    /// The `forge-intel` exit code for this error: 2 for usage, 3 for every
    /// refusal.
    pub fn exit_code(&self) -> i32 {
        match self {
            ForgeError::Usage(_) => 2,
            ForgeError::Json(_)
            | ForgeError::Schema { .. }
            | ForgeError::Semantic { .. }
            | ForgeError::Refused { .. }
            | ForgeError::HostRequired { .. }
            | ForgeError::Process(_)
            | ForgeError::Io(_) => 3,
        }
    }

    /// The refusal as a JSON record, what `forge-intel` prints on stderr:
    /// `error` names the variant, `message` is the display text, and the
    /// variant's own fields follow.
    pub fn to_value(&self) -> Value {
        let message = self.to_string();
        match self {
            ForgeError::Json(_) => json!({"error": "json", "message": message}),
            ForgeError::Schema { kind, path, .. } => {
                json!({"error": "schema", "message": message, "kind": kind, "path": path})
            }
            ForgeError::Semantic { kind, path, .. } => {
                json!({"error": "semantic", "message": message, "kind": kind, "path": path})
            }
            ForgeError::Refused {
                operation,
                field,
                reason,
            } => json!({
                "error": "refused",
                "message": message,
                "operation": operation,
                "field": field,
                "reason": reason,
            }),
            ForgeError::HostRequired { operation, reason } => json!({
                "error": "host_required",
                "message": message,
                "operation": operation,
                "reason": reason,
            }),
            ForgeError::Process(_) => json!({"error": "process", "message": message}),
            ForgeError::Io(_) => json!({"error": "io", "message": message}),
            ForgeError::Usage(_) => json!({"error": "usage", "message": message}),
        }
    }
}

impl fmt::Display for ForgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ForgeError::Json(m) => write!(f, "not strict JSON: {m}"),
            ForgeError::Schema {
                kind,
                path,
                message,
            } => write!(f, "{kind}: schema: {path}: {message}"),
            ForgeError::Semantic {
                kind,
                path,
                message,
            } => write!(f, "{kind}: semantic: {path}: {message}"),
            ForgeError::Refused {
                operation,
                field,
                reason,
            } => write!(f, "{operation}: refused: {field}: {reason}"),
            ForgeError::HostRequired { operation, reason } => {
                write!(f, "{operation}: host required: {reason}")
            }
            ForgeError::Process(m) => write!(f, "process: {m}"),
            ForgeError::Io(m) => write!(f, "io: {m}"),
            ForgeError::Usage(m) => write!(f, "usage: {m}"),
        }
    }
}

impl std::error::Error for ForgeError {}

impl From<axon_canonical::CanonError> for ForgeError {
    fn from(e: axon_canonical::CanonError) -> Self {
        ForgeError::Json(e.to_string())
    }
}
