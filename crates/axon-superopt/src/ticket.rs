use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum TicketError {
    #[error("I/O error reading/writing ticket file: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON parse error on line {line}: {source}")]
    JsonLine {
        line: usize,
        source: serde_json::Error,
    },
    #[error("unsupported or invalid C signature '{0}'")]
    InvalidSignature(String),
    #[error("ticket validation failed: {0}")]
    Validation(String),
}

/// Source language of the kernel to superoptimize.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceLang {
    #[serde(alias = "C", alias = "c99", alias = "c11")]
    C,
    #[serde(alias = "ll", alias = "llvm", alias = "LLVM", alias = "llvm-ir")]
    LlvmIr,
    #[serde(alias = "rs", alias = "Rust")]
    Rust,
}

impl SourceLang {
    pub fn file_extension(&self) -> &'static str {
        match self {
            SourceLang::C => "c",
            SourceLang::LlvmIr => "ll",
            SourceLang::Rust => "rs",
        }
    }
}

/// Supported native C ABI kernel signatures (Tier 0 + Tier 1 + Tier 2) for differential verification and ABBA benchmarking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KernelSignature {
    // Tier 0 (raw i64/f64)
    /// `int64_t fn(int64_t)`
    ScalarI64,
    /// `int64_t fn(int64_t, int64_t)`
    BinaryI64,
    /// `int64_t fn(const int64_t*, int64_t)`
    ArrayI64Reduce,
    /// `double fn(const double*, int64_t)`
    ArrayF64Reduce,
    /// `void fn(const int64_t*, int64_t*, int64_t)`
    ArrayI64Transform,
    // Tier 1 (f32 DSP/ML, i32 token/index, &[u8]/&str byte scanners)
    /// `float fn(const float*, int64_t)`
    ArrayF32Reduce,
    /// `void fn(const float*, float*, int64_t)`
    ArrayF32Transform,
    /// `int64_t fn(const uint8_t*, int64_t)`
    BytesScanI64,
    /// `int64_t fn(const int32_t*, int64_t)`
    ArrayI32Reduce,
    // Tier 2 (arena/scratchpad-scoped byte/string transforms returning written len or -1 on error)
    /// `int64_t fn(const uint8_t*, int64_t, uint8_t*, int64_t)`
    ArenaBytesTransform,
}

impl KernelSignature {
    /// Parse a C function signature string into one of the supported ABI classes.
    ///
    /// Accepts flexible forms such as:
    /// - `int64_t foo(int64_t x)`
    /// - `(i64) -> i64`
    /// - `int64_t sum_pos(const int64_t *a, int64_t n)`
    /// - `double dot_sq(const double *a, int64_t n)`
    /// - `void transform(const int64_t *in, int64_t *out, int64_t n)`
    pub fn parse(sig: &str) -> Result<Self, TicketError> {
        let trimmed = sig.trim();
        if trimmed.is_empty() {
            return Err(TicketError::InvalidSignature(sig.to_string()));
        }

        // Support Rust/arrow shorthand syntax like `(const i64*, i64) -> i64`
        if let Some((args_part, ret_part)) = trimmed.split_once("->") {
            let ret = normalize_type(ret_part);
            let args = split_args(args_part)?;
            return classify_signature(&ret, &args, sig);
        }

        // Standard C declaration syntax: `<ret> <name>(<args>)` or `<ret> (<args>)`
        let open = trimmed
            .find('(')
            .ok_or_else(|| TicketError::InvalidSignature(sig.to_string()))?;
        let close = trimmed
            .rfind(')')
            .ok_or_else(|| TicketError::InvalidSignature(sig.to_string()))?;
        if close < open {
            return Err(TicketError::InvalidSignature(sig.to_string()));
        }

        let before_paren = trimmed[..open].trim();
        let args_raw = &trimmed[open + 1..close];

        // Return type is before the function identifier (or all of before_paren if unnamed).
        let ret_raw = extract_return_type(before_paren);
        let ret = normalize_type(&ret_raw);
        let args = split_args(args_raw)?;

        classify_signature(&ret, &args, sig)
    }

    pub fn canonical_c_signature(&self, fn_name: &str) -> String {
        match self {
            KernelSignature::ScalarI64 => format!("int64_t {fn_name}(int64_t x)"),
            KernelSignature::BinaryI64 => format!("int64_t {fn_name}(int64_t a, int64_t b)"),
            KernelSignature::ArrayI64Reduce => {
                format!("int64_t {fn_name}(const int64_t *a, int64_t n)")
            }
            KernelSignature::ArrayF64Reduce => {
                format!("double {fn_name}(const double *a, int64_t n)")
            }
            KernelSignature::ArrayI64Transform => {
                format!("void {fn_name}(const int64_t *in, int64_t *out, int64_t n)")
            }
            KernelSignature::ArrayF32Reduce => {
                format!("float {fn_name}(const float *a, int64_t n)")
            }
            KernelSignature::ArrayF32Transform => {
                format!("void {fn_name}(const float *in, float *out, int64_t n)")
            }
            KernelSignature::BytesScanI64 => {
                format!("int64_t {fn_name}(const uint8_t *buf, int64_t n)")
            }
            KernelSignature::ArrayI32Reduce => {
                format!("int64_t {fn_name}(const int32_t *a, int64_t n)")
            }
            KernelSignature::ArenaBytesTransform => {
                format!("int64_t {fn_name}(const uint8_t *in_buf, int64_t in_len, uint8_t *out_buf, int64_t out_cap)")
            }
        }
    }

    pub fn capability_tier(&self) -> u8 {
        match self {
            KernelSignature::ScalarI64
            | KernelSignature::BinaryI64
            | KernelSignature::ArrayI64Reduce
            | KernelSignature::ArrayF64Reduce
            | KernelSignature::ArrayI64Transform => 0,
            KernelSignature::ArrayF32Reduce
            | KernelSignature::ArrayF32Transform
            | KernelSignature::BytesScanI64
            | KernelSignature::ArrayI32Reduce => 1,
            KernelSignature::ArenaBytesTransform => 2,
        }
    }
}

fn extract_return_type(before_paren: &str) -> String {
    let tokens: Vec<&str> = before_paren.split_whitespace().collect();
    if tokens.len() <= 1 {
        return before_paren.to_string();
    }
    // Drop trailing function name token, keeping qualifiers/pointers attached to return type.
    let last = tokens[tokens.len() - 1];
    let has_ident = last.chars().any(|c| c.is_ascii_alphanumeric() || c == '_');
    if has_ident && !is_type_keyword(last) {
        let mut prefix = tokens[..tokens.len() - 1].join(" ");
        // If last token started with '*', keep the stars on the return type.
        let leading_stars: String = last.chars().take_while(|&c| c == '*').collect();
        if !leading_stars.is_empty() {
            prefix.push_str(&leading_stars);
        }
        prefix
    } else {
        before_paren.to_string()
    }
}

fn is_type_keyword(tok: &str) -> bool {
    matches!(
        tok.trim_matches('*'),
        "void"
            | "int"
            | "long"
            | "short"
            | "char"
            | "signed"
            | "unsigned"
            | "double"
            | "float"
            | "int64_t"
            | "i64"
            | "int32_t"
            | "i32"
            | "uint32_t"
            | "u32"
            | "uint8_t"
            | "u8"
            | "f64"
            | "f32"
            | "size_t"
            | "ssize_t"
            | "usize"
            | "isize"
            | "const"
            | "__restrict__"
            | "restrict"
    )
}

fn split_args(raw: &str) -> Result<Vec<String>, TicketError> {
    let inner = raw.trim().trim_start_matches('(').trim_end_matches(')').trim();
    if inner.is_empty() || inner == "void" {
        return Ok(Vec::new());
    }
    Ok(inner
        .split(',')
        .map(|part| normalize_param_type(part))
        .collect())
}

fn normalize_param_type(param: &str) -> String {
    let cleaned = param
        .replace("__restrict__", " ")
        .replace("__restrict", " ")
        .replace("restrict", " ");
    let trimmed = cleaned.trim();
    // Separate stars cleanly
    let spaced = trimmed.replace('*', " * ");
    let mut tokens: Vec<&str> = spaced.split_whitespace().collect();
    // Remove trailing parameter name if present (not a type keyword and not '*')
    if tokens.len() >= 2 {
        let last = tokens[tokens.len() - 1];
        if last != "*" && !is_type_keyword(last) {
            tokens.pop();
        }
    }
    normalize_type(&tokens.join(" "))
}

fn normalize_type(raw: &str) -> String {
    let s = raw
        .replace("__restrict__", " ")
        .replace("__restrict", " ")
        .replace("restrict", " ");
    let s = s.replace('*', " * ");
    let tokens: Vec<&str> = s.split_whitespace().collect();

    let mut is_const = false;
    let mut ptr_depth = 0usize;
    let mut base_tokens = Vec::new();
    for tok in tokens {
        match tok {
            "const" => is_const = true,
            "*" => ptr_depth += 1,
            other => base_tokens.push(other),
        }
    }

    let base_joined = base_tokens.join(" ");
    let canonical_base = match base_joined.as_str() {
        "int64_t" | "i64" | "long" | "long long" | "long int" | "long long int" | "signed long"
        | "signed long long" | "ssize_t" | "size_t" | "usize" | "isize" => "i64",
        "int32_t" | "i32" | "int" | "signed int" => "i32",
        "uint8_t" | "u8" | "unsigned char" | "char" => "u8",
        "double" | "f64" => "f64",
        "float" | "f32" => "f32",
        "void" => "void",
        other => other,
    };

    let mut out = String::new();
    if is_const && ptr_depth > 0 {
        out.push_str("const ");
    }
    out.push_str(canonical_base);
    for _ in 0..ptr_depth {
        out.push('*');
    }
    out
}

fn classify_signature(
    ret: &str,
    args: &[String],
    original: &str,
) -> Result<KernelSignature, TicketError> {
    let arg_refs: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
    match (ret, arg_refs.as_slice()) {
        ("i64", ["i64"]) => Ok(KernelSignature::ScalarI64),
        ("i64", ["i64", "i64"]) => Ok(KernelSignature::BinaryI64),
        ("i64", ["const i64*", "i64"]) | ("i64", ["i64*", "i64"]) => {
            Ok(KernelSignature::ArrayI64Reduce)
        }
        ("f64", ["const f64*", "i64"]) | ("f64", ["f64*", "i64"]) => {
            Ok(KernelSignature::ArrayF64Reduce)
        }
        ("void", ["const i64*", "i64*", "i64"]) | ("void", ["i64*", "i64*", "i64"]) => {
            Ok(KernelSignature::ArrayI64Transform)
        }
        ("f32", ["const f32*", "i64"]) | ("f32", ["f32*", "i64"]) => {
            Ok(KernelSignature::ArrayF32Reduce)
        }
        ("void", ["const f32*", "f32*", "i64"]) | ("void", ["f32*", "f32*", "i64"]) => {
            Ok(KernelSignature::ArrayF32Transform)
        }
        ("i64", ["const u8*", "i64"]) | ("i64", ["u8*", "i64"]) => {
            Ok(KernelSignature::BytesScanI64)
        }
        ("i64", ["const i32*", "i64"]) | ("i64", ["i32*", "i64"]) => {
            Ok(KernelSignature::ArrayI32Reduce)
        }
        ("i64", ["const u8*", "i64", "u8*", "i64"]) | ("i64", ["u8*", "i64", "u8*", "i64"]) => {
            Ok(KernelSignature::ArenaBytesTransform)
        }
        _ => Err(TicketError::InvalidSignature(original.to_string())),
    }
}

fn default_min_speedup() -> f64 {
    1.05
}

fn default_max_fuzz_cases() -> usize {
    1024
}

fn default_goal() -> String {
    "minimize_latency".to_string()
}

fn default_source_lang() -> SourceLang {
    SourceLang::C
}

/// Experiment ticket compatible with `axon-meta-exec`'s `request_optimization_experiment` JSONL schema.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperimentTicket {
    /// Optional event/ticket type tag (e.g., `"request_optimization_experiment"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// Optional unique ticket identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ticket_id: Option<String>,
    /// Exported C symbol name to profile, verify, and optimize.
    pub fn_name: String,
    /// Source language (`"c"` or `"llvm_ir"`).
    #[serde(default = "default_source_lang")]
    pub source_lang: SourceLang,
    /// SHA-256 content hash of the input IR/source (empty string auto-computes from `source_code`).
    #[serde(default, alias = "input_ir_hash")]
    pub ir_sha256: String,
    /// Full compilable C or LLVM-IR source unit containing `fn_name`.
    pub source_code: String,
    /// C ABI function signature for `fn_name`.
    pub c_signature: String,
    /// Optimization objective (e.g., `"minimize_latency"`, `"branchless"`, `"simd"`, `"ilp"`).
    #[serde(default = "default_goal")]
    pub goal: String,
    /// Minimum paired ABBA speedup ratio required to promote a verified candidate.
    #[serde(default = "default_min_speedup")]
    pub min_speedup: f64,
    /// Number of randomized property fuzz cases (in addition to structured boundary cases).
    #[serde(default = "default_max_fuzz_cases")]
    pub max_fuzz_cases: usize,
    /// Optional maximum ULP tolerance for `double` reductions (default: 64 ULPs for FP reassociation).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_ulp: Option<u64>,
    /// Optional extra constraints map from `axon-meta-exec`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constraints: Option<serde_json::Value>,
}

impl ExperimentTicket {
    /// Construct a new C experiment ticket with computed `ir_sha256`.
    pub fn new_c(
        fn_name: impl Into<String>,
        c_signature: impl Into<String>,
        source_code: impl Into<String>,
        goal: impl Into<String>,
    ) -> Self {
        let source_code = source_code.into();
        let ir_sha256 = sha256_hex(source_code.as_bytes());
        Self {
            kind: Some("request_optimization_experiment".to_string()),
            ticket_id: None,
            fn_name: fn_name.into(),
            source_lang: SourceLang::C,
            ir_sha256,
            source_code,
            c_signature: c_signature.into(),
            goal: goal.into(),
            min_speedup: default_min_speedup(),
            max_fuzz_cases: default_max_fuzz_cases(),
            max_ulp: None,
            constraints: None,
        }
    }

    /// Return the canonical content-address key (`ir_sha256` if non-empty, else SHA-256 of `source_code`).
    pub fn effective_input_sha256(&self) -> String {
        if self.ir_sha256.trim().is_empty() {
            sha256_hex(self.source_code.as_bytes())
        } else {
            self.ir_sha256.trim().to_lowercase()
        }
    }

    /// Parse the declared C ABI signature.
    pub fn parsed_signature(&self) -> Result<KernelSignature, TicketError> {
        KernelSignature::parse(&self.c_signature)
    }

    /// Validate ticket fields before execution.
    pub fn validate(&self) -> Result<KernelSignature, TicketError> {
        if self.fn_name.trim().is_empty() {
            return Err(TicketError::Validation("fn_name must not be empty".into()));
        }
        if self.source_code.trim().is_empty() {
            return Err(TicketError::Validation(
                "source_code must not be empty".into(),
            ));
        }
        if !self.min_speedup.is_finite() || self.min_speedup <= 0.0 {
            return Err(TicketError::Validation(
                "min_speedup must be a finite positive number".into(),
            ));
        }
        self.parsed_signature()
    }
}

/// Compute lowercase hex SHA-256 digest of a byte slice.
pub fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hex::encode(hasher.finalize())
}

/// Parse newline-delimited JSONL experiment tickets (skipping empty and `#` comment lines).
pub fn parse_tickets_jsonl(content: &str) -> Result<Vec<ExperimentTicket>, TicketError> {
    let mut tickets = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut ticket: ExperimentTicket =
            serde_json::from_str(trimmed).map_err(|source| TicketError::JsonLine {
                line: idx + 1,
                source,
            })?;
        if ticket.ir_sha256.trim().is_empty() {
            ticket.ir_sha256 = sha256_hex(ticket.source_code.as_bytes());
        }
        tickets.push(ticket);
    }
    Ok(tickets)
}

/// Load experiment tickets from a JSONL file on disk.
pub fn load_tickets_jsonl(path: impl AsRef<Path>) -> Result<Vec<ExperimentTicket>, TicketError> {
    let content = fs::read_to_string(path)?;
    parse_tickets_jsonl(&content)
}

/// Append or write experiment tickets as JSONL.
pub fn write_tickets_jsonl(
    path: impl AsRef<Path>,
    tickets: &[ExperimentTicket],
) -> Result<(), TicketError> {
    let mut buf = String::new();
    for t in tickets {
        let line = serde_json::to_string(t).map_err(|source| TicketError::JsonLine {
            line: 0,
            source,
        })?;
        buf.push_str(&line);
        buf.push('\n');
    }
    fs::write(path, buf)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_supported_signatures() {
        assert_eq!(
            KernelSignature::parse("int64_t foo(int64_t x)").unwrap(),
            KernelSignature::ScalarI64
        );
        assert_eq!(
            KernelSignature::parse("(i64, i64) -> i64").unwrap(),
            KernelSignature::BinaryI64
        );
        assert_eq!(
            KernelSignature::parse("int64_t sum_pos(const int64_t *a, int64_t n)").unwrap(),
            KernelSignature::ArrayI64Reduce
        );
        assert_eq!(
            KernelSignature::parse("double sum_sq(const double *a, int64_t n)").unwrap(),
            KernelSignature::ArrayF64Reduce
        );
        assert_eq!(
            KernelSignature::parse("void xform(const int64_t *in, int64_t *out, int64_t n)")
                .unwrap(),
            KernelSignature::ArrayI64Transform
        );
    }
}
