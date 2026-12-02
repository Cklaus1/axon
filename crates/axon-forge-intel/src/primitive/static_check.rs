//! Static AST/token-level invariant checker ForgePrimitive
//! (`forge.intel.static_invariant_checker@1`).
//!
//! Deterministically scans Python or Axon candidate source code for common
//! safety, purity, and correctness violations BEFORE running tests:
//! - `no_banned_apis`: refuses `eval(`, `exec(`, `__import__(`, `os.system(`,
//!   `subprocess.`, `pickle.loads(`, etc.
//! - `no_input_mutation`: detects in-place mutation of function parameter
//!   collections (`.sort(`, `.append(`, `.pop(`, `.clear(`, `.update(`, `param[...] =`).
//! - `no_bare_except`: detects bare `except:` clauses that silently swallow failures.
//! - `no_unbounded_loop`: detects `while True:` / `loop {` without a `break` or `return`.
//! - `require_return`: detects functions with no `return` statement.
//! - `no_float_equality`: detects `==` / `!=` directly involving decimal float literals.
//!
//! Comments and string literals are stripped before rule checks so prose/test
//! strings do not cause false positives.

use std::collections::{BTreeMap, BTreeSet};

use crate::contracts::ForgePrimitiveManifest;
use crate::error::Result;
use crate::primitive::{
    Applicability, Context, ExecutionResult, ForgePrimitive, Native, ResourceEstimate, TypedValue,
};
use crate::proc::CancelToken;

/// Capability revision implemented by this ForgePrimitive.
pub const CAPABILITY: &str = "forge.intel.static_invariant_checker@1";

/// Maximum accepted source length in bytes.
pub const MAX_SOURCE_BYTES: usize = 32_768;

const MANIFEST_JSON: &str = include_str!("../../manifests/static-invariant-checker.manifest.json");
const MODEL_JSON: &str =
    include_str!("../../manifests/static-invariant-checker.resource-model.json");
const SOURCE: &[u8] = include_bytes!("static_check.rs");

const VALID_RULES: [&str; 6] = [
    "no_banned_apis",
    "no_input_mutation",
    "no_bare_except",
    "no_unbounded_loop",
    "require_return",
    "no_float_equality",
];

/// Deterministic static invariant checker ForgePrimitive.
#[derive(Debug, Clone)]
pub struct StaticInvariantChecker {
    native: Native,
}

impl StaticInvariantChecker {
    /// Embedded checked-in manifest JSON.
    pub const MANIFEST_JSON: &'static str = MANIFEST_JSON;
    /// Embedded source bytes hashed by the manifest's `artifact_digest`.
    pub const SOURCE: &'static [u8] = SOURCE;

    /// Load the checked-in manifest and verify its `artifact_digest`.
    pub fn new() -> Result<Self> {
        Ok(Self {
            native: Native::load(CAPABILITY, MANIFEST_JSON, MODEL_JSON, SOURCE)?,
        })
    }
}

impl ForgePrimitive for StaticInvariantChecker {
    fn manifest(&self) -> &ForgePrimitiveManifest {
        &self.native.manifest
    }

    fn supports(&self, input: &TypedValue, _context: &Context) -> Applicability {
        match parse_input(input) {
            Some((lang, src, rules))
                if matches!(lang, "python" | "axon")
                    && src.len() <= MAX_SOURCE_BYTES
                    && !rules.is_empty()
                    && rules.iter().all(|r| VALID_RULES.contains(&r.as_str())) =>
            {
                Applicability::Applicable
            }
            _ => Applicability::Unsupported,
        }
    }

    fn estimate(&self, input: &TypedValue, context: &Context) -> ResourceEstimate {
        self.native.estimate(self.supports(input, context))
    }

    fn execute(
        &self,
        input: &TypedValue,
        context: &Context,
        cancellation: &CancelToken,
    ) -> ExecutionResult {
        let app = self.supports(input, context);
        self.native.execute(app, context, cancellation, || {
            let (lang, src, rules) = parse_input(input)?;
            let (violations, steps) = check_source(lang, src, &rules);
            let mut out = BTreeMap::new();
            out.insert("passed".into(), TypedValue::Boolean(violations.is_empty()));
            out.insert(
                "violation_count".into(),
                TypedValue::Integer(violations.len() as i64),
            );
            let list = violations
                .into_iter()
                .map(|(rule, line, detail)| {
                    let mut rec = BTreeMap::new();
                    rec.insert("rule".into(), TypedValue::Text(rule));
                    rec.insert("line".into(), TypedValue::Integer(line as i64));
                    rec.insert("detail".into(), TypedValue::Text(detail));
                    TypedValue::Record(rec)
                })
                .collect();
            out.insert("violations".into(), TypedValue::List(list));
            Some((TypedValue::Record(out), steps))
        })
    }
}

fn parse_input(input: &TypedValue) -> Option<(&str, &str, Vec<String>)> {
    let TypedValue::Record(map) = input else {
        return None;
    };
    if map.len() != 3 {
        return None;
    }
    let TypedValue::Text(lang) = map.get("language")? else {
        return None;
    };
    let TypedValue::Text(src) = map.get("source")? else {
        return None;
    };
    let TypedValue::List(rule_vals) = map.get("rules")? else {
        return None;
    };
    let mut rules = Vec::with_capacity(rule_vals.len());
    for rv in rule_vals {
        let TypedValue::Text(s) = rv else {
            return None;
        };
        rules.push(s.clone());
    }
    Some((lang.as_str(), src.as_str(), rules))
}

/// Replace string literal contents and line comments with spaces, preserving line numbers.
fn strip_strings_and_comments(lang: &str, src: &str) -> Vec<String> {
    let comment_char = if lang == "python" { b'#' } else { b'/' };
    let mut lines = Vec::new();
    for raw_line in src.lines() {
        let bytes = raw_line.as_bytes();
        let mut cleaned = String::with_capacity(raw_line.len());
        let mut i = 0usize;
        let mut quote: Option<u8> = None;
        while i < bytes.len() {
            let b = bytes[i];
            if let Some(q) = quote {
                if b == b'\\' && i + 1 < bytes.len() {
                    cleaned.push(' ');
                    cleaned.push(' ');
                    i += 2;
                    continue;
                }
                cleaned.push(' ');
                if b == q {
                    quote = None;
                }
                i += 1;
            } else if b == b'"' || b == b'\'' {
                quote = Some(b);
                cleaned.push(' ');
                i += 1;
            } else if comment_char == b'#' && b == b'#' {
                break;
            } else if comment_char == b'/' && b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                break;
            } else {
                cleaned.push(b as char);
                i += 1;
            }
        }
        lines.push(cleaned);
    }
    lines
}

fn extract_param_names(lang: &str, lines: &[String]) -> BTreeSet<String> {
    let mut params = BTreeSet::new();
    let kw = if lang == "python" { "def " } else { "fn " };
    for line in lines {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix(kw) {
            if let (Some(open), Some(close)) = (rest.find('('), rest.rfind(')')) {
                if close > open {
                    for part in rest[open + 1..close].split(',') {
                        let p = part
                            .split(':')
                            .next()
                            .unwrap_or("")
                            .split('=')
                            .next()
                            .unwrap_or("")
                            .trim()
                            .trim_start_matches('*');
                        if !p.is_empty()
                            && p != "self"
                            && p.bytes()
                                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                        {
                            params.insert(p.to_string());
                        }
                    }
                }
            }
        }
    }
    params
}

fn has_float_literal_eq(line: &str) -> bool {
    let bytes = line.as_bytes();
    let has_eq = line.contains("==") || line.contains("!=");
    if !has_eq {
        return false;
    }
    for i in 1..bytes.len().saturating_sub(1) {
        if bytes[i] == b'.' && bytes[i - 1].is_ascii_digit() && bytes[i + 1].is_ascii_digit() {
            return true;
        }
    }
    false
}

fn check_source(
    lang: &str,
    src: &str,
    rules: &[String],
) -> (Vec<(String, usize, String)>, u64) {
    let rule_set: BTreeSet<&str> = rules.iter().map(String::as_str).collect();
    let lines = strip_strings_and_comments(lang, src);
    let params = extract_param_names(lang, &lines);
    let mut violations = Vec::new();
    let mut steps = lines.len() as u64 + 1;

    const BANNED_APIS: [&str; 7] = [
        "eval(",
        "exec(",
        "__import__(",
        "os.system(",
        "subprocess.",
        "pickle.loads(",
        "marshal.loads(",
    ];
    const MUTATING_METHODS: [&str; 8] = [
        ".sort(",
        ".append(",
        ".extend(",
        ".insert(",
        ".pop(",
        ".remove(",
        ".clear(",
        ".update(",
    ];

    let mut has_any_fn = false;
    let mut has_any_return = false;
    let mut has_break_or_return = false;
    let mut unbounded_loop_lines = Vec::new();

    for (idx, line) in lines.iter().enumerate() {
        let lineno = idx + 1;
        let trimmed = line.trim();
        steps += 1;

        if trimmed.starts_with("def ") || trimmed.starts_with("fn ") {
            has_any_fn = true;
        }
        if trimmed.starts_with("return") || trimmed.contains(" return ") {
            has_any_return = true;
            has_break_or_return = true;
        }
        if trimmed == "break" || trimmed.starts_with("break ") || trimmed.contains(" break") {
            has_break_or_return = true;
        }

        if rule_set.contains("no_banned_apis") {
            for api in BANNED_APIS {
                if trimmed.contains(api) {
                    violations.push((
                        "no_banned_apis".into(),
                        lineno,
                        format!("disallowed API call `{api}`"),
                    ));
                }
            }
        }

        if rule_set.contains("no_bare_except")
            && (trimmed == "except:" || trimmed.starts_with("except: "))
        {
            violations.push((
                "no_bare_except".into(),
                lineno,
                "bare `except:` swallows unexpected errors".into(),
            ));
        }

        if rule_set.contains("no_input_mutation") {
            for p in &params {
                for meth in MUTATING_METHODS {
                    let pat = format!("{p}{meth}");
                    if trimmed.contains(&pat) {
                        violations.push((
                            "no_input_mutation".into(),
                            lineno,
                            format!("in-place mutation of input parameter `{p}` via `{meth}`"),
                        ));
                    }
                }
                let sub_pat = format!("{p}[");
                if let Some(pos) = trimmed.find(&sub_pat) {
                    let after = &trimmed[pos..];
                    if let Some(eq) = after.find('=') {
                        let next_ch = after.as_bytes().get(eq + 1).copied();
                        let prev_ch = eq.checked_sub(1).and_then(|k| after.as_bytes().get(k).copied());
                        if next_ch != Some(b'=')
                            && !matches!(prev_ch, Some(b'!' | b'<' | b'>' | b'='))
                        {
                            violations.push((
                                "no_input_mutation".into(),
                                lineno,
                                format!("in-place subscript assignment on input parameter `{p}`"),
                            ));
                        }
                    }
                }
            }
        }

        if rule_set.contains("no_unbounded_loop")
            && (trimmed.starts_with("while True:")
                || trimmed.starts_with("while true")
                || trimmed.starts_with("loop {"))
        {
            unbounded_loop_lines.push(lineno);
        }

        if rule_set.contains("no_float_equality") && has_float_literal_eq(trimmed) {
            violations.push((
                "no_float_equality".into(),
                lineno,
                "direct equality comparison against a float literal".into(),
            ));
        }
    }

    if rule_set.contains("no_unbounded_loop") && !has_break_or_return {
        for lineno in unbounded_loop_lines {
            violations.push((
                "no_unbounded_loop".into(),
                lineno,
                "unbounded loop without `break` or `return`".into(),
            ));
        }
    }

    if rule_set.contains("require_return") && has_any_fn && !has_any_return {
        violations.push((
            "require_return".into(),
            1,
            "function declared without any `return` statement".into(),
        ));
    }

    (violations, steps)
}
