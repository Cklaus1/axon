//! Pure-Rust microsecond static security & bug-pattern linter (Pillar E #45).
//!
//! Scans Python, Rust, and TypeScript source code entirely in memory with zero
//! I/O, zero environment lookups, and zero authority operations (`I031`).
//!
//! Rules enforced:
//! - Banned unsafe APIs:
//!   - Python: `eval(`, `exec(`, `os.system(`, `shell=True`, `pickle.loads`
//!   - Rust: `unsafe {` without an adjacent `SAFETY:` comment
//!   - TypeScript: `eval(`, `new Function(`
//! - Bug patterns:
//!   - Python: bare `except:`
//!   - Python/Rust/TS: unbounded `while True:` / `while true {` / `while (true)`
//!     without `break` or `return`
//! - Hardcoded secret prefixes (all languages, including inside string literals):
//!   - `sk-ant-` (Anthropic API keys)
//!   - `AKIA` (AWS Access Key IDs)
//!   - `ghp_` (GitHub personal access tokens)

use std::time::Instant;

use serde_json::{json, Value};

use crate::error::{ForgeError, Result};

/// Supported source languages for the static invariant linter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LintLang {
    Python,
    Rust,
    TypeScript,
}

impl LintLang {
    /// Parses a wire language identifier (`"python"`, `"rust"`, `"ts"`, etc.).
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "python" | "py" => Ok(Self::Python),
            "rust" | "rs" => Ok(Self::Rust),
            "ts" | "typescript" | "tsx" | "js" | "javascript" => Ok(Self::TypeScript),
            other => Err(ForgeError::refused(
                "static_lint",
                "lang",
                format!("unsupported lang {other:?}; expected python, rust, or ts"),
            )),
        }
    }

    /// Canonical wire name of the language.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Python => "python",
            Self::Rust => "rust",
            Self::TypeScript => "ts",
        }
    }
}

/// Severity level of a static linter finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LintSeverity {
    Error,
    Warning,
}

impl LintSeverity {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warning => "warning",
        }
    }
}

/// One static security or bug-pattern finding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LintFinding {
    pub rule_id: &'static str,
    pub severity: LintSeverity,
    pub line: usize,
    pub column: usize,
    pub message: String,
    pub snippet: String,
}

impl LintFinding {
    pub fn to_value(&self) -> Value {
        json!({
            "rule_id": self.rule_id,
            "severity": self.severity.as_str(),
            "line": self.line,
            "column": self.column,
            "message": self.message,
            "snippet": self.snippet,
        })
    }
}

/// Aggregate result of scanning one source buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LintReport {
    pub lang: LintLang,
    pub clean: bool,
    pub findings: Vec<LintFinding>,
    pub lines_scanned: usize,
    pub bytes_scanned: usize,
    pub elapsed_us: u64,
    pub elapsed_ns: u64,
}

impl LintReport {
    /// Strict canonical-profile JSON representation (integers only, no floats).
    pub fn to_value(&self) -> Value {
        let error_count = self
            .findings
            .iter()
            .filter(|f| f.severity == LintSeverity::Error)
            .count();
        let warning_count = self
            .findings
            .iter()
            .filter(|f| f.severity == LintSeverity::Warning)
            .count();
        let findings: Vec<Value> = self.findings.iter().map(LintFinding::to_value).collect();
        json!({
            "schema": "axon.forge-intel.static-lint/1",
            "is_admission": false,
            "lang": self.lang.as_str(),
            "clean": self.clean,
            "error_count": error_count,
            "warning_count": warning_count,
            "finding_count": self.findings.len(),
            "lines_scanned": self.lines_scanned,
            "bytes_scanned": self.bytes_scanned,
            "elapsed_us": self.elapsed_us,
            "elapsed_ns": self.elapsed_ns,
            "findings": findings,
        })
    }
}

#[inline]
fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn trim_snippet(line: &str) -> String {
    let trimmed = line.trim();
    if trimmed.len() <= 160 {
        trimmed.to_string()
    } else {
        let mut end = 160;
        while end > 0 && !trimmed.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}...", &trimmed[..end])
    }
}

/// Produces code-only lines (comments and string literal contents replaced with
/// spaces so byte column offsets remain 1:1 with the raw lines).
fn blank_python_comments_and_strings(raw_lines: &[&str]) -> Vec<String> {
    let mut out = Vec::with_capacity(raw_lines.len());
    let mut triple_delim: Option<u8> = None;

    for &line in raw_lines {
        let bytes = line.as_bytes();
        let mut buf = vec![b' '; bytes.len()];
        let mut i = 0usize;
        while i < bytes.len() {
            if let Some(delim) = triple_delim {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if i + 2 < bytes.len()
                    && bytes[i] == delim
                    && bytes[i + 1] == delim
                    && bytes[i + 2] == delim
                {
                    triple_delim = None;
                    i += 3;
                } else {
                    i += 1;
                }
                continue;
            }

            let b = bytes[i];
            if b == b'#' {
                break;
            }
            if b == b'"' || b == b'\'' {
                if i + 2 < bytes.len() && bytes[i + 1] == b && bytes[i + 2] == b {
                    triple_delim = Some(b);
                    i += 3;
                    continue;
                }
                // Single-line string literal.
                let delim = b;
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == delim {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                continue;
            }
            buf[i] = b;
            i += 1;
        }
        // Safe because we only kept original bytes or ASCII spaces; if a multi-byte
        // UTF-8 sequence appeared outside comments/strings it is preserved intact.
        out.push(String::from_utf8_lossy(&buf).into_owned());
    }
    out
}

/// Produces code-only lines for Rust or TypeScript (comments and string
/// contents blanked with spaces while preserving 1:1 column offsets).
fn blank_c_style_comments_and_strings(raw_lines: &[&str], nested_block: bool, is_ts: bool) -> Vec<String> {
    let mut out = Vec::with_capacity(raw_lines.len());
    let mut block_depth: usize = 0;
    let mut in_template_str = false;

    for &line in raw_lines {
        let bytes = line.as_bytes();
        let mut buf = vec![b' '; bytes.len()];
        let mut i = 0usize;
        while i < bytes.len() {
            if block_depth > 0 {
                if nested_block && i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    block_depth += 1;
                    i += 2;
                } else if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    block_depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            if in_template_str {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'`' {
                    in_template_str = false;
                }
                i += 1;
                continue;
            }

            let b = bytes[i];
            if i + 1 < bytes.len() && b == b'/' && bytes[i + 1] == b'/' {
                break;
            }
            if i + 1 < bytes.len() && b == b'/' && bytes[i + 1] == b'*' {
                block_depth = 1;
                i += 2;
                continue;
            }
            if b == b'"' || (is_ts && b == b'\'') {
                let delim = b;
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == delim {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                continue;
            }
            if is_ts && b == b'`' {
                in_template_str = true;
                i += 1;
                continue;
            }
            if !is_ts && b == b'\'' {
                // Rust char literal vs lifetime (`'a`).
                if i + 2 < bytes.len() && bytes[i + 1] == b'\\' {
                    i += 2;
                    while i < bytes.len() && bytes[i] != b'\'' {
                        i += 1;
                    }
                    if i < bytes.len() {
                        i += 1;
                    }
                    continue;
                }
                if i + 2 < bytes.len() && bytes[i + 2] == b'\'' {
                    i += 3;
                    continue;
                }
            }
            buf[i] = b;
            i += 1;
        }
        out.push(String::from_utf8_lossy(&buf).into_owned());
    }
    out
}

/// Finds all occurrences of a whole-word identifier followed immediately (or
/// after horizontal whitespace) by `suffix`.
fn find_call_occurrences(code_line: &str, ident: &str, allow_dot_prefix: Option<&str>) -> Vec<usize> {
    let bytes = code_line.as_bytes();
    let needle = ident.as_bytes();
    let mut hits = Vec::new();
    let mut pos = 0usize;

    while pos + needle.len() <= bytes.len() {
        let Some(rel) = code_line[pos..].find(ident) else {
            break;
        };
        let idx = pos + rel;
        let before_ok = if idx == 0 {
            true
        } else {
            let prev = bytes[idx - 1];
            if is_ident_byte(prev) {
                false
            } else if prev == b'.' {
                match allow_dot_prefix {
                    Some(prefix) => code_line[..idx].ends_with(prefix),
                    None => false,
                }
            } else {
                true
            }
        };
        if before_ok {
            let mut after = idx + needle.len();
            while after < bytes.len() && (bytes[after] == b' ' || bytes[after] == b'\t') {
                after += 1;
            }
            if after < bytes.len() && bytes[after] == b'(' {
                hits.push(idx);
            }
        }
        pos = idx + needle.len();
    }
    hits
}

/// Finds occurrences of `lhs.rhs` (optionally requiring `(` after).
fn find_dotted_api(code_line: &str, lhs: &str, rhs: &str, require_paren: bool) -> Vec<usize> {
    let bytes = code_line.as_bytes();
    let mut hits = Vec::new();
    let pattern = format!("{lhs}.{rhs}");
    let mut pos = 0usize;
    while pos + pattern.len() <= bytes.len() {
        let Some(rel) = code_line[pos..].find(&pattern) else {
            break;
        };
        let idx = pos + rel;
        let before_ok = idx == 0 || (!is_ident_byte(bytes[idx - 1]) && bytes[idx - 1] != b'.');
        let end = idx + pattern.len();
        let after_ok = if require_paren {
            let mut k = end;
            while k < bytes.len() && (bytes[k] == b' ' || bytes[k] == b'\t') {
                k += 1;
            }
            k < bytes.len() && bytes[k] == b'('
        } else {
            end == bytes.len() || !is_ident_byte(bytes[end])
        };
        if before_ok && after_ok {
            hits.push(idx);
        }
        pos = end;
    }
    hits
}

/// Finds `shell=True` (with optional spaces around `=`).
fn find_shell_true(code_line: &str) -> Vec<usize> {
    let bytes = code_line.as_bytes();
    let mut hits = Vec::new();
    let mut pos = 0usize;
    while pos + 5 <= bytes.len() {
        let Some(rel) = code_line[pos..].find("shell") else {
            break;
        };
        let idx = pos + rel;
        let before_ok = idx == 0 || !is_ident_byte(bytes[idx - 1]);
        if before_ok {
            let mut k = idx + 5;
            while k < bytes.len() && (bytes[k] == b' ' || bytes[k] == b'\t') {
                k += 1;
            }
            if k < bytes.len() && bytes[k] == b'=' && bytes.get(k + 1) != Some(&b'=') {
                k += 1;
                while k < bytes.len() && (bytes[k] == b' ' || bytes[k] == b'\t') {
                    k += 1;
                }
                if code_line[k..].starts_with("True") {
                    let end = k + 4;
                    if end == bytes.len() || !is_ident_byte(bytes[end]) {
                        hits.push(idx);
                    }
                }
            }
        }
        pos = idx + 5;
    }
    hits
}

/// Checks if a sanitized code line contains a whole-word keyword (`break` or `return`).
fn contains_whole_word(code_line: &str, word: &str) -> bool {
    let bytes = code_line.as_bytes();
    let mut pos = 0usize;
    while pos + word.len() <= bytes.len() {
        let Some(rel) = code_line[pos..].find(word) else {
            break;
        };
        let idx = pos + rel;
        let before_ok = idx == 0 || (!is_ident_byte(bytes[idx - 1]) && bytes[idx - 1] != b'.');
        let end = idx + word.len();
        let after_ok = end == bytes.len() || !is_ident_byte(bytes[end]);
        if before_ok && after_ok {
            return true;
        }
        pos = end;
    }
    false
}

/// Computes visual indentation width (tab = 4 spaces).
fn leading_indent(line: &str) -> usize {
    let mut indent = 0usize;
    for b in line.bytes() {
        match b {
            b' ' => indent += 1,
            b'\t' => indent += 4,
            _ => break,
        }
    }
    indent
}

/// Detects a bare `except:` on a sanitized Python line. Returns byte offset if matched.
fn find_bare_except(code_line: &str) -> Option<usize> {
    let trimmed = code_line.trim_start();
    if !trimmed.starts_with("except") {
        return None;
    }
    let offset = code_line.len() - trimmed.len();
    let rest = &trimmed[6..];
    if rest.starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_') {
        return None;
    }
    let after_ws = rest.trim_start();
    if after_ws.starts_with(':') {
        Some(offset)
    } else {
        None
    }
}

/// Detects `while True:` (or `while (True):`) on a sanitized Python line.
/// Returns `(byte_offset, rest_after_colon)` if matched.
fn find_python_while_true(code_line: &str) -> Option<(usize, &str)> {
    let trimmed = code_line.trim_start();
    if !trimmed.starts_with("while") {
        return None;
    }
    let offset = code_line.len() - trimmed.len();
    let rest = &trimmed[5..];
    if rest.is_empty() || is_ident_byte(rest.as_bytes()[0]) {
        return None;
    }
    let mut cond = rest.trim_start();
    let wrapped = if let Some(inner) = cond.strip_prefix('(') {
        cond = inner.trim_start();
        true
    } else {
        false
    };
    let after_true = cond.strip_prefix("True")?;
    if after_true.starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_') {
        return None;
    }
    let mut tail = after_true.trim_start();
    if wrapped {
        tail = tail.strip_prefix(')')?.trim_start();
    }
    let after_colon = tail.strip_prefix(':')?;
    Some((offset, after_colon))
}

/// Scans all raw lines (including string literals) for hardcoded secret prefixes.
fn scan_secrets(raw_lines: &[&str], findings: &mut Vec<LintFinding>) {
    for (idx, &raw) in raw_lines.iter().enumerate() {
        let line_no = idx + 1;
        let bytes = raw.as_bytes();

        // 1. Anthropic key prefix `sk-ant-`
        if let Some(col) = raw.find("sk-ant-") {
            findings.push(LintFinding {
                rule_id: "secret.anthropic_key",
                severity: LintSeverity::Error,
                line: line_no,
                column: col + 1,
                message: "Hardcoded Anthropic API key pattern (`sk-ant-`) detected".to_string(),
                snippet: trim_snippet(raw),
            });
        }

        // 2. AWS Access Key ID prefix `AKIA` followed by >= 4 uppercase/digit chars
        let mut pos = 0usize;
        while pos + 4 <= bytes.len() {
            let Some(rel) = raw[pos..].find("AKIA") else {
                break;
            };
            let start = pos + rel;
            let before_ok = start == 0 || !is_ident_byte(bytes[start - 1]);
            let tail_alnum = raw[start + 4..]
                .bytes()
                .take_while(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
                .count();
            if before_ok && tail_alnum >= 4 {
                findings.push(LintFinding {
                    rule_id: "secret.aws_access_key",
                    severity: LintSeverity::Error,
                    line: line_no,
                    column: start + 1,
                    message: "Hardcoded AWS Access Key ID pattern (`AKIA...`) detected".to_string(),
                    snippet: trim_snippet(raw),
                });
                break;
            }
            pos = start + 4;
        }

        // 3. GitHub Personal Access Token prefix `ghp_`
        let mut gpos = 0usize;
        while gpos + 4 <= bytes.len() {
            let Some(rel) = raw[gpos..].find("ghp_") else {
                break;
            };
            let start = gpos + rel;
            let before_ok = start == 0 || !is_ident_byte(bytes[start - 1]);
            if before_ok {
                findings.push(LintFinding {
                    rule_id: "secret.github_pat",
                    severity: LintSeverity::Error,
                    line: line_no,
                    column: start + 1,
                    message: "Hardcoded GitHub personal access token pattern (`ghp_`) detected"
                        .to_string(),
                    snippet: trim_snippet(raw),
                });
                break;
            }
            gpos = start + 4;
        }
    }
}

fn scan_python(raw_lines: &[&str], findings: &mut Vec<LintFinding>) {
    let code_lines = blank_python_comments_and_strings(raw_lines);

    for (idx, code) in code_lines.iter().enumerate() {
        let line_no = idx + 1;
        let raw = raw_lines[idx];

        for col in find_call_occurrences(code, "eval", Some("builtins.")) {
            findings.push(LintFinding {
                rule_id: "unsafe_api.eval",
                severity: LintSeverity::Error,
                line: line_no,
                column: col + 1,
                message: "Banned unsafe API `eval(` in Python source".to_string(),
                snippet: trim_snippet(raw),
            });
        }
        for col in find_call_occurrences(code, "exec", Some("builtins.")) {
            findings.push(LintFinding {
                rule_id: "unsafe_api.exec",
                severity: LintSeverity::Error,
                line: line_no,
                column: col + 1,
                message: "Banned unsafe API `exec(` in Python source".to_string(),
                snippet: trim_snippet(raw),
            });
        }
        for col in find_dotted_api(code, "os", "system", true) {
            findings.push(LintFinding {
                rule_id: "unsafe_api.os_system",
                severity: LintSeverity::Error,
                line: line_no,
                column: col + 1,
                message: "Banned unsafe API `os.system(` in Python source".to_string(),
                snippet: trim_snippet(raw),
            });
        }
        for col in find_shell_true(code) {
            findings.push(LintFinding {
                rule_id: "unsafe_api.shell_true",
                severity: LintSeverity::Error,
                line: line_no,
                column: col + 1,
                message: "Banned subprocess `shell=True` invocation".to_string(),
                snippet: trim_snippet(raw),
            });
        }
        for col in find_dotted_api(code, "pickle", "loads", false) {
            findings.push(LintFinding {
                rule_id: "unsafe_api.pickle_loads",
                severity: LintSeverity::Error,
                line: line_no,
                column: col + 1,
                message: "Banned unsafe deserialization API `pickle.loads`".to_string(),
                snippet: trim_snippet(raw),
            });
        }
        if let Some(col) = find_bare_except(code) {
            findings.push(LintFinding {
                rule_id: "bug.bare_except",
                severity: LintSeverity::Warning,
                line: line_no,
                column: col + 1,
                message: "Bare `except:` catches SystemExit/KeyboardInterrupt; specify exception type"
                    .to_string(),
                snippet: trim_snippet(raw),
            });
        }

        if let Some((col, after_colon)) = find_python_while_true(code) {
            let inline = after_colon.trim();
            let has_exit = if !inline.is_empty() {
                contains_whole_word(inline, "break") || contains_whole_word(inline, "return")
            } else {
                let while_indent = leading_indent(code);
                let mut found_exit = false;
                let mut nested_def_indent: Option<usize> = None;
                for body_line in &code_lines[idx + 1..] {
                    if body_line.trim().is_empty() {
                        continue;
                    }
                    let indent = leading_indent(body_line);
                    if indent <= while_indent {
                        break;
                    }
                    if let Some(def_ind) = nested_def_indent {
                        if indent > def_ind {
                            continue;
                        }
                        nested_def_indent = None;
                    }
                    let trimmed_body = body_line.trim_start();
                    if trimmed_body.starts_with("def ")
                        || trimmed_body.starts_with("async def ")
                        || trimmed_body.starts_with("class ")
                    {
                        nested_def_indent = Some(indent);
                        continue;
                    }
                    if contains_whole_word(body_line, "break")
                        || contains_whole_word(body_line, "return")
                    {
                        found_exit = true;
                        break;
                    }
                }
                found_exit
            };
            if !has_exit {
                findings.push(LintFinding {
                    rule_id: "bug.unbounded_while_true",
                    severity: LintSeverity::Error,
                    line: line_no,
                    column: col + 1,
                    message: "`while True:` loop has no `break` or `return` statement".to_string(),
                    snippet: trim_snippet(raw),
                });
            }
        }
    }
}

/// Checks if line `idx` in Rust source has a `SAFETY:` comment on the same line
/// or on immediately preceding comment/blank lines (up to 5 lines above).
fn has_rust_safety_comment(raw_lines: &[&str], idx: usize) -> bool {
    let contains_safety = |s: &str| -> bool {
        let lower = s.to_ascii_lowercase();
        (lower.contains("//") || lower.contains("/*") || lower.trim_start().starts_with('*'))
            && lower.contains("safety:")
    };

    if contains_safety(raw_lines[idx]) {
        return true;
    }

    let mut back = idx;
    let mut checked = 0usize;
    while back > 0 && checked < 5 {
        back -= 1;
        checked += 1;
        let trimmed = raw_lines[back].trim();
        if trimmed.is_empty() {
            continue;
        }
        if contains_safety(trimmed) {
            return true;
        }
        if trimmed.starts_with("//")
            || trimmed.starts_with("/*")
            || trimmed.starts_with('*')
            || trimmed.ends_with("*/")
        {
            continue;
        }
        break;
    }
    false
}

/// Scans a brace-delimited block starting from `(start_line, open_brace_col)`
/// for whole-word `break` or `return`.
fn brace_block_has_exit(code_lines: &[String], start_line: usize, open_brace_col: usize) -> bool {
    let mut depth: i32 = 0;
    for (line_offset, line) in code_lines[start_line..].iter().enumerate() {
        let start_col = if line_offset == 0 { open_brace_col } else { 0 };
        let slice = &line[start_col..];
        let mut seg_start = 0usize;
        for (i, b) in slice.bytes().enumerate() {
            if b == b'{' {
                depth += 1;
                if depth == 1 {
                    seg_start = i + 1;
                }
            } else if b == b'}' {
                if depth == 1 {
                    let seg = &slice[seg_start..i];
                    if contains_whole_word(seg, "break") || contains_whole_word(seg, "return") {
                        return true;
                    }
                    return false;
                }
                depth -= 1;
            }
        }
        if depth >= 1 {
            let check_seg = if line_offset == 0 {
                &slice[seg_start..]
            } else {
                slice
            };
            if contains_whole_word(check_seg, "break") || contains_whole_word(check_seg, "return") {
                return true;
            }
        }
    }
    false
}

fn scan_rust(raw_lines: &[&str], findings: &mut Vec<LintFinding>) {
    let code_lines = blank_c_style_comments_and_strings(raw_lines, true, false);

    for (idx, code) in code_lines.iter().enumerate() {
        let line_no = idx + 1;
        let raw = raw_lines[idx];
        let bytes = code.as_bytes();

        // 1. `unsafe {` without adjacent `SAFETY:` comment
        let mut pos = 0usize;
        while pos + 6 <= bytes.len() {
            let Some(rel) = code[pos..].find("unsafe") else {
                break;
            };
            let start = pos + rel;
            let before_ok = start == 0 || !is_ident_byte(bytes[start - 1]);
            let after_kw = start + 6;
            let after_kw_ok = after_kw == bytes.len() || !is_ident_byte(bytes[after_kw]);
            if before_ok && after_kw_ok {
                let mut k = after_kw;
                while k < bytes.len() && (bytes[k] == b' ' || bytes[k] == b'\t') {
                    k += 1;
                }
                if k < bytes.len() && bytes[k] == b'{' && !has_rust_safety_comment(raw_lines, idx) {
                    findings.push(LintFinding {
                        rule_id: "unsafe_api.rust_unsafe_no_safety_comment",
                        severity: LintSeverity::Error,
                        line: line_no,
                        column: start + 1,
                        message: "`unsafe {` block missing adjacent `// SAFETY:` justification comment"
                            .to_string(),
                        snippet: trim_snippet(raw),
                    });
                }
            }
            pos = after_kw;
        }

        // 2. `while true {` without `break`/`return`
        if let Some(rel) = code.find("while") {
            let before_ok = rel == 0 || !is_ident_byte(bytes[rel - 1]);
            if before_ok {
                let rest = code[rel + 5..].trim_start();
                if let Some(after_true) = rest.strip_prefix("true") {
                    if after_true.trim_start().starts_with('{') {
                        if let Some(brace_pos) = code[rel..].find('{') {
                            if !brace_block_has_exit(&code_lines, idx, rel + brace_pos) {
                                findings.push(LintFinding {
                                    rule_id: "bug.unbounded_while_true",
                                    severity: LintSeverity::Error,
                                    line: line_no,
                                    column: rel + 1,
                                    message: "`while true {` loop has no `break` or `return`"
                                        .to_string(),
                                    snippet: trim_snippet(raw),
                                });
                            }
                        }
                    }
                }
            }
        }
    }
}

fn scan_typescript(raw_lines: &[&str], findings: &mut Vec<LintFinding>) {
    let code_lines = blank_c_style_comments_and_strings(raw_lines, false, true);

    for (idx, code) in code_lines.iter().enumerate() {
        let line_no = idx + 1;
        let raw = raw_lines[idx];
        let bytes = code.as_bytes();

        for col in find_call_occurrences(code, "eval", Some("globalThis.")) {
            findings.push(LintFinding {
                rule_id: "unsafe_api.eval",
                severity: LintSeverity::Error,
                line: line_no,
                column: col + 1,
                message: "Banned unsafe API `eval(` in TypeScript source".to_string(),
                snippet: trim_snippet(raw),
            });
        }

        // `new Function(`
        let mut pos = 0usize;
        while pos + 3 <= bytes.len() {
            let Some(rel) = code[pos..].find("new") else {
                break;
            };
            let start = pos + rel;
            let before_ok = start == 0 || !is_ident_byte(bytes[start - 1]);
            let mut k = start + 3;
            if before_ok && k < bytes.len() && (bytes[k] == b' ' || bytes[k] == b'\t') {
                while k < bytes.len() && (bytes[k] == b' ' || bytes[k] == b'\t') {
                    k += 1;
                }
                if code[k..].starts_with("Function") {
                    let mut m = k + 8;
                    while m < bytes.len() && (bytes[m] == b' ' || bytes[m] == b'\t') {
                        m += 1;
                    }
                    if m < bytes.len() && bytes[m] == b'(' {
                        findings.push(LintFinding {
                            rule_id: "unsafe_api.new_function",
                            severity: LintSeverity::Error,
                            line: line_no,
                            column: start + 1,
                            message: "Banned dynamic code execution `new Function(` in TypeScript"
                                .to_string(),
                            snippet: trim_snippet(raw),
                        });
                    }
                }
            }
            pos = start + 3;
        }

        // `while (true)` without `break` or `return`
        if let Some(rel) = code.find("while") {
            let before_ok = rel == 0 || !is_ident_byte(bytes[rel - 1]);
            if before_ok {
                let rest = code[rel + 5..].trim_start();
                if let Some(inner) = rest.strip_prefix('(') {
                    if let Some(after_true) = inner.trim_start().strip_prefix("true") {
                        if let Some(after_close) = after_true.trim_start().strip_prefix(')') {
                            if after_close.trim_start().starts_with('{') {
                                if let Some(brace_pos) = code[rel..].find('{') {
                                    if !brace_block_has_exit(&code_lines, idx, rel + brace_pos) {
                                        findings.push(LintFinding {
                                            rule_id: "bug.unbounded_while_true",
                                            severity: LintSeverity::Error,
                                            line: line_no,
                                            column: rel + 1,
                                            message: "`while (true)` loop has no `break` or `return`"
                                                .to_string(),
                                            snippet: trim_snippet(raw),
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Runs all static security and bug-pattern invariants over `code`.
pub fn lint_source(code: &str, lang: LintLang) -> LintReport {
    let t0 = Instant::now();
    let raw_lines: Vec<&str> = code.lines().collect();
    let mut findings = Vec::new();

    match lang {
        LintLang::Python => scan_python(&raw_lines, &mut findings),
        LintLang::Rust => scan_rust(&raw_lines, &mut findings),
        LintLang::TypeScript => scan_typescript(&raw_lines, &mut findings),
    }
    scan_secrets(&raw_lines, &mut findings);

    findings.sort_by_key(|f| (f.line, f.column, f.rule_id));

    let elapsed = t0.elapsed();
    LintReport {
        lang,
        clean: findings.is_empty(),
        findings,
        lines_scanned: raw_lines.len(),
        bytes_scanned: code.len(),
        elapsed_us: elapsed.as_micros() as u64,
        elapsed_ns: elapsed.as_nanos() as u64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_detects_all_banned_apis_bare_except_secrets_and_while_true() {
        let bad_py = r#"
import os, pickle, subprocess

API_KEY = "sk-ant-api03-secret-token-value"
AWS_KEY = "AKIAIOSFODNN7EXAMPLE"
GH_PAT  = "ghp_1234567890abcdefghijklmnopqrstuv"

def bad(user_input, data):
    x = eval(user_input)
    exec("a = 1")
    os.system("ls -la")
    subprocess.run("echo hi", shell = True)
    obj = pickle.loads(data)
    try:
        return obj
    except:
        pass
    while True:
        x = x + 1
"#;
        let report = lint_source(bad_py, LintLang::Python);
        assert!(!report.clean);
        let rules: Vec<&str> = report.findings.iter().map(|f| f.rule_id).collect();
        for expected in [
            "secret.anthropic_key",
            "secret.aws_access_key",
            "secret.github_pat",
            "unsafe_api.eval",
            "unsafe_api.exec",
            "unsafe_api.os_system",
            "unsafe_api.shell_true",
            "unsafe_api.pickle_loads",
            "bug.bare_except",
            "bug.unbounded_while_true",
        ] {
            assert!(
                rules.contains(&expected),
                "missing expected rule {expected}; got {rules:?}"
            );
        }
        // Canonical JSON safety check (no floats!)
        let val = report.to_value();
        assert_eq!(val["is_admission"], json!(false));
        assert!(axon_canonical::canonical_bytes(&val).is_ok());
    }

    #[test]
    fn python_clean_code_and_comments_strings_do_not_false_positive() {
        let clean_py = r#"
"""
Docstring mentioning eval(x), exec(y), os.system("x"), while True:
"""
import subprocess

def safe_fn(model, items):
    # Do not call eval(x) or pickle.loads(y) or bare except:
    note = "eval(1) exec(2) os.system('x') shell=True pickle.loads(b)"
    model.eval()
    subprocess.run(["echo", "ok"], shell=False)
    try:
        while True:
            if not items:
                break
            items.pop()
    except ValueError:
        return note
    return "ok"
"#;
        let report = lint_source(clean_py, LintLang::Python);
        assert!(
            report.clean,
            "expected clean Python report, got {:?}",
            report.findings
        );
    }

    #[test]
    fn rust_unsafe_requires_safety_comment() {
        let bad_rs = r#"
fn bad(ptr: *const u8) -> u8 {
    unsafe { *ptr }
}
fn bad_loop() {
    while true {
        let _x = 1;
    }
}
"#;
        let bad_report = lint_source(bad_rs, LintLang::Rust);
        assert!(!bad_report.clean);
        let rules: Vec<&str> = bad_report.findings.iter().map(|f| f.rule_id).collect();
        assert!(rules.contains(&"unsafe_api.rust_unsafe_no_safety_comment"));
        assert!(rules.contains(&"bug.unbounded_while_true"));

        let good_rs = r#"
fn good(ptr: *const u8) -> u8 {
    // SAFETY: caller guarantees ptr is valid and aligned.
    unsafe { *ptr }
}
fn good_inline(ptr: *const u8) -> u8 {
    unsafe { *ptr } // SAFETY: valid pointer
}
fn good_loop(mut n: u32) -> u32 {
    while true {
        if n == 0 {
            return 0;
        }
        n -= 1;
    }
    n
}
"#;
        let good_report = lint_source(good_rs, LintLang::Rust);
        assert!(
            good_report.clean,
            "expected clean Rust report, got {:?}",
            good_report.findings
        );
    }

    #[test]
    fn typescript_detects_eval_new_function_while_true_and_secrets() {
        let bad_ts = r#"
const token = "ghp_secretTokenValue999";
function run(src: string) {
    eval(src);
    const fnObj = new Function("return 42");
    while (true) {
        fnObj();
    }
}
"#;
        let report = lint_source(bad_ts, LintLang::TypeScript);
        let rules: Vec<&str> = report.findings.iter().map(|f| f.rule_id).collect();
        assert!(rules.contains(&"secret.github_pat"));
        assert!(rules.contains(&"unsafe_api.eval"));
        assert!(rules.contains(&"unsafe_api.new_function"));
        assert!(rules.contains(&"bug.unbounded_while_true"));
    }

    #[test]
    fn static_linter_runs_in_microseconds() {
        let sample = "def f(x):\n    return x + 1\n".repeat(40);
        // Warm up once, then measure 100 runs.
        let _ = lint_source(&sample, LintLang::Python);
        let mut total_ns: u64 = 0;
        let iters = 100u64;
        for _ in 0..iters {
            let r = lint_source(&sample, LintLang::Python);
            assert!(r.clean);
            total_ns += r.elapsed_ns;
        }
        let avg_us = (total_ns as f64) / (iters as f64) / 1000.0;
        eprintln!(
            "static_linter benchmark (80-line Python, {iters} runs): avg={avg_us:.2}us"
        );
        assert!(
            avg_us < 2000.0,
            "expected microsecond-scale static lint latency, got avg={avg_us:.2}us"
        );
    }
}
