//! Automatic Mid-Thought Interception Router (Forge Primitives v2 Pillar 3).
//!
//! Instead of static bucket routing (`if bucket == "exact_math"`),
//! [`PrimitiveRouter`] inspects arbitrary prompts, mid-reasoning snippets, or
//! structured tool payloads, extracts candidate structured subproblems (exact
//! arithmetic/rational expressions, boolean CNF/SAT formulas, or typed JSON
//! inputs matching built-in or dynamically mounted WASM plugins), probes each
//! primitive's `supports(input)` applicability guard in microseconds, executes
//! the matching primitive, verifies its [`ProofWitness`], and returns an
//! [`InterceptionHit`] — falling back cleanly to neural Cortex Wave branches
//! whenever no primitive is applicable.

use serde_json::{json, Value};

use crate::contracts::ExecutionStatus;
use crate::primitive::witness::{build_builtin_witness, verify_witness, ProofWitness};
use crate::primitive::{Applicability, Context, ExecutionResult, Table, TypedValue};
use crate::proc::CancelToken;

/// Successful deterministic interception by a Forge Primitive.
#[derive(Debug, Clone)]
pub struct InterceptionHit {
    pub capability: String,
    pub matched_by: String,
    pub extracted_input: Value,
    pub result: ExecutionResult,
    pub witness: Option<ProofWitness>,
    pub witness_verified: bool,
}

impl InterceptionHit {
    /// Render the interception hit as canonical JSON.
    pub fn to_value(&self) -> Value {
        json!({
            "intercepted": true,
            "capability": self.capability,
            "matched_by": self.matched_by,
            "extracted_input": self.extracted_input,
            "status": self.result.status.as_str(),
            "output": self.result.output.as_ref().map(TypedValue::to_json),
            "steps_used": self.result.steps_used,
            "witness": self.witness.as_ref().map(ProofWitness::to_value),
            "witness_verified": self.witness_verified,
        })
    }
}

/// Zero-authority automatic interception router over a [`Table`] of Forge Primitives.
pub struct PrimitiveRouter<'a> {
    table: &'a Table,
}

impl<'a> PrimitiveRouter<'a> {
    /// Create a router probing every primitive (built-in and dynamic WASM) in `table`.
    pub fn new(table: &'a Table) -> Self {
        Self { table }
    }

    /// Probe every primitive's `supports(input)` guard and execute the first applicable one.
    pub fn intercept_structured(
        &self,
        input: &TypedValue,
        context: &Context,
        cancel: &CancelToken,
    ) -> Option<InterceptionHit> {
        for cap in self.table.capabilities() {
            let cap_str = cap.to_string();
            let Ok(prim) = self.table.lookup(&cap_str) else {
                continue;
            };
            if prim.supports(input, context) != Applicability::Applicable {
                continue;
            }
            let mut res = prim.execute(input, context, cancel);
            if res.status != ExecutionStatus::Success {
                continue;
            }
            let in_json = input.to_json();
            let witness = res.witness.clone().or_else(|| {
                res.output
                    .as_ref()
                    .and_then(|o| build_builtin_witness(&cap_str, &in_json, &o.to_json()))
            });
            let witness_verified = witness.as_ref().is_some_and(verify_witness);
            if res.witness.is_none() {
                res.witness = witness.clone();
            }
            return Some(InterceptionHit {
                capability: cap_str,
                matched_by: "structured_applicability_guard".into(),
                extracted_input: in_json,
                result: res,
                witness,
                witness_verified,
            });
        }
        None
    }

    /// Automatically detect and intercept structured subproblems embedded in an
    /// arbitrary natural-language prompt or mid-stream reasoning snippet.
    ///
    /// Probes:
    /// 1. Boolean CNF/SAT formulas (`(x1 | x2) & (~x1 | x3) ...`) -> `constraint_solver@1`
    /// 2. Exact rational/modular arithmetic expressions -> `exact_calculator@1`
    /// 3. Embedded structured JSON payloads matching any built-in or dynamic WASM primitive.
    pub fn intercept_prompt(
        &self,
        prompt: &str,
        context: &Context,
        cancel: &CancelToken,
    ) -> Option<InterceptionHit> {
        // 1. CNF/SAT formula detection (e.g. `(x1 | x2) & (~x1 | x3)`)
        if let Some((num_vars, clauses)) = extract_cnf_formula(prompt) {
            let payload = json!({
                "mode": "sat",
                "num_vars": num_vars,
                "clauses": clauses,
            });
            if let Ok(tv) = TypedValue::from_json(&payload) {
                if let Some(mut hit) = self.intercept_structured(&tv, context, cancel) {
                    hit.matched_by = "prompt_cnf_interception".into();
                    return Some(hit);
                }
            }
        }

        // 2. Exact arithmetic expression detection inside backticks (only when prompt asks for exact math evaluation)
        let low = prompt.to_ascii_lowercase();
        let looks_like_exact_math = low.contains("solve_exact")
            || low.contains("exact reduced rational")
            || low.contains("exact rational")
            || low.contains("exact value");
        if looks_like_exact_math {
            for candidate_expr in extract_backtick_segments(prompt) {
                if let Some(norm) = normalize_math_expr(&candidate_expr) {
                    let payload = json!({"expression": norm});
                    if let Ok(tv) = TypedValue::from_json(&payload) {
                        if let Some(mut hit) = self.intercept_structured(&tv, context, cancel) {
                            hit.matched_by = "prompt_exact_math_interception".into();
                            return Some(hit);
                        }
                    }
                }
            }
        }

        // 3. Embedded JSON object matching any primitive (including dynamically loaded WASM plugins).
        //    If the prompt names a specific mounted capability (or its short suffix), prefer it first.
        let lower_prompt = prompt.to_ascii_lowercase();
        let preferred_cap: Option<String> = self
            .table
            .capabilities()
            .into_iter()
            .map(|c| c.to_string())
            .find(|cap| {
                let base = cap.split('@').next().unwrap_or(cap).to_ascii_lowercase();
                let short = base.rsplit('.').next().unwrap_or(&base);
                let tail = short.strip_prefix("compiled_").unwrap_or(short);
                lower_prompt.contains(&base)
                    || lower_prompt.contains(short)
                    || (!tail.is_empty() && lower_prompt.contains(&tail.replace('_', " ")))
            });

        let mut json_candidates = extract_backtick_segments(prompt);
        // Stage-1 v3 scanner: also extract top-level balanced `{...}` JSON objects
        // directly from messy prose / mid-thought streams (e.g. `<<PRIMITIVE:{"array":[...]}>>`).
        for inline in extract_balanced_json_objects(prompt) {
            if !json_candidates.contains(&inline) {
                json_candidates.push(inline);
            }
        }

        for seg in json_candidates {
            let trimmed = seg.trim();
            if trimmed.starts_with('{') && trimmed.ends_with('}') {
                if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
                    if let Ok(tv) = TypedValue::from_json(&val) {
                        if let Some(ref pref) = preferred_cap {
                            if let Ok(prim) = self.table.lookup(pref) {
                                if prim.supports(&tv, context) == Applicability::Applicable {
                                    let mut res = prim.execute(&tv, context, cancel);
                                    if res.status == ExecutionStatus::Success {
                                        let in_json = tv.to_json();
                                        let witness = res.witness.clone().or_else(|| {
                                            res.output.as_ref().and_then(|o| {
                                                build_builtin_witness(pref, &in_json, &o.to_json())
                                            })
                                        });
                                        let witness_verified =
                                            witness.as_ref().is_some_and(verify_witness);
                                        if res.witness.is_none() {
                                            res.witness = witness.clone();
                                        }
                                        return Some(InterceptionHit {
                                            capability: pref.clone(),
                                            matched_by: "prompt_json_interception".into(),
                                            extracted_input: in_json,
                                            result: res,
                                            witness,
                                            witness_verified,
                                        });
                                    }
                                }
                            }
                        }
                        if let Some(mut hit) = self.intercept_structured(&tv, context, cancel) {
                            hit.matched_by = "prompt_json_interception".into();
                            return Some(hit);
                        }
                    }
                }
            }
        }

        // Stage-1 v3 fallback: detect inline `<<EXACT: ...>>` mid-thought marker.
        if let Some(start) = prompt.find("<<EXACT:") {
            let rest = &prompt[start + 8..];
            if let Some(end) = rest.find(">>") {
                if let Some(norm) = normalize_math_expr(rest[..end].trim()) {
                    let payload = json!({"expression": norm});
                    if let Ok(tv) = TypedValue::from_json(&payload) {
                        if let Some(mut hit) = self.intercept_structured(&tv, context, cancel) {
                            hit.matched_by = "mid_thought_exact_marker".into();
                            return Some(hit);
                        }
                    }
                }
            }
        }

        None
    }
}

#[inline(always)]
fn swar_eq_mask(word: u64, byte: u8) -> u64 {
    let splat = (byte as u64).wrapping_mul(0x0101_0101_0101_0101u64);
    let x = word ^ splat;
    x.wrapping_sub(0x0101_0101_0101_0101u64) & !x & 0x8080_8080_8080_8080u64
}

#[inline]
fn swar_find_byte(bytes: &[u8], mut pos: usize, needle: u8) -> usize {
    let len = bytes.len();
    let end8 = len & !7usize;
    while pos + 8 <= end8 {
        let word = u64::from_le_bytes(unsafe { *(bytes.as_ptr().add(pos) as *const [u8; 8]) });
        let mask = swar_eq_mask(word, needle);
        if mask != 0 {
            return pos + (mask.trailing_zeros() >> 3) as usize;
        }
        pos += 8;
    }
    while pos < len {
        if bytes[pos] == needle {
            return pos;
        }
        pos += 1;
    }
    len
}

#[inline]
fn swar_find_any2(bytes: &[u8], mut pos: usize, a: u8, b: u8) -> usize {
    let len = bytes.len();
    let end8 = len & !7usize;
    while pos + 8 <= end8 {
        let word = u64::from_le_bytes(unsafe { *(bytes.as_ptr().add(pos) as *const [u8; 8]) });
        let mask = swar_eq_mask(word, a) | swar_eq_mask(word, b);
        if mask != 0 {
            return pos + (mask.trailing_zeros() >> 3) as usize;
        }
        pos += 8;
    }
    while pos < len {
        let ch = bytes[pos];
        if ch == a || ch == b {
            return pos;
        }
        pos += 1;
    }
    len
}

#[inline]
fn swar_find_any4(bytes: &[u8], mut pos: usize, a: u8, b: u8, c: u8, d: u8) -> usize {
    let len = bytes.len();
    let end8 = len & !7usize;
    while pos + 8 <= end8 {
        let word = u64::from_le_bytes(unsafe { *(bytes.as_ptr().add(pos) as *const [u8; 8]) });
        let mask = swar_eq_mask(word, a)
            | swar_eq_mask(word, b)
            | swar_eq_mask(word, c)
            | swar_eq_mask(word, d);
        if mask != 0 {
            return pos + (mask.trailing_zeros() >> 3) as usize;
        }
        pos += 8;
    }
    while pos < len {
        let ch = bytes[pos];
        if ch == a || ch == b || ch == c || ch == d {
            return pos;
        }
        pos += 1;
    }
    len
}

/// Tier 3C-2 8-byte SWAR balanced JSON object extractor (bit-exact vs char-by-char reference).
fn extract_balanced_json_objects(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        let open = swar_find_byte(bytes, i, b'{');
        if open >= len {
            break;
        }
        let mut depth = 1usize;
        let mut in_str = false;
        let mut saw_quote = false;
        let mut saw_colon = false;
        let mut j = open + 1;
        let mut matched_end: Option<usize> = None;

        while j < len {
            if in_str {
                j = swar_find_any2(bytes, j, b'"', b'\\');
                if j >= len {
                    break;
                }
                if bytes[j] == b'\\' {
                    j += 2;
                    continue;
                }
                in_str = false;
                j += 1;
            } else {
                j = swar_find_any4(bytes, j, b'{', b'}', b'"', b':');
                if j >= len {
                    break;
                }
                match bytes[j] {
                    b'"' => {
                        saw_quote = true;
                        in_str = true;
                        j += 1;
                    }
                    b':' => {
                        saw_colon = true;
                        j += 1;
                    }
                    b'{' => {
                        depth += 1;
                        j += 1;
                    }
                    b'}' => {
                        depth -= 1;
                        if depth == 0 {
                            matched_end = Some(j);
                            break;
                        }
                        j += 1;
                    }
                    _ => j += 1,
                }
            }
        }

        if let Some(end_idx) = matched_end {
            let slice = &text[open..=end_idx];
            if saw_quote && (saw_colon || slice.as_bytes().contains(&b':')) {
                out.push(slice.to_string());
            }
            i = end_idx + 1;
        } else {
            i = open + 1;
        }
    }
    out
}

fn extract_backtick_segments(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find('`') {
        rest = &rest[start + 1..];
        if let Some(end) = rest.find('`') {
            let seg = rest[..end].trim();
            if !seg.is_empty() && !seg.starts_with("python") {
                out.push(seg.to_string());
            }
            rest = &rest[end + 1..];
        } else {
            break;
        }
    }
    out
}

fn normalize_math_expr(raw: &str) -> Option<String> {
    let s = raw.trim();
    if s.is_empty() || s.len() > 200 || s.contains("def ") || s.contains("->") || s.contains("assert") {
        return None;
    }
    // Must contain at least one digit and one math operator or function.
    if !s.bytes().any(|b| b.is_ascii_digit()) {
        return None;
    }
    if !s.bytes().any(|b| matches!(b, b'+' | b'-' | b'*' | b'/' | b'^' | b'%'))
        && !s.contains("gcd(")
        && !s.contains("lcm(")
        && !s.contains("mod(")
    {
        return None;
    }
    // Convert `((a) % b)` or `(a % b)` into `mod(a, b)` for exact_calculator@1.
    let mut expr = s.to_string();
    while let Some(pct) = expr.find('%') {
        // Find enclosing `(` ... `)` around `%`
        let bytes = expr.as_bytes();
        let mut depth = 0i32;
        let mut open = None;
        for i in (0..pct).rev() {
            match bytes[i] {
                b')' => depth += 1,
                b'(' => {
                    if depth == 0 {
                        open = Some(i);
                        break;
                    }
                    depth -= 1;
                }
                _ => {}
            }
        }
        let mut depth_r = 0i32;
        let mut close = None;
        for (i, &ch) in bytes.iter().enumerate().skip(pct + 1) {
            match ch {
                b'(' => depth_r += 1,
                b')' => {
                    if depth_r == 0 {
                        close = Some(i);
                        break;
                    }
                    depth_r -= 1;
                }
                _ => {}
            }
        }
        match (open, close) {
            (Some(lo), Some(hi)) => {
                let lhs = expr[lo + 1..pct].trim();
                let rhs = expr[pct + 1..hi].trim();
                expr = format!("{}mod({}, {}){}", &expr[..lo], lhs, rhs, &expr[hi + 1..]);
            }
            _ => {
                let lhs = expr[..pct].trim();
                let rhs = expr[pct + 1..].trim();
                expr = format!("mod({}, {})", lhs, rhs);
            }
        }
    }
    Some(expr)
}

fn extract_cnf_formula(prompt: &str) -> Option<(usize, Vec<Vec<i64>>)> {
    // Look for a backticked segment containing `&` and `x1`/`x2` CNF clauses like `(x1 | x2) & (~x1 | x3)`
    for seg in extract_backtick_segments(prompt) {
        if !seg.contains('&') || !seg.contains('x') {
            continue;
        }
        let mut clauses: Vec<Vec<i64>> = Vec::new();
        let mut max_var = 0usize;
        let mut ok = true;
        for part in seg.split('&') {
            let p = part.trim().trim_start_matches('(').trim_end_matches(')').trim();
            if p.is_empty() {
                ok = false;
                break;
            }
            let mut lits = Vec::new();
            for raw_lit in p.split('|') {
                let t = raw_lit.trim();
                let (neg, rest) = if let Some(r) = t.strip_prefix('~').or_else(|| t.strip_prefix('!')) {
                    (true, r.trim())
                } else {
                    (false, t)
                };
                let Some(num_s) = rest.strip_prefix('x') else {
                    ok = false;
                    break;
                };
                let Ok(v) = num_s.parse::<usize>() else {
                    ok = false;
                    break;
                };
                if v == 0 || v > 20 {
                    ok = false;
                    break;
                }
                max_var = max_var.max(v);
                lits.push(if neg { -(v as i64) } else { v as i64 });
            }
            if !ok || lits.is_empty() {
                ok = false;
                break;
            }
            clauses.push(lits);
        }
        if ok && max_var > 0 && !clauses.is_empty() {
            return Some((max_var, clauses));
        }
    }
    None
}
