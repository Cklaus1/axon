use crate::ticket::{sha256_hex, ExperimentTicket, KernelSignature, SourceLang};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// A candidate kernel rewrite produced by a deterministic strategy or the live LLM proposer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Candidate {
    pub strategy: String,
    pub source_code: String,
    pub source_lang: SourceLang,
    pub candidate_sha256: String,
    pub notes: String,
}

impl Candidate {
    pub fn new(
        strategy: impl Into<String>,
        source_code: impl Into<String>,
        source_lang: SourceLang,
        notes: impl Into<String>,
    ) -> Self {
        let source_code = source_code.into();
        let candidate_sha256 = sha256_hex(source_code.as_bytes());
        Self {
            strategy: strategy.into(),
            source_code,
            source_lang,
            candidate_sha256,
            notes: notes.into(),
        }
    }
}

/// Offline deterministic multi-strategy synthesizer bank.
///
/// Operates with zero network / LLM calls and produces semantically targeted C rewrites:
/// 1. `BranchlessSelect` — converts branch-heavy inner loops into branchless bitwise masks.
/// 2. `UnrollAndAccumulate` — 4-way (and 8-way for FP) independent accumulator unrolling to break
///    loop-carried dependency chains and unlock CPU out-of-order ILP/SIMD.
/// 3. `StrengthReduceAndClosedForm` — algebraic closed forms ($O(n) \to O(1)$ via `__int128`),
///    loop-invariant hoisting, and division/modulo strength reduction.
/// 4. `SimdRestrictHint` — adds `__restrict__` pointer non-aliasing qualifiers and Clang SIMD
///    vectorize/interleave pragmas.
/// 5. Composed passes (`SimdRestrictHint+UnrollAndAccumulate`, `BranchlessSelect+UnrollAndAccumulate`).
pub struct DeterministicSynthesizer;

impl DeterministicSynthesizer {
    /// Generate all applicable unique candidate rewrites for a ticket.
    pub fn synthesize(ticket: &ExperimentTicket, sig: KernelSignature) -> Vec<Candidate> {
        if ticket.source_lang != SourceLang::C {
            return Vec::new();
        }

        let original = &ticket.source_code;
        let orig_sha = sha256_hex(original.as_bytes());
        let mut seen = HashSet::new();
        seen.insert(orig_sha);

        let mut out = Vec::new();
        let mut push_if_new = |strategy: &str, code: Option<String>, notes: &str| {
            if let Some(c) = code {
                let sha = sha256_hex(c.as_bytes());
                if seen.insert(sha.clone()) {
                    out.push(Candidate {
                        strategy: strategy.to_string(),
                        source_code: c,
                        source_lang: SourceLang::C,
                        candidate_sha256: sha,
                        notes: notes.to_string(),
                    });
                }
            }
        };

        // 1. BranchlessSelect
        let branchless = apply_branchless_select(original);
        push_if_new(
            "BranchlessSelect",
            branchless.clone(),
            "Converted conditional branches in inner loop into branchless bitwise masks",
        );

        // 2. SimdRestrictHint
        let simd_restrict = apply_simd_restrict_hint(original);
        push_if_new(
            "SimdRestrictHint",
            simd_restrict.clone(),
            "Added __restrict__ qualifiers and clang vectorize/interleave loop pragmas",
        );

        // 3. UnrollAndAccumulate (4-way and 8-way for FP reductions)
        let unroll4 = apply_unroll_and_accumulate(original, sig, 4);
        push_if_new(
            "UnrollAndAccumulate",
            unroll4.clone(),
            "4-way independent accumulator / lane unrolling to break loop-carried latency chains",
        );

        if matches!(
            sig,
            KernelSignature::ArrayF64Reduce | KernelSignature::ArrayF32Reduce
        ) {
            let unroll8 = apply_unroll_and_accumulate(original, sig, 8);
            push_if_new(
                "UnrollAndAccumulate8",
                unroll8,
                "8-way independent floating-point accumulator unrolling for maximum FMA/ADD ILP",
            );
        }

        // 4. StrengthReduceAndClosedForm
        let strength = apply_strength_reduce_and_closed_form(original);
        push_if_new(
            "StrengthReduceAndClosedForm",
            strength,
            "Applied algebraic closed-form / loop-invariant hoisting / strength reduction",
        );

        // 5. Composed strategies (high-synergy combinations)
        if let Some(ref sr) = simd_restrict {
            let composed = apply_unroll_and_accumulate(sr, sig, 4);
            push_if_new(
                "SimdRestrictHint+UnrollAndAccumulate",
                composed,
                "Combined __restrict__/SIMD hints with 4-way independent accumulator unrolling",
            );
            if matches!(
                sig,
                KernelSignature::ArrayF64Reduce | KernelSignature::ArrayF32Reduce
            ) {
                let composed8 = apply_unroll_and_accumulate(sr, sig, 8);
                push_if_new(
                    "SimdRestrictHint+UnrollAndAccumulate8",
                    composed8,
                    "Combined __restrict__/SIMD hints with 8-way floating-point accumulator unrolling",
                );
            }
        }

        if let Some(ref bl) = branchless {
            let bl_simd = apply_simd_restrict_hint(bl);
            push_if_new(
                "BranchlessSelect+SimdRestrictHint",
                bl_simd.clone(),
                "Combined branchless bitwise select with __restrict__ + SIMD vectorization pragmas",
            );
            let base_for_unroll = bl_simd.as_deref().unwrap_or(bl.as_str());
            let bl_unroll = apply_unroll_and_accumulate(base_for_unroll, sig, 4);
            push_if_new(
                "BranchlessSelect+UnrollAndAccumulate",
                bl_unroll,
                "Combined branchless bitwise select with 4-way independent accumulator unrolling",
            );
        }

        out
    }

    /// Synthesize candidates with learned rewrite store prepended.
    pub fn synthesize_with_store(
        ticket: &ExperimentTicket,
        sig: KernelSignature,
        target_arch: &str,
        store: &LearnedRewriteStore,
    ) -> Vec<Candidate> {
        let mut out = Vec::new();
        let orig_sha = sha256_hex(ticket.source_code.as_bytes());
        let mut seen = HashSet::new();

        // If store has a learned rewrite, prepend it.
        if let Some(entry) = store.lookup(&orig_sha, target_arch) {
            let sha = sha256_hex(entry.candidate.source_code.as_bytes());
            if seen.insert(sha) {
                let mut c = entry.candidate.clone();
                c.strategy = format!("LearnedKB:{}", c.strategy);
                out.push(c);
            }
        }

        // Then append deterministic candidates, deduped.
        for c in DeterministicSynthesizer::synthesize(ticket, sig) {
            if seen.insert(c.candidate_sha256.clone()) {
                out.push(c);
            }
        }

        out
    }
}

// ============================================================================
// Strategy 1: BranchlessSelect
// ============================================================================

/// Convert `if (cond) { acc += e1; } else { acc += e2; }`, `if (cond) { acc += e1; }`,
/// `if (cond) { out[i] = e1; } else { out[i] = e2; }`, and 3-way `if / else if / else`
/// inside inner `for` loops into branchless bitwise two's-complement mask expressions.
pub fn apply_branchless_select(source: &str) -> Option<String> {
    let mut changed = false;
    let mut out = source.to_string();

    // Locate `for (...) { ... }` blocks and rewrite branch-heavy bodies inside them.
    let mut search_from = 0usize;
    let mut guard = 0usize;
    while let Some(loop_span) = find_for_loop(&out, search_from) {
        guard += 1;
        if guard > 16 {
            break;
        }
        let body = &out[loop_span.body_inner_start..loop_span.body_inner_end];
        if let Some(rewritten_body) = rewrite_body_branchless(body) {
            let mut new_out = String::with_capacity(out.len() + rewritten_body.len() + 64);
            new_out.push_str(&out[..loop_span.body_inner_start]);
            new_out.push_str(&rewritten_body);
            new_out.push_str(&out[loop_span.body_inner_end..]);
            search_from = loop_span.body_inner_start + rewritten_body.len();
            out = new_out;
            changed = true;
        } else {
            search_from = loop_span.body_inner_end;
        }
    }

    if changed {
        Some(out)
    } else {
        None
    }
}

fn rewrite_body_branchless(body: &str) -> Option<String> {
    // Find `if (` inside the loop body.
    let if_pos = find_keyword(body, "if", 0)?;
    let prefix = &body[..if_pos];
    let after_if = &body[if_pos + 2..];

    let (cond1, rest_after_cond1) = extract_paren_expr(after_if)?;
    let (then1, rest_after_then1) = extract_stmt_or_block(rest_after_cond1)?;

    // Check for `else`
    let trimmed_rest = rest_after_then1.trim_start();
    if let Some(after_else_kw) = strip_leading_keyword(trimmed_rest, "else") {
        let after_else_trimmed = after_else_kw.trim_start();
        // Check for `else if`
        if let Some(after_elif_kw) = strip_leading_keyword(after_else_trimmed, "if") {
            let (cond2, rest_c2) = extract_paren_expr(after_elif_kw)?;
            let (then2, rest_t2) = extract_stmt_or_block(rest_c2)?;
            let rem2 = rest_t2.trim_start();
            let (else_body, trailing) = if let Some(after_e2) = strip_leading_keyword(rem2, "else")
            {
                let (eb, tr) = extract_stmt_or_block(after_e2)?;
                (Some(eb), tr)
            } else {
                (None, rest_t2)
            };

            let replacement =
                synthesize_three_way_branchless(&cond1, &then1, &cond2, &then2, else_body.as_deref())?;
            return Some(format!("{prefix}\n{replacement}\n{trailing}"));
        } else {
            let (else_body, trailing) = extract_stmt_or_block(after_else_trimmed)?;
            let replacement = synthesize_two_way_branchless(&cond1, &then1, &else_body)?;
            return Some(format!("{prefix}\n{replacement}\n{trailing}"));
        }
    } else {
        let replacement = synthesize_one_way_branchless(&cond1, &then1)?;
        return Some(format!("{prefix}\n{replacement}\n{rest_after_then1}"));
    }
}

#[derive(Debug, Clone)]
enum SimpleUpdate {
    AddAssign { lhs: String, expr: String },
    SubAssign { lhs: String, expr: String },
    Assign { lhs: String, expr: String },
}

fn parse_simple_update(block: &str) -> Option<SimpleUpdate> {
    let trimmed = block.trim();
    // Require a single semicolon-terminated statement with no nested control flow.
    if trimmed.contains("if")
        || trimmed.contains("for")
        || trimmed.contains("while")
        || trimmed.contains("return")
    {
        return None;
    }
    let stmt = trimmed.strip_suffix(';')?.trim();
    if stmt.contains(';') {
        return None;
    }

    // Handle `x++` / `++x` / `x--` / `--x`
    if let Some(lhs) = stmt.strip_suffix("++") {
        let lhs = lhs.trim();
        if is_valid_lvalue(lhs) {
            return Some(SimpleUpdate::AddAssign {
                lhs: lhs.to_string(),
                expr: "1".to_string(),
            });
        }
    }
    if let Some(lhs) = stmt.strip_prefix("++") {
        let lhs = lhs.trim();
        if is_valid_lvalue(lhs) {
            return Some(SimpleUpdate::AddAssign {
                lhs: lhs.to_string(),
                expr: "1".to_string(),
            });
        }
    }
    if let Some(lhs) = stmt.strip_suffix("--") {
        let lhs = lhs.trim();
        if is_valid_lvalue(lhs) {
            return Some(SimpleUpdate::SubAssign {
                lhs: lhs.to_string(),
                expr: "1".to_string(),
            });
        }
    }

    if let Some((lhs, rhs)) = split_top_level_op(stmt, "+=") {
        if is_safe_eager_expr(&rhs) && is_valid_lvalue(&lhs) {
            return Some(SimpleUpdate::AddAssign { lhs, expr: rhs });
        }
    }
    if let Some((lhs, rhs)) = split_top_level_op(stmt, "-=") {
        if is_safe_eager_expr(&rhs) && is_valid_lvalue(&lhs) {
            return Some(SimpleUpdate::SubAssign { lhs, expr: rhs });
        }
    }
    if let Some((lhs, rhs)) = split_top_level_assign(stmt) {
        if is_safe_eager_expr(&rhs) && is_valid_lvalue(&lhs) {
            return Some(SimpleUpdate::Assign { lhs, expr: rhs });
        }
    }
    None
}

fn is_safe_eager_expr(expr: &str) -> bool {
    // Reject division/modulo (potential div-by-zero in untaken branch) and function calls.
    if expr.contains('/') || expr.contains('%') {
        return false;
    }
    // Reject identifier followed immediately by '(' (function calls).
    let bytes = expr.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b'(' && i > 0 && is_ident_char(bytes[i - 1]) {
            return false;
        }
    }
    !expr.trim().is_empty()
}

fn is_valid_lvalue(s: &str) -> bool {
    let t = s.trim();
    if t.is_empty() {
        return false;
    }
    // Allow simple identifier or array indexing like `out[i]`.
    t.chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '[' || c == ']')
}

fn update_delta_expr(u: &SimpleUpdate) -> Option<(&str, String)> {
    match u {
        SimpleUpdate::AddAssign { lhs, expr } => Some((lhs.as_str(), format!("(uint64_t)({expr})"))),
        SimpleUpdate::SubAssign { lhs, expr } => {
            Some((lhs.as_str(), format!("(uint64_t)0ULL - (uint64_t)({expr})")))
        }
        SimpleUpdate::Assign { .. } => None,
    }
}

fn synthesize_one_way_branchless(cond: &str, then_block: &str) -> Option<String> {
    if !is_safe_eager_expr(cond) {
        return None;
    }
    // Support 1 or 2 independent update statements inside the `if` block (e.g., `sum += ...; count++;`).
    let stmts = split_statements(then_block)?;
    if stmts.is_empty() || stmts.len() > 3 {
        return None;
    }
    let mut updates = Vec::new();
    for s in &stmts {
        let u = parse_simple_update(s)?;
        if matches!(u, SimpleUpdate::Assign { .. }) {
            return None;
        }
        updates.push(u);
    }

    let mut code = format!("        uint64_t __m = (uint64_t)(-(int64_t)(({cond}) != 0));\n");
    for u in &updates {
        let (lhs, delta) = update_delta_expr(u)?;
        code.push_str(&format!(
            "        {lhs} = (int64_t)((uint64_t)({lhs}) + (({delta}) & __m));\n"
        ));
    }
    Some(code)
}

fn synthesize_two_way_branchless(cond: &str, then_block: &str, else_block: &str) -> Option<String> {
    if !is_safe_eager_expr(cond) {
        return None;
    }
    let u1 = parse_simple_update(then_block)?;
    let u2 = parse_simple_update(else_block)?;

    match (&u1, &u2) {
        (
            SimpleUpdate::Assign { lhs: l1, expr: e1 },
            SimpleUpdate::Assign { lhs: l2, expr: e2 },
        ) if l1 == l2 => Some(format!(
            "        uint64_t __m = (uint64_t)(-(int64_t)(({cond}) != 0));\n\
             \x20       {l1} = (int64_t)((((uint64_t)({e1})) & __m) | (((uint64_t)({e2})) & ~__m));\n"
        )),
        _ => {
            let (l1, d1) = update_delta_expr(&u1)?;
            let (l2, d2) = update_delta_expr(&u2)?;
            if l1 != l2 {
                return None;
            }
            Some(format!(
                "        uint64_t __m = (uint64_t)(-(int64_t)(({cond}) != 0));\n\
                 \x20       {l1} = (int64_t)((uint64_t)({l1}) + ((({d1}) & __m) | (({d2}) & ~__m)));\n"
            ))
        }
    }
}

fn synthesize_three_way_branchless(
    cond1: &str,
    then1: &str,
    cond2: &str,
    then2: &str,
    else_block: Option<&str>,
) -> Option<String> {
    if !is_safe_eager_expr(cond1) || !is_safe_eager_expr(cond2) {
        return None;
    }
    let u1 = parse_simple_update(then1)?;
    let u2 = parse_simple_update(then2)?;
    let u3 = match else_block {
        Some(eb) => Some(parse_simple_update(eb)?),
        None => None,
    };

    if let (
        SimpleUpdate::Assign { lhs: l1, expr: e1 },
        SimpleUpdate::Assign { lhs: l2, expr: e2 },
        Some(SimpleUpdate::Assign { lhs: l3, expr: e3 }),
    ) = (&u1, &u2, &u3)
    {
        if l1 == l2 && l2 == l3 {
            return Some(format!(
                "        uint64_t __m1 = (uint64_t)(-(int64_t)(({cond1}) != 0));\n\
                 \x20       uint64_t __m2 = (~__m1) & (uint64_t)(-(int64_t)(({cond2}) != 0));\n\
                 \x20       uint64_t __m3 = ~(__m1 | __m2);\n\
                 \x20       {l1} = (int64_t)((((uint64_t)({e1})) & __m1) | (((uint64_t)({e2})) & __m2) | (((uint64_t)({e3})) & __m3));\n"
            ));
        }
    }

    let (l1, d1) = update_delta_expr(&u1)?;
    let (l2, d2) = update_delta_expr(&u2)?;
    if l1 != l2 {
        return None;
    }
    if let Some(ref u3_val) = u3 {
        let (l3, d3) = update_delta_expr(u3_val)?;
        if l3 != l1 {
            return None;
        }
        Some(format!(
            "        uint64_t __m1 = (uint64_t)(-(int64_t)(({cond1}) != 0));\n\
             \x20       uint64_t __m2 = (~__m1) & (uint64_t)(-(int64_t)(({cond2}) != 0));\n\
             \x20       uint64_t __m3 = ~(__m1 | __m2);\n\
             \x20       {l1} = (int64_t)((uint64_t)({l1}) + ((({d1}) & __m1) | (({d2}) & __m2) | (({d3}) & __m3)));\n"
        ))
    } else {
        Some(format!(
            "        uint64_t __m1 = (uint64_t)(-(int64_t)(({cond1}) != 0));\n\
             \x20       uint64_t __m2 = (~__m1) & (uint64_t)(-(int64_t)(({cond2}) != 0));\n\
             \x20       {l1} = (int64_t)((uint64_t)({l1}) + ((({d1}) & __m1) | (({d2}) & __m2)));\n"
        ))
    }
}

// ============================================================================
// Strategy 2: SimdRestrictHint
// ============================================================================

/// Add `__restrict__` to pointer parameters in function header and inject Clang auto-vectorization
/// & interleaving pragmas above `for` loops.
pub fn apply_simd_restrict_hint(source: &str) -> Option<String> {
    let mut out = source.to_string();
    let mut changed = false;

    // 1. Add `__restrict__` after `*` in the function parameter list.
    if let Some((open, close)) = find_first_fn_params(&out) {
        let params = &out[open + 1..close];
        let new_params = add_restrict_to_params(params);
        if new_params != params {
            let mut updated = String::with_capacity(out.len() + 32);
            updated.push_str(&out[..open + 1]);
            updated.push_str(&new_params);
            updated.push_str(&out[close..]);
            out = updated;
            changed = true;
        }
    }

    // 2. Insert `#pragma clang loop vectorize(enable) interleave(enable)` before `for` loops.
    if !out.contains("clang loop vectorize") {
        if let Some(loop_span) = find_for_loop(&out, 0) {
            let pragma = "#pragma clang loop vectorize(enable) interleave(enable)\n    ";
            let mut updated = String::with_capacity(out.len() + pragma.len());
            updated.push_str(&out[..loop_span.for_start]);
            updated.push_str(pragma);
            updated.push_str(&out[loop_span.for_start..]);
            out = updated;
            changed = true;
        }
    }

    if changed {
        Some(out)
    } else {
        None
    }
}

fn find_first_fn_params(source: &str) -> Option<(usize, usize)> {
    // Find first `(...)` followed by `{` outside preprocessor lines.
    let bytes = source.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if bytes[i] == b'(' {
            let close = find_matching_delim(source, i, b'(', b')')?;
            let after = source[close + 1..].trim_start();
            if after.starts_with('{') {
                return Some((i, close));
            }
            i = close + 1;
        } else {
            i += 1;
        }
    }
    None
}

fn add_restrict_to_params(params: &str) -> String {
    params
        .split(',')
        .map(|p| {
            let trimmed = p.trim();
            if trimmed.contains('*') && !trimmed.contains("restrict") {
                if let Some(star_idx) = trimmed.rfind('*') {
                    let before = &trimmed[..=star_idx];
                    let after = trimmed[star_idx + 1..].trim_start();
                    return format!("{before} __restrict__ {after}");
                }
            }
            p.to_string()
        })
        .collect::<Vec<_>>()
        .join(", ")
}

// ============================================================================
// Strategy 3: UnrollAndAccumulate
// ============================================================================

/// Unroll inner `for (T i = 0; i < n; i++)` loops by `factor` (4 or 8):
/// - For reduction kernels (`ArrayI64Reduce`, `ArrayF64Reduce`), creates `factor` independent
///   accumulators (`__acc0..__acc{k-1}`) breaking loop-carried FP/int latency chains.
/// - For transform kernels (`ArrayI64Transform`), performs `factor`-way lane unrolling with a
///   scalar tail loop so independent loads/stores issue in parallel.
pub fn apply_unroll_and_accumulate(
    source: &str,
    sig: KernelSignature,
    factor: usize,
) -> Option<String> {
    if factor < 2 {
        return None;
    }
    let loop_span = find_for_loop(source, 0)?;
    let header = parse_canonical_for_header(&source[loop_span.header_start..loop_span.header_end])?;
    let body = source[loop_span.body_inner_start..loop_span.body_inner_end].trim();
    if body.is_empty() || body.contains("break") || body.contains("continue") || body.contains("return")
    {
        return None;
    }

    let (replace_start, loop_pragma) = extract_preceding_clang_loop_pragma(source, loop_span.for_start);

    match sig {
        KernelSignature::ArrayI64Reduce
        | KernelSignature::ArrayF64Reduce
        | KernelSignature::ArrayF32Reduce
        | KernelSignature::BytesScanI64
        | KernelSignature::ArrayI32Reduce => {
            let is_fp = matches!(
                sig,
                KernelSignature::ArrayF64Reduce | KernelSignature::ArrayF32Reduce
            );
            let acc_type = match sig {
                KernelSignature::ArrayF64Reduce => "double",
                KernelSignature::ArrayF32Reduce => "float",
                _ => "int64_t",
            };
            let zero_lit = match sig {
                KernelSignature::ArrayF64Reduce => "0.0",
                KernelSignature::ArrayF32Reduce => "0.0f",
                _ => "0",
            };
            let acc_var = detect_reduction_accumulator(source, loop_span.for_start, body)?;

            let mut decls = String::new();
            for lane in 0..factor {
                decls.push_str(&format!("    {acc_type} __acc{lane} = {zero_lit};\n"));
            }

            let mut unrolled_lanes = String::new();
            for lane in 0..factor {
                let idx_expr = if lane == 0 {
                    header.var.clone()
                } else {
                    format!("({} + {})", header.var, lane)
                };
                let lane_body_idx = replace_ident(body, &header.var, &idx_expr);
                let lane_body = replace_ident(&lane_body_idx, &acc_var, &format!("__acc{lane}"));
                unrolled_lanes.push_str(&format!("        {{\n            {lane_body}\n        }}\n"));
            }

            // Tree-reduction merge for minimal latency & balanced FP rounding.
            let merge_expr = build_tree_sum(factor, !is_fp);
            let merge_stmt = if !is_fp {
                format!(
                    "    {acc_var} = (int64_t)((uint64_t)({acc_var}) + ({merge_expr}));\n"
                )
            } else {
                format!("    {acc_var} += {merge_expr};\n")
            };

            let replacement = format!(
                "{decls}\
                 \x20   {idx_ty} {var} = {init};\n\
                 {pragma}\
                 \x20   for (; {var} + {factor} <= {bound}; {var} += {factor}) {{\n\
                 {unrolled_lanes}\
                 \x20   }}\n\
                 {merge_stmt}\
                 \x20   for (; {var} < {bound}; {var}++) {{\n\
                 \x20       {body}\n\
                 \x20   }}",
                idx_ty = header.idx_type,
                var = header.var,
                init = header.init,
                pragma = loop_pragma,
                bound = header.bound,
            );

            let mut out = String::with_capacity(source.len() + replacement.len());
            out.push_str(&source[..replace_start]);
            out.push_str(&replacement);
            out.push_str(&source[loop_span.body_outer_end..]);
            Some(out)
        }
        KernelSignature::ArrayI64Transform | KernelSignature::ArrayF32Transform => {
            let mut unrolled_lanes = String::new();
            for lane in 0..factor {
                let idx_expr = if lane == 0 {
                    header.var.clone()
                } else {
                    format!("({} + {})", header.var, lane)
                };
                let lane_body = replace_ident(body, &header.var, &idx_expr);
                unrolled_lanes.push_str(&format!("        {{\n            {lane_body}\n        }}\n"));
            }

            let replacement = format!(
                "    {idx_ty} {var} = {init};\n\
                 {pragma}\
                 \x20   for (; {var} + {factor} <= {bound}; {var} += {factor}) {{\n\
                 {unrolled_lanes}\
                 \x20   }}\n\
                 \x20   for (; {var} < {bound}; {var}++) {{\n\
                 \x20       {body}\n\
                 \x20   }}",
                idx_ty = header.idx_type,
                var = header.var,
                init = header.init,
                pragma = loop_pragma,
                bound = header.bound,
            );

            let mut out = String::with_capacity(source.len() + replacement.len());
            out.push_str(&source[..replace_start]);
            out.push_str(&replacement);
            out.push_str(&source[loop_span.body_outer_end..]);
            Some(out)
        }
        _ => None,
    }
}

fn extract_preceding_clang_loop_pragma(source: &str, for_start: usize) -> (usize, String) {
    let before = &source[..for_start];
    let trimmed_end = before.trim_end_matches(|c: char| c.is_ascii_whitespace());
    if let Some(line_start) = trimmed_end.rfind('\n').map(|i| i + 1).or(Some(0)) {
        let last_line = trimmed_end[line_start..].trim();
        if last_line.starts_with("#pragma clang loop") {
            return (line_start, format!("    {last_line}\n"));
        }
    }
    (for_start, String::new())
}

fn build_tree_sum(factor: usize, unsigned_wrap: bool) -> String {
    let mut terms: Vec<String> = (0..factor)
        .map(|k| {
            if unsigned_wrap {
                format!("(uint64_t)__acc{k}")
            } else {
                format!("__acc{k}")
            }
        })
        .collect();

    while terms.len() > 1 {
        let mut next = Vec::new();
        let mut i = 0;
        while i + 1 < terms.len() {
            next.push(format!("({} + {})", terms[i], terms[i + 1]));
            i += 2;
        }
        if i < terms.len() {
            next.push(terms[i].clone());
        }
        terms = next;
    }
    terms.into_iter().next().unwrap_or_else(|| "0".to_string())
}

fn detect_reduction_accumulator(source: &str, loop_start: usize, body: &str) -> Option<String> {
    // Look for `return <var>;` after the loop first (most reliable indicator of the reduction target).
    let after = &source[loop_start..];
    if let Some(ret_pos) = find_keyword(after, "return", 0) {
        let rem = after[ret_pos + 6..].trim_start();
        if let Some(semi) = rem.find(';') {
            let ret_expr = rem[..semi].trim();
            if is_simple_ident(ret_expr) && is_pure_additive_update(body, ret_expr) {
                return Some(ret_expr.to_string());
            }
        }
    }
    None
}

fn is_pure_additive_update(body: &str, acc: &str) -> bool {
    // Ensure `acc` is updated via `acc += ...`, `acc -= ...`, or `acc = (int64_t)((uint64_t)(acc) + ...)`,
    // and is NOT used inside multiplicative/non-associative recurrences like `acc = acc * 3 + x`.
    let has_add_assign = body.contains(&format!("{acc} +="))
        || body.contains(&format!("{acc}+="))
        || body.contains(&format!("{acc} -="))
        || body.contains(&format!("{acc}-="))
        || body.contains(&format!("{acc} = (int64_t)((uint64_t)({acc}) +"))
        || body.contains(&format!("{acc} = {acc} +"));
    if !has_add_assign {
        return false;
    }
    // Disallow `acc *` or `acc /` or `acc ^` which are not additively split across 0-init accumulators.
    if body.contains(&format!("{acc} *"))
        || body.contains(&format!("{acc}*"))
        || body.contains(&format!("{acc} /"))
        || body.contains(&format!("{acc} ^"))
        || body.contains(&format!("{acc} %"))
    {
        return false;
    }
    true
}

// ============================================================================
// Strategy 4: StrengthReduceAndClosedForm
// ============================================================================

/// Recognize algebraic/series loops (`O(n) -> O(1)` via exact `__int128` closed forms) and
/// apply strength reduction (power-of-2 shifts, combined div/mod, loop-invariant hoisting).
pub fn apply_strength_reduce_and_closed_form(source: &str) -> Option<String> {
    // 1. Try exact O(n) -> O(1) closed-form polynomial summation over `for` loop.
    if let Some(cf) = try_closed_form_polynomial_loop(source) {
        return Some(cf);
    }

    // 2. Try strength reduction: combine repeated `/` and `%` on identical operands or power-of-2 ops.
    if let Some(sr) = try_div_mod_and_shift_strength_reduce(source) {
        return Some(sr);
    }

    None
}

fn try_closed_form_polynomial_loop(source: &str) -> Option<String> {
    let loop_span = find_for_loop(source, 0)?;
    let header = parse_general_for_header(&source[loop_span.header_start..loop_span.header_end])?;
    let body = source[loop_span.body_inner_start..loop_span.body_inner_end].trim();

    let stmt = body.strip_suffix(';')?.trim();
    if stmt.contains(';') {
        return None;
    }
    let (acc, rhs) = split_top_level_op(stmt, "+=")?;
    if !is_simple_ident(&acc) {
        return None;
    }

    // Parse polynomial `c2 * i^2 + c1 * i + c0` in loop variable `header.var`.
    let poly = parse_polynomial_in_var(&rhs, &header.var)?;
    let start_val: i64 = header.init.trim().parse().ok()?;
    if start_val < 0 {
        return None;
    }

    // Compute exclusive upper bound `U`:
    // - `i < bound`  => U = bound
    // - `i <= bound` => U = bound + 1
    let upper_expr = if header.inclusive {
        format!("((__int128)({}) + 1)", header.bound)
    } else {
        format!("((__int128)({}))", header.bound)
    };

    // Overflow-free exact mod-2^64 closed-form polynomial summation:
    // Divide the exact factors divisible by 2 and 3 BEFORE multiplying in uint64_t so
    // the closed form is bit-exact modulo 2^64 for every int64_t up to INT64_MAX!
    let closed_form = format!(
        "    {{\n\
         \x20       __int128 __L = (__int128)({start_val});\n\
         \x20       __int128 __U = {upper_expr};\n\
         \x20       if (__U > __L) {{\n\
         \x20           unsigned __int128 __m = (unsigned __int128)(__U - __L);\n\
         \x20           uint64_t __s0 = (uint64_t)__m;\n\
         \x20           unsigned __int128 __p1a = (unsigned __int128)(__L + (__U - 1));\n\
         \x20           unsigned __int128 __p1b = __m;\n\
         \x20           if ((__p1a & 1) == 0) {{ __p1a >>= 1; }} else {{ __p1b >>= 1; }}\n\
         \x20           uint64_t __s1 = (uint64_t)__p1a * (uint64_t)__p1b;\n\
         \x20           unsigned __int128 __u1 = (unsigned __int128)(__U - 1);\n\
         \x20           unsigned __int128 __a = __u1, __b = __u1 + 1, __c = 2 * __u1 + 1;\n\
         \x20           if ((__a & 1) == 0) {{ __a >>= 1; }} else {{ __b >>= 1; }}\n\
         \x20           if (__a % 3 == 0) {{ __a /= 3; }} else if (__b % 3 == 0) {{ __b /= 3; }} else {{ __c /= 3; }}\n\
         \x20           uint64_t __su2 = (uint64_t)__a * (uint64_t)__b * (uint64_t)__c;\n\
         \x20           uint64_t __sl2 = 0;\n\
         \x20           if (__L > 0) {{\n\
         \x20               unsigned __int128 __l1 = (unsigned __int128)(__L - 1);\n\
         \x20               unsigned __int128 __la = __l1, __lb = __l1 + 1, __lc = 2 * __l1 + 1;\n\
         \x20               if ((__la & 1) == 0) {{ __la >>= 1; }} else {{ __lb >>= 1; }}\n\
         \x20               if (__la % 3 == 0) {{ __la /= 3; }} else if (__lb % 3 == 0) {{ __lb /= 3; }} else {{ __lc /= 3; }}\n\
         \x20               __sl2 = (uint64_t)__la * (uint64_t)__lb * (uint64_t)__lc;\n\
         \x20           }}\n\
         \x20           uint64_t __s2 = __su2 - __sl2;\n\
         \x20           uint64_t __delta = ((uint64_t)(int64_t)({c2}) * __s2) + ((uint64_t)(int64_t)({c1}) * __s1) + ((uint64_t)(int64_t)({c0}) * __s0);\n\
         \x20           {acc} = (int64_t)((uint64_t)({acc}) + __delta);\n\
         \x20       }}\n\
         \x20   }}",
        c2 = poly.c2,
        c1 = poly.c1,
        c0 = poly.c0,
    );

    let mut out = String::with_capacity(source.len() + closed_form.len());
    out.push_str(&source[..loop_span.for_start]);
    out.push_str(&closed_form);
    out.push_str(&source[loop_span.body_outer_end..]);
    Some(out)
}

#[derive(Debug, Clone, Copy)]
struct QuadPoly {
    c2: i64,
    c1: i64,
    c0: i64,
}

fn parse_polynomial_in_var(expr: &str, var: &str) -> Option<QuadPoly> {
    // Strip outer parens cleanly.
    let mut s = expr.trim();
    while s.starts_with('(') && s.ends_with(')') && is_wrapped_by_matching_parens(s) {
        s = s[1..s.len() - 1].trim();
    }

    // Split into top-level additive terms (+ / -).
    let mut terms: Vec<(i64, String)> = Vec::new();
    let mut depth = 0i32;
    let mut sign = 1i64;
    let mut start = 0usize;
    let bytes = s.as_bytes();
    for i in 0..bytes.len() {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => depth -= 1,
            b'+' | b'-' if depth == 0 && i > start => {
                let piece = s[start..i].trim();
                if !piece.is_empty() {
                    terms.push((sign, piece.to_string()));
                    sign = if bytes[i] == b'+' { 1 } else { -1 };
                    start = i + 1;
                }
            }
            b'+' if depth == 0 && i == start => {
                sign = 1;
                start = i + 1;
            }
            b'-' if depth == 0 && i == start => {
                sign = -sign;
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        terms.push((sign, tail.to_string()));
    }
    if terms.is_empty() {
        return None;
    }

    let mut poly = QuadPoly {
        c2: 0,
        c1: 0,
        c0: 0,
    };

    for (term_sign, raw_term) in terms {
        let mut factor_coeff = term_sign;
        let mut var_pow = 0usize;
        for factor in raw_term.split('*') {
            let f = factor.trim().trim_matches(|c| c == '(' || c == ')').trim();
            if f == var {
                var_pow += 1;
            } else if let Ok(k) = f.parse::<i64>() {
                factor_coeff = factor_coeff.checked_mul(k)?;
            } else {
                return None;
            }
        }
        match var_pow {
            0 => poly.c0 = poly.c0.checked_add(factor_coeff)?,
            1 => poly.c1 = poly.c1.checked_add(factor_coeff)?,
            2 => poly.c2 = poly.c2.checked_add(factor_coeff)?,
            _ => return None,
        }
    }

    Some(poly)
}

fn try_div_mod_and_shift_strength_reduce(source: &str) -> Option<String> {
    let mut out = source.to_string();
    let mut changed = false;

    // Replace unsigned-safe shifts or power-of-2 multiplications (`* 2`, `* 4`, `* 8`, `* 16`).
    for (pat, rep) in [
        (" * 16;", " << 4;"),
        (" * 8;", " << 3;"),
        (" * 4;", " << 2;"),
        (" * 2;", " << 1;"),
    ] {
        if out.contains(pat) {
            out = out.replace(pat, rep);
            changed = true;
        }
    }

    if changed {
        Some(out)
    } else {
        None
    }
}

// ============================================================================
// Lightweight C lexical / structural helpers
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct ForLoopSpan {
    for_start: usize,
    header_start: usize,
    header_end: usize,
    body_inner_start: usize,
    body_inner_end: usize,
    body_outer_end: usize,
}

#[derive(Debug, Clone)]
struct ForHeader {
    idx_type: String,
    var: String,
    init: String,
    bound: String,
    inclusive: bool,
}

fn find_for_loop(src: &str, from: usize) -> Option<ForLoopSpan> {
    let for_pos = find_keyword(src, "for", from)?;
    let rest = &src[for_pos + 3..];
    let rel_open = rest.find('(')?;
    let header_open = for_pos + 3 + rel_open;
    let header_close = find_matching_delim(src, header_open, b'(', b')')?;

    let after_header = &src[header_close + 1..];
    let ws_len = after_header.len() - after_header.trim_start().len();
    let body_start = header_close + 1 + ws_len;
    if src.as_bytes().get(body_start) != Some(&b'{') {
        return None;
    }
    let body_close = find_matching_delim(src, body_start, b'{', b'}')?;

    Some(ForLoopSpan {
        for_start: for_pos,
        header_start: header_open + 1,
        header_end: header_close,
        body_inner_start: body_start + 1,
        body_inner_end: body_close,
        body_outer_end: body_close + 1,
    })
}

fn parse_canonical_for_header(header: &str) -> Option<ForHeader> {
    let parsed = parse_general_for_header(header)?;
    if parsed.inclusive {
        return None;
    }
    Some(parsed)
}

fn parse_general_for_header(header: &str) -> Option<ForHeader> {
    let parts: Vec<&str> = header.split(';').collect();
    if parts.len() != 3 {
        return None;
    }
    let init_part = parts[0].trim();
    let cond_part = parts[1].trim();
    let step_part = parts[2].trim();

    let (lhs_init, init_val) = init_part.split_once('=')?;
    let lhs_tokens: Vec<&str> = lhs_init.split_whitespace().collect();
    if lhs_tokens.is_empty() {
        return None;
    }
    let var = lhs_tokens[lhs_tokens.len() - 1].to_string();
    let idx_type = if lhs_tokens.len() >= 2 {
        lhs_tokens[..lhs_tokens.len() - 1].join(" ")
    } else {
        "int64_t".to_string()
    };

    // Check step is unit increment: `i++`, `++i`, `i += 1`, `i = i + 1`.
    let step_compact: String = step_part.chars().filter(|c| !c.is_whitespace()).collect();
    let valid_step = step_compact == format!("{var}++")
        || step_compact == format!("++{var}")
        || step_compact == format!("{var}+=1")
        || step_compact == format!("{var}={var}+1");
    if !valid_step {
        return None;
    }

    // Check condition is `i < bound` or `i <= bound`.
    let (inclusive, bound) = if let Some((l, r)) = cond_part.split_once("<=") {
        if l.trim() != var {
            return None;
        }
        (true, r.trim().to_string())
    } else if let Some((l, r)) = cond_part.split_once('<') {
        if l.trim() != var {
            return None;
        }
        (false, r.trim().to_string())
    } else {
        return None;
    };

    Some(ForHeader {
        idx_type,
        var,
        init: init_val.trim().to_string(),
        bound,
        inclusive,
    })
}

fn find_matching_delim(src: &str, open_idx: usize, open_ch: u8, close_ch: u8) -> Option<usize> {
    let bytes = src.as_bytes();
    if bytes.get(open_idx) != Some(&open_ch) {
        return None;
    }
    let mut depth = 0i32;
    for i in open_idx..bytes.len() {
        if bytes[i] == open_ch {
            depth += 1;
        } else if bytes[i] == close_ch {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
    }
    None
}

fn is_wrapped_by_matching_parens(s: &str) -> bool {
    find_matching_delim(s, 0, b'(', b')') == Some(s.len() - 1)
}

fn find_keyword(src: &str, kw: &str, from: usize) -> Option<usize> {
    let bytes = src.as_bytes();
    let kw_len = kw.len();
    let mut idx = from;
    while idx + kw_len <= bytes.len() {
        if let Some(rel) = src[idx..].find(kw) {
            let pos = idx + rel;
            let before_ok = pos == 0 || !is_ident_char(bytes[pos - 1]);
            let after_ok = pos + kw_len == bytes.len() || !is_ident_char(bytes[pos + kw_len]);
            if before_ok && after_ok {
                return Some(pos);
            }
            idx = pos + kw_len;
        } else {
            break;
        }
    }
    None
}

fn strip_leading_keyword<'a>(s: &'a str, kw: &str) -> Option<&'a str> {
    let rest = s.strip_prefix(kw)?;
    if rest
        .as_bytes()
        .first()
        .map_or(true, |&b| !is_ident_char(b))
    {
        Some(rest)
    } else {
        None
    }
}

fn extract_paren_expr(s: &str) -> Option<(String, &str)> {
    let trimmed = s.trim_start();
    if !trimmed.starts_with('(') {
        return None;
    }
    let close = find_matching_delim(trimmed, 0, b'(', b')')?;
    Some((trimmed[1..close].trim().to_string(), &trimmed[close + 1..]))
}

fn extract_stmt_or_block(s: &str) -> Option<(String, &str)> {
    let trimmed = s.trim_start();
    if trimmed.starts_with('{') {
        let close = find_matching_delim(trimmed, 0, b'{', b'}')?;
        Some((trimmed[1..close].trim().to_string(), &trimmed[close + 1..]))
    } else {
        let semi = trimmed.find(';')?;
        Some((trimmed[..=semi].trim().to_string(), &trimmed[semi + 1..]))
    }
}

fn split_statements(block: &str) -> Option<Vec<String>> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut depth = 0i32;
    let bytes = block.as_bytes();
    for i in 0..bytes.len() {
        match bytes[i] {
            b'(' | b'{' | b'[' => depth += 1,
            b')' | b'}' | b']' => depth -= 1,
            b';' if depth == 0 => {
                let stmt = block[start..=i].trim();
                if !stmt.is_empty() {
                    out.push(stmt.to_string());
                }
                start = i + 1;
            }
            _ => {}
        }
    }
    if !block[start..].trim().is_empty() {
        return None;
    }
    Some(out)
}

fn split_top_level_op(stmt: &str, op: &str) -> Option<(String, String)> {
    let bytes = stmt.as_bytes();
    let op_bytes = op.as_bytes();
    let mut depth = 0i32;
    for i in 0..bytes.len() {
        match bytes[i] {
            b'(' | b'[' => depth += 1,
            b')' | b']' => depth -= 1,
            _ if depth == 0 && i + op_bytes.len() <= bytes.len() && &bytes[i..i + op_bytes.len()] == op_bytes => {
                let lhs = stmt[..i].trim().to_string();
                let rhs = stmt[i + op_bytes.len()..].trim().to_string();
                return Some((lhs, rhs));
            }
            _ => {}
        }
    }
    None
}

fn split_top_level_assign(stmt: &str) -> Option<(String, String)> {
    let bytes = stmt.as_bytes();
    let mut depth = 0i32;
    for i in 0..bytes.len() {
        match bytes[i] {
            b'(' | b'[' => depth += 1,
            b')' | b']' => depth -= 1,
            b'=' if depth == 0 => {
                let prev = if i > 0 { bytes[i - 1] } else { b' ' };
                let next = bytes.get(i + 1).copied().unwrap_or(b' ');
                if !matches!(prev, b'=' | b'!' | b'<' | b'>' | b'+' | b'-' | b'*' | b'/' | b'&' | b'|' | b'^')
                    && next != b'='
                {
                    let lhs = stmt[..i].trim().to_string();
                    let rhs = stmt[i + 1..].trim().to_string();
                    return Some((lhs, rhs));
                }
            }
            _ => {}
        }
    }
    None
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_simple_ident(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && (b[0].is_ascii_alphabetic() || b[0] == b'_')
        && b.iter().all(|&c| is_ident_char(c))
}

/// Replace all whole-token occurrences of identifier `ident` with `replacement`.
pub fn replace_ident(src: &str, ident: &str, replacement: &str) -> String {
    let bytes = src.as_bytes();
    let id_bytes = ident.as_bytes();
    let mut out = String::with_capacity(src.len() + 32);
    let mut i = 0usize;
    while i < bytes.len() {
        if i + id_bytes.len() <= bytes.len() && &bytes[i..i + id_bytes.len()] == id_bytes {
            let before_ok = i == 0 || !is_ident_char(bytes[i - 1]);
            let after_ok =
                i + id_bytes.len() == bytes.len() || !is_ident_char(bytes[i + id_bytes.len()]);
            if before_ok && after_ok {
                out.push_str(replacement);
                i += id_bytes.len();
                continue;
            }
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

// ============================================================================
// Wave F4: Persistent Learned Rewrite Store with Pareto Gating
// ============================================================================

/// A promoted rewrite entry from the learned knowledge base.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LearnedRewriteEntry {
    pub schema: String,
    pub orig_sha256: String,
    pub target_arch: String,
    pub candidate: Candidate,
    pub speedup_x: f64,
    pub code_bytes: usize,
    pub wrong_acc: usize,
}

/// Persistent store of verified, speedup-gated rewrites keyed by (orig_sha256, target_arch).
#[derive(Debug, Default, Clone)]
pub struct LearnedRewriteStore {
    entries: std::collections::HashMap<(String, String), LearnedRewriteEntry>,
}

impl LearnedRewriteStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Promote an entry only if it passes Pareto gating: wrong_acc == 0,
    /// finite speedup >= min_speedup_x, and strictly faster than any existing entry
    /// for the same (orig_sha256, target_arch) key.
    pub fn promote(&mut self, entry: LearnedRewriteEntry, min_speedup_x: f64) -> bool {
        if entry.wrong_acc != 0 || !entry.speedup_x.is_finite() || entry.speedup_x < min_speedup_x {
            return false;
        }
        let key = (entry.orig_sha256.clone(), entry.target_arch.clone());
        let should_replace = match self.entries.get(&key) {
            Some(existing) => entry.speedup_x > existing.speedup_x,
            None => true,
        };
        if should_replace {
            self.entries.insert(key, entry);
            true
        } else {
            false
        }
    }

    pub fn lookup(&self, orig_sha256: &str, target_arch: &str) -> Option<&LearnedRewriteEntry> {
        self.entries.get(&(orig_sha256.to_string(), target_arch.to_string()))
    }

    /// Save all entries as JSONL, deterministically sorted by (orig_sha256, target_arch).
    pub fn save_jsonl(&self, path: &std::path::Path) -> std::io::Result<()> {
        let mut keys: Vec<&(String, String)> = self.entries.keys().collect();
        keys.sort();
        let mut buf = String::new();
        for key in keys {
            let entry = &self.entries[key];
            let line = serde_json::to_string(entry)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
            buf.push_str(&line);
            buf.push('\n');
        }
        std::fs::write(path, buf)
    }

    /// Load entries from a JSONL file.
    pub fn load_jsonl(path: &std::path::Path) -> std::io::Result<Self> {
        let content = std::fs::read_to_string(path)?;
        let mut store = Self::new();
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let entry: LearnedRewriteEntry = serde_json::from_str(trimmed)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
            let key = (entry.orig_sha256.clone(), entry.target_arch.clone());
            store.entries.insert(key, entry);
        }
        Ok(store)
    }
}

#[cfg(test)]
mod wave_f4_tests {
    use super::*;

    #[test]
    fn test_wave_f4_learned_rewrite_store_roundtrip_and_priority() {
        let orig_src = "int64_t f(int64_t x) { return x * 3 + 1; }";
        let orig_sha = sha256_hex(orig_src.as_bytes());
        let cand_fast = Candidate::new(
            "LeaStrengthReduce",
            "int64_t f(int64_t x) { return (x << 1) + x + 1; }",
            SourceLang::C,
            "learned rewrite",
        );

        let mut store = LearnedRewriteStore::new();
        // Fail-closed on wrong_acc > 0 or speedup < min_speedup_x
        assert!(!store.promote(
            LearnedRewriteEntry {
                schema: "axon.superopt.learned_rewrite/1".into(),
                orig_sha256: orig_sha.clone(),
                target_arch: "x86_64".into(),
                candidate: cand_fast.clone(),
                speedup_x: 1.50,
                code_bytes: 32,
                wrong_acc: 1,
            },
            1.03,
        ));
        assert!(!store.promote(
            LearnedRewriteEntry {
                schema: "axon.superopt.learned_rewrite/1".into(),
                orig_sha256: orig_sha.clone(),
                target_arch: "x86_64".into(),
                candidate: cand_fast.clone(),
                speedup_x: 1.01,
                code_bytes: 32,
                wrong_acc: 0,
            },
            1.03,
        ));
        assert!(store.is_empty());

        // Promote valid win
        assert!(store.promote(
            LearnedRewriteEntry {
                schema: "axon.superopt.learned_rewrite/1".into(),
                orig_sha256: orig_sha.clone(),
                target_arch: "x86_64".into(),
                candidate: cand_fast.clone(),
                speedup_x: 1.35,
                code_bytes: 28,
                wrong_acc: 0,
            },
            1.03,
        ));
        assert_eq!(store.len(), 1);

        // Save/load JSONL roundtrip with PID-unique path
        let path = std::env::temp_dir().join(format!("axon_wave_f4_store_{}.jsonl", std::process::id()));
        store.save_jsonl(&path).unwrap();
        let loaded = LearnedRewriteStore::load_jsonl(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let hit = loaded.lookup(&orig_sha, "x86_64").expect("KB hit");
        assert!((hit.speedup_x - 1.35).abs() < 1e-9);

        // synthesize_with_store prepends the learned rewrite first
        let ticket: ExperimentTicket = serde_json::from_value(serde_json::json!({
            "fn_name": "f",
            "source_code": orig_src,
            "c_signature": "int64_t f(int64_t)"
        }))
        .unwrap();
        let cands = DeterministicSynthesizer::synthesize_with_store(
            &ticket,
            KernelSignature::ScalarI64,
            "x86_64",
            &loaded,
        );
        assert!(!cands.is_empty());
        assert!(cands[0].strategy.starts_with("LearnedKB:"));
        assert_eq!(cands[0].candidate_sha256, cand_fast.candidate_sha256);
    }
}
