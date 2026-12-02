//! Forge Primitives v4 — Typed Python -> Axon-IR -> Dual WASM + AOT Native (`cc -O3`)
//! Meta-Compiler, Unbounded Symbolic Algebraic Prover, and Composable Skill Graph.
//!
//! Strictly zero-authority (`I031`, `is_admission: false`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::contracts::{Contract, ExecutionStatus};
use crate::error::{ForgeError, Result};
use crate::primitive::compile_v3::{
    synthesize_imperative_wasm_primitive, ImperativeSynthesisSpec, ImperativeSynthesizedPrimitive,
    ImperativeTestCase,
};
use crate::primitive::witness::{verify_witness, ProofWitness};
use crate::primitive::{Context, Table, TypedValue};
use crate::proc::CancelToken;

const OP_PY: &str = "primitive.compile_py_v4";
const OP_SYM: &str = "primitive.prove_symbolic_v4";
const OP_GRAPH: &str = "primitive.skill_graph_v4";

// ── Pillar 1: Typed Python-Subset -> Axon-IR -> Dual WASM + Native C AOT ────

/// Lowered Axon-IR representation produced from a typed Python function.
#[derive(Debug, Clone)]
pub struct TranspiledPython {
    pub func_name: String,
    pub params: Vec<String>,
    pub array_param: Option<String>,
    pub axon_ir: String,
    pub c99_source: String,
}

fn clean_py_expr(expr: &str, array_param: Option<&str>) -> String {
    let mut s = expr.trim().to_string();
    if let Some(ap) = array_param {
        s = s.replace(&format!("len({ap})"), "n");
        s = s.replace(&format!("{ap}["), "mem[");
    }
    s = s.replace("//", "/");
    // Word-boundary replacements for Python `and` / `or`
    let mut out = String::with_capacity(s.len() + 8);
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if s[i..].starts_with("and")
            && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_')
            && (i + 3 == bytes.len() || !bytes[i + 3].is_ascii_alphanumeric() && bytes[i + 3] != b'_')
        {
            out.push_str("&&");
            i += 3;
            continue;
        }
        if s[i..].starts_with("or")
            && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_')
            && (i + 2 == bytes.len() || !bytes[i + 2].is_ascii_alphanumeric() && bytes[i + 2] != b'_')
        {
            out.push_str("||");
            i += 2;
            continue;
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

/// Transpile a strict typed Python function (`def run(...) -> int:`) into
/// deterministic Axon-IR (for WASM compilation) and fuel-metered C99 (for native AOT).
pub fn transpile_python_to_axon_ir(py_source: &str) -> Result<TranspiledPython> {
    let raw_lines: Vec<&str> = py_source
        .lines()
        .filter(|l| {
            let t = l.trim();
            !t.is_empty() && !t.starts_with('#')
        })
        .collect();
    if raw_lines.is_empty() {
        return Err(ForgeError::refused(OP_PY, "python", "empty source"));
    }
    let header = raw_lines[0].trim();
    if !header.starts_with("def ") || !header.ends_with(':') {
        return Err(ForgeError::refused(
            OP_PY,
            "python",
            "expected `def <name>(<typed params>) -> int:` header",
        ));
    }
    let lp = header
        .find('(')
        .ok_or_else(|| ForgeError::refused(OP_PY, "python", "missing `(`"))?;
    let rp = header
        .rfind(')')
        .ok_or_else(|| ForgeError::refused(OP_PY, "python", "missing `)`"))?;
    let func_name = header[4..lp].trim().to_string();
    let param_str = header[lp + 1..rp].trim();

    let mut params = Vec::new();
    let mut array_param: Option<String> = None;
    for part in param_str.split(',').filter(|s| !s.trim().is_empty()) {
        let (name_raw, ty_raw) = part.split_once(':').unwrap_or((part, "int"));
        let name = name_raw.trim().to_string();
        let ty = ty_raw.trim();
        if ty.starts_with("list[") || ty == "list" {
            if array_param.is_some() {
                return Err(ForgeError::refused(OP_PY, "params", "at most one list[int] parameter"));
            }
            array_param = Some(name);
            params.insert(0, "n".to_string());
        } else {
            params.push(name);
        }
    }
    if params.is_empty() {
        return Err(ForgeError::refused(OP_PY, "params", "at least one parameter required"));
    }

    // Parse indentation-scoped statements into Axon-IR + C99 simultaneously.
    #[derive(Clone)]
    enum Frame {
        Block,
        ForRange(String),
    }

    let mut ir_lines = Vec::new();
    let mut c_lines = Vec::new();
    let mut declared: BTreeSet<String> = params.iter().cloned().collect();
    let mut c_declared: BTreeSet<String> = params.iter().cloned().collect();
    let mut stack: Vec<(usize, Frame)> = Vec::new();

    let base_indent = raw_lines[0].len() - raw_lines[0].trim_start().len();

    let close_to = |indent: usize,
                    stack: &mut Vec<(usize, Frame)>,
                    ir: &mut Vec<String>,
                    cl: &mut Vec<String>| {
        while let Some((top_ind, _)) = stack.last() {
            if *top_ind >= indent {
                let (_, frame) = stack.pop().unwrap();
                if let Frame::ForRange(var) = frame {
                    ir.push(format!("{var} = {var} + 1;"));
                    cl.push(format!("if (++__steps > __max_steps) return 2; {var} = {var} + 1;"));
                }
                ir.push("}".into());
                cl.push("}".into());
            } else {
                break;
            }
        }
    };

    for &line in &raw_lines[1..] {
        let indent = line.len() - line.trim_start().len();
        if indent <= base_indent {
            return Err(ForgeError::refused(OP_PY, "python", "unexpected dedent past function body"));
        }
        let stmt = line.trim();
        let is_elif_or_else = stmt.starts_with("elif ") || stmt == "else:";
        if is_elif_or_else {
            while let Some((top_ind, _)) = stack.last() {
                if *top_ind > indent {
                    let (_, frame) = stack.pop().unwrap();
                    if let Frame::ForRange(var) = frame {
                        ir_lines.push(format!("{var} = {var} + 1;"));
                        c_lines.push(format!("{var} = {var} + 1;"));
                    }
                    ir_lines.push("}".into());
                    c_lines.push("}".into());
                } else {
                    break;
                }
            }
            if let Some((top_ind, _)) = stack.last() {
                if *top_ind == indent {
                    stack.pop();
                    ir_lines.push("}".into());
                    c_lines.push("}".into());
                }
            }
        } else {
            close_to(indent, &mut stack, &mut ir_lines, &mut c_lines);
        }

        if let Some(rest) = stmt.strip_prefix("return ") {
            let e = clean_py_expr(rest, array_param.as_deref());
            ir_lines.push(format!("return {e};"));
            c_lines.push(format!("*__out = ({e}); return 0;"));
        } else if let Some(rest) = stmt.strip_prefix("if ").and_then(|s| s.strip_suffix(':')) {
            let cond = clean_py_expr(rest, array_param.as_deref());
            ir_lines.push(format!("if {cond} {{"));
            c_lines.push(format!("if ({cond}) {{"));
            stack.push((indent, Frame::Block));
        } else if let Some(rest) = stmt.strip_prefix("elif ").and_then(|s| s.strip_suffix(':')) {
            let cond = clean_py_expr(rest, array_param.as_deref());
            ir_lines.push(format!("else if {cond} {{"));
            c_lines.push(format!("else if ({cond}) {{"));
            stack.push((indent, Frame::Block));
        } else if stmt == "else:" {
            ir_lines.push("else {".into());
            c_lines.push("else {".into());
            stack.push((indent, Frame::Block));
        } else if let Some(rest) = stmt.strip_prefix("while ").and_then(|s| s.strip_suffix(':')) {
            let cond = clean_py_expr(rest, array_param.as_deref());
            ir_lines.push(format!("while {cond} {{"));
            c_lines.push(format!(
                "while ({cond}) {{ if (++__steps > __max_steps) return 2;"
            ));
            stack.push((indent, Frame::Block));
        } else if let Some(rest) = stmt.strip_prefix("for ").and_then(|s| s.strip_suffix(':')) {
            let Some((var_s, iter_s)) = rest.split_once(" in ") else {
                return Err(ForgeError::refused(OP_PY, "python", "unsupported for-loop form"));
            };
            let var = var_s.trim().to_string();
            let iter_t = iter_s.trim();
            let Some(inner) = iter_t.strip_prefix("range(").and_then(|s| s.strip_suffix(')')) else {
                return Err(ForgeError::refused(OP_PY, "python", "only `for i in range(...)` is supported"));
            };
            let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
            let (start_e, end_e) = match parts.as_slice() {
                [end] => ("0".to_string(), clean_py_expr(end, array_param.as_deref())),
                [st, end] => (
                    clean_py_expr(st, array_param.as_deref()),
                    clean_py_expr(end, array_param.as_deref()),
                ),
                _ => {
                    return Err(ForgeError::refused(
                        OP_PY,
                        "python",
                        "range() accepts 1 or 2 arguments",
                    ));
                }
            };
            if declared.insert(var.clone()) {
                ir_lines.push(format!("let {var} = {start_e};"));
            } else {
                ir_lines.push(format!("{var} = {start_e};"));
            }
            if c_declared.insert(var.clone()) {
                c_lines.push(format!("int64_t {var} = ({start_e});"));
            } else {
                c_lines.push(format!("{var} = ({start_e});"));
            }
            ir_lines.push(format!("while {var} < {end_e} {{"));
            c_lines.push(format!(
                "while ({var} < ({end_e})) {{ if (++__steps > __max_steps) return 2;"
            ));
            stack.push((indent, Frame::ForRange(var)));
        } else if let Some((lhs_raw, rhs_raw)) = stmt.split_once('=') {
            // Handle augmented `+=`, `-=`, `*=` cleanly
            let (lhs_clean, rhs_expr) = if let Some(var) = lhs_raw.strip_suffix('+') {
                let v = var.trim();
                (v.to_string(), format!("{v} + ({})", clean_py_expr(rhs_raw, array_param.as_deref())))
            } else if let Some(var) = lhs_raw.strip_suffix('-') {
                let v = var.trim();
                (v.to_string(), format!("{v} - ({})", clean_py_expr(rhs_raw, array_param.as_deref())))
            } else if let Some(var) = lhs_raw.strip_suffix('*') {
                let v = var.trim();
                (v.to_string(), format!("{v} * ({})", clean_py_expr(rhs_raw, array_param.as_deref())))
            } else {
                let v = lhs_raw.split(':').next().unwrap_or(lhs_raw).trim();
                (v.to_string(), clean_py_expr(rhs_raw, array_param.as_deref()))
            };
            if declared.insert(lhs_clean.clone()) {
                ir_lines.push(format!("let {lhs_clean} = {rhs_expr};"));
            } else {
                ir_lines.push(format!("{lhs_clean} = {rhs_expr};"));
            }
            if c_declared.insert(lhs_clean.clone()) {
                c_lines.push(format!("int64_t {lhs_clean} = ({rhs_expr});"));
            } else {
                c_lines.push(format!("{lhs_clean} = ({rhs_expr});"));
            }
        } else {
            return Err(ForgeError::refused(
                OP_PY,
                "python",
                format!("unsupported statement `{stmt}`"),
            ));
        }
    }
    close_to(0, &mut stack, &mut ir_lines, &mut c_lines);

    let axon_ir = ir_lines.join("\n");
    let c_params: String = params
        .iter()
        .map(|p| format!("int64_t {p}"))
        .collect::<Vec<_>>()
        .join(", ");
    let mut c_arg_parse = String::new();
    for (idx, p) in params.iter().enumerate() {
        c_arg_parse.push_str(&format!(
            "  int64_t {p} = (argc > {}) ? strtoll(argv[{}], NULL, 10) : 0;\n",
            idx + 2,
            idx + 2
        ));
    }
    let c_call_args = params.join(", ");

    let c99_source = format!(
        r#"#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static inline int64_t min(int64_t a, int64_t b) {{ return a < b ? a : b; }}
static inline int64_t max(int64_t a, int64_t b) {{ return a > b ? a : b; }}
static inline int64_t clamp(int64_t x, int64_t lo, int64_t hi) {{ return min(max(x, lo), hi); }}
static inline int64_t i64_abs(int64_t x) {{ return x < 0 ? -x : x; }}
#define abs i64_abs

static int64_t mem[8192];

static int run_kernel({c_params}, uint64_t __max_steps, int64_t *__out) {{
  uint64_t __steps = 0;
  {body}
  *__out = 0;
  return 0;
}}

int main(int argc, char **argv) {{
  uint64_t max_steps = (argc > 1) ? strtoull(argv[1], NULL, 10) : 1000000ULL;
{c_arg_parse}
  int base = {arr_base};
  for (int i = 0; base + i < argc && i < 8192; ++i) {{
    mem[i] = strtoll(argv[base + i], NULL, 10);
  }}
  int64_t out = 0;
  int rc = run_kernel({c_call_args}, max_steps, &out);
  if (rc != 0) {{ return rc; }}
  printf("%lld\n", (long long)out);
  return 0;
}}
"#,
        body = c_lines.join("\n  "),
        arr_base = params.len() + 2,
    );

    Ok(TranspiledPython {
        func_name,
        params,
        array_param,
        axon_ir,
        c99_source,
    })
}

/// Result of compiling typed Python -> Axon-IR -> both `.wasm` and AOT native binary.
#[derive(Debug, Clone)]
pub struct DualCompiledPrimitiveV4 {
    pub wasm_bundle: ImperativeSynthesizedPrimitive,
    pub transpiled: TranspiledPython,
    pub native_binary_path: Option<String>,
    pub native_binary_digest: Option<String>,
    pub native_verified_cases: usize,
}

impl DualCompiledPrimitiveV4 {
    pub fn to_value(&self) -> Value {
        json!({
            "schema": "forge.intel.compiled-python-v4/1",
            "is_admission": false,
            "capability": self.wasm_bundle.bundle.manifest.capability_revision().to_string(),
            "wasm_artifact_digest": self.wasm_bundle.bundle.artifact_digest,
            "wasm_size_bytes": self.wasm_bundle.bundle.wasm_bytes.len(),
            "uses_memory": self.wasm_bundle.uses_memory,
            "native_binary_path": self.native_binary_path,
            "native_binary_digest": self.native_binary_digest,
            "native_verified_cases": self.native_verified_cases,
            "tests_verified": self.wasm_bundle.bundle.tests_verified,
            "axon_ir": self.transpiled.axon_ir,
        })
    }
}

/// Compile a typed Python function into BOTH a verified `.wasm` Forge Primitive
/// AND a native `-O3` AOT fuel-metered x86_64 binary via `cc` (when available in PATH).
pub fn compile_python_v4(
    id: &str,
    revision: &str,
    py_source: &str,
    test_cases: Vec<ImperativeTestCase>,
    out_dir: &Path,
) -> Result<DualCompiledPrimitiveV4> {
    let transpiled = transpile_python_to_axon_ir(py_source)?;
    let wasm_bundle = synthesize_imperative_wasm_primitive(&ImperativeSynthesisSpec {
        id: id.to_string(),
        revision: revision.to_string(),
        params: transpiled.params.clone(),
        program: transpiled.axon_ir.clone(),
        test_cases: test_cases.clone(),
        proof_domain: None,
        max_steps: None,
    })?;

    std::fs::create_dir_all(out_dir)
        .map_err(|e| ForgeError::Io(format!("create {}: {e}", out_dir.display())))?;
    std::fs::write(out_dir.join("module.wasm"), &wasm_bundle.bundle.wasm_bytes)
        .map_err(|e| ForgeError::Io(format!("write module.wasm: {e}")))?;
    std::fs::write(
        out_dir.join("manifest.json"),
        axon_canonical::canonical_bytes(&wasm_bundle.bundle.manifest.to_value())?,
    )
    .map_err(|e| ForgeError::Io(format!("write manifest.json: {e}")))?;
    let c_path = out_dir.join("kernel.c");
    std::fs::write(&c_path, &transpiled.c99_source)
        .map_err(|e| ForgeError::Io(format!("write kernel.c: {e}")))?;

    let bin_path = out_dir.join("kernel_native");
    let cc_status = Command::new("cc")
        .args(["-O3", "-std=c99", "-o"])
        .arg(&bin_path)
        .arg(&c_path)
        .output();

    let mut native_binary_path = None;
    let mut native_binary_digest = None;
    let mut native_verified = 0usize;

    if let Ok(out) = cc_status {
        if out.status.success() && bin_path.is_file() {
            let bin_bytes = std::fs::read(&bin_path)
                .map_err(|e| ForgeError::Io(format!("read native bin: {e}")))?;
            native_binary_digest = Some(format!("sha256:{:x}", Sha256::digest(&bin_bytes)));
            native_binary_path = Some(bin_path.display().to_string());

            for (idx, tc) in test_cases.iter().enumerate() {
                let mut cmd = Command::new(&bin_path);
                cmd.arg("1000000");
                if let Some(ref arr) = tc.array {
                    cmd.arg(arr.len().to_string());
                    for a in &tc.args {
                        cmd.arg(a.to_string());
                    }
                    for v in arr {
                        cmd.arg(v.to_string());
                    }
                } else {
                    for a in &tc.args {
                        cmd.arg(a.to_string());
                    }
                }
                let run_out = cmd
                    .output()
                    .map_err(|e| ForgeError::Io(format!("run native AOT: {e}")))?;
                if !run_out.status.success() {
                    return Err(ForgeError::refused(
                        OP_PY,
                        "native_aot",
                        format!("native AOT trapped on test_case[{idx}]"),
                    ));
                }
                let got: i64 = String::from_utf8_lossy(&run_out.stdout)
                    .trim()
                    .parse()
                    .map_err(|_| ForgeError::refused(OP_PY, "native_aot", "non-integer output"))?;
                if got != tc.expected {
                    return Err(ForgeError::refused(
                        OP_PY,
                        "native_aot",
                        format!("native AOT mismatch on test_case[{idx}]: got {got} != {}", tc.expected),
                    ));
                }
                native_verified += 1;
            }
        }
    }

    Ok(DualCompiledPrimitiveV4 {
        wasm_bundle,
        transpiled,
        native_binary_path,
        native_binary_digest,
        native_verified_cases: native_verified,
    })
}

// ── Pillar 2: Unbounded Symbolic Algebraic Equivalence Prover (∀x ∈ ℤ^d) ────

/// Canonical sparse multivariate polynomial over `ℤ[x_1, ..., x_d]`.
/// Key: sorted list of `(var_name, exponent)` with `exponent > 0`.
type Monomial = Vec<(String, u32)>;
type Poly = BTreeMap<Monomial, i128>;

fn poly_const(c: i128) -> Poly {
    let mut p = BTreeMap::new();
    if c != 0 {
        p.insert(Vec::new(), c);
    }
    p
}

fn poly_var(name: String) -> Poly {
    let mut p = BTreeMap::new();
    p.insert(vec![(name, 1)], 1);
    p
}

fn poly_add(mut a: Poly, b: &Poly, sign: i128) -> Poly {
    for (m, &c) in b {
        let entry = a.entry(m.clone()).or_insert(0);
        *entry += sign * c;
        if *entry == 0 {
            a.remove(m);
        }
    }
    a
}

fn poly_mul(a: &Poly, b: &Poly) -> Poly {
    let mut out: Poly = BTreeMap::new();
    for (ma, &ca) in a {
        for (mb, &cb) in b {
            let mut m: BTreeMap<String, u32> = BTreeMap::new();
            for (v, e) in ma {
                *m.entry(v.clone()).or_insert(0) += *e;
            }
            for (v, e) in mb {
                *m.entry(v.clone()).or_insert(0) += *e;
            }
            let mon: Monomial = m.into_iter().filter(|(_, e)| *e > 0).collect();
            let entry = out.entry(mon.clone()).or_insert(0);
            *entry += ca * cb;
            if *entry == 0 {
                out.remove(&mon);
            }
        }
    }
    out
}

fn poly_format(p: &Poly) -> String {
    if p.is_empty() {
        return "0".into();
    }
    let mut terms = Vec::new();
    for (m, &c) in p {
        if m.is_empty() {
            terms.push(c.to_string());
        } else {
            let vars: Vec<String> = m
                .iter()
                .map(|(v, e)| if *e == 1 { v.clone() } else { format!("{v}^{e}") })
                .collect();
            terms.push(format!("{c}*{}", vars.join("*")));
        }
    }
    terms.join(" + ")
}

fn poly_eval(p: &Poly, env: &BTreeMap<String, i128>) -> i128 {
    let mut sum = 0i128;
    for (m, &c) in p {
        let mut prod = c;
        for (v, e) in m {
            let val = *env.get(v).unwrap_or(&0);
            prod = prod.saturating_mul(val.saturating_pow(*e));
        }
        sum = sum.saturating_add(prod);
    }
    sum
}

struct SymParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> SymParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && (self.bytes[self.pos] as char).is_ascii_whitespace() {
            self.pos += 1;
        }
    }
    fn peek(&mut self) -> Option<char> {
        self.skip_ws();
        self.bytes.get(self.pos).map(|&b| b as char)
    }
    fn parse_add(&mut self) -> Result<Poly> {
        let mut acc = self.parse_mul()?;
        while let Some(c) = self.peek() {
            if c == '+' {
                self.pos += 1;
                let r = self.parse_mul()?;
                acc = poly_add(acc, &r, 1);
            } else if c == '-' {
                self.pos += 1;
                let r = self.parse_mul()?;
                acc = poly_add(acc, &r, -1);
            } else {
                break;
            }
        }
        Ok(acc)
    }
    fn parse_mul(&mut self) -> Result<Poly> {
        let mut acc = self.parse_unary()?;
        while self.peek() == Some('*') {
            self.pos += 1;
            let r = self.parse_unary()?;
            acc = poly_mul(&acc, &r);
        }
        Ok(acc)
    }
    fn parse_unary(&mut self) -> Result<Poly> {
        if self.peek() == Some('-') {
            self.pos += 1;
            let r = self.parse_unary()?;
            return Ok(poly_add(BTreeMap::new(), &r, -1));
        }
        self.parse_atom()
    }
    fn parse_atom(&mut self) -> Result<Poly> {
        let Some(c) = self.peek() else {
            return Err(ForgeError::refused(OP_SYM, "expr", "unexpected EOF"));
        };
        if c == '(' {
            self.pos += 1;
            let inner = self.parse_add()?;
            if self.peek() != Some(')') {
                return Err(ForgeError::refused(OP_SYM, "expr", "missing `)`"));
            }
            self.pos += 1;
            return Ok(inner);
        }
        if c.is_ascii_digit() {
            let start = self.pos;
            while self.pos < self.bytes.len() && (self.bytes[self.pos] as char).is_ascii_digit() {
                self.pos += 1;
            }
            let n: i128 = std::str::from_utf8(&self.bytes[start..self.pos])
                .unwrap()
                .parse()
                .map_err(|_| ForgeError::refused(OP_SYM, "expr", "integer overflow"))?;
            return Ok(poly_const(n));
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let start = self.pos;
            while self.pos < self.bytes.len()
                && ((self.bytes[self.pos] as char).is_ascii_alphanumeric()
                    || self.bytes[self.pos] == b'_')
            {
                self.pos += 1;
            }
            let name = std::str::from_utf8(&self.bytes[start..self.pos])
                .unwrap()
                .to_string();
            return Ok(poly_var(name));
        }
        Err(ForgeError::refused(
            OP_SYM,
            "expr",
            format!("unexpected char `{c}` in polynomial expression"),
        ))
    }
}

fn parse_poly(expr: &str) -> Result<Poly> {
    let mut p = SymParser {
        bytes: expr.as_bytes(),
        pos: 0,
    };
    let poly = p.parse_add()?;
    if p.peek().is_some() {
        return Err(ForgeError::refused(OP_SYM, "expr", "trailing tokens in expression"));
    }
    Ok(poly)
}

/// Unbounded symbolic proof that `∀x ∈ ℤ^d, expr_a(x) == expr_b(x)` via
/// canonical multivariate polynomial normal form (`ℤ[x_1, ..., x_d]`).
/// Returns `Ok(ProofWitness)` (`symbolic_algebraic_equivalence_certificate`),
/// or `Err` with an explicit counterexample point when non-equivalent!
pub fn prove_symbolic_equivalence(
    capability: &str,
    expr_a: &str,
    expr_b: &str,
) -> Result<ProofWitness> {
    let pa = parse_poly(expr_a)?;
    let pb = parse_poly(expr_b)?;
    let diff = poly_add(pa.clone(), &pb, -1);

    if !diff.is_empty() {
        // Construct a concrete counterexample assignment over small integers.
        let mut vars: BTreeSet<String> = BTreeSet::new();
        for m in diff.keys() {
            for (v, _) in m {
                vars.insert(v.clone());
            }
        }
        let mut ce = BTreeMap::new();
        for (i, v) in vars.iter().enumerate() {
            ce.insert(v.clone(), (i as i128) + 2);
        }
        if poly_eval(&diff, &ce) == 0 {
            for (i, v) in vars.iter().enumerate() {
                ce.insert(v.clone(), (i as i128) + 5);
            }
        }
        let va = poly_eval(&pa, &ce);
        let vb = poly_eval(&pb, &ce);
        return Err(ForgeError::refused(
            OP_SYM,
            "counterexample",
            format!("symbolic equivalence disproved at {ce:?}: lhs={va} != rhs={vb}"),
        ));
    }

    let canon = poly_format(&pa);
    let canon_digest = format!("sha256:{:x}", Sha256::digest(canon.as_bytes()));
    Ok(ProofWitness::build(
        capability,
        "symbolic_algebraic_equivalence_certificate",
        json!({
            "expr_a": expr_a,
            "expr_b": expr_b,
            "canonical_normal_form": canon,
            "normal_form_digest": canon_digest,
            "unbounded": true,
            "domain": "Z^d",
            "difference_is_zero": true,
        }),
    ))
}

// ── Pillar 3: Composable Skill Graph (Primitives Calling Primitives) ────────

/// One step in a composable versioned Skill Graph.
#[derive(Debug, Clone)]
pub struct SkillGraphNode {
    pub node_id: String,
    pub capability: String,
    /// Input JSON template where strings equal to `"$input"` or `"$node:<id>"`
    /// are substituted with the graph input or an upstream node's output value.
    pub input_template: Value,
}

/// Composable DAG of versioned Forge Primitives with end-to-end witness chaining.
#[derive(Debug, Clone)]
pub struct SkillGraph {
    pub graph_id: String,
    pub nodes: Vec<SkillGraphNode>,
    pub output_node_id: String,
}

/// Verified execution result of a [`SkillGraph`].
#[derive(Debug, Clone)]
pub struct SkillGraphResult {
    pub graph_id: String,
    pub output: Value,
    pub witnesses: Vec<ProofWitness>,
    pub all_witnesses_verified: bool,
    pub total_steps: u64,
    pub elapsed_us: u64,
}

fn substitute_refs(tmpl: &Value, root_in: &Value, outputs: &BTreeMap<String, Value>) -> Value {
    match tmpl {
        Value::String(s) => {
            if s == "$input" {
                root_in.clone()
            } else if let Some(rest) = s.strip_prefix("$node:") {
                if let Some((nid, field)) = rest.split_once('.') {
                    outputs
                        .get(nid)
                        .and_then(|v| v.get(field))
                        .cloned()
                        .unwrap_or(Value::Null)
                } else {
                    outputs.get(rest).cloned().unwrap_or(Value::Null)
                }
            } else {
                tmpl.clone()
            }
        }
        Value::Array(arr) => Value::Array(
            arr.iter()
                .map(|x| substitute_refs(x, root_in, outputs))
                .collect(),
        ),
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), substitute_refs(v, root_in, outputs)))
                .collect(),
        ),
        _ => tmpl.clone(),
    }
}

/// Execute a composable [`SkillGraph`] over `table` (built-in + dynamic WASM plugins),
/// verifying every emitted [`ProofWitness`] at each hop.
pub fn execute_skill_graph(
    graph: &SkillGraph,
    input: &Value,
    table: &Table,
    timeout: Duration,
) -> Result<SkillGraphResult> {
    let t0 = Instant::now();
    let ctx = Context::within(timeout);
    let cancel = CancelToken::new();
    let mut outputs: BTreeMap<String, Value> = BTreeMap::new();
    let mut witnesses: Vec<ProofWitness> = Vec::new();
    let mut total_steps = 0u64;

    for node in &graph.nodes {
        let resolved = substitute_refs(&node.input_template, input, &outputs);
        let tv = TypedValue::from_json(&resolved)?;
        let res = table.execute_with_witness(&node.capability, &tv, &ctx, &cancel)?;
        if res.status != ExecutionStatus::Success {
            return Err(ForgeError::refused(
                OP_GRAPH,
                &node.node_id,
                format!(
                    "node `{}` ({}) failed: {:?} ({:?})",
                    node.node_id, node.capability, res.status, res.reason
                ),
            ));
        }
        total_steps = total_steps.saturating_add(res.steps_used);
        if let Some(w) = res.witness {
            witnesses.push(w);
        }
        let out_val = res
            .output
            .map(|o| o.to_json())
            .unwrap_or(Value::Null);
        outputs.insert(node.node_id.clone(), out_val);
    }

    let final_out = outputs
        .get(&graph.output_node_id)
        .cloned()
        .ok_or_else(|| ForgeError::refused(OP_GRAPH, "output_node_id", "missing output node"))?;
    let all_verified = !witnesses.is_empty() && witnesses.iter().all(verify_witness);

    Ok(SkillGraphResult {
        graph_id: graph.graph_id.clone(),
        output: final_out,
        witnesses,
        all_witnesses_verified: all_verified,
        total_steps,
        elapsed_us: t0.elapsed().as_micros() as u64,
    })
}
