use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{MetaError, MetaResult};
use crate::ir::{
    eval_function_ir, specialize_function_ir, validate_function_ir, BuildEdge, BuildNode,
    CompileTimeTest, CompileTimeTestResult, Declaration, Diagnostic, FunctionIr, IrType, IrValue,
    OptimizationTicket, PassSpec, SemanticModule, Severity, Span, SuperoptLockfile, TypeDef,
};
use crate::phases::{MetaOp, Phase};
use crate::sandbox::{sha256_hex, Sandbox};

/// Deterministic asset transforms supported by `forge.meta.process_assets`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AssetTransform {
    Copy,
    Uppercase,
    Lowercase,
    Trim,
    MinifyJson,
    HashManifest,
    Prefix { prefix: String },
    Replace { from: String, to: String },
}

impl AssetTransform {
    pub fn from_name(name: &str) -> MetaResult<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "copy" => Ok(Self::Copy),
            "uppercase" => Ok(Self::Uppercase),
            "lowercase" => Ok(Self::Lowercase),
            "trim" => Ok(Self::Trim),
            "minify_json" | "minify-json" => Ok(Self::MinifyJson),
            "hash_manifest" | "hash-manifest" => Ok(Self::HashManifest),
            other => Err(MetaError::VmRuntime(format!(
                "unknown asset transform '{other}'"
            ))),
        }
    }
}

/// First-class host API providing all 14 `forge.meta.*` compile-time operations
/// plus sandboxed capability checks.
pub struct MetaHost<'a> {
    pub phase: Phase,
    pub module: &'a mut SemanticModule,
    pub sandbox: &'a mut Sandbox,
}

impl<'a> MetaHost<'a> {
    pub fn new(phase: Phase, module: &'a mut SemanticModule, sandbox: &'a mut Sandbox) -> Self {
        Self {
            phase,
            module,
            sandbox,
        }
    }

    fn check_phase_and_fuel(&mut self, op: MetaOp, fuel: u64) -> MetaResult<()> {
        self.phase.check_op(op)?;
        self.sandbox.consume_fuel(fuel)?;
        Ok(())
    }

    /// 1. `forge.meta.inspect_types()`
    pub fn inspect_types(&mut self) -> MetaResult<Vec<TypeDef>> {
        self.check_phase_and_fuel(MetaOp::InspectTypes, 5)?;
        Ok(self.module.types.values().cloned().collect())
    }

    /// 2. `forge.meta.inspect_ir(fn_name?)`
    pub fn inspect_ir(&mut self, fn_name: Option<&str>) -> MetaResult<Vec<FunctionIr>> {
        self.check_phase_and_fuel(MetaOp::InspectIr, 5)?;
        match fn_name {
            Some(name) => {
                let func = self.module.functions.get(name).cloned().ok_or_else(|| {
                    MetaError::IrInvalid(format!("inspect_ir: unknown function '{name}'"))
                })?;
                Ok(vec![func])
            }
            None => Ok(self.module.functions.values().cloned().collect()),
        }
    }

    /// 3. `forge.meta.generate_declarations(decls)`
    pub fn generate_declarations(&mut self, decls: Vec<Declaration>) -> MetaResult<usize> {
        self.check_phase_and_fuel(MetaOp::GenerateDeclarations, 10)?;
        let mut added = 0usize;
        for decl in decls {
            let mem = (decl.name.len() + decl.kind.len() + decl.body.len()) as u64;
            self.sandbox.allocate_memory(mem)?;
            if let Some(ref td) = decl.type_def {
                self.module.types.insert(td.name.clone(), td.clone());
            }
            self.module.declarations.push(decl);
            added += 1;
        }
        Ok(added)
    }

    /// 4. `forge.meta.generate_data(name, bytes, write_path?)`
    pub fn generate_data(
        &mut self,
        name: &str,
        bytes: Vec<u8>,
        write_path: Option<&str>,
    ) -> MetaResult<String> {
        self.check_phase_and_fuel(MetaOp::GenerateData, 10)?;
        self.sandbox.allocate_memory(bytes.len() as u64)?;
        let digest = sha256_hex(&bytes);
        if let Some(path) = write_path {
            self.sandbox.stage_write(path, bytes.clone())?;
        }
        self.module.generated_data.insert(name.to_string(), bytes);
        Ok(digest)
    }

    /// 5. `forge.meta.generate_code(name, source, write_path?)`
    pub fn generate_code(
        &mut self,
        name: &str,
        source: &str,
        write_path: Option<&str>,
    ) -> MetaResult<String> {
        self.check_phase_and_fuel(MetaOp::GenerateCode, 10)?;
        self.sandbox.allocate_memory(source.len() as u64)?;
        let digest = sha256_hex(source.as_bytes());
        if let Some(path) = write_path {
            self.sandbox.stage_write(path, source.as_bytes().to_vec())?;
        }
        self.module
            .generated_code
            .insert(name.to_string(), source.to_string());
        Ok(digest)
    }

    /// 6. `forge.meta.replace_ir(fn_name, new_ir)`
    ///
    /// Transactional: validates types, SSA single-assignment, arities, and cross-function callers
    /// before committing. Rolls back cleanly without mutating the module on invalid IR.
    pub fn replace_ir(&mut self, fn_name: &str, mut new_ir: FunctionIr) -> MetaResult<String> {
        self.check_phase_and_fuel(MetaOp::ReplaceIr, 25)?;
        if new_ir.name.is_empty() {
            new_ir.name = fn_name.to_string();
        }
        if new_ir.name != fn_name {
            return Err(MetaError::IrInvalid(format!(
                "replace_ir target '{fn_name}' does not match FunctionIr.name '{}'",
                new_ir.name
            )));
        }

        // Snapshot before mutation for transactional rollback
        let snapshot = self.module.functions.clone();
        let mut candidate = snapshot.clone();
        candidate.insert(fn_name.to_string(), new_ir.clone());

        // Validate replaced function AND all functions in module (catches caller arity/type breakage).
        // Rollback is automatic because `self.module.functions` is not mutated until after validation.
        for func in candidate.values() {
            validate_function_ir(&candidate, func)?;
        }

        let hash = new_ir.content_hash()?;
        self.module.functions = candidate;
        Ok(hash)
    }

    /// 7. `forge.meta.specialize_function(fn_name, const_args)`
    ///
    /// Partial evaluation & constant propagation creating a validated specialized clone.
    pub fn specialize_function(
        &mut self,
        fn_name: &str,
        const_args: BTreeMap<String, IrValue>,
    ) -> MetaResult<FunctionIr> {
        self.check_phase_and_fuel(MetaOp::SpecializeFunction, 30)?;
        let specialized = specialize_function_ir(&self.module.functions, fn_name, &const_args)?;
        self.module
            .functions
            .insert(specialized.name.clone(), specialized.clone());
        Ok(specialized)
    }

    /// 8. `forge.meta.register_pass(pass_spec)`
    pub fn register_pass(&mut self, pass_spec: PassSpec) -> MetaResult<()> {
        self.check_phase_and_fuel(MetaOp::RegisterPass, 10)?;
        if pass_spec.name.trim().is_empty() {
            return Err(MetaError::IrInvalid(
                "pass_spec.name cannot be empty".to_string(),
            ));
        }
        if pass_spec.target_phase < self.phase {
            return Err(MetaError::PhaseViolation(format!(
                "cannot register pass '{}' targeting earlier phase '{}' from phase '{}'",
                pass_spec.name,
                pass_spec.target_phase.as_str(),
                self.phase.as_str()
            )));
        }
        self.module.registered_passes.push(pass_spec);
        Ok(())
    }

    /// 9. `forge.meta.run_tests(tests)`
    ///
    /// Executes compile-time test assertions inside the deterministic IR evaluator.
    pub fn run_tests(&mut self, tests: Vec<CompileTimeTest>) -> MetaResult<Vec<CompileTimeTestResult>> {
        self.check_phase_and_fuel(MetaOp::RunTests, 15)?;
        let mut results = Vec::with_capacity(tests.len());

        for test in tests {
            self.sandbox.consume_fuel(10)?;
            let remaining = self
                .sandbox
                .max_fuel()
                .saturating_sub(self.sandbox.fuel_used());
            let mut eval_fuel = remaining.min(100_000);
            let before = eval_fuel;

            let eval_res = eval_function_ir(
                &self.module.functions,
                &test.fn_name,
                &test.args,
                &mut eval_fuel,
                0,
            );
            let used = before.saturating_sub(eval_fuel);
            self.sandbox.consume_fuel(used)?;

            let result = match eval_res {
                Ok(actual) => {
                    let passed = actual == test.expected;
                    CompileTimeTestResult {
                        name: test.name,
                        fn_name: test.fn_name,
                        passed,
                        expected: test.expected,
                        actual: Some(actual),
                        error: if passed {
                            None
                        } else {
                            Some("actual return value did not match expected".to_string())
                        },
                    }
                }
                Err(err) => CompileTimeTestResult {
                    name: test.name,
                    fn_name: test.fn_name,
                    passed: false,
                    expected: test.expected,
                    actual: None,
                    error: Some(err.to_string()),
                },
            };
            self.module.test_results.push(result.clone());
            results.push(result);
        }

        Ok(results)
    }

    /// 10. `forge.meta.generate_bindings(target_lang, write_path?)`
    ///
    /// Supports `"c"`, `"python"`, `"typescript"`, `"rust"`.
    pub fn generate_bindings(
        &mut self,
        target_lang: &str,
        write_path: Option<&str>,
    ) -> MetaResult<String> {
        self.check_phase_and_fuel(MetaOp::GenerateBindings, 25)?;
        let lang = target_lang.trim().to_ascii_lowercase();
        let code = match lang.as_str() {
            "c" => render_c_bindings(self.module),
            "python" | "py" => render_python_bindings(self.module),
            "typescript" | "ts" => render_typescript_bindings(self.module),
            "rust" | "rs" => render_rust_bindings(self.module),
            other => {
                return Err(MetaError::VmRuntime(format!(
                    "unsupported binding target language '{other}' (expected c|python|typescript|rust)"
                )));
            }
        };

        let canonical_lang = match lang.as_str() {
            "py" => "python",
            "ts" => "typescript",
            "rs" => "rust",
            x => x,
        }
        .to_string();

        self.sandbox.allocate_memory(code.len() as u64)?;
        if let Some(path) = write_path {
            self.sandbox.stage_write(path, code.as_bytes().to_vec())?;
        }
        self.module.bindings.insert(canonical_lang, code.clone());
        Ok(code)
    }

    /// 11. `forge.meta.process_assets(glob, transform, output_dir)`
    ///
    /// Respects both `filesystem_read` and `filesystem_write` capability allowlists!
    pub fn process_assets(
        &mut self,
        glob_pattern: &str,
        transform: AssetTransform,
        output_dir: &str,
    ) -> MetaResult<Vec<String>> {
        self.check_phase_and_fuel(MetaOp::ProcessAssets, 20)?;
        let matched_files = self.sandbox.list_matching_files(glob_pattern)?;
        let out_prefix = output_dir
            .trim()
            .replace('\\', "/")
            .trim_start_matches("./")
            .trim_end_matches('/')
            .to_string();

        let mut written = Vec::new();

        if matches!(transform, AssetTransform::HashManifest) {
            let mut manifest: BTreeMap<String, String> = BTreeMap::new();
            for rel_path in &matched_files {
                let bytes = self.sandbox.read_file_bytes(rel_path)?;
                manifest.insert(rel_path.clone(), sha256_hex(&bytes));
            }
            let manifest_json = serde_json::to_string_pretty(&manifest)
                .map_err(|e| MetaError::VmRuntime(format!("manifest serialize error: {e}")))?;
            let out_path = if out_prefix.is_empty() {
                "asset_manifest.json".to_string()
            } else {
                format!("{out_prefix}/asset_manifest.json")
            };
            let staged = self
                .sandbox
                .stage_write(&out_path, manifest_json.into_bytes())?;
            written.push(staged);
            return Ok(written);
        }

        for rel_path in matched_files {
            let bytes = self.sandbox.read_file_bytes(&rel_path)?;
            let transformed = apply_asset_transform(&bytes, &transform)?;
            let file_name = Path::new(&rel_path)
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| rel_path.clone());
            let out_path = if out_prefix.is_empty() {
                file_name
            } else {
                format!("{out_prefix}/{file_name}")
            };
            let staged = self.sandbox.stage_write(&out_path, transformed)?;
            written.push(staged);
        }

        Ok(written)
    }

    /// 12. `forge.meta.construct_build_graph(nodes, edges)`
    ///
    /// Transactional DAG construction with strict cycle detection (`E_CYCLE_DETECTED`).
    pub fn construct_build_graph(
        &mut self,
        nodes: Vec<BuildNode>,
        edges: Vec<BuildEdge>,
    ) -> MetaResult<Vec<String>> {
        self.check_phase_and_fuel(MetaOp::ConstructBuildGraph, 20)?;
        let mut candidate = self.module.build_graph.clone();
        for node in nodes {
            if node.id.trim().is_empty() {
                return Err(MetaError::IrInvalid(
                    "build graph node id cannot be empty".to_string(),
                ));
            }
            candidate.nodes.insert(node.id.clone(), node);
        }
        for edge in edges {
            candidate.edges.insert(edge);
        }
        let topo_order = candidate.validate_and_topo_sort()?;
        self.module.build_graph = candidate;
        Ok(topo_order)
    }

    /// 13. `forge.meta.request_optimization_experiment(fn_name, goal, constraints)`
    ///
    /// Emits a content-hashed deterministic ticket to `.axon/meta/experiments.jsonl`
    /// WITHOUT breaking `deterministic: true`, AND replays pinned verified rewrites
    /// from `superopt.lock.json` if present!
    pub fn request_optimization_experiment(
        &mut self,
        fn_name: &str,
        goal: &str,
        constraints: BTreeMap<String, serde_json::Value>,
    ) -> MetaResult<OptimizationTicket> {
        self.check_phase_and_fuel(MetaOp::RequestOptimizationExperiment, 25)?;
        let orig_fn = self.module.functions.get(fn_name).ok_or_else(|| {
            MetaError::IrInvalid(format!(
                "request_optimization_experiment: unknown function '{fn_name}'"
            ))
        })?;
        let input_ir_hash = orig_fn.content_hash()?;
        let constraints_json = serde_json::to_string(&constraints).map_err(|e| {
            MetaError::VmRuntime(format!("failed to serialize constraints: {e}"))
        })?;

        let mut hasher = Sha256::new();
        hasher.update(fn_name.as_bytes());
        hasher.update(b"\0");
        hasher.update(input_ir_hash.as_bytes());
        hasher.update(b"\0");
        hasher.update(goal.as_bytes());
        hasher.update(b"\0");
        hasher.update(constraints_json.as_bytes());
        let ticket_id = hex::encode(hasher.finalize());

        let mut replayed_from_lockfile = false;
        let mut applied_ir_hash: Option<String> = None;

        // Check for pinned verified rewrite in superopt.lock.json
        if let Some((_lock_path, lock_text)) = self.sandbox.read_superopt_lockfile()? {
            let lockfile: SuperoptLockfile = serde_json::from_str(&lock_text).map_err(|e| {
                MetaError::IrInvalid(format!("failed to parse superopt.lock.json: {e}"))
            })?;

            if let Some(entry) = lockfile.entries.iter().find(|e| {
                let by_id = e.ticket_id.as_deref() == Some(ticket_id.as_str());
                let by_sig = e.fn_name == fn_name
                    && e.input_ir_hash == input_ir_hash
                    && e.goal == goal;
                by_id || by_sig
            }) {
                if !entry.verified {
                    return Err(MetaError::IrInvalid(format!(
                        "superopt.lock.json entry for '{fn_name}' is not marked verified"
                    )));
                }
                // Validate transactionally before applying
                let mut candidate = self.module.functions.clone();
                let mut rewritten = entry.rewritten_ir.clone();
                if rewritten.name.is_empty() {
                    rewritten.name = fn_name.to_string();
                }
                if rewritten.name != fn_name {
                    return Err(MetaError::IrInvalid(format!(
                        "superopt.lock.json rewrite name '{}' != '{fn_name}'",
                        rewritten.name
                    )));
                }
                candidate.insert(fn_name.to_string(), rewritten.clone());
                for f in candidate.values() {
                    validate_function_ir(&candidate, f)?;
                }
                let new_hash = rewritten.content_hash()?;
                self.module.functions = candidate;
                replayed_from_lockfile = true;
                applied_ir_hash = Some(new_hash);
            }
        }

        let virtual_time_ms = self.sandbox.clock_ms()?;
        let ticket = OptimizationTicket {
            ticket_id: ticket_id.clone(),
            fn_name: fn_name.to_string(),
            input_ir_hash,
            goal: goal.to_string(),
            constraints,
            virtual_time_ms,
            replayed_from_lockfile,
            applied_ir_hash,
        };

        let ticket_line = serde_json::to_string(&ticket)
            .map_err(|e| MetaError::VmRuntime(format!("failed to serialize ticket: {e}")))?;
        self.sandbox
            .stage_experiment_ticket(ticket_id, ticket_line);
        self.module.experiment_tickets.push(ticket.clone());

        Ok(ticket)
    }

    /// 14. `forge.meta.emit_diagnostic(severity, code, message, span?)`
    pub fn emit_diagnostic(
        &mut self,
        severity: Severity,
        code: &str,
        message: &str,
        span: Option<Span>,
    ) -> MetaResult<Diagnostic> {
        self.check_phase_and_fuel(MetaOp::EmitDiagnostic, 2)?;
        let diag = Diagnostic {
            severity,
            code: code.to_string(),
            message: message.to_string(),
            span,
        };
        self.module.diagnostics.push(diag.clone());
        Ok(diag)
    }
}

fn apply_asset_transform(bytes: &[u8], transform: &AssetTransform) -> MetaResult<Vec<u8>> {
    match transform {
        AssetTransform::Copy => Ok(bytes.to_vec()),
        AssetTransform::Uppercase => {
            let s = std::str::from_utf8(bytes)
                .map_err(|e| MetaError::VmRuntime(format!("asset not valid UTF-8: {e}")))?;
            Ok(s.to_uppercase().into_bytes())
        }
        AssetTransform::Lowercase => {
            let s = std::str::from_utf8(bytes)
                .map_err(|e| MetaError::VmRuntime(format!("asset not valid UTF-8: {e}")))?;
            Ok(s.to_lowercase().into_bytes())
        }
        AssetTransform::Trim => {
            let s = std::str::from_utf8(bytes)
                .map_err(|e| MetaError::VmRuntime(format!("asset not valid UTF-8: {e}")))?;
            Ok(s.trim().as_bytes().to_vec())
        }
        AssetTransform::MinifyJson => {
            let val: serde_json::Value = serde_json::from_slice(bytes)
                .map_err(|e| MetaError::VmRuntime(format!("invalid JSON asset: {e}")))?;
            serde_json::to_vec(&val)
                .map_err(|e| MetaError::VmRuntime(format!("failed to minify JSON: {e}")))
        }
        AssetTransform::Prefix { prefix } => {
            let mut out = prefix.as_bytes().to_vec();
            out.extend_from_slice(bytes);
            Ok(out)
        }
        AssetTransform::Replace { from, to } => {
            let s = std::str::from_utf8(bytes)
                .map_err(|e| MetaError::VmRuntime(format!("asset not valid UTF-8: {e}")))?;
            Ok(s.replace(from, to).into_bytes())
        }
        AssetTransform::HashManifest => Ok(bytes.to_vec()),
    }
}

fn render_c_type(ty: &IrType) -> String {
    match ty {
        IrType::Unit => "void".to_string(),
        IrType::Bool => "bool".to_string(),
        IrType::I64 => "int64_t".to_string(),
        IrType::F64 => "double".to_string(),
        IrType::Str => "const char*".to_string(),
        IrType::Bytes => "const uint8_t*".to_string(),
        IrType::Struct(name) => format!("struct {name}"),
        IrType::List(inner) => format!("{}*", render_c_type(inner)),
    }
}

fn render_c_bindings(module: &SemanticModule) -> String {
    let mut out = String::new();
    let guard = format!(
        "AXON_{}_H",
        module
            .name
            .to_uppercase()
            .replace(|c: char| !c.is_ascii_alphanumeric(), "_")
    );
    out.push_str(&format!("/* Auto-generated C bindings for module '{}' */\n", module.name));
    out.push_str(&format!("#ifndef {guard}\n#define {guard}\n\n"));
    out.push_str("#include <stdbool.h>\n#include <stdint.h>\n#include <stddef.h>\n\n");

    for td in module.types.values() {
        out.push_str(&format!("typedef struct {} {{\n", td.name));
        for f in &td.fields {
            out.push_str(&format!("    {} {};\n", render_c_type(&f.ty), f.name));
        }
        out.push_str(&format!("}} {};\n\n", td.name));
    }

    for func in module.functions.values() {
        let params: Vec<String> = if func.params.is_empty() {
            vec!["void".to_string()]
        } else {
            func.params
                .iter()
                .map(|p| format!("{} {}", render_c_type(&p.ty), p.name))
                .collect()
        };
        out.push_str(&format!(
            "{} {}({});\n",
            render_c_type(&func.return_type),
            func.name,
            params.join(", ")
        ));
    }

    out.push_str(&format!("\n#endif /* {guard} */\n"));
    out
}

fn render_py_type(ty: &IrType) -> String {
    match ty {
        IrType::Unit => "None".to_string(),
        IrType::Bool => "bool".to_string(),
        IrType::I64 => "int".to_string(),
        IrType::F64 => "float".to_string(),
        IrType::Str => "str".to_string(),
        IrType::Bytes => "bytes".to_string(),
        IrType::Struct(name) => name.clone(),
        IrType::List(inner) => format!("list[{}]", render_py_type(inner)),
    }
}

fn render_python_bindings(module: &SemanticModule) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "# Auto-generated Python bindings for module '{}'\n",
        module.name
    ));
    out.push_str("from __future__ import annotations\nfrom dataclasses import dataclass\n\n");

    for td in module.types.values() {
        out.push_str("@dataclass\n");
        out.push_str(&format!("class {}:\n", td.name));
        if td.fields.is_empty() {
            out.push_str("    pass\n");
        } else {
            for f in &td.fields {
                out.push_str(&format!("    {}: {}\n", f.name, render_py_type(&f.ty)));
            }
        }
        out.push('\n');
    }

    for func in module.functions.values() {
        let params: Vec<String> = func
            .params
            .iter()
            .map(|p| format!("{}: {}", p.name, render_py_type(&p.ty)))
            .collect();
        out.push_str(&format!(
            "def {}({}) -> {}:\n    raise NotImplementedError(\"FFI stub for {}\")\n\n",
            func.name,
            params.join(", "),
            render_py_type(&func.return_type),
            func.name
        ));
    }

    out
}

fn render_ts_type(ty: &IrType) -> String {
    match ty {
        IrType::Unit => "void".to_string(),
        IrType::Bool => "boolean".to_string(),
        IrType::I64 | IrType::F64 => "number".to_string(),
        IrType::Str => "string".to_string(),
        IrType::Bytes => "Uint8Array".to_string(),
        IrType::Struct(name) => name.clone(),
        IrType::List(inner) => format!("Array<{}>", render_ts_type(inner)),
    }
}

fn render_typescript_bindings(module: &SemanticModule) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "// Auto-generated TypeScript bindings for module '{}'\n\n",
        module.name
    ));

    for td in module.types.values() {
        out.push_str(&format!("export interface {} {{\n", td.name));
        for f in &td.fields {
            out.push_str(&format!("  {}: {};\n", f.name, render_ts_type(&f.ty)));
        }
        out.push_str("}\n\n");
    }

    for func in module.functions.values() {
        let params: Vec<String> = func
            .params
            .iter()
            .map(|p| format!("{}: {}", p.name, render_ts_type(&p.ty)))
            .collect();
        out.push_str(&format!(
            "export declare function {}({}): {};\n",
            func.name,
            params.join(", "),
            render_ts_type(&func.return_type)
        ));
    }

    out
}

fn render_rust_type(ty: &IrType) -> String {
    match ty {
        IrType::Unit => "()".to_string(),
        IrType::Bool => "bool".to_string(),
        IrType::I64 => "i64".to_string(),
        IrType::F64 => "f64".to_string(),
        IrType::Str => "String".to_string(),
        IrType::Bytes => "Vec<u8>".to_string(),
        IrType::Struct(name) => name.clone(),
        IrType::List(inner) => format!("Vec<{}>", render_rust_type(inner)),
    }
}

fn render_rust_bindings(module: &SemanticModule) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "// Auto-generated Rust bindings for module '{}'\n\n",
        module.name
    ));

    for td in module.types.values() {
        out.push_str("#[derive(Debug, Clone, PartialEq)]\n");
        out.push_str(&format!("pub struct {} {{\n", td.name));
        for f in &td.fields {
            out.push_str(&format!("    pub {}: {},\n", f.name, render_rust_type(&f.ty)));
        }
        out.push_str("}\n\n");
    }

    out.push_str("extern \"C\" {\n");
    for func in module.functions.values() {
        let params: Vec<String> = func
            .params
            .iter()
            .map(|p| format!("{}: {}", p.name, render_rust_type(&p.ty)))
            .collect();
        out.push_str(&format!(
            "    pub fn {}({}) -> {};\n",
            func.name,
            params.join(", "),
            render_rust_type(&func.return_type)
        ));
    }
    out.push_str("}\n");

    out
}
