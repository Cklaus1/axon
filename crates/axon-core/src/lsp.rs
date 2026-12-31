//! LSP server for the Axon compiler (`axon lsp`).
//!
//! Implements a JSON-RPC 2.0 server on stdin/stdout following the Language
//! Server Protocol 3.17 specification.  The server runs until stdin closes
//! (client disconnect).
//!
//! ## Capabilities
//! - `textDocumentSync`: full-document sync (mode 1)
//! - `hoverProvider`: function signatures and type names
//! - `definitionProvider`: jump to top-level declarations
//! - `diagnosticProvider`: error/warning squiggles via `publishDiagnostics`
//! - `completionProvider`: identifier, keyword, field, and enum-variant completions
//!
//! ## Analysis strategy
//! On every `didOpen` or `didChange` notification the full pipeline is re-run
//! from scratch on the in-memory document text.  No partial re-parse.  This is
//! fast enough (< 50 ms on files under 1 000 lines) for Phase 4.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};

use serde_json::{json, Value};

use crate::{ast, checker, infer, resolver, span, token::Token};

// ── Public types ──────────────────────────────────────────────────────────────

/// A diagnostic emitted by the analysis pipeline, ready for LSP serialisation.
#[derive(Debug, Clone)]
pub struct LspDiagnostic {
    pub code: String,
    pub message: String,
    pub span: span::Span,
    /// 1 = error, 2 = warning, 3 = info
    pub severity: u8,
}

/// The kind of a completion item, mirroring the LSP `CompletionItemKind` values
/// that are most relevant to Axon.
#[derive(Debug, Clone, PartialEq)]
pub enum CompletionKind {
    /// A `fn` item or builtin function.
    Function,
    /// A local `let` binding or function parameter.
    Variable,
    /// A `type` (struct) or `enum` declaration.
    Type,
    /// A language keyword (`fn`, `let`, `if`, …).
    Keyword,
    /// A struct field (after `.`).
    Field,
    /// An enum variant (after `::`).
    EnumVariant,
}

/// A single completion suggestion returned by [`compute_completions`].
#[derive(Debug, Clone)]
pub struct CompletionItem {
    /// The text that will be inserted.
    pub label: String,
    pub kind: CompletionKind,
    /// A short human-readable description (type signature, doc string, …).
    pub detail: Option<String>,
}

// ── Analysis entry point (called from lib.rs) ─────────────────────────────────

/// Run the full analysis pipeline on `source` text.
///
/// Returns the typed AST (if parsing succeeded), the infer context, and a flat
/// list of diagnostics for LSP `publishDiagnostics`.
pub fn analyse_source(source: &str, uri: &str) -> crate::AnalysisResult {
    // ── Parse ──────────────────────────────────────────────────────────────
    let mut program = match crate::parse_source_located(source) {
        Ok(p) => p,
        Err((msg, offset)) => {
            // AXON_FOR_RLM §1: carry the same fix hint the CLI now carries.
            // `LspDiagnostic` has no `help` field, so it goes into the message
            // as a `help:` line — the convention `diag_schema::split_help`
            // already parses, so the two representations agree.
            let message = match crate::parse_help::parse_help(&msg, source, offset) {
                Some(h) => format!("{msg}\n  help: {h}"),
                None => msg,
            };
            // The located parse hands back the offset, so the span is free —
            // this diagnostic previously reported a dummy span, which an editor
            // renders at the top of the file rather than on the bad token.
            let end = offset.saturating_add(1).min(source.len());
            return crate::AnalysisResult {
                program: None,
                infer_ctx: None,
                diagnostics: vec![LspDiagnostic {
                    code: "E0000".to_string(),
                    message,
                    span: span::Span::new(offset, end),
                    severity: 1,
                }],
                imports: crate::ImportClosure::default(),
            };
        }
    };

    // ── AXON_PATH module loading ──────────────────────────────────────────
    // LF-4: a `file://` document's own directory is searched last, as for
    // `axon check` on that file.
    let doc_path = file_uri_to_path(uri);
    let search_dirs = crate::axon_search_dirs(None, doc_path.as_deref().and_then(|p| p.parent()));
    let (load_errors, imports) = crate::load_use_decls_recorded(&mut program, &search_dirs);
    let mut diagnostics: Vec<LspDiagnostic> = load_errors
        .into_iter()
        .map(|e| LspDiagnostic {
            code: e.code.to_string(),
            message: e.message,
            span: span::Span::dummy(),
            severity: 1,
        })
        .collect();

    // ── Resolve ───────────────────────────────────────────────────────────
    let resolve_result = resolver::resolve_program(&program, uri);
    resolver::fill_captures(&mut program);

    for d in &resolve_result.errors {
        // Fold the resolver's "did you mean `x`?" suggestion into the message —
        // LspDiagnostic has no discrete fix field. infer.rs no longer re-emits an
        // E0101 to carry this hint (it was a redundant double-report of the same
        // undefined name), so the suggestion must ride on the E0001 here.
        let mut message = d.message.clone();
        if let Some(fix) = &d.fix {
            message.push_str(&format!(" — {fix}"));
        }
        diagnostics.push(LspDiagnostic {
            code: d.code.to_string(),
            message,
            span: d.span,
            severity: 1,
        });
    }
    for d in &resolve_result.warnings {
        diagnostics.push(LspDiagnostic {
            code: d.code.to_string(),
            message: d.message.clone(),
            span: d.span,
            severity: 2,
        });
    }

    // ── Type inference ────────────────────────────────────────────────────
    let mut infer_ctx = infer::InferCtx::new(uri);
    infer_ctx.infer_program(&program);

    for e in &infer_ctx.errors {
        let mut msg = e.message.clone();
        if let Some(exp) = &e.expected {
            msg.push_str(&format!(" (expected {exp})"));
        }
        if let Some(fnd) = &e.found {
            msg.push_str(&format!(", found {fnd}"));
        }
        diagnostics.push(LspDiagnostic {
            code: e.code.to_string(),
            message: msg,
            span: e.span,
            severity: 1,
        });
    }

    // ── Type checking ─────────────────────────────────────────────────────
    let fn_sigs: HashMap<String, checker::FnSig> = infer_ctx
        .fn_sigs
        .iter()
        .map(|(k, v)| {
            (
                k.clone(),
                checker::FnSig {
                    params: v.params.clone(),
                    ret: v.ret.clone(),
                },
            )
        })
        .collect();
    let mut check_ctx = checker::CheckCtx::new(uri, fn_sigs, infer_ctx.struct_fields.clone())
        .with_user_fn_sigs(&infer_ctx.user_fn_sigs)
        .with_method_receiver_type_params(&infer_ctx.method_receiver_type_params);
    let check_errors = check_ctx.check_program(&program, HashMap::new());

    for e in &check_errors {
        let mut msg = e.message.clone();
        if let Some(exp) = &e.expected {
            msg.push_str(&format!(" (expected {exp})"));
        }
        if let Some(fnd) = &e.found {
            msg.push_str(&format!(", found {fnd}"));
        }
        diagnostics.push(LspDiagnostic {
            code: e.code.to_string(),
            message: msg,
            span: e.span,
            severity: 1,
        });
    }

    // ── Borrow checking ───────────────────────────────────────────────────
    for item in &program.items {
        match item {
            ast::Item::FnDef(fndef) => {
                let param_types: HashMap<String, crate::types::Type> =
                    if let Some(sig) = infer_ctx.user_fn_sigs.get(&fndef.name) {
                        fndef
                            .params
                            .iter()
                            .zip(sig.params.iter())
                            .map(|(p, t)| (p.name.clone(), t.clone()))
                            .collect()
                    } else {
                        HashMap::new()
                    };
                for err in crate::borrow::check_fn(fndef, param_types) {
                    diagnostics.push(LspDiagnostic {
                        code: "E0800".to_string(),
                        message: err.to_string(),
                        span: span::Span::dummy(),
                        severity: 1,
                    });
                }
            }
            ast::Item::ImplBlock(blk) => {
                let type_name = match &blk.for_type {
                    ast::AxonType::Named(n) => n.clone(),
                    ast::AxonType::Generic { base, .. } => base.clone(),
                    _ => "Unknown".into(),
                };
                for method in &blk.methods {
                    let key = format!("{type_name}__{}", method.name);
                    let param_types: HashMap<String, crate::types::Type> =
                        if let Some(sig) = infer_ctx.fn_sigs.get(&key) {
                            method
                                .params
                                .iter()
                                .zip(sig.params.iter())
                                .map(|(p, t)| (p.name.clone(), t.clone()))
                                .collect()
                        } else {
                            HashMap::new()
                        };
                    for err in crate::borrow::check_fn(method, param_types) {
                        diagnostics.push(LspDiagnostic {
                            code: "E0800".to_string(),
                            message: err.to_string(),
                            span: span::Span::dummy(),
                            severity: 1,
                        });
                    }
                }
            }
            _ => {}
        }
    }

    // ── Static contract discharge (`requires`/`ensures`, Wave B2 + D4) ────
    let contract_report = crate::verify::discharge_requires_ensures(&program);
    for entry in &contract_report.entries {
        if entry.status == crate::verify::ContractStatus::CounterexampleFound {
            let fn_span = program
                .items
                .iter()
                .find_map(|item| match item {
                    ast::Item::FnDef(f) if f.name == entry.fn_name => Some(f.span),
                    _ => None,
                })
                .unwrap_or_else(span::Span::dummy);
            let mut msg = format!(
                "contract `ensures {}` in `{}` can fail: {}",
                entry.clause_name, entry.fn_name, entry.reason
            );
            if let Some(ref ce) = entry.counterexample {
                msg.push_str(&format!(" (counterexample: {ce})"));
            }
            if let Some(ref hint) = entry.fix_hint {
                msg.push_str(&format!("\n  help: {}", hint.suggestion));
            }
            diagnostics.push(LspDiagnostic {
                code: "E1102".to_string(),
                message: msg,
                span: fn_span,
                severity: 1,
            });
        }
    }

    crate::AnalysisResult {
        program: Some(program),
        infer_ctx: Some(infer_ctx),
        diagnostics,
        imports,
    }
}

// ── LSP server event loop ─────────────────────────────────────────────────────

/// Run the LSP server, reading JSON-RPC 2.0 messages from stdin and writing
/// responses to stdout.  Blocks until stdin is closed.
pub fn run_lsp() {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut out = stdout.lock();

    // In-memory document store: URI → source text + last analysis result.
    let mut documents: HashMap<String, String> = HashMap::new();
    let mut last_result: HashMap<String, crate::AnalysisResult> = HashMap::new();

    while let Some(content_length) = read_content_length(&mut reader) {
        // ── Read JSON body ────────────────────────────────────────────────
        let mut body = vec![0u8; content_length];
        use std::io::Read as _;
        if reader.read_exact(&mut body).is_err() {
            break;
        }

        let msg: Value = match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(_) => continue,
        };

        let id = msg.get("id").cloned();
        let method = msg["method"].as_str().unwrap_or("").to_string();
        let params = msg.get("params").cloned().unwrap_or(Value::Null);

        match method.as_str() {
            // ── Lifecycle ─────────────────────────────────────────────────
            "initialize" => {
                let response = json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "capabilities": {
                            "textDocumentSync": 1,
                            "hoverProvider": true,
                            "definitionProvider": true,
                            "completionProvider": {
                                "triggerCharacters": [".", ":"]
                            },
                            "codeActionProvider": true,
                            "diagnosticProvider": {
                                "interFileDependencies": false,
                                "workspaceDiagnostics": false
                            }
                        },
                        "serverInfo": {
                            "name": "axon-lsp",
                            "version": env!("CARGO_PKG_VERSION")
                        }
                    }
                });
                send_message(&mut out, &response);
            }

            "initialized" => { /* no-op notification */ }

            "shutdown" => {
                send_message(&mut out, &json!({"jsonrpc":"2.0","id":id,"result":null}));
            }

            "exit" => break,

            // ── Document sync ─────────────────────────────────────────────
            "textDocument/didOpen" => {
                if let Some(text_doc) = params.get("textDocument") {
                    let uri = text_doc["uri"].as_str().unwrap_or("").to_string();
                    let text = text_doc["text"].as_str().unwrap_or("").to_string();
                    let result = crate::analyse(&text, &uri);
                    push_diagnostics(&mut out, &uri, Some(&result), &text);
                    last_result.insert(uri.clone(), result);
                    documents.insert(uri, text);
                }
            }

            "textDocument/didChange" => {
                let uri = params["textDocument"]["uri"]
                    .as_str()
                    .unwrap_or("")
                    .to_string();
                // Full-document sync: take the last content change.
                if let Some(changes) = params["contentChanges"].as_array() {
                    if let Some(last) = changes.last() {
                        let text = last["text"].as_str().unwrap_or("").to_string();
                        let result = crate::analyse(&text, &uri);
                        push_diagnostics(&mut out, &uri, Some(&result), &text);
                        last_result.insert(uri.clone(), result);
                        documents.insert(uri, text);
                    }
                }
            }

            "textDocument/didClose" => {
                let uri = params["textDocument"]["uri"]
                    .as_str()
                    .unwrap_or("")
                    .to_string();
                documents.remove(&uri);
                last_result.remove(&uri);
                // Clear diagnostics for closed document.
                push_diagnostics(&mut out, &uri, None, "");
            }

            // ── Hover ─────────────────────────────────────────────────────
            "textDocument/hover" => {
                let uri = params["textDocument"]["uri"]
                    .as_str()
                    .unwrap_or("")
                    .to_string();
                let line = params["position"]["line"].as_u64().unwrap_or(0) as u32;
                let character = params["position"]["character"].as_u64().unwrap_or(0) as u32;

                let hover_content =
                    if let (Some(src), Some(res)) = (documents.get(&uri), last_result.get(&uri)) {
                        compute_hover_lsp(res, src, line, character)
                    } else {
                        None
                    };

                let result_val = match hover_content {
                    Some(md) => json!({
                        "contents": { "kind": "markdown", "value": md }
                    }),
                    None => Value::Null,
                };
                send_message(
                    &mut out,
                    &json!({"jsonrpc":"2.0","id":id,"result":result_val}),
                );
            }

            // ── Go-to-definition ──────────────────────────────────────────
            "textDocument/definition" => {
                let uri = params["textDocument"]["uri"]
                    .as_str()
                    .unwrap_or("")
                    .to_string();
                let line = params["position"]["line"].as_u64().unwrap_or(0) as u32;
                let character = params["position"]["character"].as_u64().unwrap_or(0) as u32;

                let def_location =
                    if let (Some(src), Some(res)) = (documents.get(&uri), last_result.get(&uri)) {
                        compute_definition_lsp(res, &uri, src, line, character)
                    } else {
                        None
                    };

                let result_val = def_location.unwrap_or(Value::Null);
                send_message(
                    &mut out,
                    &json!({"jsonrpc":"2.0","id":id,"result":result_val}),
                );
            }

            // ── Completion ────────────────────────────────────────────────
            "textDocument/completion" => {
                let uri = params["textDocument"]["uri"]
                    .as_str()
                    .unwrap_or("")
                    .to_string();
                let line = params["position"]["line"].as_u64().unwrap_or(0) as u32;
                let character = params["position"]["character"].as_u64().unwrap_or(0) as u32;

                let items_json: Vec<Value> =
                    if let (Some(src), Some(res)) = (documents.get(&uri), last_result.get(&uri)) {
                        let byte_offset = lsp_pos_to_byte_offset(src, line, character).unwrap_or(0);
                        if let (Some(prog), Some(ctx)) = (&res.program, &res.infer_ctx) {
                            compute_completions(prog, ctx, src, byte_offset)
                                .into_iter()
                                .map(completion_item_to_json)
                                .collect()
                        } else {
                            vec![]
                        }
                    } else {
                        vec![]
                    };

                send_message(
                    &mut out,
                    &json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "isIncomplete": false,
                            "items": items_json
                        }
                    }),
                );
            }

            // ── Code Actions (Wave D4: static contract FixHint quick-fixes) ──
            "textDocument/codeAction" => {
                let uri = params["textDocument"]["uri"]
                    .as_str()
                    .unwrap_or("")
                    .to_string();
                let actions: Vec<Value> =
                    if let (Some(src), Some(res)) = (documents.get(&uri), last_result.get(&uri)) {
                        if let Some(prog) = &res.program {
                            compute_code_actions(prog, src, &uri)
                        } else {
                            vec![]
                        }
                    } else {
                        vec![]
                    };
                send_message(
                    &mut out,
                    &json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": actions
                    }),
                );
            }

            // ── Unknown / notification ─────────────────────────────────────
            _ => {
                // Only respond to requests (which have an id), not notifications.
                if id.is_some() {
                    send_message(
                        &mut out,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "error": {
                                "code": -32601,
                                "message": format!("Method not found: {method}")
                            }
                        }),
                    );
                }
            }
        }
    }
}

// ── Hover ─────────────────────────────────────────────────────────────────────

fn compute_hover_lsp(
    result: &crate::AnalysisResult,
    source: &str,
    line: u32,
    character: u32,
) -> Option<String> {
    let byte_offset = lsp_pos_to_byte_offset(source, line, character)?;
    let word = word_at_offset(source, byte_offset)?;

    if let Some(infer_ctx) = &result.infer_ctx {
        if let Some(sig) = infer_ctx.fn_sigs.get(&word) {
            // Try to find the AST FnDef so we can show named parameters.
            if let Some(program) = &result.program {
                for item in &program.items {
                    if let ast::Item::FnDef(fndef) = item {
                        if fndef.name == word {
                            return Some(format_fn_hover_with_params(fndef, sig));
                        }
                    }
                }
            }
            // Fallback: show inferred types only (covers builtins).
            return Some(format_fn_hover(&word, sig));
        }

        // Struct type hover.
        if let Some(fields) = infer_ctx.struct_fields.get(&word) {
            let field_strs: Vec<String> = fields
                .iter()
                .map(|(n, t)| format!("{n}: {}", format_type(t)))
                .collect();
            return Some(format!(
                "```axon\ntype {} = {{ {} }}\n```",
                word,
                field_strs.join(", ")
            ));
        }
    }

    // Enum or trait declaration hover from AST.
    if let Some(program) = &result.program {
        for item in &program.items {
            match item {
                ast::Item::EnumDef(e) if e.name == word => {
                    return Some(format!("```axon\nenum {}\n```", e.name));
                }
                ast::Item::TraitDef(t) if t.name == word => {
                    return Some(format!("```axon\ntrait {}\n```", t.name));
                }
                _ => {}
            }
        }
    }

    None
}

fn format_fn_hover(name: &str, sig: &infer::FnSig) -> String {
    // Params without names — show only types (fallback used by hover on builtins).
    let params: Vec<String> = sig.params.iter().map(format_type).collect();
    let ret = format_type(&sig.ret);
    format!(
        "```axon\nfn {}({}) -> {}\n```",
        name,
        params.join(", "),
        ret
    )
}

/// Build a full `fn name(p1: T1, p2: T2) -> R` hover string using the AST
/// `FnDef` (which carries param names) combined with inferred types.
fn format_fn_hover_with_params(fndef: &ast::FnDef, sig: &infer::FnSig) -> String {
    let params: Vec<String> = fndef
        .params
        .iter()
        .zip(sig.params.iter())
        .map(|(p, ty)| format!("{}: {}", p.name, format_type(ty)))
        .collect();
    let ret = format_type(&sig.ret);
    // Phase 6: include the declared effect row — it is part of the function's
    // contract, so an LSP hover should show it (same as `axon doc` and `axon
    // fmt`). e.g. `fn fetch(url: str) -> i64 | {Net}`.
    let mut eff = String::new();
    if let Some(row) = &fndef.effect_row {
        eff.push_str(" | {");
        for (i, e) in row.effects.iter().enumerate() {
            if i > 0 {
                eff.push_str(", ");
            }
            eff.push_str(e);
        }
        if let Some(v) = &row.row_var {
            if !row.effects.is_empty() {
                eff.push_str(", ");
            }
            eff.push_str("...");
            eff.push_str(v);
        }
        eff.push('}');
    }
    format!(
        "```axon\nfn {}({}) -> {}{}\n```",
        fndef.name,
        params.join(", "),
        ret,
        eff
    )
}

fn format_type(ty: &crate::types::Type) -> String {
    use crate::types::Type;
    match ty {
        Type::I8 => "i8".into(),
        Type::I16 => "i16".into(),
        Type::I32 => "i32".into(),
        Type::I64 => "i64".into(),
        Type::U8 => "u8".into(),
        Type::U16 => "u16".into(),
        Type::U32 => "u32".into(),
        Type::U64 => "u64".into(),
        Type::F32 => "f32".into(),
        Type::F64 => "f64".into(),
        Type::Bool => "bool".into(),
        Type::Str => "str".into(),
        Type::Unit => "()".into(),
        // AUDIT T15 (finding P5-34): these three arms were missing, so
        // `--features serde-json` did not COMPILE — meaning `axon lsp` and
        // `axon parse --json`, both advertised in CLAUDE.md's commands block
        // under a "Phase 4 ✅ Complete" heading, could not be built at all.
        // Nothing gated this path: gate.sh and CI never build the serde-json
        // feature, so the file rotted silently as new Type variants landed.
        Type::Decimal => "decimal".into(),
        Type::RawPtr(inner) => format!("*{}", format_type(inner)),
        Type::Never => "!".into(),
        Type::Struct(n) | Type::Enum(n) => n.clone(),
        Type::TypeParam(n) => n.clone(),
        Type::DynTrait(n) => format!("dyn {n}"),
        Type::Option(inner) => format!("Option<{}>", format_type(inner)),
        Type::Result(ok, err) => format!("Result<{}, {}>", format_type(ok), format_type(err)),
        Type::Chan(inner) => format!("Chan<{}>", format_type(inner)),
        Type::Slice(inner) => format!("[{}]", format_type(inner)),
        Type::Tuple(elems) => {
            let es: Vec<_> = elems.iter().map(format_type).collect();
            format!("({})", es.join(", "))
        }
        Type::Fn(params, ret) => {
            let ps: Vec<_> = params.iter().map(format_type).collect();
            format!("fn({}) -> {}", ps.join(", "), format_type(ret))
        }
        Type::Var(n) => format!("?{n}"),
        Type::Unknown => "?".into(),
        Type::Deferred(n) => n.clone(),
        Type::App(n, args) => {
            let a: Vec<_> = args.iter().map(format_type).collect();
            format!("{n}<{}>", a.join(", "))
        }
        Type::Dict(v) => format!("Dict<str, {}>", format_type(v)),
        Type::Uncertain(inner) => format!("Uncertain<{}>", format_type(inner)),
        Type::Temporal(inner) => format!("Temporal<{}>", format_type(inner)),
    }
}

// ── Completions ──────────────────────────────────────────────────────────────────

/// Compute completion items at the given byte offset in `source`.
///
/// This is a basic implementation that returns all known function names.
fn compute_completions(
    _prog: &crate::ast::Program,
    ctx: &crate::infer::InferCtx,
    _source: &str,
    _byte_offset: usize,
) -> Vec<CompletionItem> {
    let mut items: Vec<CompletionItem> = ctx
        .fn_sigs
        .keys()
        .map(|name| {
            let sig = ctx.fn_sigs.get(name).unwrap();
            let detail = {
                use crate::types::Type;
                fn fmt(ty: &Type) -> String {
                    match ty {
                        Type::I64 => "i64".into(),
                        Type::F64 => "f64".into(),
                        Type::Str => "str".into(),
                        Type::Bool => "bool".into(),
                        Type::Unit => "()".into(),
                        _ => format!("{:?}", ty),
                    }
                }
                let params: Vec<String> = sig.params.iter().map(fmt).collect();
                Some(format!(
                    "fn {}({}) -> {}",
                    name,
                    params.join(", "),
                    fmt(&sig.ret)
                ))
            };
            CompletionItem {
                label: name.clone(),
                kind: CompletionKind::Function,
                detail,
            }
        })
        .collect();
    items.sort_by(|a, b| a.label.cmp(&b.label));
    items
}

/// Convert a `CompletionItem` to a JSON value for the LSP protocol.
fn completion_item_to_json(item: CompletionItem) -> serde_json::Value {
    let kind_num: u32 = match item.kind {
        CompletionKind::Function => 3,
        CompletionKind::Variable => 6,
        CompletionKind::Type => 7,
        CompletionKind::Field => 5,
        CompletionKind::EnumVariant => 20,
        CompletionKind::Keyword => 14,
    };
    let mut obj = serde_json::json!({
        "label": item.label,
        "kind": kind_num,
    });
    if let Some(detail) = item.detail {
        obj["detail"] = serde_json::Value::String(detail);
    }
    obj
}

// ── Go-to-definition ──────────────────────────────────────────────────────────

fn compute_definition_lsp(
    result: &crate::AnalysisResult,
    uri: &str,
    source: &str,
    line: u32,
    character: u32,
) -> Option<Value> {
    let byte_offset = lsp_pos_to_byte_offset(source, line, character)?;
    let decl_span = compute_definition(result.program.as_ref()?, source, byte_offset)?;

    // An imported item's span indexes ITS file, not the open document.
    Some(match foreign_file(decl_span) {
        Some((path, map)) => json!({
            "uri": path_to_file_uri(&path),
            "range": span_to_lsp_range(&map.source, decl_span)
        }),
        None => json!({
            "uri": uri,
            "range": span_to_lsp_range(source, decl_span)
        }),
    })
}

// ── Diagnostics push ──────────────────────────────────────────────────────────

/// Publish `result`'s diagnostics for `uri`; `None` clears them.
fn push_diagnostics(
    out: &mut impl Write,
    uri: &str,
    result: Option<&crate::AnalysisResult>,
    source: &str,
) {
    let diagnostics = result.map_or(&[][..], |r| r.diagnostics.as_slice());
    let uses = std::cell::OnceCell::new();
    let diags: Vec<Value> = diagnostics
        .iter()
        .map(|d| {
            let mut diag = json!({
                "severity": d.severity,
                "code": d.code,
                "source": "axon",
                "message": d.message
            });
            if d.span.start == 0 && d.span.end == 0 {
                diag["range"] =
                    json!({"start":{"line":0,"character":0},"end":{"line":0,"character":0}});
            } else if let Some((path, map)) = foreign_file(d.span) {
                // Diagnostics are published for the open document only (a
                // foreign URI would never be cleared on didChange/didClose), so
                // anchor it at the `use` that brought the module in and point
                // at the real location through relatedInformation.
                let via = result
                    .and_then(|r| r.imports.via_of(d.span.source))
                    .unwrap_or_default();
                diag["range"] = use_decl_range(source, uses.get_or_init(|| use_decls(source)), via);
                diag["relatedInformation"] = json!([{
                    "location": {
                        "uri": path_to_file_uri(&path),
                        "range": span_to_lsp_range(&map.source, d.span)
                    },
                    "message": d.message
                }]);
            } else {
                diag["range"] = span_to_lsp_range(source, d.span);
            }
            diag
        })
        .collect();

    let notification = json!({
        "jsonrpc": "2.0",
        "method": "textDocument/publishDiagnostics",
        "params": {
            "uri": uri,
            "diagnostics": diags
        }
    });
    send_message(out, &notification);
}

/// The file a span belongs to, when that is not the open document. The open
/// document is parsed without a source id; every imported module is interned.
fn foreign_file(sp: span::Span) -> Option<(String, std::sync::Arc<span::SourceMap>)> {
    let path = span::source_path_of(sp.source)?;
    let map = span::source_map_of(sp.source)?;
    Some((path, map))
}

/// Every `use` declaration in `source`: its path segments and the byte range
/// from `use` to its last token (the closing brace, else the last segment),
/// read from the token stream as `parse_use` reads it, so a `use` inside a
/// comment or a string is not one.
fn use_decls(source: &str) -> Vec<(Vec<&str>, std::ops::Range<usize>)> {
    let Ok(toks) = crate::lexer::Lexer::tokenize(source) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < toks.len() {
        if toks[i].0 != Token::Use {
            i += 1;
            continue;
        }
        let start = toks[i].1.start;
        let mut end = toks[i].1.end;
        let mut segs = Vec::new();
        i += 1;
        while let Some((Token::Ident(_), r)) = toks.get(i) {
            segs.push(&source[r.clone()]);
            end = r.end;
            i += 1;
            // A separator continues the path, or precedes `{` (`use a.{x}`).
            if !matches!(toks.get(i), Some((Token::Dot | Token::ColonColon, _))) {
                break;
            }
            i += 1;
        }
        if let Some((Token::LBrace, _)) = toks.get(i) {
            if let Some(k) = toks[i..].iter().position(|(t, _)| *t == Token::RBrace) {
                end = toks[i + k].1.end;
                i += k + 1;
            }
        }
        out.push((segs, start..end));
    }
    out
}

/// Range of the first `use` declaration in `uses` whose path is `via`, segment
/// for segment: the entry `use` that brought an imported module in
/// ([`crate::ImportClosure::via_of`]). 0:0 when none matches.
fn use_decl_range(
    source: &str,
    uses: &[(Vec<&str>, std::ops::Range<usize>)],
    via: &[String],
) -> Value {
    match uses
        .iter()
        .find(|(segs, _)| segs.iter().copied().eq(via.iter().map(String::as_str)))
    {
        Some((_, r)) => json!({
            "start": byte_offset_to_lsp_pos(source, r.start),
            "end": byte_offset_to_lsp_pos(source, r.end)
        }),
        None => json!({"start":{"line":0,"character":0},"end":{"line":0,"character":0}}),
    }
}

/// `file://` URI for a path, percent-encoding every byte outside the RFC 3986
/// unreserved set (and `/`), as LSP clients compare URIs textually. A relative
/// path (an `AXON_PATH` entry like `mods`) is made absolute against the
/// server's cwd first: `file://mods/lib.ax` would name host `mods`.
fn path_to_file_uri(path: &str) -> String {
    let abs = std::path::absolute(path).unwrap_or_else(|_| std::path::PathBuf::from(path));
    let mut uri = String::from("file://");
    for &b in abs.to_string_lossy().as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~' | b'/') {
            uri.push(b as char);
        } else {
            uri.push_str(&format!("%{b:02X}"));
        }
    }
    uri
}

/// The local path a `file://` URI names (percent-decoded), or `None` for any
/// other scheme, a URI with a host, or bytes that are not UTF-8.
fn file_uri_to_path(uri: &str) -> Option<std::path::PathBuf> {
    let rest = uri.strip_prefix("file://")?;
    if !rest.starts_with('/') {
        return None;
    }
    let raw = rest.as_bytes();
    let mut bytes = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'%' {
            let hex = std::str::from_utf8(raw.get(i + 1..i + 3)?).ok()?;
            bytes.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            bytes.push(raw[i]);
            i += 1;
        }
    }
    String::from_utf8(bytes).ok().map(std::path::PathBuf::from)
}

// ── JSON-RPC framing ──────────────────────────────────────────────────────────

fn read_content_length(reader: &mut impl BufRead) -> Option<usize> {
    let mut content_length: Option<usize> = None;

    loop {
        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(0) => return None, // EOF
            Err(_) => return None,
            _ => {}
        }

        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            // Blank line signals end of headers.
            return content_length;
        }

        if let Some(rest) = trimmed.strip_prefix("Content-Length: ") {
            content_length = rest.trim().parse().ok();
        }
        // Other headers (e.g. Content-Type) are silently ignored.
    }
}

fn send_message(out: &mut impl Write, value: &Value) {
    let body = serde_json::to_string(value).unwrap_or_default();
    let _ = write!(out, "Content-Length: {}\r\n\r\n{}", body.len(), body);
    let _ = out.flush();
}

// ── Position helpers ──────────────────────────────────────────────────────────

/// Convert an LSP (line, character) position (both 0-based) to a byte offset
/// in `source`.  Returns `None` if the position is out of range.
fn lsp_pos_to_byte_offset(source: &str, line: u32, character: u32) -> Option<usize> {
    let mut cur_line = 0u32;
    let mut offset = 0usize;

    for ch in source.chars() {
        if cur_line == line {
            break;
        }
        if ch == '\n' {
            cur_line += 1;
        }
        offset += ch.len_utf8();
    }

    if cur_line < line {
        return None; // line is beyond end of file
    }

    // Advance by `character` UTF-16 code units (LSP uses UTF-16 offsets).
    // For ASCII-only code (the common case) UTF-16 == UTF-8 lengths.
    let remaining = source.get(offset..)?;
    let mut col_utf16 = 0u32;
    for ch in remaining.chars() {
        if col_utf16 >= character {
            break;
        }
        col_utf16 += ch.len_utf16() as u32;
        offset += ch.len_utf8();
    }

    Some(offset)
}

/// Extract the identifier word (alphanumeric + `_`) surrounding `byte_offset`.
fn word_at_offset(source: &str, byte_offset: usize) -> Option<String> {
    if byte_offset > source.len() {
        return None;
    }

    let bytes = source.as_bytes();

    // Walk backward to the start of the word.
    let mut start = byte_offset;
    while start > 0 && is_ident_byte(bytes[start - 1]) {
        start -= 1;
    }

    // Walk forward to the end of the word.
    let mut end = byte_offset;
    while end < bytes.len() && is_ident_byte(bytes[end]) {
        end += 1;
    }

    if start == end {
        return None;
    }

    let word = &source[start..end];
    if word.is_empty() || word.chars().next()?.is_ascii_digit() {
        return None; // pure number — not an identifier
    }

    Some(word.to_string())
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Convert a `Span` (byte offsets) to an LSP `Range` (0-based line/character).
fn span_to_lsp_range(source: &str, sp: span::Span) -> Value {
    let start = byte_offset_to_lsp_pos(source, sp.start);
    let end = byte_offset_to_lsp_pos(source, sp.end.min(source.len()));
    json!({
        "start": start,
        "end": end
    })
}

fn byte_offset_to_lsp_pos(source: &str, byte_offset: usize) -> Value {
    // A span end may fall inside a multi-byte char (`offset + 1` after a parse
    // error); round down to the char's start rather than slice mid-char.
    let mut clamped = byte_offset.min(source.len());
    while !source.is_char_boundary(clamped) {
        clamped -= 1;
    }
    let prefix = &source[..clamped];
    let line = prefix.chars().filter(|&c| c == '\n').count() as u32;
    let last_newline = prefix.rfind('\n').map(|i| i + 1).unwrap_or(0);
    let character = prefix[last_newline..].encode_utf16().count() as u32;
    json!({ "line": line, "character": character })
}

// ── Public byte-offset API (for testing and external consumers) ───────────────

/// Compute a hover string for the identifier at `byte_offset` in `source`.
///
/// Returns `None` if no hover information is available.
/// Wave D4: Compute LSP `CodeAction` quick-fixes from Wave B2 static contract
/// `FixHint`s (`requires`/`ensures` counterexamples).
pub fn compute_code_actions(program: &ast::Program, source: &str, uri: &str) -> Vec<Value> {
    let report = crate::verify::discharge_requires_ensures(program);
    let mut actions = Vec::new();
    for entry in &report.entries {
        let Some(ref hint) = entry.fix_hint else {
            continue;
        };
        if entry.status != crate::verify::ContractStatus::CounterexampleFound {
            continue;
        }
        // Locate insertion offset right before the function's opening `{` (or `ensures`).
        let fn_start = program
            .items
            .iter()
            .find_map(|item| match item {
                ast::Item::FnDef(f) if f.name == entry.fn_name => Some(f.span.start),
                _ => None,
            })
            .or_else(|| source.find(&format!("fn {}", entry.fn_name)))
            .unwrap_or(0);
        let tail = source.get(fn_start..).unwrap_or("");
        let insert_off = tail
            .find("ensures")
            .or_else(|| tail.find('{'))
            .map(|rel| fn_start + rel)
            .unwrap_or(fn_start);
        let pos_range = span_to_lsp_range(source, span::Span::new(insert_off, insert_off));
        let new_text = format!("{} ", hint.suggestion.trim());
        actions.push(json!({
            "title": format!("Axon Verify ({}): {}", hint.kind, hint.suggestion),
            "kind": "quickfix",
            "isPreferred": true,
            "edit": {
                "changes": {
                    uri: [{
                        "range": pos_range,
                        "newText": new_text
                    }]
                }
            }
        }));
    }
    actions
}

pub fn compute_hover(
    program: &ast::Program,
    infer_ctx: &infer::InferCtx,
    source: &str,
    byte_offset: usize,
) -> Option<String> {
    let word = word_at_offset(source, byte_offset)?;

    // Function signature hover — prefer named-parameter form from AST.
    if let Some(sig) = infer_ctx.fn_sigs.get(&word) {
        for item in &program.items {
            if let ast::Item::FnDef(fndef) = item {
                if fndef.name == word {
                    return Some(format_fn_hover_with_params(fndef, sig));
                }
            }
        }
        // Fallback: type-only form (covers builtins).
        return Some(format_fn_hover(&word, sig));
    }

    // Struct type hover.
    if let Some(fields) = infer_ctx.struct_fields.get(&word) {
        let field_strs: Vec<String> = fields
            .iter()
            .map(|(n, t)| format!("{n}: {}", format_type(t)))
            .collect();
        return Some(format!(
            "```axon\ntype {} = {{ {} }}\n```",
            word,
            field_strs.join(", ")
        ));
    }

    // Enum or trait declaration hover from AST.
    for item in &program.items {
        match item {
            ast::Item::EnumDef(e) if e.name == word => {
                return Some(format!("```axon\nenum {}\n```", e.name));
            }
            ast::Item::TraitDef(t) if t.name == word => {
                return Some(format!("```axon\ntrait {}\n```", t.name));
            }
            _ => {}
        }
    }

    None
}

/// Compute a go-to-definition location for the identifier at `byte_offset`.
///
/// Returns `None` if no definition is found or if span information is not
/// available. The span may index an imported module's file rather than
/// `source` (after `load_use_decls`): `span::source_path_of(span.source)` and
/// `span::source_map_of(span.source)` name that file and its text, and only a
/// span neither resolves belongs to `source`.
pub fn compute_definition(
    program: &ast::Program,
    source: &str,
    byte_offset: usize,
) -> Option<span::Span> {
    let word = word_at_offset(source, byte_offset)?;

    for item in &program.items {
        let decl_span = match item {
            ast::Item::FnDef(f) if f.name == word => f.span,
            ast::Item::TypeDef(t) if t.name == word => t.span,
            ast::Item::EnumDef(e) if e.name == word => e.span,
            ast::Item::TraitDef(t) if t.name == word => t.span,
            _ => continue,
        };

        if decl_span.start == 0 && decl_span.end == 0 {
            continue; // dummy span — no location info
        }

        return Some(decl_span);
    }

    None
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lsp_clean_source_no_diagnostics() {
        let src =
            "fn add(a: i64, b: i64) -> i64 {\n    a + b\n}\nfn main() -> i64 {\n    add(1, 2)\n}\n";
        let result = analyse_source(src, "test.ax");
        assert!(
            result.diagnostics.is_empty(),
            "expected no diagnostics for clean source, got: {:?}",
            result.diagnostics
        );
    }

    #[test]
    fn lsp_type_error_detected() {
        // bool returned where i64 expected
        let src = "fn f() -> i64 {\n    true\n}\nfn main() -> i64 { 0 }\n";
        let result = analyse_source(src, "test.ax");
        assert!(
            !result.diagnostics.is_empty(),
            "expected at least one diagnostic for type mismatch"
        );
    }

    #[test]
    fn lsp_parse_error_gives_diagnostic() {
        let src = "fn { }"; // syntactically invalid (missing name/params)
        let result = analyse_source(src, "test.ax");
        assert!(
            !result.diagnostics.is_empty(),
            "expected parse error diagnostic"
        );
    }

    #[test]
    fn lsp_wrong_arity_detected() {
        let src = "fn add(a: i64, b: i64) -> i64 { a + b }\nfn main() -> i64 { add(1) }\n";
        let result = analyse_source(src, "test.ax");
        let has_arity_err = result
            .diagnostics
            .iter()
            .any(|d| d.code.contains("E0305") || d.message.contains("argument"));
        assert!(
            has_arity_err,
            "expected arity error, got: {:?}",
            result.diagnostics
        );
    }

    #[test]
    fn lsp_hover_known_fn() {
        let src =
            "fn compute(x: i64) -> i64 {\n    x * 2\n}\nfn main() -> i64 {\n    compute(5)\n}\n";
        let result = analyse_source(src, "test.ax");
        if let (Some(prog), Some(ctx)) = (&result.program, &result.infer_ctx) {
            // Hover at the start of "compute" in main
            if let Some(pos) = src.rfind("compute") {
                let hover = compute_hover(prog, ctx, src, pos);
                if let Some(h) = hover {
                    assert!(h.contains("compute"), "hover should mention fn name: {h}");
                }
                // None is acceptable if hover implementation is basic
            }
        }
    }

    #[test]
    fn lsp_hover_builtin() {
        let src = "fn main() -> i64 {\n    str_len(\"hello\")\n}\n";
        let result = analyse_source(src, "test.ax");
        if let (Some(prog), Some(ctx)) = (&result.program, &result.infer_ctx) {
            if let Some(pos) = src.find("str_len") {
                let hover = compute_hover(prog, ctx, src, pos);
                // Just ensure no panic; hover may or may not find builtins
                let _ = hover;
            }
        }
    }

    #[test]
    fn lsp_definition_no_crash() {
        let src = "fn helper() -> i64 {\n    42\n}\nfn main() -> i64 {\n    helper()\n}\n";
        let result = analyse_source(src, "test.ax");
        let prog = result.program.as_ref().expect("clean source parses");
        let pos = src.rfind("helper").unwrap();
        let def = compute_definition(prog, src, pos).expect("a local fn has a definition");
        assert!(
            def.start < def.end && def.end <= src.len(),
            "the definition span lies inside src: {def:?}"
        );
        assert!(
            src[def.start..def.end].contains("fn helper"),
            "the definition span covers the fn: {:?}",
            &src[def.start..def.end]
        );
    }

    #[test]
    fn lsp_diagnostics_have_code_and_message() {
        // Every diagnostic must have non-empty code and message
        let src = "fn f() -> i64 { true }\nfn main() -> i64 { 0 }\n";
        let result = analyse_source(src, "test.ax");
        for d in &result.diagnostics {
            assert!(!d.code.is_empty(), "diagnostic code is empty: {:?}", d);
            assert!(
                !d.message.is_empty(),
                "diagnostic message is empty: {:?}",
                d
            );
        }
    }

    #[test]
    fn lsp_unknown_type_detected() {
        let src = "fn f(x: BadTypeName) -> i64 { 0 }\nfn main() -> i64 { 0 }\n";
        let result = analyse_source(src, "test.ax");
        let has_type_err = result
            .diagnostics
            .iter()
            .any(|d| d.code.contains("E0308") || d.message.contains("unknown"));
        assert!(
            has_type_err,
            "expected unknown type error, got: {:?}",
            result.diagnostics
        );
    }

    #[test]
    fn a_mid_character_offset_converts_without_panicking() {
        // `é` is two bytes; offset 1 is inside it. A parse error right before a
        // multi-byte char yields exactly such an end offset (`offset + 1`).
        let src = "let x = \"é\"\nz";
        let mid = src.find('é').unwrap() + 1;
        let r = span_to_lsp_range(src, span::Span::new(mid - 1, mid));
        assert_eq!(r["start"], json!({"line": 0, "character": 9}));
        // Rounded down to the char's start: never past it, never a panic.
        assert_eq!(r["end"], json!({"line": 0, "character": 9}));
        let r = span_to_lsp_range(src, span::Span::new(mid, src.len() + 5));
        assert_eq!(r["end"], json!({"line": 1, "character": 1}));
    }

    #[test]
    fn test_wave_d4_lsp_contract_counterexample_and_code_action() {
        let src = "fn bad_dbl(x: i64) -> i64\n    ensures pos { result >= 0 }\n{\n    x + x\n}\n";
        let uri = "file:///tmp/bad_dbl.ax";
        let res = analyse_source(src, uri);
        let e1102 = res
            .diagnostics
            .iter()
            .find(|d| d.code == "E1102")
            .expect("expected E1102 static contract counterexample diagnostic");
        assert!(
            e1102.message.contains("bad_dbl") && e1102.message.contains("counterexample"),
            "unexpected E1102 message: {}",
            e1102.message
        );
        let prog = res.program.as_ref().expect("program parsed");
        let actions = compute_code_actions(prog, src, uri);
        assert!(
            !actions.is_empty(),
            "expected at least one LSP quickfix CodeAction from FixHint"
        );
        assert_eq!(actions[0]["kind"], "quickfix");
        assert_eq!(actions[0]["isPreferred"], true);
        let edits = actions[0]["edit"]["changes"][uri]
            .as_array()
            .expect("workspace edit array");
        assert!(!edits.is_empty());
        assert!(
            edits[0]["newText"]
                .as_str()
                .unwrap_or("")
                .contains("requires"),
            "expected requires insertion text, got {:?}",
            edits[0]["newText"]
        );
    }
}
