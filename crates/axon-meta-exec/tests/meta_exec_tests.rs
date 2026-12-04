use std::collections::BTreeMap;
use std::fs;
#[cfg(unix)]
use std::os::unix::fs::symlink;
use std::path::PathBuf;

use serde_json::json;
use tempfile::TempDir;

use axon_meta_exec::error::ErrorCode;
use axon_meta_exec::host::AssetTransform;
use axon_meta_exec::ir::{
    BuildEdge, BuildNode, CompileTimeTest, Declaration, FieldDef, FunctionIr, IrOp, IrType,
    IrValue, ParamDef, PassSpec, SemanticModule, Severity, Span, SuperoptLockEntry,
    SuperoptLockfile, TypeDef,
};
use axon_meta_exec::phases::Phase;
use axon_meta_exec::policy::{Capabilities, MetaExecutionPolicy};
use axon_meta_exec::vm::{Expr, MetaProgram, ProgramAst, Stmt};
use axon_meta_exec::{forge_meta_execute, forge_meta_execute_native, MetaContext};

fn sample_module() -> SemanticModule {
    let mut module = SemanticModule::new("demo_math");

    module.add_type(TypeDef {
        name: "Vec2".to_string(),
        fields: vec![
            FieldDef {
                name: "x".to_string(),
                ty: IrType::F64,
                doc: Some("X coordinate".to_string()),
            },
            FieldDef {
                name: "y".to_string(),
                ty: IrType::F64,
                doc: Some("Y coordinate".to_string()),
            },
        ],
        attributes: BTreeMap::new(),
    });

    // affine(x: i64, scale: i64, bias: i64) -> i64 { return x * scale + bias; }
    module
        .add_function(FunctionIr {
            name: "affine".to_string(),
            params: vec![
                ParamDef {
                    name: "x".to_string(),
                    ty: IrType::I64,
                },
                ParamDef {
                    name: "scale".to_string(),
                    ty: IrType::I64,
                },
                ParamDef {
                    name: "bias".to_string(),
                    ty: IrType::I64,
                },
            ],
            return_type: IrType::I64,
            ops: vec![
                IrOp::Mul {
                    dst: "t0".to_string(),
                    lhs: "x".to_string(),
                    rhs: "scale".to_string(),
                },
                IrOp::Add {
                    dst: "t1".to_string(),
                    lhs: "t0".to_string(),
                    rhs: "bias".to_string(),
                },
                IrOp::Return {
                    value: Some("t1".to_string()),
                },
            ],
            attributes: BTreeMap::new(),
        })
        .expect("valid sample function");

    // double_affine(x: i64) -> i64 { return affine(x, 2, 10); }
    module
        .add_function(FunctionIr {
            name: "double_affine".to_string(),
            params: vec![ParamDef {
                name: "x".to_string(),
                ty: IrType::I64,
            }],
            return_type: IrType::I64,
            ops: vec![
                IrOp::Const {
                    dst: "c2".to_string(),
                    ty: IrType::I64,
                    value: IrValue::I64(2),
                },
                IrOp::Const {
                    dst: "c10".to_string(),
                    ty: IrType::I64,
                    value: IrValue::I64(10),
                },
                IrOp::Call {
                    dst: "res".to_string(),
                    callee: "affine".to_string(),
                    args: vec!["x".to_string(), "c2".to_string(), "c10".to_string()],
                },
                IrOp::Return {
                    value: Some("res".to_string()),
                },
            ],
            attributes: BTreeMap::new(),
        })
        .expect("valid caller function");

    module
}

fn permissive_fs_policy() -> MetaExecutionPolicy {
    MetaExecutionPolicy {
        capabilities: Capabilities {
            filesystem_read: vec![
                "./src/**".to_string(),
                "./schemas/**".to_string(),
                "./assets/**".to_string(),
            ],
            filesystem_write: vec!["./generated/**".to_string()],
            network: false,
            process_spawn: false,
            environment_read: false,
            secrets: false,
        },
        deterministic: true,
        max_cpu_ms: 5_000,
        max_memory_mb: 512,
        max_meta_rounds: 5,
        prng_seed: 0x1234_5678_9ABC_DEF0,
    }
}

#[test]
fn test_example_manifest_toml_and_json_roundtrip() {
    let manifest_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/meta_policy.toml");
    let policy = MetaExecutionPolicy::from_file(&manifest_path).expect("load example TOML");
    assert!(policy.deterministic);
    assert_eq!(policy.max_cpu_ms, 5000);
    assert_eq!(policy.max_memory_mb, 512);
    assert_eq!(policy.max_meta_rounds, 3);
    assert!(!policy.capabilities.network);
    assert!(!policy.capabilities.process_spawn);
    assert!(!policy.capabilities.environment_read);
    assert!(!policy.capabilities.secrets);

    let json = policy.canonical_json().expect("canonical json");
    let from_json = MetaExecutionPolicy::from_json(&json).expect("parse json");
    assert_eq!(
        policy.digest_sha256().unwrap(),
        from_json.digest_sha256().unwrap()
    );
}

#[test]
fn test_all_14_operations_end_to_end_via_dsl_vm_and_host() {
    let tmp = TempDir::new().unwrap();
    fs::create_dir_all(tmp.path().join("assets")).unwrap();
    fs::write(tmp.path().join("assets/b.txt"), "hello world").unwrap();
    fs::write(tmp.path().join("assets/a.txt"), "axon meta").unwrap();

    let policy = permissive_fs_policy();
    let mut ctx = MetaContext::new(tmp.path(), sample_module()).unwrap();

    // ---- Phase 1: Graph ----
    // Exercises: construct_build_graph (#12), process_assets (#11), generate_data (#4),
    //            register_pass (#8), inspect_types (#1), emit_diagnostic (#14)
    let graph_script = MetaProgram::script(
        r#"
        let types = forge.meta.inspect_types();
        assert(len(types) == 1, "expected 1 initial type");

        let order = forge.meta.construct_build_graph(
            [
                { "id": "parse", "kind": "frontend", "inputs": ["src/main.ax"], "outputs": ["ast"] },
                { "id": "typecheck", "kind": "check", "inputs": ["ast"], "outputs": ["typed"] },
                { "id": "codegen", "kind": "backend", "inputs": ["typed"], "outputs": ["bin"] }
            ],
            [
                { "from": "parse", "to": "typecheck", "label": "ast" },
                { "from": "typecheck", "to": "codegen", "label": "typed" }
            ]
        );
        assert(order[0] == "parse" && order[1] == "typecheck" && order[2] == "codegen", "topo order mismatch");

        let processed = forge.meta.process_assets("./assets/*.txt", "uppercase", "./generated/assets");
        assert(len(processed) == 2, "expected 2 processed assets");
        assert(processed[0] == "generated/assets/a.txt", "sorted asset processing");

        let data_hash = forge.meta.generate_data("lookup_tbl", [1, 2, 3, 4], "./generated/lookup.bin");
        assert(len(data_hash) == 64, "sha256 hex digest");

        forge.meta.register_pass({
            "name": "const_fold",
            "target_phase": "semantic_ir",
            "priority": 10,
            "config": { "aggressive": true }
        });

        forge.meta.emit_diagnostic("note", "M001", "Graph phase complete", {
            "file": "src/main.ax",
            "line": 1,
            "column": 1,
            "length": 10
        });

        return order;
        "#,
    );
    let out_graph = forge_meta_execute(&graph_script, Phase::Graph, &policy, &mut ctx).unwrap();
    assert!(!out_graph.cache_hit);
    assert!(out_graph.receipt.verify().unwrap());
    assert_eq!(out_graph.return_value, json!(["parse", "typecheck", "codegen"]));
    assert_eq!(
        fs::read_to_string(tmp.path().join("generated/assets/a.txt")).unwrap(),
        "AXON META"
    );
    assert_eq!(
        fs::read_to_string(tmp.path().join("generated/assets/b.txt")).unwrap(),
        "HELLO WORLD"
    );
    assert_eq!(
        fs::read(tmp.path().join("generated/lookup.bin")).unwrap(),
        vec![1u8, 2, 3, 4]
    );

    // ---- Phase 2: Typed ----
    // Exercises: generate_declarations (#3), generate_code (#5), generate_bindings (#10: c, py, ts, rs)
    let typed_script = MetaProgram::script(
        r#"
        let decl_count = forge.meta.generate_declarations([
            {
                "name": "Rect",
                "kind": "struct",
                "body": "struct Rect { w: i64, h: i64 }",
                "type_def": {
                    "name": "Rect",
                    "fields": [
                        { "name": "w", "ty": "i64" },
                        { "name": "h", "ty": "i64" }
                    ]
                }
            }
        ]);
        assert(decl_count == 1, "should add 1 declaration");

        let types_after = forge.meta.inspect_types();
        assert(len(types_after) == 2, "Rect should now be registered in types");

        forge.meta.generate_code(
            "banner",
            "pub const VERSION: &str = \"1.0.0\";\n",
            "./generated/banner.rs"
        );

        let c_hdr = forge.meta.generate_bindings("c", "./generated/bindings.h");
        let py_mod = forge.meta.generate_bindings("python", "./generated/bindings.py");
        let ts_dts = forge.meta.generate_bindings("typescript", "./generated/bindings.d.ts");
        let rs_ffi = forge.meta.generate_bindings("rust", "./generated/bindings.rs");

        return {
            "c_len": len(c_hdr),
            "py_len": len(py_mod),
            "ts_len": len(ts_dts),
            "rs_len": len(rs_ffi)
        };
        "#,
    );
    let out_typed = forge_meta_execute(&typed_script, Phase::Typed, &policy, &mut ctx).unwrap();
    assert!(out_typed.receipt.verify().unwrap());
    assert!(ctx.module.bindings["c"].contains("typedef struct Rect"));
    assert!(ctx.module.bindings["python"].contains("class Rect:"));
    assert!(ctx.module.bindings["typescript"].contains("export interface Rect"));
    assert!(ctx.module.bindings["rust"].contains("pub struct Rect"));
    assert!(tmp.path().join("generated/bindings.h").exists());
    assert!(tmp.path().join("generated/bindings.py").exists());
    assert!(tmp.path().join("generated/bindings.d.ts").exists());
    assert!(tmp.path().join("generated/bindings.rs").exists());

    // ---- Phase 3: SemanticIr ----
    // Exercises: inspect_ir (#2), specialize_function (#7), replace_ir (#6),
    //            request_optimization_experiment (#13)
    let ir_script = MetaProgram::script(
        r#"
        let all_ir = forge.meta.inspect_ir();
        assert(len(all_ir) == 2, "expected 2 functions");

        // Partial evaluation: bind scale = 1, bias = 0 -> identity function!
        let spec = forge.meta.specialize_function("affine", { "scale": 1, "bias": 0 });
        assert(len(spec.params) == 1, "specialized function should have 1 remaining param");
        assert(len(spec.ops) == 1, "x * 1 + 0 should fold down to a single Return op!");

        // Constant fold: bind scale = 4, bias = 7 -> x * 4 + 7
        let spec2 = forge.meta.specialize_function("affine", { "scale": 4, "bias": 7 });
        assert(len(spec2.params) == 1, "spec2 has 1 remaining param");

        // Replace IR of double_affine with optimized direct computation: x * 2 + 10
        forge.meta.replace_ir("double_affine", {
            "name": "double_affine",
            "params": [{ "name": "x", "ty": "i64" }],
            "return_type": "i64",
            "ops": [
                { "op": "const", "dst": "k2", "ty": "i64", "value": { "kind": "i64", "value": 2 } },
                { "op": "const", "dst": "k10", "ty": "i64", "value": { "kind": "i64", "value": 10 } },
                { "op": "mul", "dst": "m", "lhs": "x", "rhs": "k2" },
                { "op": "add", "dst": "out", "lhs": "m", "rhs": "k10" },
                { "op": "return", "value": "out" }
            ]
        });

        let ticket = forge.meta.request_optimization_experiment(
            "affine",
            "minimize_latency",
            { "max_ops": 3, "target_arch": "x86_64" }
        );
        assert(len(ticket.ticket_id) == 64, "content-hashed ticket_id");
        assert(!ticket.replayed_from_lockfile, "no lockfile present yet");

        return {
            "spec_name": spec.name,
            "spec2_name": spec2.name,
            "ticket_id": ticket.ticket_id
        };
        "#,
    );
    let out_ir = forge_meta_execute(&ir_script, Phase::SemanticIr, &policy, &mut ctx).unwrap();
    assert!(out_ir.receipt.verify().unwrap());
    let spec_name = out_ir.return_value["spec_name"].as_str().unwrap().to_string();
    let spec2_name = out_ir.return_value["spec2_name"].as_str().unwrap().to_string();

    // Verify deterministic ticket was written to .axon/meta/experiments.jsonl
    let exp_jsonl = fs::read_to_string(tmp.path().join(".axon/meta/experiments.jsonl")).unwrap();
    assert!(exp_jsonl.contains(out_ir.return_value["ticket_id"].as_str().unwrap()));

    // ---- Phase 4: Verify ----
    // Exercises: run_tests (#9) on original, replaced, and specialized functions!
    let verify_script = MetaProgram::script(format!(
        r#"
        let results = forge.meta.run_tests([
            {{
                "name": "affine_basic",
                "fn_name": "affine",
                "args": [
                    {{ "kind": "i64", "value": 5 }},
                    {{ "kind": "i64", "value": 3 }},
                    {{ "kind": "i64", "value": 2 }}
                ],
                "expected": {{ "kind": "i64", "value": 17 }}
            }},
            {{
                "name": "replaced_double_affine",
                "fn_name": "double_affine",
                "args": [{{ "kind": "i64", "value": 7 }}],
                "expected": {{ "kind": "i64", "value": 24 }}
            }},
            {{
                "name": "specialized_identity",
                "fn_name": "{spec_name}",
                "args": [{{ "kind": "i64", "value": 42 }}],
                "expected": {{ "kind": "i64", "value": 42 }}
            }},
            {{
                "name": "specialized_4x_plus_7",
                "fn_name": "{spec2_name}",
                "args": [{{ "kind": "i64", "value": 10 }}],
                "expected": {{ "kind": "i64", "value": 47 }}
            }}
        ]);
        assert(len(results) == 4, "4 tests ran");
        assert(results[0].passed && results[1].passed && results[2].passed && results[3].passed, "all 4 tests must pass");
        return results;
        "#
    ));
    let out_verify = forge_meta_execute(&verify_script, Phase::Verify, &policy, &mut ctx).unwrap();
    assert!(out_verify.receipt.verify().unwrap());
    assert_eq!(ctx.module.test_results.len(), 4);
    assert!(ctx.module.test_results.iter().all(|r| r.passed));
}

#[test]
fn test_json_ast_program_execution() {
    let tmp = TempDir::new().unwrap();
    let policy = permissive_fs_policy();
    let mut ctx = MetaContext::new(tmp.path(), sample_module()).unwrap();

    let ast = ProgramAst {
        statements: vec![
            Stmt::Let {
                name: "types".to_string(),
                value: Expr::Call {
                    callee: "forge.meta.inspect_types".to_string(),
                    args: vec![],
                },
            },
            Stmt::Return {
                value: Some(Expr::Call {
                    callee: "len".to_string(),
                    args: vec![Expr::Var {
                        name: "types".to_string(),
                    }],
                }),
            },
        ],
    };
    let json_str = serde_json::to_string(&ast).unwrap();
    let prog = MetaProgram::from_json(&json_str).unwrap();

    let out = forge_meta_execute(&prog, Phase::Verify, &policy, &mut ctx).unwrap();
    assert_eq!(out.return_value, json!(1));
}

#[test]
fn test_every_capability_denial_and_path_escapes() {
    let tmp = TempDir::new().unwrap();
    let outside = TempDir::new().unwrap();

    fs::create_dir_all(tmp.path().join("src")).unwrap();
    fs::create_dir_all(tmp.path().join("secrets")).unwrap();
    fs::create_dir_all(tmp.path().join("generated")).unwrap();
    fs::write(tmp.path().join("src/ok.txt"), "allowed").unwrap();
    fs::write(tmp.path().join("secrets/token.txt"), "SUPER_SECRET").unwrap();
    fs::write(outside.path().join("outside.txt"), "OUTSIDE_SECRET").unwrap();

    #[cfg(unix)]
    {
        // Symlink inside ./src/ pointing outside workspace root
        symlink(
            outside.path().join("outside.txt"),
            tmp.path().join("src/escape_outside.txt"),
        )
        .unwrap();
        // Symlink inside ./src/ pointing to non-allowlisted sibling ./secrets/token.txt
        symlink(
            tmp.path().join("secrets/token.txt"),
            tmp.path().join("src/escape_secrets.txt"),
        )
        .unwrap();
        // Symlink inside ./generated/ pointing outside workspace for write escape
        symlink(
            outside.path().join("pwned.txt"),
            tmp.path().join("generated/escape_write.txt"),
        )
        .unwrap();
    }

    let policy = permissive_fs_policy();

    let assert_code = |script: &str, expected: ErrorCode| {
        let mut ctx = MetaContext::new(tmp.path(), sample_module()).unwrap();
        let prog = MetaProgram::script(script);
        let err = forge_meta_execute(&prog, Phase::Graph, &policy, &mut ctx)
            .expect_err(&format!("expected {expected} for script: {script}"));
        assert_eq!(
            err.code(),
            expected,
            "wrong error code for '{script}': got {err}"
        );
    };

    // 1. E_CAP_FS_READ: outside allowlist, ../ traversal, absolute path, symlink outside workspace, symlink to secrets
    assert_code(r#"forge.fs.read("./secrets/token.txt");"#, ErrorCode::CapFsRead);
    assert_code(r#"forge.fs.read("./src/../secrets/token.txt");"#, ErrorCode::CapFsRead);
    assert_code(r#"forge.fs.read("../../etc/passwd");"#, ErrorCode::CapFsRead);
    assert_code(r#"forge.fs.read("/etc/passwd");"#, ErrorCode::CapFsRead);
    #[cfg(unix)]
    {
        assert_code(r#"forge.fs.read("./src/escape_outside.txt");"#, ErrorCode::CapFsRead);
        assert_code(r#"forge.fs.read("./src/escape_secrets.txt");"#, ErrorCode::CapFsRead);
    }

    // 2. E_CAP_FS_WRITE: outside allowlist, ../ traversal, symlink escape
    assert_code(r#"forge.fs.write("./src/hack.rs", "bad");"#, ErrorCode::CapFsWrite);
    assert_code(r#"forge.fs.write("./generated/../src/hack.rs", "bad");"#, ErrorCode::CapFsWrite);
    #[cfg(unix)]
    {
        assert_code(
            r#"forge.fs.write("./generated/escape_write.txt", "pwned");"#,
            ErrorCode::CapFsWrite,
        );
        assert!(!outside.path().join("pwned.txt").exists());
    }

    // 3. E_CAP_NETWORK
    assert_code(r#"forge.net.fetch("https://example.com");"#, ErrorCode::CapNetwork);

    // 4. E_CAP_SPAWN
    assert_code(r#"forge.proc.spawn("sh -c id");"#, ErrorCode::CapSpawn);

    // 5. E_CAP_ENV
    assert_code(r#"forge.env.get("HOME");"#, ErrorCode::CapEnv);

    // 6. E_CAP_SECRETS
    assert_code(r#"forge.secrets.get("API_KEY");"#, ErrorCode::CapSecrets);
}

#[test]
fn test_transactional_fs_write_rollback_on_error() {
    let tmp = TempDir::new().unwrap();
    let policy = permissive_fs_policy();
    let mut ctx = MetaContext::new(tmp.path(), sample_module()).unwrap();
    let initial_hash = ctx.module.content_hash().unwrap();

    // Stage a valid write AND mutate module, then trigger a capability error!
    let prog = MetaProgram::script(
        r#"
        forge.fs.write("./generated/partial.txt", "must never hit disk");
        forge.meta.emit_diagnostic("note", "N1", "staged");
        forge.net.fetch("https://blocked.invalid");
        "#,
    );
    let err = forge_meta_execute(&prog, Phase::Graph, &policy, &mut ctx).unwrap_err();
    assert_eq!(err.code(), ErrorCode::CapNetwork);

    // Neither filesystem nor SemanticModule should have been mutated!
    assert!(!tmp.path().join("generated/partial.txt").exists());
    assert_eq!(ctx.module.content_hash().unwrap(), initial_hash);
    assert!(ctx.module.diagnostics.is_empty());
}

#[test]
fn test_cpu_fuel_exhaustion_and_memory_budget_exhaustion() {
    let tmp = TempDir::new().unwrap();

    // CPU budget exhaustion: max_cpu_ms = 1 => 1,000 fuel units
    let mut cpu_policy = permissive_fs_policy();
    cpu_policy.max_cpu_ms = 1;
    let mut ctx = MetaContext::new(tmp.path(), sample_module()).unwrap();

    let infinite_loop = MetaProgram::script(
        r#"
        let i = 0;
        while i < 100000 {
            i = i + 1;
        }
        return i;
        "#,
    );
    let cpu_err = forge_meta_execute(&infinite_loop, Phase::Verify, &cpu_policy, &mut ctx)
        .expect_err("expected E_BUDGET_CPU");
    assert_eq!(cpu_err.code(), ErrorCode::BudgetCpu);

    // Memory budget exhaustion: max_memory_mb = 1 (1,048,576 bytes), allocate 2 MB
    let mut mem_policy = permissive_fs_policy();
    mem_policy.max_memory_mb = 1;
    let mut ctx2 = MetaContext::new(tmp.path(), sample_module()).unwrap();

    let mem_hog = MetaProgram::script(
        r#"
        forge.mem.alloc(2097152);
        "#,
    );
    let mem_err = forge_meta_execute(&mem_hog, Phase::Verify, &mem_policy, &mut ctx2)
        .expect_err("expected E_BUDGET_MEMORY");
    assert_eq!(mem_err.code(), ErrorCode::BudgetMemory);

    // Max meta rounds exhaustion
    let mut round_policy = permissive_fs_policy();
    round_policy.max_meta_rounds = 2;
    let mut ctx3 = MetaContext::new(tmp.path(), sample_module()).unwrap();
    let noop = MetaProgram::script("return 1;");
    forge_meta_execute(&noop, Phase::Verify, &round_policy, &mut ctx3).unwrap();
    forge_meta_execute(&noop, Phase::Verify, &round_policy, &mut ctx3).unwrap();
    let round_err = forge_meta_execute(&noop, Phase::Verify, &round_policy, &mut ctx3)
        .expect_err("expected E_BUDGET_ROUNDS");
    assert_eq!(round_err.code(), ErrorCode::BudgetRounds);
}

#[test]
fn test_phase_monotonicity_violations() {
    let tmp = TempDir::new().unwrap();
    let policy = permissive_fs_policy();

    // 1. SemanticIr cannot mutate Graph build graph
    let mut ctx = MetaContext::new(tmp.path(), sample_module()).unwrap();
    let mutate_graph_in_ir = MetaProgram::script(
        r#"
        forge.meta.construct_build_graph(
            [{ "id": "a", "kind": "step" }],
            []
        );
        "#,
    );
    let err = forge_meta_execute(&mutate_graph_in_ir, Phase::SemanticIr, &policy, &mut ctx)
        .expect_err("SemanticIr mutating build graph must fail");
    assert_eq!(err.code(), ErrorCode::PhaseViolation);

    // 2. Graph cannot replace_ir before IR exists
    let replace_in_graph = MetaProgram::script(
        r#"
        forge.meta.replace_ir("affine", {
            "name": "affine",
            "params": [],
            "return_type": "unit",
            "ops": []
        });
        "#,
    );
    let err2 = forge_meta_execute(&replace_in_graph, Phase::Graph, &policy, &mut ctx)
        .expect_err("Graph running replace_ir must fail");
    assert_eq!(err2.code(), ErrorCode::PhaseViolation);

    // 3. Verify cannot mutate code or IR
    let mutate_in_verify = MetaProgram::script(
        r#"forge.meta.generate_code("x", "fn x() {}");"#,
    );
    let err3 = forge_meta_execute(&mutate_in_verify, Phase::Verify, &policy, &mut ctx)
        .expect_err("Verify generating code must fail");
    assert_eq!(err3.code(), ErrorCode::PhaseViolation);

    // 4. Backward phase transition (SemanticIr -> Graph) forbidden!
    let ok_prog = MetaProgram::script("return 42;");
    forge_meta_execute(&ok_prog, Phase::SemanticIr, &policy, &mut ctx).unwrap();
    let back_err = forge_meta_execute(&ok_prog, Phase::Graph, &policy, &mut ctx)
        .expect_err("backward transition SemanticIr -> Graph must fail");
    assert_eq!(back_err.code(), ErrorCode::PhaseViolation);
}

#[test]
fn test_transactional_ir_rollback_and_build_graph_cycle_detection() {
    let tmp = TempDir::new().unwrap();
    let policy = permissive_fs_policy();
    let mut ctx = MetaContext::new(tmp.path(), sample_module()).unwrap();
    let orig_affine = ctx.module.functions["affine"].clone();

    // 1. SSA violation (duplicate dst register) -> E_IR_INVALID + clean rollback
    let bad_ssa = MetaProgram::script(
        r#"
        forge.meta.replace_ir("affine", {
            "name": "affine",
            "params": [
                { "name": "x", "ty": "i64" },
                { "name": "scale", "ty": "i64" },
                { "name": "bias", "ty": "i64" }
            ],
            "return_type": "i64",
            "ops": [
                { "op": "mul", "dst": "t0", "lhs": "x", "rhs": "scale" },
                { "op": "add", "dst": "t0", "lhs": "t0", "rhs": "bias" },
                { "op": "return", "value": "t0" }
            ]
        });
        "#,
    );
    let err = forge_meta_execute(&bad_ssa, Phase::SemanticIr, &policy, &mut ctx).unwrap_err();
    assert_eq!(err.code(), ErrorCode::IrInvalid);
    assert_eq!(ctx.module.functions["affine"], orig_affine);

    // 2. Arity breakage on callee (double_affine calls affine with 3 args, replacing affine with 2 params!)
    let bad_arity = MetaProgram::script(
        r#"
        forge.meta.replace_ir("affine", {
            "name": "affine",
            "params": [
                { "name": "x", "ty": "i64" },
                { "name": "scale", "ty": "i64" }
            ],
            "return_type": "i64",
            "ops": [
                { "op": "mul", "dst": "t0", "lhs": "x", "rhs": "scale" },
                { "op": "return", "value": "t0" }
            ]
        });
        "#,
    );
    let err2 = forge_meta_execute(&bad_arity, Phase::SemanticIr, &policy, &mut ctx).unwrap_err();
    assert_eq!(err2.code(), ErrorCode::IrInvalid);
    assert_eq!(ctx.module.functions["affine"], orig_affine);

    // 3. Build graph cycle detection -> E_CYCLE_DETECTED + rollback
    let mut ctx_graph = MetaContext::new(tmp.path(), sample_module()).unwrap();
    let cyclic = MetaProgram::script(
        r#"
        forge.meta.construct_build_graph(
            [
                { "id": "a", "kind": "step" },
                { "id": "b", "kind": "step" },
                { "id": "c", "kind": "step" }
            ],
            [
                { "from": "a", "to": "b" },
                { "from": "b", "to": "c" },
                { "from": "c", "to": "a" }
            ]
        );
        "#,
    );
    let err3 = forge_meta_execute(&cyclic, Phase::Graph, &policy, &mut ctx_graph).unwrap_err();
    assert_eq!(err3.code(), ErrorCode::CycleDetected);
    assert!(ctx_graph.module.build_graph.nodes.is_empty());
}

#[test]
fn test_deterministic_cache_hit_sub_ms_and_invalidation() {
    let tmp = TempDir::new().unwrap();
    let cache_dir = tmp.path().join(".axon/meta/cache");
    fs::create_dir_all(tmp.path().join("schemas")).unwrap();
    fs::write(tmp.path().join("schemas/api.json"), r#"{"version": 1}"#).unwrap();

    let policy = permissive_fs_policy();
    let initial_module = sample_module();
    let mut ctx = MetaContext::with_disk_cache(tmp.path(), initial_module.clone(), &cache_dir)
        .unwrap();

    let prog = MetaProgram::script(
        r#"
        let schema = forge.fs.read("./schemas/api.json");
        let t = forge.sys.clock_ms();
        let r = forge.sys.rand_u64();
        forge.meta.generate_code("schema_const", schema, "./generated/schema_copy.json");
        return { "clock": t, "rand": r };
        "#,
    );

    // Cold run (cache miss)
    let first = forge_meta_execute(&prog, Phase::Typed, &policy, &mut ctx).unwrap();
    assert!(!first.cache_hit);
    assert!(first.receipt.verify().unwrap());
    assert!(first.receipt.files_read.contains_key("schemas/api.json"));
    assert!(first.receipt.files_written.contains_key("generated/schema_copy.json"));

    // Warm in-memory cache hit on replay with identical inputs!
    ctx.reset_for_replay(initial_module.clone());
    let second = forge_meta_execute(&prog, Phase::Typed, &policy, &mut ctx).unwrap();
    assert!(second.cache_hit, "expected deterministic cache hit");
    assert!(
        second.elapsed_us < 1_000,
        "expected sub-millisecond cache hit, took {} us",
        second.elapsed_us
    );
    assert_eq!(second.return_value, first.return_value);
    assert_eq!(second.receipt.receipt_sha256, first.receipt.receipt_sha256);
    assert_eq!(second.receipt.input_digest, first.receipt.input_digest);
    assert_eq!(second.receipt.ir_delta_hash, first.receipt.ir_delta_hash);

    // Tampered receipt detection
    let mut tampered = second.receipt.clone();
    tampered.fuel_used += 1;
    assert!(!tampered.verify().unwrap());

    // Persistent disk cache hit from a brand-new MetaContext
    let mut fresh_ctx =
        MetaContext::with_disk_cache(tmp.path(), initial_module.clone(), &cache_dir).unwrap();
    let third = forge_meta_execute(&prog, Phase::Typed, &policy, &mut fresh_ctx).unwrap();
    assert!(third.cache_hit, "expected disk cache hit");
    assert_eq!(third.receipt.receipt_sha256, first.receipt.receipt_sha256);

    // Modify read file on disk -> input_digest changes -> cache MISS!
    fs::write(tmp.path().join("schemas/api.json"), r#"{"version": 2}"#).unwrap();
    ctx.reset_for_replay(initial_module);
    let fourth = forge_meta_execute(&prog, Phase::Typed, &policy, &mut ctx).unwrap();
    assert!(!fourth.cache_hit, "modified read file must invalidate cache");
    assert_ne!(fourth.receipt.input_digest, first.receipt.input_digest);
    assert_eq!(
        fs::read_to_string(tmp.path().join("generated/schema_copy.json")).unwrap(),
        r#"{"version": 2}"#
    );
}

#[test]
fn test_request_optimization_experiment_lockfile_replay() {
    let tmp = TempDir::new().unwrap();
    let policy = permissive_fs_policy();
    let initial_module = sample_module();
    let orig_affine_hash = initial_module.functions["affine"].content_hash().unwrap();

    // Create a verified superopt rewrite in superopt.lock.json:
    // Rewrites `affine(x, scale, bias)` to `bias + (scale * x)` (commuted verified equivalent)
    let rewritten_affine = FunctionIr {
        name: "affine".to_string(),
        params: vec![
            ParamDef {
                name: "x".to_string(),
                ty: IrType::I64,
            },
            ParamDef {
                name: "scale".to_string(),
                ty: IrType::I64,
            },
            ParamDef {
                name: "bias".to_string(),
                ty: IrType::I64,
            },
        ],
        return_type: IrType::I64,
        ops: vec![
            IrOp::Mul {
                dst: "prod".to_string(),
                lhs: "scale".to_string(),
                rhs: "x".to_string(),
            },
            IrOp::Add {
                dst: "sum".to_string(),
                lhs: "bias".to_string(),
                rhs: "prod".to_string(),
            },
            IrOp::Return {
                value: Some("sum".to_string()),
            },
        ],
        attributes: {
            let mut m = BTreeMap::new();
            m.insert("superopt".to_string(), "pinned_v1".to_string());
            m
        },
    };
    let expected_rewritten_hash = rewritten_affine.content_hash().unwrap();

    let lockfile = SuperoptLockfile {
        version: 1,
        entries: vec![SuperoptLockEntry {
            ticket_id: None,
            fn_name: "affine".to_string(),
            input_ir_hash: orig_affine_hash.clone(),
            goal: "minimize_cycles".to_string(),
            verified: true,
            rewritten_ir: rewritten_affine.clone(),
        }],
    };
    fs::write(
        tmp.path().join("superopt.lock.json"),
        serde_json::to_string_pretty(&lockfile).unwrap(),
    )
    .unwrap();

    let mut ctx = MetaContext::new(tmp.path(), initial_module.clone()).unwrap();
    let prog = MetaProgram::script(
        r#"
        let ticket = forge.meta.request_optimization_experiment(
            "affine",
            "minimize_cycles",
            { "isa": "avx2" }
        );
        assert(ticket.replayed_from_lockfile, "expected pinned rewrite replay from superopt.lock.json");

        // Verify the rewritten function still passes compile-time semantic tests!
        let results = forge.meta.run_tests([
            {
                "name": "equiv_check",
                "fn_name": "affine",
                "args": [
                    { "kind": "i64", "value": 6 },
                    { "kind": "i64", "value": 7 },
                    { "kind": "i64", "value": 3 }
                ],
                "expected": { "kind": "i64", "value": 45 }
            }
        ]);
        assert(results[0].passed, "rewritten affine must remain semantically equivalent");
        return ticket;
        "#,
    );

    let out1 = forge_meta_execute(&prog, Phase::SemanticIr, &policy, &mut ctx).unwrap();
    assert_eq!(out1.return_value["replayed_from_lockfile"], json!(true));
    assert_eq!(
        out1.return_value["applied_ir_hash"].as_str().unwrap(),
        expected_rewritten_hash
    );
    assert_eq!(ctx.module.functions["affine"], rewritten_affine);

    // Determinism check: running again on a fresh context produces identical ticket_id & receipt!
    let mut ctx2 = MetaContext::new(tmp.path(), initial_module).unwrap();
    let out2 = forge_meta_execute(&prog, Phase::SemanticIr, &policy, &mut ctx2).unwrap();
    assert_eq!(out1.return_value["ticket_id"], out2.return_value["ticket_id"]);
    assert_eq!(out1.receipt.receipt_sha256, out2.receipt.receipt_sha256);

    // And `.axon/meta/experiments.jsonl` has exactly 1 deduplicated deterministic line!
    let jsonl = fs::read_to_string(tmp.path().join(".axon/meta/experiments.jsonl")).unwrap();
    assert_eq!(jsonl.lines().count(), 1);
}

#[test]
fn test_rust_native_host_api_direct() {
    let tmp = TempDir::new().unwrap();
    fs::create_dir_all(tmp.path().join("assets")).unwrap();
    fs::write(tmp.path().join("assets/cfg.json"), "{ \"a\": 1, \"b\": 2 }").unwrap();

    let policy = permissive_fs_policy();
    let mut ctx = MetaContext::new(tmp.path(), sample_module()).unwrap();

    let outcome = forge_meta_execute_native(
        "rust_pipeline",
        Phase::Graph,
        &policy,
        &mut ctx,
        |host| {
            let types = host.inspect_types()?;
            assert_eq!(types.len(), 1);

            let order = host.construct_build_graph(
                vec![
                    BuildNode {
                        id: "n1".into(),
                        kind: "build".into(),
                        inputs: vec![],
                        outputs: vec![],
                    },
                    BuildNode {
                        id: "n2".into(),
                        kind: "link".into(),
                        inputs: vec![],
                        outputs: vec![],
                    },
                ],
                vec![BuildEdge {
                    from: "n1".into(),
                    to: "n2".into(),
                    label: None,
                }],
            )?;
            assert_eq!(order, vec!["n1", "n2"]);

            let written = host.process_assets(
                "./assets/*.json",
                AssetTransform::MinifyJson,
                "./generated/min",
            )?;
            assert_eq!(written, vec!["generated/min/cfg.json"]);

            host.generate_declarations(vec![Declaration {
                name: "Tag".into(),
                kind: "const".into(),
                body: "const TAG: u32 = 7;".into(),
                type_def: None,
            }])?;
            host.register_pass(PassSpec {
                name: "dce".into(),
                target_phase: Phase::SemanticIr,
                priority: 1,
                config: BTreeMap::new(),
            })?;
            host.emit_diagnostic(
                Severity::Warning,
                "W100",
                "native check ok",
                Some(Span {
                    file: "lib.rs".into(),
                    line: 10,
                    column: 2,
                    length: 5,
                }),
            )?;
            Ok(json!({ "ok": true }))
        },
    )
    .unwrap();

    assert!(outcome.receipt.verify().unwrap());
    assert_eq!(
        fs::read_to_string(tmp.path().join("generated/min/cfg.json")).unwrap(),
        r#"{"a":1,"b":2}"#
    );

    // Also run compile-time test via native host in Verify phase
    let verify_out = forge_meta_execute_native(
        "rust_verify",
        Phase::Verify,
        &policy,
        &mut ctx,
        |host| {
            let ir = host.inspect_ir(Some("affine"))?;
            assert_eq!(ir.len(), 1);
            let res = host.run_tests(vec![CompileTimeTest {
                name: "t1".into(),
                fn_name: "affine".into(),
                args: vec![IrValue::I64(2), IrValue::I64(3), IrValue::I64(4)],
                expected: IrValue::I64(10),
            }])?;
            assert!(res[0].passed);
            Ok(json!(res.len()))
        },
    )
    .unwrap();
    assert!(verify_out.receipt.verify().unwrap());
    assert_eq!(verify_out.return_value, json!(1));
}

#[test]
fn test_cli_end_to_end_exec_and_verify_receipt() {
    let tmp = TempDir::new().unwrap();
    let bin = env!("CARGO_BIN_EXE_axon-meta-exec");
    let manifest_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/meta_policy.toml");

    // 1. validate-policy
    let val_out = std::process::Command::new(bin)
        .args(["validate-policy", "--policy", manifest_path.to_str().unwrap()])
        .output()
        .expect("run validate-policy");
    assert!(
        val_out.status.success(),
        "validate-policy failed: {}",
        String::from_utf8_lossy(&val_out.stderr)
    );
    assert!(String::from_utf8_lossy(&val_out.stdout).contains("valid policy: sha256="));

    // 2. exec
    let prog_path = tmp.path().join("gen.meta");
    fs::write(
        &prog_path,
        r#"
        forge.meta.generate_code("cli_gen", "pub const CLI: i64 = 99;", "./generated/cli.rs");
        return 99;
        "#,
    )
    .unwrap();
    let receipt_path = tmp.path().join("receipt.json");
    let out_mod_path = tmp.path().join("out_module.json");

    let exec_out = std::process::Command::new(bin)
        .args([
            "exec",
            "--program",
            prog_path.to_str().unwrap(),
            "--phase",
            "typed",
            "--policy",
            manifest_path.to_str().unwrap(),
            "--workspace",
            tmp.path().to_str().unwrap(),
            "--out-module",
            out_mod_path.to_str().unwrap(),
            "--out-receipt",
            receipt_path.to_str().unwrap(),
        ])
        .output()
        .expect("run exec");
    assert!(
        exec_out.status.success(),
        "exec failed: {}",
        String::from_utf8_lossy(&exec_out.stderr)
    );
    assert_eq!(
        fs::read_to_string(tmp.path().join("generated/cli.rs")).unwrap(),
        "pub const CLI: i64 = 99;"
    );

    // 3. verify-receipt
    let ver_out = std::process::Command::new(bin)
        .args(["verify-receipt", "--receipt", receipt_path.to_str().unwrap()])
        .output()
        .expect("run verify-receipt");
    assert!(
        ver_out.status.success(),
        "verify-receipt failed: {}",
        String::from_utf8_lossy(&ver_out.stderr)
    );
    assert!(String::from_utf8_lossy(&ver_out.stdout).contains("receipt verified:"));
}
