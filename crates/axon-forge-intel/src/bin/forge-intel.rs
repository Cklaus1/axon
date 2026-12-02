//! `forge-intel`: the command line of the Forge Intelligence profile (FI-11).
//!
//! JSON in, JSON out. A verb reads its documents from the files named on the
//! command line, as strict canonical-profile JSON, makes one library call and
//! prints the result as one canonical JSON document and a newline.
//!
//! * exit 0: the library call returned. What it returned is data: a
//!   ForgePrimitive run that ended `UNSUPPORTED`, a guard report with a
//!   demonstrated regression and a core whose qualification is `FAIL` are
//!   all results, printed on stdout.
//! * exit 2: the command line is malformed. The reason and the usage text are
//!   on stderr.
//! * exit 3: a refusal. Nothing is on stdout; stderr holds the refusal as one
//!   JSON object ([`ForgeError::to_value`]).
//! * exit 4: `bench run --stop-before` stopped starting (task, arm) units
//!   before the run was done. Stdout holds the incomplete record (`missing`
//!   pairs, `incomplete: N of M rows missing`); `bench run --resume` over the
//!   same output directory runs the missing pairs.
//!
//! The binary reads no environment variable and looks for no other binary:
//! `bench run` is given the paths of `cortex` and `axon`. It holds no rule of
//! its own, and every reference a document needs is supplied by the caller.

use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixListener;
use std::path::Path;
use std::time::{Duration, Instant, UNIX_EPOCH};

use serde_json::{json, Value};

use axon_forge_intel::bench::{assemble, bench, load_tasks, BenchConfig};
use axon_forge_intel::contracts::{
    document_ref, validate_and_check, Contract, ContractKind, ForgePrimitiveManifest,
    IntelligenceStrategyProfile,
};
use axon_forge_intel::cortex_loop::{
    check_governor, evaluate_pareto, generate_frontier, plan_generation, FrontierRequest,
    GenerationPlanRequest, GovernorRequest, ParetoCandidate,
};
use axon_forge_intel::cortex_loop_v3::{
    evaluate_ablations, evaluate_islands, evaluate_red_blue_round, plan_weight_consolidation,
    ConsolidationRequest, IslandsRequest, PruneRequest, RedBlueRequest,
};
use axon_forge_intel::cortex_loop_v5::{
    check_spec_consistency, evaluate_arch_proxies, plan_milestone_dag, route_memory_tier,
    ArchProxyCandidate, DiscoveryArtifact, MilestoneSpec,
};
use axon_forge_intel::error::{ForgeError, Result};
use axon_forge_intel::guard::GuardRequest;
use axon_forge_intel::primitive::{
    compile_python_v4, emit_simd_and_cuda_batch_kernel, mine_primitive_candidates,
    prove_symbolic_equivalence, superoptimize_skill_graph, synthesize_imperative_wasm_primitive,
    synthesize_wasm_primitive, verify_federated_bundle, AlgebraicNode, Context,
    FederatedSkillBundle, ImperativeSynthesisSpec, ImperativeTestCase, PrimitiveRouter,
    SynthesisSpec, Table, TraceObservation, TypedValue, DEFAULT_WASM_MAX_MEMORY_BYTES,
    DEFAULT_WASM_MAX_STEPS,
};
use axon_forge_intel::pathway::{self, PathwaySource, RewriteRequest};
use axon_forge_intel::perf::report::{report, MeasurementSet};
use axon_forge_intel::proc::{CancelToken, GroupRunner};
use axon_forge_intel::rsi::{mine_failures, tune_strategy, RsiTraceSet, TuningBounds};
use axon_forge_intel::static_linter::{lint_source, LintLang};
use axon_forge_intel::verify::{reduce, EventBatch};
use axon_forge_intel::ws::{CoreEvidence, CoreRequest};

const USAGE: &str = "\
usage: forge-intel <verb> [arguments]

  validate <kind> <file>
  ref <file>
  primitive run <id@revision> <input-file> [--implementation <id>] [--deadline-ms <n>] [--wasm-manifest <m> --wasm-module <w>] [--wasm-plugins <m:w,...>]
  primitive compile <spec-file> <out-dir>
  primitive compile-v3 <spec-file> <out-dir>
  primitive compile-py <spec-file> <out-dir>
  primitive prove-symbolic <spec-file>
  primitive superopt <spec-file> <out-dir>
  primitive simd-cuda <spec-file> <out-dir>
  primitive bundle-verify <bundle-file>
  primitive mine <observations-file> <out-dir>
  primitive intercept <prompt-or-input-file> [--deadline-ms <n>] [--wasm-manifest <m> --wasm-module <w>] [--wasm-plugins <m:w,...>]
  verify reduce <event-batch-file>
  guard check <request-file>
  pathway compile <source-file> --registry-projection-ref <ref>
  pathway rewrite <source-file> <request-file> --registry-projection-ref <ref>
                  --equivalence-evidence-ref <ref>
  ws compile-core <request-file> [--evidence <file>]
  bench run --tasks <dir> --profile <file> --cortex <path> --axon <path>
            --generator <spec> --out <dir> [--direct-generator cmd:<path>]
            [--run-deadline-ms <n>] [--check-deadline-ms <n>] [--jobs <n>]
            [--resume] [--salvage-arm] [--stop-before <unix-seconds>]
  bench assemble --out <dir>
  perf report <run-file> <comparison-file> --experiment-ref <ref>
              --evidence-ref <ref>
  rsi mine <trace-file>
  rsi tune <strategy-profile-file> <trace-file>
  loop plan <plan-request-file>
  loop frontier <frontier-request-file>
  loop pareto <candidates-file>
  loop governor <governor-request-file>
  loop consolidate <consolidation-request-file>
  loop red-blue <red-blue-request-file>
  loop islands <islands-request-file>
  loop prune <prune-request-file>
  loop memory-tier <artifacts-file>
  loop check-spec <spec-file>
  loop milestones <milestones-file>
  loop arch-evolve <arch-request-file>
  serve [--socket <path>] [--deadline-ms <n>] [--max-requests <n>] [--wasm-manifest <m> --wasm-module <w>] [--wasm-plugins <m:w,...>]

JSON in, JSON out. Exit 0 on success, 2 on usage, 3 on refusal, 4 when
`bench run --stop-before` stopped an incomplete run (resume it with --resume).
";

/// Default UNIX domain socket path for `forge-intel serve`.
const DEFAULT_SERVE_SOCKET: &str = "/tmp/axon-forge-intel.sock";

/// How long `primitive run` lets a ForgePrimitive run unless `--deadline-ms` says
/// otherwise.
const MM_DEADLINE: Duration = Duration::from_secs(10);

/// The exit code of a `bench run` that `--stop-before` stopped: its record,
/// printed on stdout, is incomplete.
const STOPPED: i32 = 4;

fn usage(message: impl Into<String>) -> ForgeError {
    ForgeError::Usage(message.into())
}

/// The arguments after a verb: positional arguments, `--name value` pairs and
/// `--name` switches.
struct Arguments<'a> {
    verb: &'static str,
    positional: Vec<&'a str>,
    flags: Vec<(&'a str, &'a str)>,
    switches: Vec<&'a str>,
}

impl<'a> Arguments<'a> {
    /// Splits `rest`. A usage error: a positional count other than
    /// `positional`, a flag outside `required` and `optional`, a flag given
    /// twice or without a value, and a required flag that is missing.
    fn split(
        verb: &'static str,
        rest: &[&'a str],
        positional: usize,
        required: &[&str],
        optional: &[&str],
    ) -> Result<Arguments<'a>> {
        Self::split_with_switches(verb, rest, positional, required, optional, &[])
    }

    /// [`Arguments::split`], and `switches` are flags that take no value. A
    /// switch given twice is a usage error too.
    fn split_with_switches(
        verb: &'static str,
        rest: &[&'a str],
        positional: usize,
        required: &[&str],
        optional: &[&str],
        switches: &[&str],
    ) -> Result<Arguments<'a>> {
        let mut out = Arguments {
            verb,
            positional: Vec::new(),
            flags: Vec::new(),
            switches: Vec::new(),
        };
        let mut words = rest.iter();
        while let Some(word) = words.next() {
            let Some(name) = word.strip_prefix("--") else {
                out.positional.push(word);
                continue;
            };
            if switches.contains(&name) {
                if out.switches.contains(&name) {
                    return Err(usage(format!("{verb}: --{name} given twice")));
                }
                out.switches.push(name);
                continue;
            }
            if !required.contains(&name) && !optional.contains(&name) {
                return Err(usage(format!("{verb}: unknown flag --{name}")));
            }
            if out.flags.iter().any(|(given, _)| *given == name) {
                return Err(usage(format!("{verb}: --{name} given twice")));
            }
            let value = words
                .next()
                .ok_or_else(|| usage(format!("{verb}: --{name} needs a value")))?;
            out.flags.push((name, value));
        }
        if out.positional.len() != positional {
            return Err(usage(format!(
                "{verb}: {} positional argument(s), expected {positional}",
                out.positional.len()
            )));
        }
        if let Some(missing) = required.iter().find(|name| out.flag(name).is_none()) {
            return Err(usage(format!("{verb}: --{missing} is required")));
        }
        Ok(out)
    }

    fn flag(&self, name: &str) -> Option<&'a str> {
        self.flags
            .iter()
            .find(|(given, _)| *given == name)
            .map(|(_, value)| *value)
    }

    /// A flag [`Arguments::split`] was told is required.
    fn required(&self, name: &str) -> &'a str {
        self.flag(name).unwrap_or_default()
    }

    /// Whether the switch `name` was given.
    fn switch(&self, name: &str) -> bool {
        self.switches.contains(&name)
    }

    /// An optional duration in whole milliseconds, at least 1.
    fn milliseconds(&self, name: &str) -> Result<Option<Duration>> {
        let Some(text) = self.flag(name) else {
            return Ok(None);
        };
        match text.parse::<u64>() {
            Ok(ms) if ms > 0 => Ok(Some(Duration::from_millis(ms))),
            _ => Err(usage(format!(
                "{}: --{name} {text:?} is not a positive count of milliseconds",
                self.verb
            ))),
        }
    }
}

fn read_text(path: &str) -> Result<String> {
    std::fs::read_to_string(path).map_err(|e| ForgeError::Io(format!("read {path}: {e}")))
}

fn read_value(path: &str) -> Result<Value> {
    Ok(axon_canonical::parse_value(&read_text(path)?)?)
}

fn validate(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("validate", rest, 2, &[], &[])?;
    let kind = ContractKind::from_wire(a.positional[0]).ok_or_else(|| {
        let kinds: Vec<&str> = ContractKind::ALL.iter().map(|k| k.as_str()).collect();
        usage(format!(
            "validate: unknown kind {:?}; one of: {}",
            a.positional[0],
            kinds.join(", ")
        ))
    })?;
    validate_and_check(kind, &read_text(a.positional[1])?)?;
    Ok(json!({"kind": kind.as_str(), "valid": true}))
}

fn reference(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("ref", rest, 1, &[], &[])?;
    Ok(json!({"ref": document_ref(&read_text(a.positional[0])?)?}))
}

fn load_table_with_optional_wasm(a: &Arguments<'_>) -> Result<Table> {
    let mut table = Table::builtin()?;
    if let (Some(mpath), Some(wpath)) = (a.flag("wasm-manifest"), a.flag("wasm-module")) {
        let manifest = ForgePrimitiveManifest::parse(&read_text(mpath)?)?;
        let wasm_bytes = std::fs::read(wpath)
            .map_err(|e| ForgeError::Io(format!("read {wpath}: {e}")))?;
        table = table.with_wasm_plugin(
            manifest,
            &wasm_bytes,
            DEFAULT_WASM_MAX_STEPS,
            DEFAULT_WASM_MAX_MEMORY_BYTES,
        )?;
    } else if a.flag("wasm-manifest").is_some() || a.flag("wasm-module").is_some() {
        return Err(usage("both --wasm-manifest and --wasm-module must be given together"));
    }
    if let Some(list) = a.flag("wasm-plugins") {
        for pair in list.split(',').filter(|s| !s.trim().is_empty()) {
            let Some((mpath, wpath)) = pair.split_once(':') else {
                return Err(usage(format!(
                    "--wasm-plugins entry {pair:?} must be MANIFEST:MODULE"
                )));
            };
            let manifest = ForgePrimitiveManifest::parse(&read_text(mpath)?)?;
            let wasm_bytes = std::fs::read(wpath)
                .map_err(|e| ForgeError::Io(format!("read {wpath}: {e}")))?;
            table = table.with_wasm_plugin(
                manifest,
                &wasm_bytes,
                DEFAULT_WASM_MAX_STEPS,
                DEFAULT_WASM_MAX_MEMORY_BYTES,
            )?;
        }
    }
    Ok(table)
}

fn mm_run(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split(
        "primitive run",
        rest,
        2,
        &[],
        &[
            "implementation",
            "deadline-ms",
            "wasm-manifest",
            "wasm-module",
            "wasm-plugins",
        ],
    )?;
    let limit = a.milliseconds("deadline-ms")?.unwrap_or(MM_DEADLINE);
    let table = load_table_with_optional_wasm(&a)?;
    let input = TypedValue::from_json(&read_value(a.positional[1])?)?;
    let mut context = Context::within(limit);
    context.implementation_id = a.flag("implementation").map(str::to_string);
    Ok(table
        .execute_with_witness(a.positional[0], &input, &context, &CancelToken::new())?
        .to_value())
}

fn primitive_compile(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("primitive compile", rest, 2, &[], &[])?;
    let raw = read_value(a.positional[0])?;
    let obj = raw
        .as_object()
        .ok_or_else(|| ForgeError::refused("primitive.compile", "spec", "expected JSON object"))?;
    let id = obj
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| ForgeError::refused("primitive.compile", "id", "missing string id"))?
        .to_string();
    let revision = obj
        .get("revision")
        .and_then(Value::as_str)
        .unwrap_or("1")
        .to_string();
    let params: Vec<String> = obj
        .get("params")
        .and_then(Value::as_array)
        .ok_or_else(|| ForgeError::refused("primitive.compile", "params", "missing params array"))?
        .iter()
        .filter_map(|v| v.as_str().map(str::to_string))
        .collect();
    let expression = obj
        .get("expression")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            ForgeError::refused("primitive.compile", "expression", "missing expression string")
        })?
        .to_string();
    let mut test_cases = Vec::new();
    if let Some(arr) = obj.get("test_cases").and_then(Value::as_array) {
        for tc in arr {
            let args: Vec<i64> = tc
                .get("args")
                .and_then(Value::as_array)
                .ok_or_else(|| ForgeError::refused("primitive.compile", "test_cases", "missing args"))?
                .iter()
                .filter_map(Value::as_i64)
                .collect();
            let exp = tc
                .get("expected")
                .and_then(Value::as_i64)
                .ok_or_else(|| {
                    ForgeError::refused("primitive.compile", "test_cases", "missing expected")
                })?;
            test_cases.push((args, exp));
        }
    }
    let fuzz_count = obj.get("fuzz_count").and_then(Value::as_u64).unwrap_or(16) as usize;
    let fuzz_seed = obj.get("fuzz_seed").and_then(Value::as_u64).unwrap_or(1337);

    let synth = synthesize_wasm_primitive(&SynthesisSpec {
        id,
        revision,
        params,
        expression,
        test_cases,
        fuzz_count,
        fuzz_seed,
    })?;

    let out_dir = Path::new(a.positional[1]);
    std::fs::create_dir_all(out_dir)
        .map_err(|e| ForgeError::Io(format!("create {}: {e}", out_dir.display())))?;
    let manifest_bytes = synth.manifest.canonical_bytes()?;
    std::fs::write(out_dir.join("manifest.json"), &manifest_bytes)
        .map_err(|e| ForgeError::Io(format!("write manifest.json: {e}")))?;
    std::fs::write(out_dir.join("module.wasm"), &synth.wasm_bytes)
        .map_err(|e| ForgeError::Io(format!("write module.wasm: {e}")))?;
    let summary = synth.summary_value();
    std::fs::write(
        out_dir.join("summary.json"),
        serde_json::to_string_pretty(&summary).unwrap_or_default(),
    )
    .map_err(|e| ForgeError::Io(format!("write summary.json: {e}")))?;
    Ok(summary)
}

fn primitive_intercept(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split(
        "primitive intercept",
        rest,
        1,
        &[],
        &["deadline-ms", "wasm-manifest", "wasm-module", "wasm-plugins"],
    )?;
    let limit = a.milliseconds("deadline-ms")?.unwrap_or(MM_DEADLINE);
    let table = load_table_with_optional_wasm(&a)?;
    let router = PrimitiveRouter::new(&table);
    let raw = read_value(a.positional[0])?;
    let ctx = Context::within(limit);
    let cancel = CancelToken::new();

    let hit = if let Some(prompt) = raw.get("prompt").and_then(Value::as_str) {
        router.intercept_prompt(prompt, &ctx, &cancel)
    } else if let Ok(tv) = TypedValue::from_json(&raw) {
        router.intercept_structured(&tv, &ctx, &cancel)
    } else {
        None
    };

    match hit {
        Some(h) => Ok(h.to_value()),
        None => Ok(json!({"intercepted": false})),
    }
}

fn verify_reduce(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("verify reduce", rest, 1, &[], &[])?;
    let batch = EventBatch::parse(&read_text(a.positional[0])?)?;
    Ok(reduce(&batch).to_value())
}

fn guard_check(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("guard check", rest, 1, &[], &[])?;
    let request = GuardRequest::parse(&read_text(a.positional[0])?)?;
    Ok(request.check(&GroupRunner::new())?.to_value())
}

fn pathway_compile(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split(
        "pathway compile",
        rest,
        1,
        &["registry-projection-ref"],
        &[],
    )?;
    let source = PathwaySource::parse(&read_text(a.positional[0])?)?;
    pathway::compile(&source, a.required("registry-projection-ref"))?.to_value()
}

fn pathway_rewrite(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split(
        "pathway rewrite",
        rest,
        2,
        &["registry-projection-ref", "equivalence-evidence-ref"],
        &[],
    )?;
    let source = PathwaySource::parse(&read_text(a.positional[0])?)?;
    let request = RewriteRequest::parse(&read_text(a.positional[1])?)?;
    let compiled = pathway::compile(&source, a.required("registry-projection-ref"))?;
    pathway::rewrite(&compiled, &request, a.required("equivalence-evidence-ref"))?.to_value()
}

fn ws_compile_core(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("ws compile-core", rest, 1, &[], &["evidence"])?;
    let compilation = CoreRequest::from_value(&read_value(a.positional[0])?)?.compile()?;
    let mut out = compilation.to_value();
    // A core document exists only around the references the caller supplies.
    if let Some(path) = a.flag("evidence") {
        let evidence = CoreEvidence::from_value(&read_value(path)?)?;
        let document = compilation.document(&evidence)?;
        if let Value::Object(fields) = &mut out {
            fields.insert("document".to_string(), document.to_value());
        }
    }
    Ok(out)
}

/// `bench run`: the record, and [`STOPPED`] as the exit code when it is
/// incomplete (only `--stop-before` leaves pairs without a row), else 0.
fn bench_run(rest: &[&str]) -> Result<(Value, i32)> {
    let a = Arguments::split_with_switches(
        "bench run",
        rest,
        0,
        &["tasks", "profile", "cortex", "axon", "generator", "out"],
        &[
            "direct-generator",
            "run-deadline-ms",
            "check-deadline-ms",
            "jobs",
            "stop-before",
        ],
        &["resume", "salvage-arm"],
    )?;
    let run_deadline = a.milliseconds("run-deadline-ms")?;
    let check_deadline = a.milliseconds("check-deadline-ms")?;
    let jobs = match a.flag("jobs") {
        None => 1,
        Some(text) => match text.parse::<usize>() {
            Ok(n) if n > 0 => n,
            _ => {
                return Err(usage(format!(
                    "bench run: --jobs {text:?} is not a positive count"
                )))
            }
        },
    };
    let stop_before = match a.flag("stop-before") {
        None => None,
        Some(text) => {
            let time = text
                .parse::<u64>()
                .ok()
                .and_then(|seconds| UNIX_EPOCH.checked_add(Duration::from_secs(seconds)));
            if time.is_none() {
                return Err(usage(format!(
                    "bench run: --stop-before {text:?}: not seconds since the Unix epoch"
                )));
            }
            time
        }
    };
    let tasks = load_tasks(Path::new(a.required("tasks")))?;
    let profile = IntelligenceStrategyProfile::parse(&read_text(a.required("profile"))?)?;
    let mut config = BenchConfig::new(
        a.required("cortex"),
        a.required("axon"),
        a.required("generator"),
        a.required("out"),
    );
    config.direct_generator = a.flag("direct-generator").map(str::to_string);
    if let Some(limit) = run_deadline {
        config.run_deadline = limit;
    }
    if let Some(limit) = check_deadline {
        config.check_deadline = limit;
    }
    config.jobs = jobs;
    config.resume = a.switch("resume");
    config.salvage_arm = a.switch("salvage-arm");
    config.stop_before = stop_before;
    let run = bench(&GroupRunner::new(), &profile, &tasks, &config)?;
    let code = if run.missing.is_empty() { 0 } else { STOPPED };
    Ok((run.to_value(), code))
}

fn bench_assemble(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("bench assemble", rest, 0, &["out"], &[])?;
    Ok(assemble(Path::new(a.required("out")))?.to_value())
}

fn perf_report(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split(
        "perf report",
        rest,
        2,
        &["experiment-ref", "evidence-ref"],
        &[],
    )?;
    let set =
        MeasurementSet::from_values(&read_value(a.positional[0])?, &read_value(a.positional[1])?)?;
    Ok(report(
        &set,
        a.required("experiment-ref"),
        a.required("evidence-ref"),
    )?
    .to_value())
}

/// Runs one verb: the canonical bytes to print and the exit code.
fn run(words: &[&str]) -> Result<(Vec<u8>, i32)> {
    let (value, code) = match words {
        ["bench", "run", rest @ ..] => bench_run(rest)?,
        _ => (verb(words)?, 0),
    };
    let mut bytes = axon_canonical::canonical_bytes(&value)?;
    bytes.push(b'\n');
    Ok((bytes, code))
}

fn rsi_mine(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("rsi mine", rest, 1, &[], &[])?;
    let text = read_text(a.positional[0])?;
    let set = RsiTraceSet::parse(&text)?;
    Ok(mine_failures(&set)?.to_value())
}

fn rsi_tune(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("rsi tune", rest, 2, &[], &[])?;
    let profile_text = read_text(a.positional[0])?;
    let trace_text = read_text(a.positional[1])?;
    let incumbent = IntelligenceStrategyProfile::parse(&profile_text)?;
    let set = RsiTraceSet::parse(&trace_text)?;
    let report = mine_failures(&set)?;
    let candidates = tune_strategy(&incumbent, &report, &TuningBounds::default())?;
    let list: Vec<Value> = candidates.iter().map(|c| c.to_value()).collect();
    Ok(json!({
        "schema": "axon.forge-intel.rsi-tune/1",
        "is_admission": false,
        "incumbent_ref": incumbent.doc_ref()?,
        "rsi_report": report.to_value(),
        "candidates": list,
    }))
}

fn loop_plan(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("loop plan", rest, 1, &[], &[])?;
    let val = read_value(a.positional[0])?;
    let req = GenerationPlanRequest::from_value(&val)?;
    Ok(plan_generation(&req)?.to_value())
}

fn loop_frontier(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("loop frontier", rest, 1, &[], &[])?;
    let val = read_value(a.positional[0])?;
    let req = FrontierRequest::from_value(&val)?;
    Ok(generate_frontier(&req)?.to_value())
}

fn loop_pareto(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("loop pareto", rest, 1, &[], &[])?;
    let val = read_value(a.positional[0])?;
    let arr = val
        .get("candidates")
        .and_then(Value::as_array)
        .ok_or_else(|| ForgeError::Refused {
            operation: "cortex-loop.pareto",
            field: "candidates".into(),
            reason: "required array of candidate objects".into(),
        })?;
    let mut cands = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        cands.push(ParetoCandidate::from_value(item, i)?);
    }
    Ok(evaluate_pareto(&cands)?.to_value())
}

fn loop_governor(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("loop governor", rest, 1, &[], &[])?;
    let val = read_value(a.positional[0])?;
    let req = GovernorRequest::from_value(&val)?;
    Ok(check_governor(&req).to_value())
}

fn loop_consolidate(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("loop consolidate", rest, 1, &[], &[])?;
    let val = read_value(a.positional[0])?;
    let req = ConsolidationRequest::from_value(&val)?;
    Ok(plan_weight_consolidation(&req)?.to_value())
}

fn loop_red_blue(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("loop red-blue", rest, 1, &[], &[])?;
    let val = read_value(a.positional[0])?;
    let req = RedBlueRequest::from_value(&val)?;
    Ok(evaluate_red_blue_round(&req).to_value())
}

fn loop_islands(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("loop islands", rest, 1, &[], &[])?;
    let val = read_value(a.positional[0])?;
    let req = IslandsRequest::from_value(&val)?;
    Ok(evaluate_islands(&req).to_value())
}

fn loop_prune(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("loop prune", rest, 1, &[], &[])?;
    let val = read_value(a.positional[0])?;
    let req = PruneRequest::from_value(&val)?;
    Ok(evaluate_ablations(&req).to_value())
}

fn parse_imp_tcs(val: Option<&Value>) -> Result<Vec<ImperativeTestCase>> {
    let mut out = Vec::new();
    if let Some(arr) = val.and_then(Value::as_array) {
        for tc in arr {
            let args: Vec<i64> = tc
                .get("args")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_i64).collect())
                .unwrap_or_default();
            let array: Option<Vec<i64>> = tc
                .get("array")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_i64).collect());
            let expected = tc.get("expected").and_then(Value::as_i64).ok_or_else(|| {
                ForgeError::refused("primitive.compile_v3", "test_cases", "missing expected i64")
            })?;
            out.push(ImperativeTestCase {
                args,
                array,
                expected,
            });
        }
    }
    Ok(out)
}

fn primitive_compile_v3(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("primitive compile-v3", rest, 2, &[], &[])?;
    let raw = read_value(a.positional[0])?;
    let obj = raw
        .as_object()
        .ok_or_else(|| ForgeError::refused("primitive.compile_v3", "spec", "expected object"))?;
    let id = obj
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| ForgeError::refused("primitive.compile_v3", "id", "missing id"))?
        .to_string();
    let revision = obj
        .get("revision")
        .and_then(Value::as_str)
        .unwrap_or("1")
        .to_string();
    let params: Vec<String> = obj
        .get("params")
        .and_then(Value::as_array)
        .ok_or_else(|| ForgeError::refused("primitive.compile_v3", "params", "missing params"))?
        .iter()
        .filter_map(|v| v.as_str().map(str::to_string))
        .collect();
    let program = obj
        .get("program")
        .and_then(Value::as_str)
        .ok_or_else(|| ForgeError::refused("primitive.compile_v3", "program", "missing program"))?
        .to_string();
    let test_cases = parse_imp_tcs(obj.get("test_cases"))?;
    let proof_domain = obj.get("proof_domain").and_then(Value::as_array).map(|arr| {
        arr.iter()
            .filter_map(|d| {
                let p = d.as_array()?;
                Some((p.first()?.as_i64()?, p.get(1)?.as_i64()?))
            })
            .collect::<Vec<_>>()
    });
    let max_steps = obj.get("max_steps").and_then(Value::as_u64);

    let synth = synthesize_imperative_wasm_primitive(&ImperativeSynthesisSpec {
        id,
        revision,
        params,
        program,
        test_cases,
        proof_domain,
        max_steps,
    })?;

    let out_dir = Path::new(a.positional[1]);
    std::fs::create_dir_all(out_dir)
        .map_err(|e| ForgeError::Io(format!("create {}: {e}", out_dir.display())))?;
    std::fs::write(out_dir.join("module.wasm"), &synth.bundle.wasm_bytes)
        .map_err(|e| ForgeError::Io(format!("write module.wasm: {e}")))?;
    let manifest_bytes = axon_canonical::canonical_bytes(&synth.bundle.manifest.to_value())?;
    std::fs::write(out_dir.join("manifest.json"), &manifest_bytes)
        .map_err(|e| ForgeError::Io(format!("write manifest.json: {e}")))?;
    let summary = synth.to_value();
    std::fs::write(
        out_dir.join("summary.json"),
        axon_canonical::canonical_bytes(&summary)?,
    )
    .map_err(|e| ForgeError::Io(format!("write summary.json: {e}")))?;
    Ok(summary)
}

fn primitive_mine(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("primitive mine", rest, 2, &[], &[])?;
    let raw = read_value(a.positional[0])?;
    let obj = raw
        .as_object()
        .ok_or_else(|| ForgeError::refused("primitive.mine", "request", "expected object"))?;
    let min_occurrences = obj.get("min_occurrences").and_then(Value::as_u64).unwrap_or(2) as usize;
    let min_total_tokens = obj.get("min_total_tokens").and_then(Value::as_u64).unwrap_or(500);
    let arr = obj
        .get("observations")
        .and_then(Value::as_array)
        .ok_or_else(|| ForgeError::refused("primitive.mine", "observations", "required array"))?;
    let mut obs = Vec::with_capacity(arr.len());
    for item in arr {
        let m = item
            .as_object()
            .ok_or_else(|| ForgeError::refused("primitive.mine", "observations", "expected object"))?;
        obs.push(TraceObservation {
            pattern_key: m
                .get("pattern_key")
                .and_then(Value::as_str)
                .ok_or_else(|| ForgeError::refused("primitive.mine", "pattern_key", "missing"))?
                .to_string(),
            params: m
                .get("params")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
                .unwrap_or_default(),
            body: m
                .get("body")
                .and_then(Value::as_str)
                .ok_or_else(|| ForgeError::refused("primitive.mine", "body", "missing"))?
                .to_string(),
            tokens_burned: m.get("tokens_burned").and_then(Value::as_u64).unwrap_or(0),
            sample_inputs: parse_imp_tcs(m.get("sample_inputs"))?,
        });
    }
    let mined = mine_primitive_candidates(&obs, min_occurrences, min_total_tokens)?;
    let out_dir = Path::new(a.positional[1]);
    std::fs::create_dir_all(out_dir)
        .map_err(|e| ForgeError::Io(format!("create {}: {e}", out_dir.display())))?;
    let mut entries = Vec::new();
    for m in &mined {
        let sub_dir = out_dir.join(m.pattern_key.replace(|c: char| !c.is_ascii_alphanumeric(), "_"));
        std::fs::create_dir_all(&sub_dir)
            .map_err(|e| ForgeError::Io(format!("create {}: {e}", sub_dir.display())))?;
        let m_path = sub_dir.join("manifest.json");
        let w_path = sub_dir.join("module.wasm");
        std::fs::write(&w_path, &m.wasm_bytes)
            .map_err(|e| ForgeError::Io(format!("write wasm: {e}")))?;
        std::fs::write(&m_path, axon_canonical::canonical_bytes(&m.manifest.to_value())?)
            .map_err(|e| ForgeError::Io(format!("write manifest: {e}")))?;
        let mut v = m.to_value();
        if let Value::Object(ref mut map) = v {
            map.insert("manifest_path".into(), json!(m_path.display().to_string()));
            map.insert("wasm_path".into(), json!(w_path.display().to_string()));
        }
        entries.push(v);
    }
    Ok(json!({
        "schema": "forge.intel.mined-primitives/3",
        "is_admission": false,
        "count": entries.len(),
        "candidates": entries,
    }))
}

fn primitive_compile_py(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("primitive compile-py", rest, 2, &[], &[])?;
    let raw = read_value(a.positional[0])?;
    let obj = raw
        .as_object()
        .ok_or_else(|| ForgeError::refused("primitive.compile_py_v4", "spec", "expected object"))?;
    let id = obj
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| ForgeError::refused("primitive.compile_py_v4", "id", "missing id"))?;
    let revision = obj.get("revision").and_then(Value::as_str).unwrap_or("1");
    let python = obj
        .get("python")
        .and_then(Value::as_str)
        .ok_or_else(|| ForgeError::refused("primitive.compile_py_v4", "python", "missing python"))?;
    let tcs = parse_imp_tcs(obj.get("test_cases"))?;
    let dual = compile_python_v4(id, revision, python, tcs, Path::new(a.positional[1]))?;
    Ok(dual.to_value())
}

fn primitive_prove_symbolic(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("primitive prove-symbolic", rest, 1, &[], &[])?;
    let raw = read_value(a.positional[0])?;
    let obj = raw
        .as_object()
        .ok_or_else(|| ForgeError::refused("primitive.prove_symbolic_v4", "spec", "expected object"))?;
    let cap = obj
        .get("capability")
        .and_then(Value::as_str)
        .unwrap_or("forge.intel.symbolic@1");
    let expr_a = obj
        .get("expr_a")
        .and_then(Value::as_str)
        .ok_or_else(|| ForgeError::refused("primitive.prove_symbolic_v4", "expr_a", "missing"))?;
    let expr_b = obj
        .get("expr_b")
        .and_then(Value::as_str)
        .ok_or_else(|| ForgeError::refused("primitive.prove_symbolic_v4", "expr_b", "missing"))?;
    let w = prove_symbolic_equivalence(cap, expr_a, expr_b)?;
    Ok(w.to_value())
}

fn primitive_superopt(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("primitive superopt", rest, 2, &[], &[])?;
    let raw = read_value(a.positional[0])?;
    let obj = raw
        .as_object()
        .ok_or_else(|| ForgeError::refused("primitive.superopt_v5", "spec", "expected object"))?;
    let id = obj
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| ForgeError::refused("primitive.superopt_v5", "id", "missing id"))?;
    let revision = obj.get("revision").and_then(Value::as_str).unwrap_or("1");
    let params: Vec<String> = obj
        .get("params")
        .and_then(Value::as_array)
        .ok_or_else(|| ForgeError::refused("primitive.superopt_v5", "params", "missing params"))?
        .iter()
        .filter_map(|v| v.as_str().map(String::from))
        .collect();
    let nodes: Vec<AlgebraicNode> = obj
        .get("nodes")
        .and_then(Value::as_array)
        .ok_or_else(|| ForgeError::refused("primitive.superopt_v5", "nodes", "missing nodes"))?
        .iter()
        .map(|n| {
            let m = n.as_object().ok_or_else(|| {
                ForgeError::refused("primitive.superopt_v5", "nodes", "node must be object")
            })?;
            Ok(AlgebraicNode {
                node_id: m
                    .get("node_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| ForgeError::refused("primitive.superopt_v5", "node_id", "missing"))?
                    .to_string(),
                expr: m
                    .get("expr")
                    .and_then(Value::as_str)
                    .ok_or_else(|| ForgeError::refused("primitive.superopt_v5", "expr", "missing"))?
                    .to_string(),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let output_node_id = obj
        .get("output_node_id")
        .and_then(Value::as_str)
        .ok_or_else(|| ForgeError::refused("primitive.superopt_v5", "output_node_id", "missing"))?;
    let mut test_cases = Vec::new();
    if let Some(arr) = obj.get("test_cases").and_then(Value::as_array) {
        for tc in arr {
            let args: Vec<i64> = tc
                .get("args")
                .and_then(Value::as_array)
                .map(|v| v.iter().filter_map(Value::as_i64).collect())
                .unwrap_or_default();
            let exp = tc.get("expected").and_then(Value::as_i64).ok_or_else(|| {
                ForgeError::refused("primitive.superopt_v5", "test_cases", "missing expected")
            })?;
            test_cases.push((args, exp));
        }
    }

    let opt = superoptimize_skill_graph(id, revision, params, &nodes, output_node_id, test_cases)?;
    let out_dir = Path::new(a.positional[1]);
    std::fs::create_dir_all(out_dir)
        .map_err(|e| ForgeError::Io(format!("create {}: {e}", out_dir.display())))?;
    std::fs::write(out_dir.join("module.wasm"), &opt.compiled_wasm.wasm_bytes)
        .map_err(|e| ForgeError::Io(format!("write module.wasm: {e}")))?;
    std::fs::write(
        out_dir.join("manifest.json"),
        opt.compiled_wasm.manifest.canonical_bytes()?,
    )
    .map_err(|e| ForgeError::Io(format!("write manifest.json: {e}")))?;

    let origin = obj
        .get("origin_node_id")
        .and_then(Value::as_str)
        .unwrap_or("node-local");
    let perf_ppm = obj.get("perf_speedup_ppm").and_then(Value::as_u64);
    let bundle = FederatedSkillBundle::build(
        origin,
        opt.compiled_wasm.manifest.clone(),
        opt.compiled_wasm.wasm_bytes.clone(),
        opt.symbolic_proof.clone(),
        perf_ppm,
    )?;
    let bundle_path = out_dir.join("federated_bundle.json");
    std::fs::write(&bundle_path, axon_canonical::canonical_bytes(&bundle.to_value())?)
        .map_err(|e| ForgeError::Io(format!("write federated_bundle.json: {e}")))?;

    let mut out = opt.to_value();
    if let Value::Object(ref mut m) = out {
        m.insert("bundle_path".into(), json!(bundle_path.display().to_string()));
        m.insert("bundle_digest".into(), json!(bundle.bundle_digest));
    }
    Ok(out)
}

fn primitive_simd_cuda(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("primitive simd-cuda", rest, 2, &[], &[])?;
    let raw = read_value(a.positional[0])?;
    let obj = raw
        .as_object()
        .ok_or_else(|| ForgeError::refused("primitive.simd_cuda_v5", "spec", "expected object"))?;
    let name = obj
        .get("kernel_name")
        .and_then(Value::as_str)
        .ok_or_else(|| ForgeError::refused("primitive.simd_cuda_v5", "kernel_name", "missing"))?;
    let slope = obj
        .get("slope")
        .and_then(Value::as_i64)
        .ok_or_else(|| ForgeError::refused("primitive.simd_cuda_v5", "slope", "missing"))?;
    let bias = obj.get("bias").and_then(Value::as_i64).unwrap_or(0);
    let lo = obj
        .get("lo")
        .and_then(Value::as_i64)
        .ok_or_else(|| ForgeError::refused("primitive.simd_cuda_v5", "lo", "missing"))?;
    let hi = obj
        .get("hi")
        .and_then(Value::as_i64)
        .ok_or_else(|| ForgeError::refused("primitive.simd_cuda_v5", "hi", "missing"))?;
    let verify_batch: Vec<i64> = obj
        .get("verify_batch")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_i64).collect())
        .unwrap_or_else(|| vec![-10, 0, 5, 25]);
    let art = emit_simd_and_cuda_batch_kernel(
        name,
        slope,
        bias,
        lo,
        hi,
        &verify_batch,
        Path::new(a.positional[1]),
    )?;
    Ok(art.to_value())
}

fn primitive_bundle_verify(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("primitive bundle-verify", rest, 1, &[], &[])?;
    let raw = read_value(a.positional[0])?;
    let bundle = FederatedSkillBundle::from_value(&raw)?;
    verify_federated_bundle(&bundle)
}

fn loop_memory_tier(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("loop memory-tier", rest, 1, &[], &[])?;
    let raw = read_value(a.positional[0])?;
    let arr = raw
        .get("artifacts")
        .and_then(Value::as_array)
        .ok_or_else(|| ForgeError::refused("cortex-loop.memory-tier", "artifacts", "required array"))?;
    let mut items = Vec::with_capacity(arr.len());
    for it in arr {
        let m = it.as_object().ok_or_else(|| {
            ForgeError::refused("cortex-loop.memory-tier", "artifacts", "expected object")
        })?;
        items.push(DiscoveryArtifact {
            artifact_id: m
                .get("artifact_id")
                .and_then(Value::as_str)
                .ok_or_else(|| ForgeError::refused("cortex-loop.memory-tier", "artifact_id", "missing"))?
                .to_string(),
            deterministic: m.get("deterministic").and_then(Value::as_bool).unwrap_or(false),
            pure_computation: m.get("pure_computation").and_then(Value::as_bool).unwrap_or(false),
            call_frequency_per_day: m
                .get("call_frequency_per_day")
                .and_then(Value::as_u64)
                .unwrap_or(0),
            distinct_inputs_ratio_bps: m
                .get("distinct_inputs_ratio_bps")
                .and_then(Value::as_u64)
                .unwrap_or(10_000),
            avg_tokens_burned: m.get("avg_tokens_burned").and_then(Value::as_u64).unwrap_or(0),
            cross_repo_reusable: m
                .get("cross_repo_reusable")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        });
    }
    route_memory_tier(&items)
}

fn loop_check_spec(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("loop check-spec", rest, 1, &[], &[])?;
    let raw = read_value(a.positional[0])?;
    let obj = raw
        .as_object()
        .ok_or_else(|| ForgeError::refused("cortex-loop.check-spec", "spec", "expected object"))?;
    let spec_id = obj
        .get("spec_id")
        .and_then(Value::as_str)
        .ok_or_else(|| ForgeError::refused("cortex-loop.check-spec", "spec_id", "missing"))?;
    let payload = obj
        .get("constraints")
        .ok_or_else(|| ForgeError::refused("cortex-loop.check-spec", "constraints", "missing"))?;
    check_spec_consistency(spec_id, payload)
}

fn loop_milestones(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("loop milestones", rest, 1, &[], &[])?;
    let raw = read_value(a.positional[0])?;
    let obj = raw
        .as_object()
        .ok_or_else(|| ForgeError::refused("cortex-loop.milestones", "request", "expected object"))?;
    let campaign_id = obj
        .get("campaign_id")
        .and_then(Value::as_str)
        .unwrap_or("campaign-v5");
    let total_gpu_hours_x10 = obj
        .get("total_gpu_hours_x10")
        .and_then(Value::as_u64)
        .unwrap_or(100);
    let completed: std::collections::BTreeSet<String> = obj
        .get("completed_ids")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();
    let arr = obj
        .get("milestones")
        .and_then(Value::as_array)
        .ok_or_else(|| ForgeError::refused("cortex-loop.milestones", "milestones", "required array"))?;
    let mut specs = Vec::with_capacity(arr.len());
    for it in arr {
        let m = it.as_object().ok_or_else(|| {
            ForgeError::refused("cortex-loop.milestones", "milestones", "expected object")
        })?;
        specs.push(MilestoneSpec {
            milestone_id: m
                .get("milestone_id")
                .and_then(Value::as_str)
                .ok_or_else(|| ForgeError::refused("cortex-loop.milestones", "milestone_id", "missing"))?
                .to_string(),
            deps: m
                .get("deps")
                .and_then(Value::as_array)
                .map(|d| d.iter().filter_map(|v| v.as_str().map(String::from)).collect())
                .unwrap_or_default(),
            estimated_gpu_hours_x10: m
                .get("estimated_gpu_hours_x10")
                .and_then(Value::as_u64)
                .unwrap_or(10),
            risk_bps: m.get("risk_bps").and_then(Value::as_u64).unwrap_or(1000),
            expected_value_score: m
                .get("expected_value_score")
                .and_then(Value::as_u64)
                .unwrap_or(100),
        });
    }
    plan_milestone_dag(campaign_id, total_gpu_hours_x10, &specs, &completed)
}

fn loop_arch_evolve(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("loop arch-evolve", rest, 1, &[], &[])?;
    let raw = read_value(a.positional[0])?;
    let arr = raw
        .get("candidates")
        .and_then(Value::as_array)
        .ok_or_else(|| ForgeError::refused("cortex-loop.arch-evolve", "candidates", "required array"))?;
    let mut cands = Vec::with_capacity(arr.len());
    for it in arr {
        let m = it.as_object().ok_or_else(|| {
            ForgeError::refused("cortex-loop.arch-evolve", "candidates", "expected object")
        })?;
        cands.push(ArchProxyCandidate {
            arch_id: m
                .get("arch_id")
                .and_then(Value::as_str)
                .ok_or_else(|| ForgeError::refused("cortex-loop.arch-evolve", "arch_id", "missing"))?
                .to_string(),
            family: m
                .get("family")
                .and_then(Value::as_str)
                .unwrap_or("hybrid")
                .to_string(),
            proxy_params_m: m.get("proxy_params_m").and_then(Value::as_u64).unwrap_or(100),
            target_params_m: m.get("target_params_m").and_then(Value::as_u64).unwrap_or(7000),
            proxy_loss_milli: m
                .get("proxy_loss_milli")
                .and_then(Value::as_u64)
                .unwrap_or(2000),
            scaling_alpha_milli: m
                .get("scaling_alpha_milli")
                .and_then(Value::as_u64)
                .unwrap_or(75),
            proxy_tok_per_sec: m
                .get("proxy_tok_per_sec")
                .and_then(Value::as_u64)
                .unwrap_or(1000),
            wrong_accepted: m.get("wrong_accepted").and_then(Value::as_u64).unwrap_or(0),
        });
    }
    evaluate_arch_proxies(&cands)
}

fn serve_primitive_intercept(
    table: &Table,
    payload: &Value,
    default_deadline: Duration,
) -> Result<Value> {
    let limit = payload
        .get("deadline_ms")
        .and_then(Value::as_u64)
        .filter(|&ms| ms > 0)
        .map(Duration::from_millis)
        .unwrap_or(default_deadline);
    let router = PrimitiveRouter::new(table);
    let ctx = Context::within(limit);
    let cancel = CancelToken::new();

    let hit = if let Some(prompt) = payload.get("prompt").and_then(Value::as_str) {
        router.intercept_prompt(prompt, &ctx, &cancel)
    } else if let Ok(tv) = TypedValue::from_json(payload) {
        router.intercept_structured(&tv, &ctx, &cancel)
    } else {
        None
    };

    match hit {
        Some(h) => Ok(h.to_value()),
        None => Ok(json!({"intercepted": false})),
    }
}

fn serve_guard_check(payload: &Value) -> Result<Value> {
    let request = GuardRequest::from_value(payload)?;
    Ok(request.check(&GroupRunner::new())?.to_value())
}

fn serve_primitive_superopt(payload: &Value) -> Result<Value> {
    let obj = payload
        .as_object()
        .ok_or_else(|| ForgeError::refused("primitive.superopt_v5", "spec", "expected object"))?;
    let id = obj
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| ForgeError::refused("primitive.superopt_v5", "id", "missing id"))?;
    let revision = obj.get("revision").and_then(Value::as_str).unwrap_or("1");
    let params: Vec<String> = obj
        .get("params")
        .and_then(Value::as_array)
        .ok_or_else(|| ForgeError::refused("primitive.superopt_v5", "params", "missing params"))?
        .iter()
        .filter_map(|v| v.as_str().map(String::from))
        .collect();
    let nodes: Vec<AlgebraicNode> = obj
        .get("nodes")
        .and_then(Value::as_array)
        .ok_or_else(|| ForgeError::refused("primitive.superopt_v5", "nodes", "missing nodes"))?
        .iter()
        .map(|n| {
            let m = n.as_object().ok_or_else(|| {
                ForgeError::refused("primitive.superopt_v5", "nodes", "node must be object")
            })?;
            Ok(AlgebraicNode {
                node_id: m
                    .get("node_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| ForgeError::refused("primitive.superopt_v5", "node_id", "missing"))?
                    .to_string(),
                expr: m
                    .get("expr")
                    .and_then(Value::as_str)
                    .ok_or_else(|| ForgeError::refused("primitive.superopt_v5", "expr", "missing"))?
                    .to_string(),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let output_node_id = obj
        .get("output_node_id")
        .and_then(Value::as_str)
        .ok_or_else(|| ForgeError::refused("primitive.superopt_v5", "output_node_id", "missing"))?;
    let mut test_cases = Vec::new();
    if let Some(arr) = obj.get("test_cases").and_then(Value::as_array) {
        for tc in arr {
            let args: Vec<i64> = tc
                .get("args")
                .and_then(Value::as_array)
                .map(|v| v.iter().filter_map(Value::as_i64).collect())
                .unwrap_or_default();
            let exp = tc.get("expected").and_then(Value::as_i64).ok_or_else(|| {
                ForgeError::refused("primitive.superopt_v5", "test_cases", "missing expected")
            })?;
            test_cases.push((args, exp));
        }
    }

    let opt = superoptimize_skill_graph(id, revision, params, &nodes, output_node_id, test_cases)?;
    let mut out = opt.to_value();

    if let Some(out_dir_str) = obj.get("out_dir").and_then(Value::as_str) {
        let out_dir = Path::new(out_dir_str);
        std::fs::create_dir_all(out_dir)
            .map_err(|e| ForgeError::Io(format!("create {}: {e}", out_dir.display())))?;
        std::fs::write(out_dir.join("module.wasm"), &opt.compiled_wasm.wasm_bytes)
            .map_err(|e| ForgeError::Io(format!("write module.wasm: {e}")))?;
        std::fs::write(
            out_dir.join("manifest.json"),
            opt.compiled_wasm.manifest.canonical_bytes()?,
        )
        .map_err(|e| ForgeError::Io(format!("write manifest.json: {e}")))?;
        let origin = obj
            .get("origin_node_id")
            .and_then(Value::as_str)
            .unwrap_or("node-local");
        let perf_ppm = obj.get("perf_speedup_ppm").and_then(Value::as_u64);
        let bundle = FederatedSkillBundle::build(
            origin,
            opt.compiled_wasm.manifest.clone(),
            opt.compiled_wasm.wasm_bytes.clone(),
            opt.symbolic_proof.clone(),
            perf_ppm,
        )?;
        let bundle_path = out_dir.join("federated_bundle.json");
        std::fs::write(&bundle_path, axon_canonical::canonical_bytes(&bundle.to_value())?)
            .map_err(|e| ForgeError::Io(format!("write federated_bundle.json: {e}")))?;
        if let Value::Object(ref mut m) = out {
            m.insert("bundle_path".into(), json!(bundle_path.display().to_string()));
            m.insert("bundle_digest".into(), json!(bundle.bundle_digest));
        }
    }
    Ok(out)
}

fn serve_loop_check_spec(payload: &Value) -> Result<Value> {
    let obj = payload
        .as_object()
        .ok_or_else(|| ForgeError::refused("cortex-loop.check-spec", "spec", "expected object"))?;
    let spec_id = obj
        .get("spec_id")
        .and_then(Value::as_str)
        .ok_or_else(|| ForgeError::refused("cortex-loop.check-spec", "spec_id", "missing"))?;
    let constraints = obj
        .get("constraints")
        .ok_or_else(|| ForgeError::refused("cortex-loop.check-spec", "constraints", "missing"))?;
    check_spec_consistency(spec_id, constraints)
}

fn serve_static_lint(payload: &Value) -> Result<Value> {
    let obj = payload
        .as_object()
        .ok_or_else(|| ForgeError::refused("static_lint", "payload", "expected JSON object"))?;
    let code = obj
        .get("code")
        .and_then(Value::as_str)
        .ok_or_else(|| ForgeError::refused("static_lint", "code", "missing string code"))?;
    let lang_str = obj
        .get("lang")
        .and_then(Value::as_str)
        .unwrap_or("python");
    let lang = LintLang::parse(lang_str)?;
    Ok(lint_source(code, lang).to_value())
}

fn dispatch_rpc_line(
    line: &str,
    table: &Table,
    default_deadline: Duration,
    started: Instant,
    served: u64,
) -> Value {
    let req: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(e) => {
            return json!({
                "ok": false,
                "op": "",
                "error": ForgeError::refused("serve", "request", format!("invalid json: {e}")).to_value(),
            });
        }
    };
    let Some(op) = req.get("op").and_then(Value::as_str) else {
        return json!({
            "ok": false,
            "op": "",
            "error": ForgeError::refused("serve", "op", "missing string op").to_value(),
        });
    };
    let empty_payload = json!({});
    let payload = req.get("payload").unwrap_or(&empty_payload);

    let outcome: Result<Value> = match op {
        "healthz" => Ok(json!({
            "status": "ok",
            "service": "axon-forge-intel",
            "is_admission": false,
            "uptime_ms": started.elapsed().as_millis() as u64,
            "requests_served": served,
        })),
        "primitive_intercept" => serve_primitive_intercept(table, payload, default_deadline),
        "guard_check" => serve_guard_check(payload),
        "primitive_superopt" => serve_primitive_superopt(payload),
        "loop_check_spec" => serve_loop_check_spec(payload),
        "static_lint" => serve_static_lint(payload),
        _ => Err(ForgeError::refused(
            "serve",
            "op",
            format!("unknown op {op:?}"),
        )),
    };

    match outcome {
        Ok(result) => json!({
            "ok": true,
            "op": op,
            "result": result,
        }),
        Err(err) => json!({
            "ok": false,
            "op": op,
            "error": err.to_value(),
        }),
    }
}

fn serve_daemon(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split(
        "serve",
        rest,
        0,
        &[],
        &[
            "socket",
            "deadline-ms",
            "max-requests",
            "wasm-manifest",
            "wasm-module",
            "wasm-plugins",
        ],
    )?;
    let socket_path_str = a.flag("socket").unwrap_or(DEFAULT_SERVE_SOCKET);
    let socket_path = Path::new(socket_path_str);
    let default_deadline = a.milliseconds("deadline-ms")?.unwrap_or(MM_DEADLINE);
    let max_requests: Option<u64> = match a.flag("max-requests") {
        None => None,
        Some(text) => match text.parse::<u64>() {
            Ok(n) if n > 0 => Some(n),
            _ => {
                return Err(usage(format!(
                    "serve: --max-requests {text:?} is not a positive integer"
                )));
            }
        },
    };

    let table = load_table_with_optional_wasm(&a)?;
    if let Some(parent) = socket_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| ForgeError::Io(format!("create {}: {e}", parent.display())))?;
        }
    }
    if socket_path.exists() {
        let _ = std::fs::remove_file(socket_path);
    }
    let listener = UnixListener::bind(socket_path)
        .map_err(|e| ForgeError::Io(format!("bind {}: {e}", socket_path.display())))?;

    let started = Instant::now();
    let mut served: u64 = 0;

    'accept: for incoming in listener.incoming() {
        let stream = match incoming {
            Ok(s) => s,
            Err(_) => continue,
        };
        let mut writer = match stream.try_clone() {
            Ok(w) => w,
            Err(_) => continue,
        };
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        loop {
            line.clear();
            let n = match reader.read_line(&mut line) {
                Ok(n) => n,
                Err(_) => break,
            };
            if n == 0 {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let reply = dispatch_rpc_line(trimmed, &table, default_deadline, started, served);
            served += 1;
            let mut bytes = match axon_canonical::canonical_bytes(&reply) {
                Ok(b) => b,
                Err(_) => serde_json::to_vec(&reply).unwrap_or_else(|_| b"{}".to_vec()),
            };
            bytes.push(b'\n');
            if writer.write_all(&bytes).is_err() || writer.flush().is_err() {
                break;
            }
            if let Some(cap) = max_requests {
                if served >= cap {
                    break 'accept;
                }
            }
        }
    }

    let _ = std::fs::remove_file(socket_path);
    Ok(json!({
        "status": "stopped",
        "socket": socket_path_str,
        "requests_served": served,
        "is_admission": false,
    }))
}

/// Every verb but `bench run`, which has an exit code of its own.
fn verb(words: &[&str]) -> Result<Value> {
    match words {
        ["validate", rest @ ..] => validate(rest),
        ["ref", rest @ ..] => reference(rest),
        ["primitive", "run", rest @ ..] => mm_run(rest),
        ["primitive", "compile", rest @ ..] => primitive_compile(rest),
        ["primitive", "compile-v3", rest @ ..] => primitive_compile_v3(rest),
        ["primitive", "compile-py", rest @ ..] => primitive_compile_py(rest),
        ["primitive", "prove-symbolic", rest @ ..] => primitive_prove_symbolic(rest),
        ["primitive", "superopt", rest @ ..] => primitive_superopt(rest),
        ["primitive", "simd-cuda", rest @ ..] => primitive_simd_cuda(rest),
        ["primitive", "bundle-verify", rest @ ..] => primitive_bundle_verify(rest),
        ["primitive", "mine", rest @ ..] => primitive_mine(rest),
        ["primitive", "intercept", rest @ ..] => primitive_intercept(rest),
        ["verify", "reduce", rest @ ..] => verify_reduce(rest),
        ["guard", "check", rest @ ..] => guard_check(rest),
        ["pathway", "compile", rest @ ..] => pathway_compile(rest),
        ["pathway", "rewrite", rest @ ..] => pathway_rewrite(rest),
        ["ws", "compile-core", rest @ ..] => ws_compile_core(rest),
        ["bench", "assemble", rest @ ..] => bench_assemble(rest),
        ["perf", "report", rest @ ..] => perf_report(rest),
        ["rsi", "mine", rest @ ..] => rsi_mine(rest),
        ["rsi", "tune", rest @ ..] => rsi_tune(rest),
        ["loop", "plan", rest @ ..] => loop_plan(rest),
        ["loop", "frontier", rest @ ..] => loop_frontier(rest),
        ["loop", "pareto", rest @ ..] => loop_pareto(rest),
        ["loop", "governor", rest @ ..] => loop_governor(rest),
        ["loop", "consolidate", rest @ ..] => loop_consolidate(rest),
        ["loop", "red-blue", rest @ ..] => loop_red_blue(rest),
        ["loop", "islands", rest @ ..] => loop_islands(rest),
        ["loop", "prune", rest @ ..] => loop_prune(rest),
        ["loop", "memory-tier", rest @ ..] => loop_memory_tier(rest),
        ["loop", "check-spec", rest @ ..] => loop_check_spec(rest),
        ["loop", "milestones", rest @ ..] => loop_milestones(rest),
        ["loop", "arch-evolve", rest @ ..] => loop_arch_evolve(rest),
        ["serve", rest @ ..] => serve_daemon(rest),
        [] => Err(usage("no verb")),
        [group @ ("primitive" | "verify" | "guard" | "pathway" | "ws" | "bench" | "perf" | "rsi" | "loop")] => {
            Err(usage(format!("{group}: no verb")))
        }
        [group @ ("primitive" | "verify" | "guard" | "pathway" | "ws" | "bench" | "perf" | "rsi" | "loop"), verb, ..] => {
            Err(usage(format!("unknown verb: {group} {verb}")))
        }
        [verb, ..] => Err(usage(format!("unknown verb: {verb}"))),
    }
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let words: Vec<&str> = arguments.iter().map(String::as_str).collect();
    let code = match run(&words) {
        Ok((bytes, code)) => match std::io::stdout().write_all(&bytes) {
            Ok(()) => code,
            Err(e) => {
                eprintln!(
                    "{}",
                    ForgeError::Io(format!("write stdout: {e}")).to_value()
                );
                3
            }
        },
        Err(ForgeError::Usage(message)) => {
            eprint!("forge-intel: {message}\n\n{USAGE}");
            2
        }
        Err(refusal) => {
            eprintln!("{}", refusal.to_value());
            refusal.exit_code()
        }
    };
    std::process::exit(code);
}

#[cfg(test)]
mod serve_static_lint_tests {
    use super::*;

    #[test]
    fn dispatch_static_lint_op_python_rust_ts() {
        let table = Table::builtin().expect("builtin table");
        let started = Instant::now();

        let py_req = json!({
            "op": "static_lint",
            "payload": {
                "code": "def f(x):\n    return eval(x)\n",
                "lang": "python"
            }
        })
        .to_string();
        let py_resp = dispatch_rpc_line(&py_req, &table, MM_DEADLINE, started, 0);
        assert_eq!(py_resp["ok"], json!(true));
        assert_eq!(py_resp["op"], json!("static_lint"));
        assert_eq!(py_resp["result"]["clean"], json!(false));
        assert_eq!(
            py_resp["result"]["findings"][0]["rule_id"],
            json!("unsafe_api.eval")
        );
        assert!(axon_canonical::canonical_bytes(&py_resp).is_ok());

        let rs_req = json!({
            "op": "static_lint",
            "payload": {
                "code": "fn f(p: *const u8) -> u8 { unsafe { *p } }\n",
                "lang": "rust"
            }
        })
        .to_string();
        let rs_resp = dispatch_rpc_line(&rs_req, &table, MM_DEADLINE, started, 1);
        assert_eq!(rs_resp["ok"], json!(true));
        assert_eq!(rs_resp["result"]["clean"], json!(false));
        assert_eq!(
            rs_resp["result"]["findings"][0]["rule_id"],
            json!("unsafe_api.rust_unsafe_no_safety_comment")
        );

        let ts_req = json!({
            "op": "static_lint",
            "payload": {
                "code": "const ok = (x: number) => x + 1;\n",
                "lang": "ts"
            }
        })
        .to_string();
        let ts_resp = dispatch_rpc_line(&ts_req, &table, MM_DEADLINE, started, 2);
        assert_eq!(ts_resp["ok"], json!(true));
        assert_eq!(ts_resp["result"]["clean"], json!(true));

        let bad_lang = json!({
            "op": "static_lint",
            "payload": {
                "code": "x = 1",
                "lang": "cobol"
            }
        })
        .to_string();
        let bad_resp = dispatch_rpc_line(&bad_lang, &table, MM_DEADLINE, started, 3);
        assert_eq!(bad_resp["ok"], json!(false));
    }
}
