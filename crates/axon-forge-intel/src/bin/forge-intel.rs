//! `forge-intel`: the command line of the Forge Intelligence profile (FI-11).
//!
//! JSON in, JSON out. A verb reads its documents from the files named on the
//! command line, as strict canonical-profile JSON, makes one library call and
//! prints the result as one canonical JSON document and a newline.
//!
//! * exit 0: the library call returned. What it returned is data: a
//!   MicroMachine run that ended `UNSUPPORTED`, a guard report with a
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

use std::io::Write;
use std::path::Path;
use std::time::{Duration, UNIX_EPOCH};

use serde_json::{json, Value};

use axon_forge_intel::bench::{assemble, bench, load_tasks, BenchConfig};
use axon_forge_intel::contracts::{
    document_ref, validate_and_check, Contract, ContractKind, IntelligenceStrategyProfile,
};
use axon_forge_intel::error::{ForgeError, Result};
use axon_forge_intel::guard::GuardRequest;
use axon_forge_intel::micromachine::{Context, Table, TypedValue};
use axon_forge_intel::pathway::{self, PathwaySource, RewriteRequest};
use axon_forge_intel::perf::report::{report, MeasurementSet};
use axon_forge_intel::proc::{CancelToken, GroupRunner};
use axon_forge_intel::verify::{reduce, EventBatch};
use axon_forge_intel::ws::{CoreEvidence, CoreRequest};

const USAGE: &str = "\
usage: forge-intel <verb> [arguments]

  validate <kind> <file>
  ref <file>
  mm run <id@revision> <input-file> [--implementation <id>] [--deadline-ms <n>]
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

JSON in, JSON out. Exit 0 on success, 2 on usage, 3 on refusal, 4 when
`bench run --stop-before` stopped an incomplete run (resume it with --resume).
";

/// How long `mm run` lets a MicroMachine run unless `--deadline-ms` says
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

fn mm_run(rest: &[&str]) -> Result<Value> {
    let a = Arguments::split("mm run", rest, 2, &[], &["implementation", "deadline-ms"])?;
    let limit = a.milliseconds("deadline-ms")?.unwrap_or(MM_DEADLINE);
    let table = Table::builtin()?;
    let machine = table.lookup(a.positional[0])?;
    let input = TypedValue::from_json(&read_value(a.positional[1])?)?;
    let mut context = Context::within(limit);
    context.implementation_id = a.flag("implementation").map(str::to_string);
    Ok(machine
        .execute(&input, &context, &CancelToken::new())
        .to_value())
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

/// Every verb but `bench run`, which has an exit code of its own.
fn verb(words: &[&str]) -> Result<Value> {
    match words {
        ["validate", rest @ ..] => validate(rest),
        ["ref", rest @ ..] => reference(rest),
        ["mm", "run", rest @ ..] => mm_run(rest),
        ["verify", "reduce", rest @ ..] => verify_reduce(rest),
        ["guard", "check", rest @ ..] => guard_check(rest),
        ["pathway", "compile", rest @ ..] => pathway_compile(rest),
        ["pathway", "rewrite", rest @ ..] => pathway_rewrite(rest),
        ["ws", "compile-core", rest @ ..] => ws_compile_core(rest),
        ["bench", "assemble", rest @ ..] => bench_assemble(rest),
        ["perf", "report", rest @ ..] => perf_report(rest),
        [] => Err(usage("no verb")),
        [group @ ("mm" | "verify" | "guard" | "pathway" | "ws" | "bench" | "perf")] => {
            Err(usage(format!("{group}: no verb")))
        }
        [group @ ("mm" | "verify" | "guard" | "pathway" | "ws" | "bench" | "perf"), verb, ..] => {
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
