//! The repair corpus (`tests/corpus/`): 50-100 tasks in the format
//! `forge-intel bench run --tasks <dir>` reads, split into `dev/` and
//! `heldout/`, each with a reference fix kept outside every task directory
//! (`references/<task>.ax`).
//!
//! * `every_task_fails_as_given_and_passes_with_its_reference`: the
//!   mechanical validation of the whole corpus. Every task directory loads as
//!   a bench task, matches its digest in `manifest.json`, differs from its
//!   reference only inside the body of its one defective symbol, and its
//!   hidden check (run the way the harness runs it, completion token
//!   included) FAILS on the task and PASSES on the reference. No two tasks
//!   share a fix; the held-out part is at least 30% of the corpus; the split
//!   digests freeze both parts.
//! * `every_task_is_the_recorded_source_task`: each task file is byte for
//!   byte the broken file of the source task its provenance names, and its
//!   reference carries that task's pristine body, checked against the source
//!   set's own digests.
//! * `bench_never_exposes_a_reference`: a bench run over the whole corpus
//!   never copies a reference into a child's tree, never names one in a
//!   child's arguments, and a reference placed inside a task directory is
//!   refused.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::Value;
use sha2::{Digest, Sha256};

use axon_forge_intel::bench::{
    bench, completion_token, hidden_verdict, load_task, load_tasks, BenchConfig, BenchTask,
    ROWS_FILE,
};
use axon_forge_intel::contracts::{Termination, VerificationStatus};
use axon_forge_intel::proc::{
    GroupRunner, ProcEnd, ProcOutcome, ProcRequest, ProcRunner, ScriptedRunner,
};
use axon_forge_intel::strategy::{strategy_profile, StrategyConfiguration};

const SCHEMA: &str = "forge-intel-repair-corpus/1";
const SPLITS: [&str; 2] = ["dev", "heldout"];
const DIFFICULTIES: [&str; 3] = ["easy", "medium", "hard"];
const DEFECT_ORIGINS: [&str; 2] = ["mutation", "handwritten"];
const REFERENCES: &str = "references";

fn corpus() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/corpus")
}

fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// The digest of a task directory: sha256 of the lines `sha256sum` prints for
/// its regular files in byte order of their names,
/// `<sha256 hex>  <name>\n` each (`cd DIR && sha256sum task.ax task.json`).
/// A task directory holds files only.
fn task_digest(dir: &Path) -> String {
    let mut names = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        assert!(
            entry.file_type().unwrap().is_file(),
            "{}: a task directory holds regular files only",
            entry.path().display()
        );
        names.push(entry.file_name().into_string().unwrap());
    }
    names.sort_unstable();
    let mut lines = String::new();
    for name in names {
        let bytes = std::fs::read(dir.join(&name)).unwrap();
        lines.push_str(&format!("{}  {name}\n", sha256_hex(&bytes)));
    }
    format!("sha256:{}", sha256_hex(lines.as_bytes()))
}

/// The digest of a split: sha256 of `<task hex> <reference hex>  <name>\n`
/// for each of its tasks in name order.
fn split_digest(entries: &[&Entry]) -> String {
    let mut sorted: Vec<&&Entry> = entries.iter().collect();
    sorted.sort_by(|a, b| a.name.cmp(&b.name));
    let mut lines = String::new();
    for e in sorted {
        let task = e.task_digest.strip_prefix("sha256:").unwrap();
        let reference = e.reference_digest.strip_prefix("sha256:").unwrap();
        lines.push_str(&format!("{task} {reference}  {}\n", e.name));
    }
    format!("sha256:{}", sha256_hex(lines.as_bytes()))
}

/// One task of `manifest.json`.
#[derive(Debug)]
struct Entry {
    name: String,
    split: String,
    symbol: String,
    difficulty: String,
    defect_origin: String,
    provenance: String,
    source: Value,
    recorded: Value,
    task_digest: String,
    reference_digest: String,
}

impl Entry {
    fn dir(&self) -> PathBuf {
        corpus().join(&self.split).join(&self.name)
    }

    fn reference(&self) -> PathBuf {
        corpus().join(REFERENCES).join(format!("{}.ax", self.name))
    }
}

fn string(v: &Value, key: &str) -> String {
    v[key]
        .as_str()
        .unwrap_or_else(|| panic!("{key}: a string in {v}"))
        .to_string()
}

fn manifest() -> (Value, Vec<Entry>) {
    let m = common::read_json(&corpus().join("manifest.json"));
    assert_eq!(m["schema"], SCHEMA);
    let entries = m["tasks"]
        .as_array()
        .expect("tasks: an array")
        .iter()
        .map(|t| Entry {
            name: string(t, "name"),
            split: string(t, "split"),
            symbol: string(t, "symbol"),
            difficulty: string(t, "difficulty"),
            defect_origin: string(t, "defect_origin"),
            provenance: string(t, "provenance"),
            source: t["source"].clone(),
            recorded: t["recorded"].clone(),
            task_digest: string(t, "task_digest"),
            reference_digest: string(t, "reference_digest"),
        })
        .collect();
    (m, entries)
}

/// `fn <name>(`'s body as the source benchmarks cut it
/// (`crates/axon-cortex/benchmarks/common.py` `fn_span`): from after the
/// first `{` following the declaration to its matching `}` (exclusive),
/// braces counted raw. `None` when the file declares no such function.
fn fn_span(src: &str, name: &str) -> Option<(usize, usize)> {
    let needle = format!("fn {name}(");
    let mut from = 0;
    let start = loop {
        let at = from + src[from..].find(&needle)?;
        let boundary = at == 0
            || !src[..at]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_alphanumeric() || c == '_');
        if boundary {
            break at;
        }
        from = at + 1;
    };
    let open = start + src[start..].find('{')?;
    let mut depth = 0usize;
    for (i, c) in src[open..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some((open + 1, open + i));
                }
            }
            _ => {}
        }
    }
    None
}

/// The return type written in `name`'s signature, `()` when it has none.
fn return_type(src: &str, name: &str) -> String {
    let (open, _) = fn_span(src, name).unwrap();
    let start = src[..open].rfind(&format!("fn {name}(")).unwrap();
    let signature = &src[start..open - 1];
    match signature.rfind("->") {
        Some(arrow) => signature[arrow + 2..].trim().to_string(),
        None => "()".to_string(),
    }
}

/// The names of the `@[test]` functions of `src`.
fn tests_in(src: &str) -> BTreeSet<String> {
    let lines: Vec<&str> = src.lines().collect();
    let mut out = BTreeSet::new();
    for (i, line) in lines.iter().enumerate() {
        if !line.trim_start().starts_with("@[test") {
            continue;
        }
        for next in lines.iter().skip(i + 1).take(3) {
            if let Some(rest) = next.trim_start().strip_prefix("fn ") {
                if let Some(paren) = rest.find('(') {
                    out.insert(rest[..paren].to_string());
                    break;
                }
            }
        }
    }
    out
}

fn normalized(body: &str) -> String {
    body.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The difficulty the manifest's rule gives a task's recorded runs: `hard`
/// when a recorded real-model run did not verify, `medium` when every run
/// verified but one needed a second proposal, `easy` otherwise.
fn difficulty_rule(recorded: &Value) -> &'static str {
    let count = |k: &str| {
        recorded[k]
            .as_u64()
            .unwrap_or_else(|| panic!("recorded.{k}: {recorded}"))
    };
    assert!(count("runs") > 0, "a task has recorded runs: {recorded}");
    if count("unverified") > 0 {
        "hard"
    } else if count("rejected_proposal_runs") > 0 {
        "medium"
    } else {
        "easy"
    }
}

/// The hidden check of `task` run on `file` (a copy of the task file, or of
/// its reference, alone in a scratch directory) the way `bench` runs it.
fn adjudicate(task: &BenchTask, source: &Path) -> (VerificationStatus, Option<String>) {
    let scratch = tempfile::tempdir().unwrap();
    let file = scratch.path().join(&task.file);
    std::fs::copy(source, &file).unwrap();
    let key: [u8; 32] = Sha256::digest(format!("{}:{:?}", task.name, Instant::now())).into();
    let mut stdin: Vec<u8> = key
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>()
        .into_bytes();
    stdin.push(b'\n');
    let request = ProcRequest {
        stdin: Some(stdin),
        ..ProcRequest::new(common::axon_bin(), Duration::from_secs(300))
            .with_args([
                "test".to_string(),
                file.to_string_lossy().into_owned(),
                "--json".into(),
                "--filter".into(),
                task.hidden_check.clone(),
                "--exact".into(),
                "--completion-key-stdin".into(),
            ])
            .in_dir(scratch.path())
    };
    let outcome = GroupRunner::new().run(&request);
    let verdict = hidden_verdict(&outcome, &task.hidden_check, &key);
    if verdict.0 == VerificationStatus::Pass {
        // The token is the one the key gives: the pass is the interpreter's.
        let token = completion_token(&key, &task.hidden_check);
        assert!(
            String::from_utf8_lossy(&outcome.stdout).contains(&token),
            "{}: a pass carries the completion token",
            task.name
        );
    }
    verdict
}

#[test]
fn every_task_fails_as_given_and_passes_with_its_reference() {
    let started = Instant::now();
    let (manifest, entries) = manifest();
    let total = entries.len();
    assert!(
        (50..=100).contains(&total),
        "the corpus holds 50-100 tasks, not {total}"
    );

    // The manifest names exactly the task directories and the references.
    let mut named: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for e in &entries {
        assert!(SPLITS.contains(&e.split.as_str()), "{}: split", e.name);
        assert!(
            named
                .entry(e.split.clone())
                .or_default()
                .insert(e.name.clone()),
            "{}: named twice",
            e.name
        );
    }
    for split in SPLITS {
        let on_disk: BTreeSet<String> = std::fs::read_dir(corpus().join(split))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(
            on_disk,
            named.get(split).cloned().unwrap_or_default(),
            "{split}/: the directories are the manifest's tasks"
        );
    }
    let references: BTreeSet<String> = std::fs::read_dir(corpus().join(REFERENCES))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    let expected: BTreeSet<String> = entries.iter().map(|e| format!("{}.ax", e.name)).collect();
    assert_eq!(
        references, expected,
        "{REFERENCES}/: one reference per task"
    );

    let mut fixes: BTreeMap<String, String> = BTreeMap::new();
    let mut verdicts = 0;
    for e in &entries {
        let task = load_task(&e.dir()).unwrap_or_else(|err| panic!("{}: {err}", e.name));
        assert!(DIFFICULTIES.contains(&e.difficulty.as_str()), "{}", e.name);
        assert!(
            DEFECT_ORIGINS.contains(&e.defect_origin.as_str()),
            "{}",
            e.name
        );
        assert!(!e.provenance.is_empty(), "{}: provenance", e.name);
        assert_eq!(
            e.difficulty,
            difficulty_rule(&e.recorded),
            "{}: the difficulty is the rule's for its recorded runs",
            e.name
        );

        // Frozen: the directory and the reference are the manifest's bytes.
        assert_eq!(
            task_digest(&e.dir()),
            e.task_digest,
            "{}: task digest",
            e.name
        );
        let reference = std::fs::read(e.reference()).unwrap();
        assert_eq!(
            format!("sha256:{}", sha256_hex(&reference)),
            e.reference_digest,
            "{}: reference digest",
            e.name
        );

        // One defective symbol: the task and its reference differ inside the
        // body of `symbol` and nowhere else.
        let broken = common::read_text(&e.dir().join(&task.file));
        let fixed = String::from_utf8(reference).unwrap();
        let tests = tests_in(&broken);
        assert!(
            tests.contains(&task.hidden_check),
            "{}: the hidden check is a test",
            e.name
        );
        assert!(
            !tests.contains(&e.symbol),
            "{}: the defective symbol is not a test",
            e.name
        );
        assert_eq!(
            tests,
            tests_in(&fixed),
            "{}: the reference keeps the tests",
            e.name
        );
        let (ba, bb) = fn_span(&broken, &e.symbol).unwrap();
        let (fa, fb) = fn_span(&fixed, &e.symbol).unwrap();
        assert_eq!(
            broken[..ba],
            fixed[..fa],
            "{}: differs before `{}`",
            e.name,
            e.symbol
        );
        assert_eq!(
            broken[bb..],
            fixed[fb..],
            "{}: differs after `{}`",
            e.name,
            e.symbol
        );
        assert_ne!(
            normalized(&broken[ba..bb]),
            normalized(&fixed[fa..fb]),
            "{}: the defect is more than layout",
            e.name
        );
        assert_eq!(
            task.answer_type,
            return_type(&broken, &e.symbol),
            "{}",
            e.name
        );

        // No two tasks share a fix.
        if let Some(other) = fixes.insert(normalized(&fixed[fa..fb]), e.name.clone()) {
            panic!("{} and {other} share a fix", e.name);
        }

        // The defect fails the hidden check; the reference passes it.
        let (as_given, why) = adjudicate(&task, &e.dir().join(&task.file));
        assert_eq!(
            as_given,
            VerificationStatus::Fail,
            "{}: as given ({why:?})",
            e.name
        );
        let (repaired, why) = adjudicate(&task, &e.reference());
        assert_eq!(
            repaired,
            VerificationStatus::Pass,
            "{}: reference ({why:?})",
            e.name
        );
        verdicts += 2;
    }

    // The split: at least 30% held out, and both parts frozen.
    let part =
        |split: &str| -> Vec<&Entry> { entries.iter().filter(|e| e.split == split).collect() };
    let heldout = part("heldout").len();
    assert!(
        heldout * 10 >= total * 3,
        "held out {heldout} of {total}: under 30%"
    );
    for split in SPLITS {
        let tasks = part(split);
        assert_eq!(
            manifest["splits"][split]["tasks"],
            tasks.len() as u64,
            "{split}"
        );
        assert_eq!(
            manifest["splits"][split]["digest"],
            split_digest(&tasks).as_str(),
            "{split}: the split digest"
        );
    }

    let count = |key: fn(&Entry) -> &str| {
        let mut by: BTreeMap<String, usize> = BTreeMap::new();
        for e in &entries {
            *by.entry(key(e).to_string()).or_default() += 1;
        }
        by
    };
    println!(
        "corpus: {total} tasks ({heldout} held out), {verdicts} hidden-check runs in {:.1} s; \
         by split {:?}; by difficulty {:?}; by source {:?}; by defect origin {:?}",
        started.elapsed().as_secs_f64(),
        count(|e| &e.split),
        count(|e| &e.difficulty),
        count(|e| e.source["set"].as_str().unwrap()),
        count(|e| &e.defect_origin),
    );
}

/// The derived tasks are the source sets' tasks. `ab-dev` and `hard-dev`
/// store sha256 of each task's broken file and of its pristine body of the
/// symbol (`oracle_body`); a `headroom-dev` task's id is `hx-<class>-` and 10
/// hex of sha256(source file, NUL, broken file), and its pristine body is the
/// symbol's body in the program as tracked. The reference is the task file
/// with that body.
#[test]
fn every_task_is_the_recorded_source_task() {
    let (_, entries) = manifest();
    let mut sets: BTreeMap<String, BTreeMap<String, Value>> = BTreeMap::new();
    let mut rows: BTreeMap<PathBuf, String> = BTreeMap::new();
    for e in &entries {
        let set = string(&e.source, "set");
        let id = string(&e.source, "id");
        let file = string(&e.source, "file");
        let task = load_task(&e.dir()).unwrap();
        assert_eq!(task.hidden_check, string(&e.source, "hidden"), "{}", e.name);
        let broken = common::read_text(&e.dir().join(&task.file));
        let fixed = common::read_text(&e.reference());
        let (a, b) = fn_span(&fixed, &e.symbol).unwrap();
        let body = &fixed[a..b];
        match set.as_str() {
            "ab-dev" | "hard-dev" => {
                let corpus = string(&e.source, "corpus");
                let tasks = sets.entry(corpus.clone()).or_insert_with(|| {
                    let doc = common::read_json(&repository().join(&corpus));
                    doc["tasks"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|t| (string(t, "id"), t.clone()))
                        .collect()
                });
                let t = tasks
                    .get(&id)
                    .unwrap_or_else(|| panic!("{}: {id} is not in {corpus}", e.name));
                assert_eq!(string(t, "source_file"), file, "{}", e.name);
                assert_eq!(string(t, "symbol"), e.symbol, "{}", e.name);
                assert_eq!(string(t, "hidden"), task.hidden_check, "{}", e.name);
                let digests = &t["sha256"];
                assert_eq!(
                    digests["broken"],
                    sha256_hex(broken.as_bytes()).as_str(),
                    "{}",
                    e.name
                );
                assert_eq!(
                    digests["oracle_body"],
                    sha256_hex(body.as_bytes()).as_str(),
                    "{}",
                    e.name
                );
            }
            "headroom-dev" => {
                let class = string(&e.source, "class");
                let mut keyed = file.clone().into_bytes();
                keyed.push(0);
                keyed.extend_from_slice(broken.as_bytes());
                assert_eq!(
                    id,
                    format!("hx-{class}-{}", &sha256_hex(&keyed)[..10]),
                    "{}: the id is the broken file's",
                    e.name
                );
                let program = common::read_text(&repository().join(&file));
                let (pa, pb) = fn_span(&program, &e.symbol).unwrap();
                assert_eq!(
                    body,
                    &program[pa..pb],
                    "{}: the body of {file} as tracked",
                    e.name
                );
            }
            other => panic!("{}: unknown source set {other}", e.name),
        }

        // `recorded` is what the listed result files say of the source task.
        let (mut runs, mut unverified, mut rejected) = (0u64, 0u64, 0u64);
        for path in e.recorded["rows"].as_array().unwrap() {
            let path = repository().join(path.as_str().unwrap());
            let text = rows
                .entry(path.clone())
                .or_insert_with(|| common::read_text(&path));
            for line in text.lines().filter(|l| !l.trim().is_empty()) {
                let row: Value = serde_json::from_str(line).unwrap();
                let real = row["variant"] == "real" || row["meta"]["variant"] == "real";
                if row["id"] != id.as_str() || !real {
                    continue;
                }
                runs += 1;
                unverified += u64::from(row["verified_clean"] != true);
                rejected += u64::from(row["proposals"].as_u64().is_some_and(|p| p > 1));
            }
        }
        assert_eq!(e.recorded["runs"], runs, "{}: recorded runs", e.name);
        assert_eq!(e.recorded["unverified"], unverified, "{}", e.name);
        assert_eq!(e.recorded["rejected_proposal_runs"], rejected, "{}", e.name);
    }
}

/// A bench run over every task of both splits, with a scripted runner that
/// inspects each child's tree as the child would see it.
#[test]
fn bench_never_exposes_a_reference() {
    let (_, entries) = manifest();
    let references: Arc<Vec<(String, Vec<u8>)>> = Arc::new(
        entries
            .iter()
            .map(|e| (e.name.clone(), std::fs::read(e.reference()).unwrap()))
            .collect(),
    );
    let mut tasks = Vec::new();
    for split in SPLITS {
        tasks.extend(load_tasks(&corpus().join(split)).unwrap());
    }
    assert_eq!(tasks.len(), entries.len());

    let violations: Arc<Mutex<Vec<String>>> = Arc::default();
    let trees: Arc<Mutex<usize>> = Arc::default();
    let runner = {
        let (references, violations, trees) =
            (references.clone(), violations.clone(), trees.clone());
        ScriptedRunner::new(move |request, _| {
            let mut found = Vec::new();
            if request.args.iter().any(|a| {
                a.contains(REFERENCES) || references.iter().any(|(_, r)| a.as_bytes() == r)
            }) {
                found.push(format!("arguments name a reference: {:?}", request.args));
            }
            let cwd = request.cwd.clone().expect("every child runs in its copy");
            let mut names = BTreeSet::new();
            for entry in std::fs::read_dir(&cwd).unwrap() {
                let entry = entry.unwrap();
                names.insert(entry.file_name().into_string().unwrap());
                let bytes = std::fs::read(entry.path()).unwrap();
                if let Some((name, _)) = references.iter().find(|(_, r)| *r == bytes) {
                    found.push(format!(
                        "{}: holds the reference of {name}",
                        entry.path().display()
                    ));
                }
            }
            let expected: BTreeSet<String> = ["task.ax", "task.json"].map(String::from).into();
            if names != expected {
                found.push(format!("{}: holds {names:?}", cwd.display()));
            }
            *trees.lock().unwrap() += 1;
            violations.lock().unwrap().extend(found);
            if request.args.first().map(String::as_str) == Some("repair") {
                ProcOutcome::ended(ProcEnd::Exited(20))
            } else {
                // The hidden check: a failing row and a summary.
                let name = &request.args[4];
                ProcOutcome::ended(ProcEnd::Exited(3)).with_stdout(format!(
                    "{{\"name\":\"{name}\",\"status\":\"failed\"}}\n{{\"type\":\"summary\",\"total\":1}}\n"
                ))
            }
        })
    };

    let out = tempfile::tempdir().unwrap();
    let config = BenchConfig::new(
        "/scripted/cortex",
        "/scripted/axon",
        "literal:\n    0\n",
        out.path().join("out"),
    );
    let mut configuration =
        StrategyConfiguration::repair(4, 3, vec!["obligation:hidden-check".into()]);
    configuration.termination = vec![Termination::Deadline];
    let profile = strategy_profile("strategy:fixed-walk", &configuration).unwrap();
    let run = bench(&runner, &profile, &tasks, &config).unwrap();
    assert_eq!(run.rows.len(), 2 * tasks.len());
    // Two children (the repair and the hidden check) per task and arm.
    assert_eq!(*trees.lock().unwrap(), 4 * tasks.len());
    assert_eq!(*violations.lock().unwrap(), Vec::<String>::new());

    // Nothing the run left in its output directory is a reference.
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(&path, out);
            } else {
                out.push(path);
            }
        }
    }
    let mut files = Vec::new();
    walk(&config.out_dir, &mut files);
    assert_eq!(
        files.len(),
        2 * 2 * tasks.len() + 1,
        "task.ax and task.json per copy, and the rows file"
    );
    assert!(files.contains(&config.out_dir.join(ROWS_FILE)));
    for file in files {
        let bytes = std::fs::read(&file).unwrap();
        assert!(
            !references.iter().any(|(_, r)| *r == bytes),
            "{}: a reference reached the output directory",
            file.display()
        );
    }

    // A reference inside a task directory is a second `.ax` file: refused.
    let e = &entries[0];
    let scratch = tempfile::tempdir().unwrap();
    let dir = scratch.path().join(&e.name);
    std::fs::create_dir(&dir).unwrap();
    for name in ["task.ax", "task.json"] {
        std::fs::copy(e.dir().join(name), dir.join(name)).unwrap();
    }
    load_task(&dir).unwrap();
    std::fs::copy(e.reference(), dir.join("reference.ax")).unwrap();
    let refused = load_task(&dir).unwrap_err().to_string();
    assert!(refused.contains("reference.ax"), "{refused}");
}
