//! IG4 - the check->repair loop: the only way a generated program reaches
//! approval.
//!
//! Round 0 asks the [`Generator`] for a program from the language card, the
//! intent and its visible examples. Every candidate then goes through
//! [`evaluate_candidate`]:
//!
//! 1. fences stripped, the text written to a private scratch directory;
//! 2. `axon check --json`: an `error` diagnostic (or a non-zero exit) rejects
//!    the candidate and its `axon-diag/1` lines become the feedback (capped at
//!    [`FEEDBACK_CAP_BYTES`]); warnings never reject;
//! 3. the full pipeline gates ([`pipeline::resolve_draft`]: confidence, the
//!    least-privilege grant, the admissibility proof); a refusal is fed back;
//! 4. every visible example run in the axon-os sandbox with the CEILING's
//!    allowlists ([`AxonCoreRuntime::run_sandboxed_capture`]): only the run's
//!    input fixtures are staged next to the program (never an expected
//!    output), and each mismatch is fed back as a diff.
//!
//! A candidate is accepted only when 2-4 are all clean; at most
//! [`MAX_REPAIR_ROUNDS`] repair rounds follow round 0. A capability refusal
//! (the gates refusing an axis the ceiling forbids, or the sandbox refusing a
//! path or host during an example) is fed back once; the second ends the loop
//! (Q4). The loop never edits a candidate and never returns one that did not
//! pass every step: on exhaustion there is no program, only the transcript
//! ([`TRANSCRIPT_SCHEMA`]).
//!
//! Arm (b) of the benchmark is round 0 of this loop: `transcript.rounds[0]`
//! carries the first candidate and its full evaluation, so no second
//! generation call exists.

use crate::generator::Generator;
use crate::intent::{self, Example, Intent};
use crate::pipeline::{self, Resolved};
use crate::refusal::Refusal;
use crate::synth::{meta_from_source, strip_fences, ProgramDraft};
use axon_os::grant::{Budget, ExecPolicy, Grant};
use axon_os::runtime::{AxonCoreRuntime, ProgramSource, SandboxOutcome};
use axon_os::verdict::Verdict;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

/// The transcript's schema tag.
pub const TRANSCRIPT_SCHEMA: &str = "axon-intent-gen/1";
/// What `compile --transcript` writes for a lifted (author-written) program:
/// `{"schema": LIFT_REPORT_SCHEMA, "report": CandidateReport}`.
pub const LIFT_REPORT_SCHEMA: &str = "axon-intent-lift/1";
/// Repair rounds after round 0 (so at most 1 + 3 generation calls).
pub const MAX_REPAIR_ROUNDS: u32 = 3;
/// The per-task generation token budget when the intent's `## Budget` names
/// no `tokens` (Q4): round 0 + 3 repairs at about 16 k tokens per call
/// (card + intent + candidate + feedback) fit with room for longer answers.
pub const DEFAULT_TOKEN_BUDGET: u64 = 100_000;
/// The most diagnostic (or example-diff) text fed back per round (PREREG-gencontext).
pub const FEEDBACK_CAP_BYTES: usize = 2048;
/// Deadline of one `axon check`.
pub const CHECK_TIMEOUT: Duration = Duration::from_secs(60);
/// Wall deadline of one example run in the sandbox.
pub const EXAMPLE_TIMEOUT: Duration = Duration::from_secs(20);
/// The file name a candidate is staged under.
pub const CANDIDATE_FILE: &str = "main.ax";

/// What the loop needs besides the intent and the generator.
#[derive(Debug, Clone)]
pub struct LoopConfig {
    /// The `axon` binary that checks and runs candidates (absolute).
    pub axon_bin: PathBuf,
    /// The language card (`axon card`), verbatim; its sha256 is recorded.
    pub card: String,
    /// Repair rounds after round 0; values above [`MAX_REPAIR_ROUNDS`] are
    /// clamped to it.
    pub max_repair_rounds: u32,
    pub check_timeout: Duration,
    pub example_timeout: Duration,
    /// `--card-sections auto` (generation-levers LV-3): the `### ` headings
    /// under `## 3.` round 0's card keeps ([`auto_sections`]); the safety net
    /// ([`net_sections`]) adds to it for later rounds. `None` = the full card.
    pub card_keep: Option<Vec<String>>,
    /// `--reference-program` (xlang-route XL-3, an experiment): a working
    /// program in another language, shown in every round's prompt.
    pub reference: Option<Reference>,
}

/// `--reference-program`'s cap in bytes (xlang-route XL-3).
pub const MAX_REFERENCE_BYTES: usize = 32_768;

/// A working program in another language for the task (xlang-route XL-3):
/// the prompt shows it; the transcript records only its [`ReferenceRecord`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reference {
    /// The fence language, `[a-z0-9+-]{1,16}`.
    pub lang: String,
    pub source: String,
}

/// What the transcript keeps of a [`Reference`]: never the source itself.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ReferenceRecord {
    pub lang: String,
    pub sha256: String,
    pub bytes: usize,
}

impl Reference {
    pub fn record(&self) -> ReferenceRecord {
        ReferenceRecord {
            lang: self.lang.clone(),
            sha256: sha256_hex(self.source.as_bytes()),
            bytes: self.source.len(),
        }
    }
}

impl LoopConfig {
    pub fn new(axon_bin: PathBuf, card: String) -> Self {
        LoopConfig {
            axon_bin,
            card,
            max_repair_rounds: MAX_REPAIR_ROUNDS,
            check_timeout: CHECK_TIMEOUT,
            example_timeout: EXAMPLE_TIMEOUT,
            card_keep: None,
            reference: None,
        }
    }
}

// -- the card sliced per task (generation-levers LV-3) ---------------------------

/// `--card-sections`: the card as `axon card` printed it, or sliced per task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CardSections {
    #[default]
    Full,
    Auto,
}

impl CardSections {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "full" => Some(CardSections::Full),
            "auto" => Some(CardSections::Auto),
            _ => None,
        }
    }
}

/// The version of [`slice_rule`]. The rules change only to fix a bug, never
/// after looking at frozen-set outcomes (generation-levers LV-3).
pub const SLICE_RULES: u32 = 1;

/// The card's builtins heading: its `### ` sections are what `auto` slices.
const BUILTINS_HEADING: &str = "## 3. ";

/// The line that replaces the omitted sections, before their names.
pub const INDEX_LINE: &str = "Other builtin sections (not shown): ";

/// One `### ` section under the card's `## 3.`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CardSection<'a> {
    /// The heading text after `### `.
    pub heading: &'a str,
    /// Its bytes, from its `### ` line up to the next heading or the card's end.
    pub text: &'a str,
    /// The builtins it lists (its `` - `name(`` lines).
    pub builtins: Vec<&'a str>,
}

/// The card split around its `### ` sections under `## 3.`: (everything
/// before the first one, the sections in card order, any `## ` part after
/// them). A card without such sections is all head.
pub fn split_card(card: &str) -> (&str, Vec<CardSection<'_>>, &str) {
    let mut in_builtins = false;
    let mut first: Option<usize> = None;
    let mut tail = card.len();
    let mut starts: Vec<usize> = Vec::new();
    let mut at = 0;
    for line in card.split_inclusive('\n') {
        if line.starts_with(BUILTINS_HEADING) {
            in_builtins = true;
        } else if in_builtins && line.starts_with("### ") {
            first.get_or_insert(at);
            starts.push(at);
        } else if in_builtins && line.starts_with("## ") {
            if first.is_some() {
                tail = at;
                break;
            }
            in_builtins = false;
        }
        at += line.len();
    }
    let Some(first) = first else {
        return (card, Vec::new(), "");
    };
    let mut sections = Vec::new();
    for (i, &s) in starts.iter().enumerate() {
        let end = starts.get(i + 1).copied().unwrap_or(tail);
        let text = &card[s..end];
        let heading = text.lines().next().unwrap_or("")["### ".len()..].trim_end();
        let builtins = text
            .lines()
            .filter_map(|l| l.strip_prefix("- `"))
            .filter_map(|l| l.split_once('(').map(|(name, _)| name))
            .filter(|n| !n.is_empty() && n.chars().all(|c| c.is_alphanumeric() || c == '_'))
            .collect();
        sections.push(CardSection {
            heading,
            text,
            builtins,
        });
    }
    (&card[..first], sections, &card[tail..])
}

/// Does `text` (lower-cased ASCII) say `word` starting at a word start? `_`
/// counts as a word boundary, so `from_json` and `json_get_str` say `json`.
fn says(text: &str, word: &str) -> bool {
    text.match_indices(word).any(|(i, _)| {
        text[..i]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_alphanumeric())
    })
}

/// `SLICE_RULES = 1`: does a task whose intent file is `text` (lower-cased)
/// with `net` hosts allowed need card section `heading`? `None`: the rules
/// know no such heading (a new card section needs its rule first).
pub fn slice_rule(heading: &str, text: &str, net: bool) -> Option<bool> {
    let any = |words: &[&str]| words.iter().any(|w| says(text, w));
    Some(match heading {
        "file" | "string" | "collection" | "conversion" | "math" | "console, time and process" => {
            true
        }
        "json" => any(&["json"]),
        "testing" => text.contains("@[test]") || any(&["unit test"]),
        "network, database and AI" => {
            net || any(&["http", "https", "url", "database", "sql", "llm"])
        }
        "goals" => {
            text.contains("@[goal]")
                || any(&["optimise", "optimize", "maximise", "maximize", "minimise", "minimize"])
        }
        "uncertainty, probability and time-validity (`E`, `Var`, `P`: refinement predicates only)" => {
            any(&["probability", "uncertain"])
        }
        "concurrency, capabilities, supervision and storage" => any(&[
            "concurrent",
            "parallel",
            "thread",
            "spawn",
            "channel",
            "supervise",
        ]),
        "systems and bare metal" => any(&["mmio", "interrupt", "bare metal"]),
        _ => return None,
    })
}

/// `--card-sections auto`: the card's `### ` headings under `## 3.` that
/// round 0 keeps for this intent, deterministic from the intent file's text
/// and its `## Allowed` `net` list only. A heading without a rule is kept.
pub fn auto_sections(card: &str, intent_text: &str, intent: &Intent) -> Vec<String> {
    let text = intent_text.to_ascii_lowercase();
    let net = !intent.cap_ceiling.net.is_empty();
    split_card(card)
        .1
        .iter()
        .filter(|s| slice_rule(s.heading, &text, net).unwrap_or(true))
        .map(|s| s.heading.to_string())
        .collect()
}

/// The card a round sends and the headings it keeps: `keep: None` keeps every
/// section (the card byte for byte); otherwise the kept sections in card
/// order and one [`INDEX_LINE`] naming the omitted ones.
pub fn round_card(card: &str, keep: Option<&[String]>) -> (String, Vec<String>) {
    let (head, sections, tail) = split_card(card);
    let mut out = String::from(head);
    let mut kept = Vec::new();
    let mut omitted = Vec::new();
    for s in &sections {
        if keep.is_none_or(|k| k.iter().any(|h| h == s.heading)) {
            out.push_str(s.text);
            kept.push(s.heading.to_string());
        } else {
            omitted.push(s.heading);
        }
    }
    if !omitted.is_empty() {
        if !out.ends_with('\n') {
            out.push('\n');
        }
        if !out.ends_with("\n\n") {
            out.push('\n');
        }
        out.push_str(&format!("{INDEX_LINE}{}.\n", omitted.join("; ")));
        if !tail.is_empty() {
            out.push('\n');
        }
    }
    out.push_str(tail);
    (out, kept)
}

/// The safety net: the omitted sections (not in `kept`) a rejected round's
/// check points at - an E0001 whose name or `did you mean` suggestion is one
/// of their builtins, or an error on a source line that calls one. The
/// `axon-diag/1` lines carry the code, message, help and line.
pub fn net_sections(card: &str, kept: &[String], report: &CandidateReport) -> Vec<String> {
    let lines: Vec<&str> = report.source.lines().collect();
    let mut called: Vec<&str> = Vec::new();
    let mut quoted: Vec<String> = Vec::new();
    for d in &report.diagnostics {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(d) else {
            continue;
        };
        let field = |k: &str| v.get(k).and_then(|x| x.as_str()).unwrap_or("");
        if field("code") == "E0001" {
            for text in [field("message"), field("help")] {
                quoted.extend(text.split('`').skip(1).step_by(2).map(str::to_string));
            }
        }
        let line = v.get("line").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
        if let Some(l) = line.checked_sub(1).and_then(|i| lines.get(i)) {
            called.extend(called_names(l));
        }
    }
    split_card(card)
        .1
        .iter()
        .filter(|s| !kept.iter().any(|k| k == s.heading))
        .filter(|s| {
            s.builtins
                .iter()
                .any(|b| called.contains(b) || quoted.iter().any(|q| q == b))
        })
        .map(|s| s.heading.to_string())
        .collect()
}

/// The identifiers `line` calls: each one followed by `(` (spaces allowed).
fn called_names(line: &str) -> Vec<&str> {
    let ident = |c: char| c.is_alphanumeric() || c == '_';
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (i, c) in line
        .char_indices()
        .chain(std::iter::once((line.len(), ' ')))
    {
        if ident(c) {
            start.get_or_insert(i);
            continue;
        }
        if let Some(s) = start.take() {
            if line[i..].trim_start().starts_with('(') {
                out.push(&line[s..i]);
            }
        }
    }
    out
}

/// A capability refusal (Q4): fed back once, the second ends the loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum RefusalClass {
    /// The gates refused: the program needs an axis the ceiling forbids.
    StaticAxis,
    /// The sandbox refused a path or host while an example ran.
    RuntimeScope,
}

/// Where a candidate stopped (or `Accepted`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Stage {
    /// `axon check` reported an error.
    Check,
    /// The pipeline gates refused it.
    Gates,
    /// An example run did not match.
    Examples,
    /// Every step was clean.
    Accepted,
    /// The checker or the sandbox could not run (not a property of the program).
    Infrastructure,
}

/// One example run's result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ExampleResult {
    pub example: String,
    /// 1-based run number within the example.
    pub run: usize,
    pub passed: bool,
    /// How the run ended (`exit 0`, `faulted: ...`, `timed out after N ms`).
    pub ended: String,
    /// Mismatches against the expectation (empty when `passed`).
    pub diffs: Vec<String>,
    /// The last lines of stderr.
    pub stderr_tail: String,
}

/// The evaluation of one candidate (steps 1-4).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CandidateReport {
    pub stage: Stage,
    /// The program after fence stripping, exactly as checked and run.
    pub source: String,
    pub fences_stripped: bool,
    /// `axon check` passed (exit 0, no error diagnostic).
    pub check_ok: bool,
    /// The `axon-diag/1` error lines `axon check` printed.
    pub diagnostics: Vec<String>,
    /// How many warnings `axon check` printed (never a rejection).
    pub warnings: usize,
    /// The gates' refusal, legible.
    pub gate_refusal: Option<String>,
    /// The gates' refusal itself (its exit code), for a caller that refuses
    /// with it (the lifted path); the transcript carries `gate_refusal`.
    #[serde(skip)]
    pub gate_error: Option<Refusal>,
    pub examples: Vec<ExampleResult>,
    pub refusal_class: Option<RefusalClass>,
    /// What the next round's prompt tells the generator (None when accepted).
    pub feedback: Option<String>,
    /// Infrastructure failure detail (stage `Infrastructure`).
    pub infrastructure: Option<String>,
}

impl CandidateReport {
    /// The refusal a caller returns for a report that was not accepted: the
    /// gates' own refusal when they refused, else exit 5 with the reason.
    pub fn refusal(&self) -> Refusal {
        if let Some(r) = &self.gate_error {
            return r.clone();
        }
        let detail = self
            .infrastructure
            .as_deref()
            .or(self.feedback.as_deref())
            .unwrap_or("not accepted");
        Refusal::LowConfidence {
            reason: detail.lines().take(6).collect::<Vec<_>>().join(" | "),
            score: 0,
        }
    }
}

/// One round of the loop in the transcript.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RoundRecord {
    /// 0 = the first candidate (arm b).
    pub round: u32,
    pub prompt_sha256: String,
    /// The card's `### ` sections under `## 3.` this round's prompt kept
    /// (every one under `--card-sections full`), in card order.
    pub card_sections: Vec<String>,
    /// sha256 of the card text this round actually sent.
    pub card_sha256: String,
    /// The generator's answer, verbatim.
    pub candidate: Option<String>,
    pub tokens: Option<u64>,
    pub generator_failure: Option<String>,
    pub wall_ms: u64,
    pub report: Option<CandidateReport>,
}

/// How the loop ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum LoopOutcome {
    Accepted,
    /// Every round was used without a clean candidate.
    Exhausted,
    /// A second capability refusal ended the loop (Q4).
    RefusedTwice,
    /// The generator produced no candidate (timeout, error).
    GeneratorFailed,
    /// The checker or the sandbox could not run.
    InfrastructureFailed,
    /// Before a repair round, the tokens the generator reported so far had
    /// passed the intent's `## Budget` `tokens` (Q4: a repair round counts
    /// against the per-task token budget).
    TokenBudgetExhausted,
}

/// The `axon-intent-gen/1` transcript: everything the loop saw and decided.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Transcript {
    pub schema: &'static str,
    pub generator: String,
    pub card_sha256: String,
    pub intent_goal: String,
    pub max_repair_rounds: u32,
    pub rounds: Vec<RoundRecord>,
    pub refusal_classes: Vec<RefusalClass>,
    pub outcome: LoopOutcome,
    pub wall_ms: u64,
    /// Sum of reported tokens; `None` unless every call reported them.
    pub tokens: Option<u64>,
    /// The sum of the tokens the calls DID report (a lower bound when some
    /// call reported none): what the token budget is enforced on.
    pub tokens_reported: u64,
    /// The intent's `## Budget` `tokens` (else [`DEFAULT_TOKEN_BUDGET`]): no
    /// repair round starts once `tokens_reported` is past it.
    pub token_budget: u64,
    /// `--reference-program` (xlang-route XL-3): its language, sha256 and
    /// size; absent without one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference: Option<ReferenceRecord>,
}

impl Transcript {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("the transcript serialises")
    }
}

/// The loop's result: the gated, accepted program (ready for approval), or a
/// refusal - and always the transcript.
pub struct LoopResult {
    pub resolved: Result<Resolved, Refusal>,
    pub transcript: Transcript,
}

/// Run the check->repair loop (IG4).
pub fn run(intent: &Intent, generator: &dyn Generator, cfg: &LoopConfig) -> LoopResult {
    let start = Instant::now();
    let repairs = cfg.max_repair_rounds.min(MAX_REPAIR_ROUNDS);
    let mut rounds: Vec<RoundRecord> = Vec::new();
    let mut classes: Vec<RefusalClass> = Vec::new();
    let mut tokens: Option<u64> = Some(0);
    let mut tokens_reported: u64 = 0;
    let token_budget = match u64::try_from(intent.budget.tokens) {
        Ok(n) if n > 0 => n,
        _ => DEFAULT_TOKEN_BUDGET,
    };
    let mut previous: Option<(String, String)> = None; // (source, feedback)
    let mut outcome = LoopOutcome::Exhausted;
    let mut accepted: Option<Resolved> = None;
    let mut keep = cfg.card_keep.clone();

    for round in 0..=repairs {
        let (card, card_sections) = round_card(&cfg.card, keep.as_deref());
        let prompt = match &previous {
            None => round0_prompt(intent, &card, cfg.reference.as_ref()),
            Some((src, fb)) => repair_prompt(intent, &card, cfg.reference.as_ref(), src, fb),
        };
        let t = Instant::now();
        let mut rec = RoundRecord {
            round,
            prompt_sha256: sha256_hex(prompt.as_bytes()),
            card_sha256: sha256_hex(card.as_bytes()),
            card_sections,
            candidate: None,
            tokens: None,
            generator_failure: None,
            wall_ms: 0,
            report: None,
        };
        let gen = generator.generate(&prompt);
        let generation = match gen {
            Ok(g) => g,
            Err(f) => {
                rec.generator_failure = Some(f.to_string());
                rec.wall_ms = ms(t.elapsed());
                rounds.push(rec);
                tokens = None;
                outcome = LoopOutcome::GeneratorFailed;
                break;
            }
        };
        tokens = match (tokens, generation.tokens) {
            (Some(a), Some(b)) => Some(a + b),
            _ => None,
        };
        tokens_reported = tokens_reported.saturating_add(generation.tokens.unwrap_or(0));
        rec.tokens = generation.tokens;
        let (report, resolved) = evaluate_candidate(intent, &generation.text, cfg);
        rec.candidate = Some(generation.text);
        rec.wall_ms = ms(t.elapsed());
        let stage = report.stage;
        if let Some(c) = report.refusal_class {
            classes.push(c);
        }
        if let Some(k) = keep.as_mut() {
            // The safety net: a section this round's check points at is kept
            // for every remaining round.
            k.extend(net_sections(&cfg.card, k, &report));
        }
        let feedback = report.feedback.clone();
        let source = report.source.clone();
        rec.report = Some(report);
        rounds.push(rec);
        match stage {
            Stage::Accepted => {
                outcome = LoopOutcome::Accepted;
                accepted = resolved;
                break;
            }
            Stage::Infrastructure => {
                outcome = LoopOutcome::InfrastructureFailed;
                break;
            }
            _ => {}
        }
        if classes.len() >= 2 {
            outcome = LoopOutcome::RefusedTwice;
            break;
        }
        previous = Some((source, feedback.unwrap_or_default()));
        // Q4: the next round is a repair, and it is paid from the per-task
        // token budget. Reported tokens already past it end the loop here; a
        // generator that reports none cannot be held to it (`tokens_reported`
        // stays a lower bound and the transcript shows `tokens: null`).
        if round < repairs && tokens_reported > token_budget {
            outcome = LoopOutcome::TokenBudgetExhausted;
            break;
        }
    }

    let transcript = Transcript {
        schema: TRANSCRIPT_SCHEMA,
        generator: generator.id(),
        card_sha256: sha256_hex(cfg.card.as_bytes()),
        intent_goal: intent.goal.clone(),
        max_repair_rounds: repairs,
        rounds,
        refusal_classes: classes,
        outcome,
        wall_ms: ms(start.elapsed()),
        tokens,
        tokens_reported,
        token_budget,
        reference: cfg.reference.as_ref().map(Reference::record),
    };
    let resolved = match accepted {
        Some(mut r) if outcome == LoopOutcome::Accepted => {
            r.request.legible.push_str(&generation_note(&transcript));
            Ok(r)
        }
        _ => Err(Refusal::LowConfidence {
            reason: refusal_reason(&transcript),
            score: 0,
        }),
    };
    LoopResult {
        resolved,
        transcript,
    }
}

fn refusal_reason(t: &Transcript) -> String {
    let n = t.rounds.len();
    let last = t.rounds.last();
    let detail = last
        .and_then(|r| {
            r.generator_failure.clone().or_else(|| {
                r.report
                    .as_ref()
                    .and_then(|p| p.infrastructure.clone().or_else(|| p.feedback.clone()))
            })
        })
        .unwrap_or_default();
    let first_line = detail.lines().next().unwrap_or("").to_string();
    let what = match t.outcome {
        LoopOutcome::Accepted => "accepted",
        LoopOutcome::Exhausted => "no candidate passed check, gates and examples",
        LoopOutcome::RefusedTwice => "a second capability refusal ended generation",
        LoopOutcome::GeneratorFailed => "the generator produced no candidate",
        LoopOutcome::InfrastructureFailed => "the checker or the sandbox could not run",
        LoopOutcome::TokenBudgetExhausted => {
            return format!(
                "generation refused after {n} round(s): the generator reported {} tokens, \
                 past the intent's token budget of {}, before a repair round; last: {first_line}",
                t.tokens_reported, t.token_budget
            )
        }
    };
    format!("generation refused after {n} round(s): {what}; last: {first_line}")
}

/// IG8 / R38 §8: what the approval request adds for a GENERATED program - the
/// rounds, the accepted candidate's example results, and every capability the
/// generator attempted and was refused, so the human approves knowing them.
fn generation_note(t: &Transcript) -> String {
    let last = t.rounds.last().and_then(|r| r.report.as_ref());
    let examples = match last.map(|r| &r.examples[..]) {
        None | Some([]) => "no stated example".to_string(),
        Some(ex) => {
            let passed = ex.iter().filter(|e| e.passed).count();
            let mut names: Vec<&str> = ex.iter().map(|e| e.example.as_str()).collect();
            names.dedup();
            format!(
                "{passed}/{} example run(s) passed ({})",
                ex.len(),
                names.join(", ")
            )
        }
    };
    let refused: Vec<String> = t
        .rounds
        .iter()
        .filter_map(|r| {
            let p = r.report.as_ref()?;
            let class = match p.refusal_class? {
                RefusalClass::StaticAxis => "static-axis",
                RefusalClass::RuntimeScope => "runtime-scope",
            };
            let why = p
                .gate_refusal
                .as_deref()
                .or(p.feedback.as_deref())
                .and_then(|s| s.lines().find(|l| !l.trim().is_empty()))
                .unwrap_or("")
                .trim();
            Some(format!("round {}: {class}: {why}", r.round))
        })
        .collect();
    format!(
        "\n  Generated by {} in {} round(s); {examples}.\n  Refused during generation: {}.",
        t.generator,
        t.rounds.len(),
        if refused.is_empty() {
            "none".to_string()
        } else {
            refused.join("; ")
        }
    )
}

/// Evaluate one generator answer (steps 1-4). Returns the report and, when
/// the candidate is accepted, the gated result ready for approval. Public so
/// the benchmark grades arm (b) and hidden examples through the same code.
pub fn evaluate_candidate(
    intent: &Intent,
    answer: &str,
    cfg: &LoopConfig,
) -> (CandidateReport, Option<Resolved>) {
    evaluate(intent, answer, true, cfg)
}

/// Evaluate the intent's own fenced program (lifted, not generated) through
/// the same steps: `axon check`, the gates and the examples. No model is
/// involved and nothing is fed back; a failure is a refusal.
pub fn evaluate_lifted(
    intent: &Intent,
    source: &str,
    cfg: &LoopConfig,
) -> (CandidateReport, Option<Resolved>) {
    evaluate(intent, source, false, cfg)
}

fn evaluate(
    intent: &Intent,
    answer: &str,
    generated: bool,
    cfg: &LoopConfig,
) -> (CandidateReport, Option<Resolved>) {
    let (source, fences_stripped) = strip_fences(answer);
    let mut rep = CandidateReport {
        stage: Stage::Check,
        source: source.clone(),
        fences_stripped,
        check_ok: false,
        diagnostics: Vec::new(),
        warnings: 0,
        gate_refusal: None,
        gate_error: None,
        examples: Vec::new(),
        refusal_class: None,
        feedback: None,
        infrastructure: None,
    };
    let infra = |mut rep: CandidateReport, why: String| {
        rep.stage = Stage::Infrastructure;
        rep.infrastructure = Some(why);
        (rep, None)
    };

    // 1-2. stage + check.
    let scratch = match Scratch::new("check") {
        Ok(s) => s,
        Err(e) => return infra(rep, format!("cannot create a scratch dir: {e}")),
    };
    let check = match check_source(&cfg.axon_bin, &source, scratch.path(), cfg.check_timeout) {
        Ok(c) => c,
        Err(e) => return infra(rep, e),
    };
    drop(scratch);
    rep.check_ok = check.ok;
    rep.diagnostics = check.errors.clone();
    rep.warnings = check.warnings;
    if !check.ok {
        rep.feedback = Some(format!(
            "`axon check` rejected the program:\n{}",
            cap_lines(&check.errors, FEEDBACK_CAP_BYTES)
        ));
        return (rep, None);
    }

    // 3. the pipeline gates.
    rep.stage = Stage::Gates;
    let draft = ProgramDraft {
        source: source.clone(),
        generated,
        fences_stripped,
        meta: meta_from_source(&source, true, Vec::new()),
    };
    let resolved = match pipeline::resolve_draft(intent, draft, None) {
        Ok(r) => r,
        Err(r) => {
            rep.refusal_class = match r {
                Refusal::GrantExceedsCeiling { .. } | Refusal::NotAdmissible { .. } => {
                    Some(RefusalClass::StaticAxis)
                }
                _ => None,
            };
            rep.gate_refusal = Some(r.legible());
            rep.feedback = Some(format!(
                "The admission gates refused the program (the authority below is imposed from \
                 outside and never widens; change the program, not its authority):\n{}",
                r.legible()
            ));
            rep.gate_error = Some(r);
            return (rep, None);
        }
    };

    // 4. the visible examples, in the sandbox with the ceiling's allowlists.
    rep.stage = Stage::Examples;
    let grant = ceiling_grant(intent);
    let rt = AxonCoreRuntime::with_bin_and_timeout(cfg.axon_bin.clone(), cfg.example_timeout);
    let mut failed = false;
    for ex in &intent.examples {
        match run_example(&rt, ex, &source, &grant, &intent.budget, intent.seed) {
            Ok(results) => {
                for r in &results {
                    if !r.passed {
                        failed = true;
                    }
                }
                if results
                    .iter()
                    .any(|r| r.ended.starts_with(SANDBOX_REFUSAL_PREFIX))
                {
                    rep.refusal_class = Some(RefusalClass::RuntimeScope);
                }
                rep.examples.extend(results);
            }
            Err(e) => return infra(rep, e),
        }
    }
    if failed {
        let mut lines = Vec::new();
        for r in rep.examples.iter().filter(|r| !r.passed) {
            lines.push(format!(
                "example `{}` run {}: {}",
                r.example, r.run, r.ended
            ));
            for d in &r.diffs {
                lines.push(format!("  {d}"));
            }
            if !r.stderr_tail.is_empty() {
                lines.push(format!("  stderr: {}", r.stderr_tail));
            }
        }
        rep.feedback = Some(format!(
            "The program type-checks but did not do what the examples expect:\n{}",
            cap_lines(&lines, FEEDBACK_CAP_BYTES)
        ));
        return (rep, None);
    }
    rep.stage = Stage::Accepted;
    (rep, Some(resolved))
}

/// The result of `axon check --json` on one source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckReport {
    /// Exit 0 and no `error` diagnostic.
    pub ok: bool,
    /// The `axon-diag/1` lines of severity `error` (or the raw output when the
    /// checker failed without one).
    pub errors: Vec<String>,
    pub warnings: usize,
}

/// The language card: `axon card` on stdout, exit 0 (IG2). Bounded like a
/// check; an empty, truncated or failed answer is an error, never a guess.
pub fn load_card(axon_bin: &Path, timeout: Duration) -> Result<String, String> {
    let mut cmd = Command::new(axon_bin);
    cmd.arg("card").env_clear();
    if let Some(p) = std::env::var_os("PATH") {
        cmd.env("PATH", p);
    }
    let run = axon_os::run_bounded_job(&mut cmd, timeout, None, 1 << 20)
        .map_err(|e| format!("cannot run {} card: {e}", axon_bin.display()))?;
    if run.timed_out {
        return Err(format!("`axon card` timed out after {} ms", ms(timeout)));
    }
    if run.code != Some(0) {
        let why = run.stderr.lines().next().unwrap_or("").trim().to_string();
        return Err(format!("`axon card` exited {:?}: {why}", run.code));
    }
    if run.stdout_omitted > 0 || run.stdout.trim().is_empty() {
        return Err("`axon card` printed no card (or more than 1 MiB)".into());
    }
    Ok(run.stdout)
}

/// Write `source` to `dir`/[`CANDIDATE_FILE`] and run `axon check --json` on
/// it. `Err` = the checker could not run (an infrastructure failure).
pub fn check_source(
    axon_bin: &Path,
    source: &str,
    dir: &Path,
    timeout: Duration,
) -> Result<CheckReport, String> {
    let file = dir.join(CANDIDATE_FILE);
    std::fs::write(&file, source).map_err(|e| format!("cannot stage the candidate: {e}"))?;
    let mut cmd = Command::new(axon_bin);
    cmd.arg("check")
        .arg("--json")
        .arg(CANDIDATE_FILE)
        .current_dir(dir)
        .env_clear();
    if let Some(p) = std::env::var_os("PATH") {
        cmd.env("PATH", p);
    }
    let run = axon_os::run_bounded_job(&mut cmd, timeout, None, 1 << 20)
        .map_err(|e| format!("cannot run {} check: {e}", axon_bin.display()))?;
    if run.timed_out {
        return Err(format!("`axon check` timed out after {} ms", ms(timeout)));
    }
    let mut errors = Vec::new();
    let mut warnings = 0;
    for line in run.stderr.lines().chain(run.stdout.lines()) {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(line.trim()) else {
            continue;
        };
        if v.get("schema").and_then(|s| s.as_str()) != Some("axon-diag/1") {
            continue;
        }
        match v.get("severity").and_then(|s| s.as_str()) {
            Some("error") => errors.push(line.trim().to_string()),
            Some("warning") => warnings += 1,
            _ => {}
        }
    }
    let ok = run.code == Some(0) && errors.is_empty();
    if !ok && errors.is_empty() {
        // Rejected without a structured diagnostic: feed back what it printed.
        let raw: Vec<String> = run
            .stderr
            .lines()
            .chain(run.stdout.lines())
            .filter(|l| !l.trim().is_empty())
            .map(str::to_string)
            .collect();
        errors = if raw.is_empty() {
            vec![format!(
                "`axon check` exited {:?} with no diagnostic",
                run.code
            )]
        } else {
            raw
        };
    }
    Ok(CheckReport {
        ok,
        errors,
        warnings,
    })
}

/// The grant examples run under: the ceiling's allowlists (Q5), so the loop
/// accepts only what the runtime will allow under the intent's authority.
pub fn ceiling_grant(intent: &Intent) -> Grant {
    let c = &intent.cap_ceiling;
    Grant {
        fs_read: c.fs_read.clone(),
        fs_write: c.fs_write.clone(),
        net: c.net.clone(),
        exec: c.exec,
        max_label: c.max_label,
        budget: intent.budget,
        reproducible: false,
    }
}

const SANDBOX_REFUSAL_PREFIX: &str = "refused by the sandbox";

/// Run one example: a fresh private directory holding the program and, before
/// each run, that run's input fixtures; runs share the directory (stateful
/// examples). Expected outputs are never written there. `Err` = the sandbox
/// could not start a run.
fn run_example(
    rt: &AxonCoreRuntime,
    ex: &Example,
    source: &str,
    grant: &Grant,
    budget: &Budget,
    seed: u64,
) -> Result<Vec<ExampleResult>, String> {
    let dir = Scratch::new("example").map_err(|e| format!("cannot create a scratch dir: {e}"))?;
    let program = dir.path().join(CANDIDATE_FILE);
    std::fs::write(&program, source).map_err(|e| format!("cannot stage the program: {e}"))?;
    // The directories the ceiling lets the program write into exist, empty, as
    // they would where the job runs (`write_file` does not create parents).
    for prefix in &grant.fs_write {
        if !prefix.ends_with('/') {
            continue;
        }
        if let Some(rel) = intent::normalized_example_path(prefix) {
            if !rel.is_empty() {
                std::fs::create_dir_all(dir.path().join(rel))
                    .map_err(|e| format!("cannot create {prefix}: {e}"))?;
            }
        }
    }
    let mut results = Vec::new();
    for (i, run) in ex.runs.iter().enumerate() {
        for f in &run.inputs {
            let rel = intent::normalized_example_path(&f.path)
                .ok_or_else(|| format!("fixture path `{}` is not relative", f.path))?;
            let p = dir.path().join(rel);
            if let Some(parent) = p.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("cannot stage {}: {e}", f.path))?;
            }
            std::fs::write(&p, &f.contents).map_err(|e| format!("cannot stage {}: {e}", f.path))?;
        }
        let cap = rt.run_sandboxed_capture(
            &ProgramSource {
                path: &program,
                text: source,
            },
            grant,
            budget,
            seed,
        );
        let mut diffs = Vec::new();
        let ended = match &cap.outcome {
            SandboxOutcome::NotRun { reason } => {
                return Err(format!("the sandbox could not start the run: {reason}"))
            }
            SandboxOutcome::CompileFailed { diagnostic } => {
                diffs.push(format!(
                    "expected exit {}, the program did not compile",
                    run.exit_code
                ));
                format!("did not compile: {diagnostic}")
            }
            SandboxOutcome::Exited { code } => {
                if *code != run.exit_code {
                    diffs.push(format!("exit: expected {}, got {code}", run.exit_code));
                }
                format!("exit {code}")
            }
            SandboxOutcome::Faulted { verdict, code } => {
                diffs.push(format!(
                    "expected exit {}, the run stopped before `main` returned",
                    run.exit_code
                ));
                match verdict {
                    Verdict::Denied { axis, reason } if axis == "sandbox" => {
                        format!("{SANDBOX_REFUSAL_PREFIX}: {reason}")
                    }
                    v => format!("faulted (status {code:?}): {}", v.legible()),
                }
            }
            SandboxOutcome::TimedOut { after_ms } => {
                diffs.push(format!(
                    "expected exit {}, the run was killed",
                    run.exit_code
                ));
                format!("timed out after {after_ms} ms")
            }
        };
        for f in &run.outputs {
            let got = intent::normalized_example_path(&f.path)
                .map(|rel| dir.path().join(rel))
                .and_then(|p| std::fs::read(p).ok());
            match got {
                None => diffs.push(format!(
                    "output {}: expected {}, the file does not exist",
                    f.path,
                    quote(&f.contents)
                )),
                Some(bytes) if bytes != f.contents.as_bytes() => diffs.push(format!(
                    "output {}: expected {}, got {}",
                    f.path,
                    quote(&f.contents),
                    quote(&String::from_utf8_lossy(&bytes))
                )),
                Some(_) => {}
            }
        }
        if let Some(want) = &run.stdout {
            if &cap.stdout != want || cap.stdout_omitted > 0 {
                diffs.push(format!(
                    "stdout: expected {}, got {}",
                    quote(want),
                    quote(&cap.stdout)
                ));
            }
        }
        let stderr_tail = tail_lines(&cap.stderr, 5);
        let passed = diffs.is_empty();
        results.push(ExampleResult {
            example: ex.name.clone(),
            run: i + 1,
            passed,
            ended,
            diffs,
            stderr_tail,
        });
        if !passed {
            break; // later runs depend on this one's files
        }
    }
    Ok(results)
}

// -- prompts ------------------------------------------------------------------

fn axis(list: &[String]) -> String {
    if list.is_empty() {
        "nothing".into()
    } else {
        list.join(", ")
    }
}

/// The task statement shared by every prompt: goal, inputs, outputs, the
/// ceiling in words with its exact prefixes, the budget and the examples.
pub fn task_statement(intent: &Intent) -> String {
    let c = &intent.cap_ceiling;
    let bullets = |xs: &[String]| {
        if xs.is_empty() {
            "- (none stated)\n".to_string()
        } else {
            xs.iter().map(|x| format!("- {x}\n")).collect()
        }
    };
    let exec = match c.exec {
        ExecPolicy::None => "no",
        _ => "yes",
    };
    let mut s = format!(
        "# Task\n{}\n\n## Inputs\n{}\n## Outputs\n{}\n## Authority\nImposed from outside by the \
         sandbox; the program declares none of it. Write paths with exactly these prefixes.\n\
         - may read files under: {}\n- may write files under: {}\n- may reach hosts: {}\n\
         - may start processes: {exec}\n- highest data label: {}\n\n## Budget\n- calls: {}\n\
         - tokens: {}\n- cost_micro: {}\n",
        intent.goal,
        bullets(&intent.inputs),
        bullets(&intent.outputs),
        axis(&c.fs_read),
        axis(&c.fs_write),
        axis(&c.net),
        c.max_label.as_str(),
        intent.budget.calls,
        intent.budget.tokens,
        intent.budget.cost_micro,
    );
    if !intent.examples.is_empty() {
        s.push_str(
            "\nThe program runs in its own directory; each example stages the inputs \
             there, runs it, then compares the files, exit status and stdout.\n\n",
        );
        s.push_str(&intent::render_examples(&intent.examples));
    }
    s
}

const ANSWER_RULES: &str = "## Answer\nReply with the complete Axon program and nothing else \
(bare source or one ```axon block). `fn main() -> i64` returns the exit status; never call \
`exit()`.\n";

/// The `--reference-program` section (xlang-route XL-3): between the task
/// statement and the answer rules; nothing at all without a reference.
fn reference_section(reference: Option<&Reference>) -> String {
    match reference {
        Some(r) => format!(
            "## A working {lang} program for this task\nIt passes the visible examples. Write the \
             Axon program that does the same.\n```{lang}\n{}\n```\n\n",
            r.source.trim_end_matches('\n'),
            lang = r.lang
        ),
        None => String::new(),
    }
}

/// Round 0: card + task (+ the reference program) + answer rules.
pub fn round0_prompt(intent: &Intent, card: &str, reference: Option<&Reference>) -> String {
    format!(
        "{card}\n\n{}\n{}{ANSWER_RULES}",
        task_statement(intent),
        reference_section(reference)
    )
}

/// A repair round: round 0's text, the previous candidate and its feedback.
pub fn repair_prompt(
    intent: &Intent,
    card: &str,
    reference: Option<&Reference>,
    previous: &str,
    feedback: &str,
) -> String {
    format!(
        "{}\n## Your previous program\n```axon\n{previous}\n```\n\n## What went wrong\n{feedback}\n\n\
         Fix the program. Reply with the complete corrected program only.\n",
        round0_prompt(intent, card, reference)
    )
}

// -- small helpers --------------------------------------------------------------

fn ms(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Lines joined until `cap` bytes; the rest summarised as a count.
fn cap_lines(lines: &[String], cap: usize) -> String {
    let mut out = String::new();
    for (i, l) in lines.iter().enumerate() {
        if out.len() + l.len() + 1 > cap {
            out.push_str(&format!("({} more line(s) omitted)\n", lines.len() - i));
            break;
        }
        out.push_str(l);
        out.push('\n');
    }
    out
}

fn quote(s: &str) -> String {
    const MAX: usize = 400;
    if s.len() <= MAX {
        return serde_json::to_string(s).expect("a string serialises");
    }
    let mut end = MAX;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    format!(
        "{}... ({} bytes)",
        serde_json::to_string(&s[..end]).expect("a string serialises"),
        s.len()
    )
}

fn tail_lines(s: &str, n: usize) -> String {
    let lines: Vec<&str> = s.lines().filter(|l| !l.trim().is_empty()).collect();
    lines[lines.len().saturating_sub(n)..].join(" | ")
}

/// A private (0700) scratch directory, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(kind: &str) -> std::io::Result<Self> {
        use std::os::unix::fs::DirBuilderExt;
        use std::sync::atomic::{AtomicU64, Ordering};
        static N: AtomicU64 = AtomicU64::new(0);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let p = std::env::temp_dir().join(format!(
            "axon-intent-{kind}-{}-{}-{nanos:x}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::DirBuilder::new().mode(0o700).create(&p)?;
        Ok(Scratch(p))
    }
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An intent with `net: none` and none of the rules' words.
    const PLAIN: &str =
        "# Intent\nCount the lines of ./data/in.txt and write the count to ./out/n.txt.\n\n\
## Inputs\n- ./data/in.txt\n\n## Outputs\n- ./out/n.txt\n\n## Allowed\n- fs_read: ./data/\n\
- fs_write: ./out/\n- net: none\n- exec: none\n- max_label: internal\n\n## Budget\n- calls: 100\n\
- tokens: 50000\n- cost_micro: 1000000\n";

    const ALWAYS: [&str; 6] = [
        "file",
        "string",
        "collection",
        "conversion",
        "math",
        "console, time and process",
    ];

    fn card() -> String {
        axon_core::card::card()
    }

    fn auto(text: &str) -> Vec<String> {
        let i = intent::parse(text).expect("the test intent parses");
        auto_sections(&card(), text, &i)
    }

    /// A check-stage report of `source` with these `axon-diag/1` lines.
    fn rejected(source: &str, diagnostics: &[&str]) -> CandidateReport {
        CandidateReport {
            stage: Stage::Check,
            source: source.into(),
            fences_stripped: false,
            check_ok: false,
            diagnostics: diagnostics.iter().map(|s| s.to_string()).collect(),
            warnings: 0,
            gate_refusal: None,
            gate_error: None,
            examples: Vec::new(),
            refusal_class: None,
            feedback: None,
            infrastructure: None,
        }
    }

    fn always() -> Vec<String> {
        ALWAYS.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn full_returns_the_card_byte_identically() {
        let c = card();
        let (sent, kept) = round_card(&c, None);
        assert!(
            sent == c,
            "ATTACK: --card-sections full changed the card ({} -> {} bytes)",
            c.len(),
            sent.len()
        );
        assert_eq!(kept.len(), split_card(&c).1.len());
        let bare = "CARD: a stand-in without builtin sections\n";
        assert_eq!(round_card(bare, None), (bare.to_string(), Vec::new()));
        assert_eq!(round_card(bare, Some(&always())).0, bare);
    }

    #[test]
    fn auto_on_a_plain_intent_keeps_the_always_set_and_drops_the_seven() {
        let kept = auto(PLAIN);
        assert!(
            kept == always(),
            "ATTACK: auto kept a section no rule selected: {kept:?}"
        );
        let c = card();
        let (sent, sections) = round_card(&c, Some(&kept));
        assert_eq!(sections, always());
        let dropped: Vec<&str> = split_card(&c)
            .1
            .iter()
            .map(|s| s.heading)
            .filter(|h| !ALWAYS.contains(h))
            .collect();
        assert_eq!(dropped.len(), 7, "{dropped:?}");
        for h in &dropped {
            assert!(!sent.contains(&format!("### {h}\n")), "{h} was sent");
        }
        assert!(
            sent.ends_with(&format!("{INDEX_LINE}{}.\n", dropped.join("; "))),
            "the index line names the omitted sections: {}",
            &sent[sent.len().saturating_sub(400)..]
        );
    }

    #[test]
    fn an_allowed_host_or_a_rule_word_keeps_its_section() {
        let net = auto(&PLAIN.replace("net: none", "net: api.example.com"));
        assert!(
            net.contains(&"network, database and AI".to_string()),
            "{net:?}"
        );
        let words = auto(&PLAIN.replace("Count the lines", "Parse from_json the HTTP lines"));
        assert!(words.contains(&"json".to_string()), "{words:?}");
        assert!(
            words.contains(&"network, database and AI".to_string()),
            "{words:?}"
        );
        // A word start only: `ajson`, `curly` (url) and `postgresql` say nothing.
        let inner = auto(&PLAIN.replace("Count the lines", "Count ajson curly postgresql lines"));
        assert_eq!(inner, always());
        // `_` is a word boundary; matching ignores case.
        assert!(says("a json_get_str b", "json") && says("x_json", "json"));
        assert!(slice_rule("testing", "a unit test here", false) == Some(true));
        assert!(slice_rule("goals", "@[goal] fn", false) == Some(true));
        assert!(auto(&PLAIN.replace("Count", "Spawn a THREAD to count"))
            .contains(&"concurrency, capabilities, supervision and storage".to_string()));
    }

    /// [REVISED: GLA-13] dropped `store`, `storage`, `register`, `goal`,
    /// `confidence`, `distribution` and `model call`: the rules use the listed
    /// words only, so none of the seven selects a section.
    #[test]
    fn the_dropped_rule_words_select_nothing() {
        let kept = auto(&PLAIN.replace(
            "Count the lines",
            "Store the goal, register a confidence distribution via a model call, storage",
        ));
        assert!(
            kept == always(),
            "ATTACK: a dropped rule word (GLA-13) selected a section: {kept:?}"
        );
    }

    #[test]
    fn a_kept_section_is_byte_identical_to_the_full_card_s() {
        let c = card();
        let (head, sections, tail) = split_card(&c);
        assert_eq!(
            format!(
                "{head}{}{tail}",
                sections.iter().map(|s| s.text).collect::<String>()
            ),
            c
        );
        let (sent, _) = round_card(&c, Some(&always()));
        let mut want = head.to_string();
        for s in sections.iter().filter(|s| ALWAYS.contains(&s.heading)) {
            assert!(
                sent.contains(s.text),
                "section {} is not verbatim",
                s.heading
            );
            want.push_str(s.text);
        }
        assert!(
            sent.starts_with(&want),
            "head + kept sections are not the prefix"
        );
    }

    #[test]
    fn kept_sections_keep_the_card_s_order() {
        let c = card();
        let mut keep = always();
        keep.reverse();
        keep.push("json".into());
        let (sent, kept) = round_card(&c, Some(&keep));
        let order: Vec<&str> = split_card(&c)
            .1
            .iter()
            .map(|s| s.heading)
            .filter(|h| keep.iter().any(|k| k == h))
            .collect();
        let at: Vec<usize> = order
            .iter()
            .map(|h| sent.find(&format!("### {h}\n")).expect("kept"))
            .collect();
        assert!(
            kept == order && at.windows(2).all(|w| w[0] < w[1]),
            "ATTACK: kept sections are not in card order: {kept:?}"
        );
    }

    #[test]
    fn every_builtins_heading_has_a_slice_rule() {
        let c = card();
        let sections = split_card(&c).1;
        assert_eq!(
            sections.len(),
            13,
            "the card's `### ` sections under `## 3.`"
        );
        let missing: Vec<&str> = sections
            .iter()
            .map(|s| s.heading)
            .filter(|h| slice_rule(h, "", false).is_none())
            .collect();
        assert!(
            missing.is_empty(),
            "a card section without a SLICE_RULES rule: {missing:?}"
        );
        assert!(sections.iter().all(|s| !s.builtins.is_empty()));
        let json = sections.iter().find(|s| s.heading == "json").unwrap();
        assert!(json.builtins.contains(&"json_parse"), "{:?}", json.builtins);
    }

    // `axon check --json` on `let r = json_prase("1")` / `let r: i64 = json_parse("1")`
    // (card 4's checker, generation-levers §6).
    const E0001_JSON_PRASE: &str = r#"{"schema":"axon-diag/1","severity":"error","code":"E0001","file":"main.ax","line":2,"col":5,"message":"cannot find name `json_prase` in this scope","help":"a name with a similar spelling exists — did you mean `json_parse`?"}"#;
    const E0102_JSON_PARSE: &str = r#"{"schema":"axon-diag/1","severity":"error","code":"E0102","file":"main.ax","line":2,"col":5,"message":"type mismatch in let type annotation (expected i64), found Result<str, str>","expected":"i64","found":"Result<str, str>"}"#;

    #[test]
    fn the_safety_net_adds_json_after_json_prase() {
        let src = "fn main() -> i64 {\n    let r = json_prase(\"1\")\n    0\n}\n";
        let added = net_sections(&card(), &always(), &rejected(src, &[E0001_JSON_PRASE]));
        assert!(
            added == ["json"],
            "ATTACK: the safety net did not add `json` after E0001 `json_prase`: {added:?}"
        );
        assert!(net_sections(
            &card(),
            &added_to(always(), "json"),
            &rejected(src, &[E0001_JSON_PRASE])
        )
        .is_empty());
    }

    fn added_to(mut v: Vec<String>, h: &str) -> Vec<String> {
        v.push(h.into());
        v
    }

    #[test]
    fn the_safety_net_adds_json_after_an_error_on_a_line_calling_json_parse() {
        let src = "fn main() -> i64 {\n    let r: i64 = json_parse(\"1\")\n    0\n}\n";
        let added = net_sections(&card(), &always(), &rejected(src, &[E0102_JSON_PARSE]));
        assert!(
            added == ["json"],
            "ATTACK: the safety net did not add `json` after an error on a `json_parse` line: {added:?}"
        );
        // The same error on a line that calls only kept builtins adds nothing.
        let other = "fn main() -> i64 {\n    let r: i64 = str_len(\"1\")\n    0\n}\n";
        assert!(net_sections(&card(), &always(), &rejected(other, &[E0102_JSON_PARSE])).is_empty());
    }

    // -- the reference program (xlang-route XL-3) --------------------------------

    /// The prompt fixture: PLAIN with one example, and a fixed stand-in card (the
    /// real card changes with the language; the pins must not).
    const STAND_IN_CARD: &str = "CARD: the Axon language card (test stand-in)\n";
    const EXAMPLES: &str = "\n## Examples\n\n### counts two lines\n- input ./data/in.txt:\n\
```fixture\nalpha\nbeta\n```\n- output ./out/n.txt:\n```fixture\n2\n```\n- exit: 0\n";

    fn exampled() -> Intent {
        intent::parse(&format!("{PLAIN}{EXAMPLES}")).expect("the test intent parses")
    }

    /// sha256 of `round0_prompt` / `repair_prompt(.., "fn main", "bad")` on the
    /// fixture, generated from the code before XL-3 (commit a1057f8c).
    const ROUND0_PIN: &str = "180e5029164c88523a897ef104f59bf52c52b326cdd5ffb1e2191d6e8510b2dc";
    const REPAIR_PIN: &str = "0ea7fbd908f980071f6a3a839a1c6f780d991b1bd5b3c06badc8d723e2daa739";

    #[test]
    fn without_a_reference_the_prompts_are_byte_identical_to_before_xl3() {
        let i = exampled();
        let r0 = round0_prompt(&i, STAND_IN_CARD, None);
        let rp = repair_prompt(&i, STAND_IN_CARD, None, "fn main", "bad");
        let (g0, gr) = (sha256_hex(r0.as_bytes()), sha256_hex(rp.as_bytes()));
        assert!(
            g0 == ROUND0_PIN && gr == REPAIR_PIN,
            "ATTACK: None rendered a reference section (round 0 {g0}, repair {gr}; pinned \
         {ROUND0_PIN}, {REPAIR_PIN}):\n{r0}"
        );
    }

    const RUST_REF: &str = "fn main() {\n    std::process::exit(0);\n}\n";
    const RUST_SECTION: &str = "## A working rust program for this task\nIt passes the visible \
examples. Write the Axon program that does the same.\n```rust\nfn main() {\n    \
std::process::exit(0);\n}\n```\n";

    fn rust_ref() -> Reference {
        Reference {
            lang: "rust".into(),
            source: RUST_REF.into(),
        }
    }

    #[test]
    fn a_reference_section_goes_after_the_examples_and_before_the_answer() {
        let i = exampled();
        let r = rust_ref();
        let p = round0_prompt(&i, STAND_IN_CARD, Some(&r));
        let at = |s: &str| p.find(s).unwrap_or_else(|| panic!("{s:?} is not in:\n{p}"));
        let (example, section, answer) = (
            at("### counts two lines\n"),
            at(RUST_SECTION),
            at("## Answer\n"),
        );
        assert!(
            example < section && section < answer,
            "the reference section is not between the examples and `## Answer`:\n{p}"
        );
        // The section is the only difference from the prompt without one.
        assert_eq!(
            p.replacen(RUST_SECTION, "", 1)
                .replacen("\n\n## Answer", "\n## Answer", 1),
            round0_prompt(&i, STAND_IN_CARD, None)
        );
    }

    #[test]
    fn a_repair_prompt_carries_the_reference_section() {
        let i = exampled();
        let r = rust_ref();
        let rp = repair_prompt(&i, STAND_IN_CARD, Some(&r), "fn main", "bad");
        assert!(
            rp.contains(RUST_SECTION),
            "ATTACK: repair prompt dropped the reference section:\n{rp}"
        );
        assert!(rp.starts_with(&round0_prompt(&i, STAND_IN_CARD, Some(&r))));
    }
}
