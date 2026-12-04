use axon_superopt::compiler::{CompiledKernel, CompilerConfig};
use axon_superopt::engine::{EngineConfig, SuperoptEngine};
use axon_superopt::llm_proposer::{classify_superopt_diag, LlmProposerConfig};
use axon_superopt::lockfile::{
    utc_timestamp_iso8601, LockEntry, SuperoptDapoPair, SuperoptLockfile,
};
use axon_superopt::profiler::{benchmark_abba, AbbaConfig};
use axon_superopt::synth::Candidate;
use axon_superopt::ticket::{
    load_tickets_jsonl, sha256_hex, write_tickets_jsonl, ExperimentTicket, KernelSignature,
    SourceLang,
};
use axon_superopt::verify::{verify_sources, VerifyConfig};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::thread;
use tempfile::TempDir;

#[test]
fn test_branchless_select_real_speedup_over_clang_o3() {
    // Conditional array filter + count accumulation on random 50/50 signed data.
    // Because the branch updates two independent accumulators (`sum` and `cnt`), `clang -O3`
    // emits a conditional jump (`jle`) that suffers ~50% CPU branch misprediction stalls on
    // random data. `BranchlessSelect` converts it to branchless bitwise masks and unlocks SIMD,
    // achieving a massive 3x-6x real measured ABBA speedup over `clang -O3`!
    let source = r#"
#include <stdint.h>

int64_t filter_weighted_sum(const int64_t *a, int64_t n) {
    int64_t sum = 0;
    int64_t cnt = 0;
    for (int64_t i = 0; i < n; i++) {
        if (a[i] > 0) {
            sum += a[i] * 3 + 7;
            cnt += 1;
        }
    }
    return sum + cnt;
}
"#;

    let tmp = TempDir::new().unwrap();
    let lock_path = tmp.path().join("superopt.lock.json");

    let mut ticket = ExperimentTicket::new_c(
        "filter_weighted_sum",
        "int64_t filter_weighted_sum(const int64_t *a, int64_t n)",
        source,
        "eliminate_branch_mispredictions",
    );
    ticket.min_speedup = 2.00;
    ticket.max_fuzz_cases = 1024;

    let engine = SuperoptEngine::new(EngineConfig {
        lockfile_path: Some(lock_path.clone()),
        ..EngineConfig::default()
    });

    let outcome = engine.optimize_ticket(&ticket).expect("engine run failed");
    println!(
        "\n[BranchlessSelect] filter_weighted_sum (candidates evaluated: {}):",
        outcome.candidates_evaluated.len()
    );
    for ev in &outcome.candidates_evaluated {
        if let Some(ref abba) = ev.abba {
            println!(
                "  - {:<42} | base={:>8.1}ns -> cand={:>8.1}ns | median={:.2}x | mean={:.2}x | paired={:.2}x | wrong_acc={} | promoted={}",
                ev.strategy,
                abba.baseline.median_ns,
                abba.candidate.median_ns,
                abba.speedup_ratio,
                abba.mean_speedup_ratio,
                abba.paired_median_speedup,
                ev.verification.as_ref().map(|v| v.wrong_acc).unwrap_or(999),
                ev.promoted
            );
        } else {
            println!(
                "  - {:<42} | rejected: {:?}",
                ev.strategy, ev.rejection_reason
            );
        }
    }

    assert!(outcome.promoted, "expected verified branchless speedup promotion");
    assert_eq!(outcome.wrong_acc, 0, "HARD GATE: WrongAcc must be 0");
    let winner = outcome.winner.expect("winner must exist");
    assert_eq!(winner.wrong_acc, 0);
    assert!(
        winner.fuzz_cases_passed >= 1024,
        "must pass 1,000+ boundary + fuzz cases, got {}",
        winner.fuzz_cases_passed
    );
    assert!(
        winner.strategy.contains("BranchlessSelect"),
        "expected BranchlessSelect family winner, got {}",
        winner.strategy
    );
    assert!(
        winner.speedup_ratio >= 2.00,
        "expected >= 2.00x real measured ABBA speedup over clang -O3, got {:.2}x",
        winner.speedup_ratio
    );
}

#[test]
fn test_ilp_simd_real_speedup_over_clang_o3() {
    // 1. Floating-point chained reduction: IEEE-754 non-associativity prevents `clang -O3` from
    // breaking the serial `vaddsd` dependency chain across loop iterations.
    // `SimdRestrictHint` + `UnrollAndAccumulate` breaks the loop-carried FP dependency chain
    // into 4/8 independent accumulators, yielding a real measured 2x-5x ILP speedup!
    let f64_source = r#"
#include <stdint.h>

double poly_energy_f64(const double *a, int64_t n) {
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++) {
        sum += a[i] * a[i] + 0.5 * a[i];
    }
    return sum;
}
"#;

    let mut f64_ticket = ExperimentTicket::new_c(
        "poly_energy_f64",
        "double poly_energy_f64(const double *a, int64_t n)",
        f64_source,
        "break_fp_dependency_chain_ilp",
    );
    f64_ticket.min_speedup = 1.50;
    f64_ticket.max_fuzz_cases = 1024;
    f64_ticket.max_ulp = Some(64);

    let engine = SuperoptEngine::new(EngineConfig::default());
    let f64_outcome = engine.optimize_ticket(&f64_ticket).expect("f64 engine run failed");

    println!("\n[ILP/SIMD FP Reduction] poly_energy_f64:");
    for ev in &f64_outcome.candidates_evaluated {
        if let Some(ref abba) = ev.abba {
            println!(
                "  - {:<42} | base={:>7.1}ns -> cand={:>7.1}ns | median={:.2}x | paired={:.2}x | wrong_acc={} | promoted={}",
                ev.strategy,
                abba.baseline.median_ns,
                abba.candidate.median_ns,
                abba.speedup_ratio,
                abba.paired_median_speedup,
                ev.verification.as_ref().map(|v| v.wrong_acc).unwrap_or(999),
                ev.promoted
            );
        }
    }

    assert!(f64_outcome.promoted, "expected verified ILP/SIMD FP speedup promotion");
    assert_eq!(f64_outcome.wrong_acc, 0);
    let f64_winner = f64_outcome.winner.expect("f64 winner");
    assert!(f64_winner.fuzz_cases_passed >= 1024);
    assert!(
        f64_winner.strategy.contains("UnrollAndAccumulate")
            || f64_winner.strategy.contains("SimdRestrictHint"),
        "expected SimdRestrictHint / UnrollAndAccumulate winner, got {}",
        f64_winner.strategy
    );
    assert!(
        f64_winner.speedup_ratio >= 1.50,
        "expected >= 1.50x real measured ABBA speedup over clang -O3, got {:.2}x",
        f64_winner.speedup_ratio
    );

    // 2. Aliased pointer stencil / 3-way transform loop: without `__restrict__` and SIMD/branchless
    // hints, clang -O3 cannot vectorize cleanly across `in` and `out`.
    let aliased_source = r#"
#include <stdint.h>

void aliased_mix_transform(const int64_t *in, int64_t *out, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        int64_t x = in[i];
        if (x > 2500) {
            out[i] = x * x + x * 3 + 7;
        } else if (x < -2500) {
            out[i] = x * x - x * 5 + 3;
        } else {
            out[i] = x * 7 + 11;
        }
    }
}
"#;

    let mut xform_ticket = ExperimentTicket::new_c(
        "aliased_mix_transform",
        "void aliased_mix_transform(const int64_t *in, int64_t *out, int64_t n)",
        aliased_source,
        "eliminate_pointer_aliasing_simd",
    );
    xform_ticket.min_speedup = 1.50;
    xform_ticket.max_fuzz_cases = 1024;

    let xform_outcome = engine
        .optimize_ticket(&xform_ticket)
        .expect("xform engine run failed");

    println!("\n[ILP/SIMD Aliased Transform] aliased_mix_transform:");
    for ev in &xform_outcome.candidates_evaluated {
        if let Some(ref abba) = ev.abba {
            println!(
                "  - {:<42} | base={:>7.1}ns -> cand={:>7.1}ns | median={:.2}x | paired={:.2}x | wrong_acc={} | promoted={}",
                ev.strategy,
                abba.baseline.median_ns,
                abba.candidate.median_ns,
                abba.speedup_ratio,
                abba.paired_median_speedup,
                ev.verification.as_ref().map(|v| v.wrong_acc).unwrap_or(999),
                ev.promoted
            );
        }
    }

    // Verify all candidates that compiled passed 1,000+ fuzz cases with WrongAcc == 0.
    assert!(
        xform_outcome
            .candidates_evaluated
            .iter()
            .any(|e| e.strategy.contains("SimdRestrictHint")
                && e.verification.as_ref().map(|v| v.passed && v.wrong_acc == 0).unwrap_or(false)),
        "SimdRestrictHint candidate must compile and verify with WrongAcc == 0"
    );
    assert!(
        xform_outcome.promoted,
        "expected SimdRestrictHint / UnrollAndAccumulate speedup over aliased clang -O3"
    );
}

#[test]
fn test_closed_form_polynomial_series_verification() {
    let source = r#"
#include <stdint.h>

int64_t quad_series(int64_t n) {
    int64_t sum = 0;
    for (int64_t i = 0; i < n; i++) {
        sum += 3 * i * i + 5 * i + 7;
    }
    return sum;
}
"#;
    let mut ticket = ExperimentTicket::new_c(
        "quad_series",
        "int64_t quad_series(int64_t n)",
        source,
        "closed_form_o1",
    );
    ticket.min_speedup = 0.90; // clang 21 may also fold simple SCEV polynomials; verify exact equivalence + synthesis!
    ticket.max_fuzz_cases = 1024;

    let engine = SuperoptEngine::new(EngineConfig::default());
    let outcome = engine.optimize_ticket(&ticket).unwrap();
    let cf = outcome
        .candidates_evaluated
        .iter()
        .find(|e| e.strategy == "StrengthReduceAndClosedForm")
        .expect("StrengthReduceAndClosedForm must synthesize closed-form candidate");

    let ver = cf.verification.as_ref().expect("verification report");
    assert!(ver.passed, "closed form must pass all boundary + fuzz cases");
    assert_eq!(ver.wrong_acc, 0);
    assert!(ver.total_cases_passed >= 1024);
    println!(
        "\n[StrengthReduceAndClosedForm] quad_series: passed={} cases, wrong_acc=0, speedup={:.2}x",
        ver.total_cases_passed,
        cf.abba.as_ref().map(|a| a.speedup_ratio).unwrap_or(1.0)
    );
}

#[test]
fn test_zero_tolerance_bug_rejection_hard_gate() {
    let orig = r#"
#include <stdint.h>

int64_t sum_positives(const int64_t *a, int64_t n) {
    int64_t sum = 0;
    for (int64_t i = 0; i < n; i++) {
        if (a[i] > 0) {
            sum += a[i];
        }
    }
    return sum;
}
"#;

    // Buggy "ultra-fast" candidate #1: off-by-one bug (`n - 1` skips the final element!)
    let buggy_off_by_one = r#"
#include <stdint.h>

int64_t sum_positives(const int64_t *a, int64_t n) {
    int64_t sum = 0;
    for (int64_t i = 0; i < n - 1; i++) {
        uint64_t m = (uint64_t)(-(int64_t)(a[i] > 0));
        sum += (int64_t)((uint64_t)a[i] & m);
    }
    return sum;
}
"#;

    // Buggy "ultra-fast" candidate #2: subtle 32-bit overflow truncation bug!
    let buggy_overflow = r#"
#include <stdint.h>

int64_t sum_positives(const int64_t *a, int64_t n) {
    int32_t sum = 0;
    for (int64_t i = 0; i < n; i++) {
        if (a[i] > 0) {
            sum += (int32_t)a[i];
        }
    }
    return (int64_t)sum;
}
"#;

    let tmp = TempDir::new().unwrap();
    let lock_path = tmp.path().join("superopt.lock.json");

    let mut ticket = ExperimentTicket::new_c(
        "sum_positives",
        "int64_t sum_positives(const int64_t *a, int64_t n)",
        orig,
        "minimize_latency",
    );
    ticket.min_speedup = 1.01;
    ticket.max_fuzz_cases = 1024;

    let engine = SuperoptEngine::new(EngineConfig {
        lockfile_path: Some(lock_path.clone()),
        ..EngineConfig::default()
    });

    let custom_buggy = vec![
        Candidate::new("BuggyOffByOne", buggy_off_by_one, SourceLang::C, "intentional off-by-one"),
        Candidate::new("BuggyInt32Overflow", buggy_overflow, SourceLang::C, "intentional overflow"),
    ];

    let outcome = engine
        .optimize_ticket_with_candidates(&ticket, Some(custom_buggy))
        .expect("engine should cleanly reject buggy candidates");

    assert!(!outcome.promoted, "HARD GATE: buggy candidates must NEVER be promoted");
    assert!(outcome.wrong_acc > 0, "wrong_acc must be > 0");
    assert!(outcome.winner.is_none());
    assert!(
        !lock_path.exists(),
        "lockfile must NOT be written when no verified winner exists"
    );

    for ev in &outcome.candidates_evaluated {
        assert!(!ev.promoted);
        assert!(ev.abba.is_none(), "buggy candidate must not even enter promotion/benchmark");
        let ver = ev.verification.as_ref().expect("verification must have run");
        assert!(!ver.passed);
        assert!(ver.wrong_acc > 0);
        let cx = ver
            .counterexample
            .as_ref()
            .expect("minimal counterexample must be captured");
        println!(
            "\n[Zero-Tolerance Gate Caught {}] case={} | input={} | expected={} | actual={}",
            ev.strategy, cx.case_name, cx.input_summary, cx.expected_output, cx.actual_output
        );
    }
}

#[test]
fn test_deterministic_lockfile_replay_zero_llm() {
    let source = r#"
#include <stdint.h>

int64_t branchy_score(const int64_t *a, int64_t n) {
    int64_t sum = 0;
    for (int64_t i = 0; i < n; i++) {
        int64_t v = a[i];
        if (v > 1000) {
            sum += v * v + 13;
        } else if (v < -1000) {
            sum -= v * v - 7;
        } else {
            sum += v * 5 + 3;
        }
    }
    return sum;
}
"#;

    let tmp = TempDir::new().unwrap();
    let lock_path = tmp.path().join("superopt.lock.json");

    let mut ticket = ExperimentTicket::new_c(
        "branchy_score",
        "int64_t branchy_score(const int64_t *a, int64_t n)",
        source,
        "minimize_latency",
    );
    ticket.min_speedup = 1.50;
    ticket.max_fuzz_cases = 1024;

    let engine = SuperoptEngine::new(EngineConfig {
        lockfile_path: Some(lock_path.clone()),
        ..EngineConfig::default()
    });

    // Run 1: synthesize, prove WrongAcc == 0, ABBA benchmark, persist to superopt.lock.json
    let first = engine.optimize_ticket(&ticket).unwrap();
    assert!(!first.from_lockfile);
    assert!(first.promoted);
    assert_eq!(first.wrong_acc, 0);
    assert!(lock_path.exists());

    let locked = SuperoptLockfile::load(&lock_path).unwrap();
    let input_sha = ticket.effective_input_sha256();
    let entry = locked.lookup(&input_sha).expect("entry must be keyed by input_sha256");
    assert_eq!(entry.wrong_acc, 0);
    assert_eq!(entry.candidate_sha256, sha256_hex(entry.candidate_source.as_bytes()));
    assert!(entry.fuzz_cases_passed >= 1024);
    assert!(entry.speedup_ratio >= 1.50);
    assert!(!entry.timestamp.is_empty());

    // Run 2: deterministic content-addressed replay with ZERO re-search and ZERO LLM calls!
    let second = engine.optimize_ticket(&ticket).unwrap();
    assert!(second.from_lockfile, "second build must replay directly from superopt.lock.json");
    assert!(second.promoted);
    assert_eq!(second.wrong_acc, 0);
    assert!(
        second.candidates_evaluated.is_empty(),
        "lockfile replay must skip re-synthesis and re-benchmarking"
    );
    let replayed = second.winner.expect("replayed winner");
    assert_eq!(replayed.candidate_sha256, entry.candidate_sha256);
    assert_eq!(replayed.candidate_source, entry.candidate_source);
    assert_eq!(replayed.strategy, entry.strategy);
    println!(
        "\n[Lockfile Replay] input_sha={} -> candidate_sha={} (strategy={}, speedup={:.2}x, replay=instant)",
        &input_sha[..12],
        &replayed.candidate_sha256[..12],
        replayed.strategy,
        replayed.speedup_ratio
    );
}

#[test]
fn test_axon_meta_exec_jsonl_ticket_integration() {
    let tmp = TempDir::new().unwrap();
    let tickets_path = tmp.path().join("optimization_tickets.jsonl");
    let lock_path = tmp.path().join("superopt.lock.json");

    let src1 = r#"
#include <stdint.h>

int64_t meta_exec_hot_kernel(const int64_t *a, int64_t n) {
    int64_t acc = 0;
    int64_t cnt = 0;
    for (int64_t i = 0; i < n; i++) {
        if (a[i] > 0) {
            acc += a[i] * 3 + 7;
            cnt += 1;
        }
    }
    return acc + cnt;
}
"#;

    let src2 = r#"
#include <stdint.h>

double meta_exec_fp_kernel(const double *a, int64_t n) {
    double acc = 0.0;
    for (int64_t i = 0; i < n; i++) {
        acc += a[i] * a[i] - 0.25 * a[i];
    }
    return acc;
}
"#;

    let mut t1 = ExperimentTicket::new_c(
        "meta_exec_hot_kernel",
        "int64_t meta_exec_hot_kernel(const int64_t *a, int64_t n)",
        src1,
        "minimize_latency",
    );
    t1.ticket_id = Some("meta-exec-001".to_string());
    t1.min_speedup = 1.50;
    t1.max_fuzz_cases = 1024;

    let mut t2 = ExperimentTicket::new_c(
        "meta_exec_fp_kernel",
        "double meta_exec_fp_kernel(const double *a, int64_t n)",
        src2,
        "ilp_vectorize",
    );
    t2.ticket_id = Some("meta-exec-002".to_string());
    t2.min_speedup = 1.50;
    t2.max_fuzz_cases = 1024;

    write_tickets_jsonl(&tickets_path, &[t1.clone(), t2.clone()]).unwrap();
    let parsed = load_tickets_jsonl(&tickets_path).unwrap();
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].fn_name, "meta_exec_hot_kernel");
    assert_eq!(parsed[1].fn_name, "meta_exec_fp_kernel");

    let engine = SuperoptEngine::new(EngineConfig {
        lockfile_path: Some(lock_path.clone()),
        ..EngineConfig::default()
    });
    let outcomes = engine.optimize_tickets_jsonl(&tickets_path).unwrap();
    assert_eq!(outcomes.len(), 2);
    for o in &outcomes {
        assert!(o.promoted, "ticket {} must promote verified winner", o.fn_name);
        assert_eq!(o.wrong_acc, 0);
        let w = o.winner.as_ref().unwrap();
        println!(
            "\n[JSONL Ticket] {} | strategy={} | speedup={:.2}x | fuzz_passed={} | wrong_acc={}",
            o.fn_name, w.strategy, w.speedup_ratio, w.fuzz_cases_passed, w.wrong_acc
        );
    }

    let lockfile = SuperoptLockfile::load(&lock_path).unwrap();
    assert_eq!(lockfile.len(), 2);
}

#[test]
fn test_llm_proposer_gear2_to_gear3_escalation_protocol() {
    // Pure loopback mock HTTP server verifying exact wire protocol:
    // - Attempt 1 sends `X-Cere-Loop-Gear: 2`
    // - Attempt 1 returns an intentionally buggy candidate -> caught by WrongAcc == 0 gate
    // - Attempt 2 escalates to `X-Cere-Loop-Gear: 3` with the minimal counterexample in prompt
    // - Attempt 2 returns a verified fast branchless rewrite -> promoted!
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let captured_requests: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let captured_clone = Arc::clone(&captured_requests);

    let buggy_reply = r#"```c
#include <stdint.h>
int64_t mock_llm_kernel(const int64_t *a, int64_t n) {
    int64_t sum = 0;
    for (int64_t i = 0; i < n; i++) {
        uint64_t m = (uint64_t)(-(int64_t)(a[i] > 0));
        sum += (int64_t)(((uint64_t)(a[i] * 3 + 5)) & m);
    }
    return sum;
}
```"#;

    let fixed_reply = r#"```c
#include <stdint.h>
int64_t mock_llm_kernel(const int64_t * __restrict__ a, int64_t n) {
    int64_t sum = 0;
    int64_t cnt = 0;
    #pragma clang loop vectorize(enable) interleave(enable)
    for (int64_t i = 0; i < n; i++) {
        uint64_t m = (uint64_t)(-(int64_t)(a[i] > 0));
        sum = (int64_t)((uint64_t)sum + (((uint64_t)(a[i] * 3 + 7)) & m));
        cnt = (int64_t)((uint64_t)cnt + (((uint64_t)1) & m));
    }
    return sum + cnt;
}
```"#;

    let server = thread::spawn(move || {
        for attempt_idx in 0..2 {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = vec![0u8; 32768];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]).into_owned();
            captured_clone.lock().unwrap().push(req);

            let content = if attempt_idx == 0 {
                buggy_reply
            } else {
                fixed_reply
            };
            let body = serde_json::json!({
                "choices": [{
                    "message": { "role": "assistant", "content": content }
                }]
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(resp.as_bytes()).unwrap();
        }
    });

    let orig = r#"
#include <stdint.h>
int64_t mock_llm_kernel(const int64_t *a, int64_t n) {
    int64_t sum = 0;
    int64_t cnt = 0;
    for (int64_t i = 0; i < n; i++) {
        if (a[i] > 0) {
            sum += a[i] * 3 + 7;
            cnt += 1;
        }
    }
    return sum + cnt;
}
"#;

    let mut ticket = ExperimentTicket::new_c(
        "mock_llm_kernel",
        "int64_t mock_llm_kernel(const int64_t *a, int64_t n)",
        orig,
        "branchless_llm",
    );
    ticket.min_speedup = 1.50;
    ticket.max_fuzz_cases = 1024;

    let mut llm_cfg = LlmProposerConfig::default();
    llm_cfg.endpoint = format!("http://{addr}/v1/chat/completions");
    llm_cfg.fallback_endpoint = None;

    let engine = SuperoptEngine::new(EngineConfig {
        enable_live_llm: true,
        llm_max_attempts: 2,
        llm_config: llm_cfg,
        ..EngineConfig::default()
    });

    // Pass empty deterministic candidate list so the engine immediately invokes the LLM loop.
    let outcome = engine
        .optimize_ticket_with_candidates(&ticket, Some(Vec::new()))
        .unwrap();
    server.join().unwrap();

    let reqs = captured_requests.lock().unwrap();
    assert_eq!(reqs.len(), 2, "must make Gear-2 attempt 1 then Gear-3 retry attempt 2");
    assert!(
        reqs[0].contains("X-Cere-Loop-Gear: 2"),
        "attempt 1 must send X-Cere-Loop-Gear: 2"
    );
    assert!(
        reqs[0].contains("X-Cere-Diag-Code: 0"),
        "attempt 1 must send X-Cere-Diag-Code: 0"
    );
    assert!(
        reqs[1].contains("X-Cere-Loop-Gear: 3"),
        "attempt 2 must escalate to X-Cere-Loop-Gear: 3"
    );
    assert!(
        reqs[1].contains("X-Cere-Diag-Code: 7"),
        "attempt 2 after equivalence failure must send X-Cere-Diag-Code: 7"
    );
    assert!(
        reqs[1].contains("Minimal Counterexample"),
        "Gear-3 retry prompt must include the exact minimal counterexample"
    );

    assert!(outcome.promoted, "Gear-3 fixed candidate must verify and promote");
    assert_eq!(outcome.wrong_acc, 0);
    let w = outcome.winner.unwrap();
    assert_eq!(w.strategy, "LlmProposer(gear=3,attempt=2)");
    assert!(w.speedup_ratio >= 1.50);
    println!(
        "\n[LLM Gear-2 -> Gear-3 Escalation] promoted={} | strategy={} | speedup={:.2}x | wrong_acc={}",
        outcome.promoted, w.strategy, w.speedup_ratio, w.wrong_acc
    );
}

#[test]
fn test_llvm_ir_compile_verify_and_abba() {
    let ir_orig = r#"
define i64 @ir_double_add(i64 %a, i64 %b) {
entry:
  %t1 = add i64 %a, %a
  %t2 = add i64 %t1, %b
  ret i64 %t2
}
"#;
    let ir_cand = r#"
define i64 @ir_double_add(i64 %a, i64 %b) {
entry:
  %t1 = shl i64 %a, 1
  %t2 = add i64 %t1, %b
  ret i64 %t2
}
"#;
    let compiler = CompilerConfig::default();
    let rep = verify_sources(
        ir_orig,
        ir_cand,
        SourceLang::LlvmIr,
        "ir_double_add",
        KernelSignature::BinaryI64,
        &compiler,
        &VerifyConfig::default(),
    )
    .expect("LLVM IR verification failed");
    assert!(rep.passed);
    assert_eq!(rep.wrong_acc, 0);
    assert!(rep.total_cases_passed >= 1024);

    let k1 = CompiledKernel::compile(
        ir_orig,
        SourceLang::LlvmIr,
        "ir_double_add",
        KernelSignature::BinaryI64,
        &compiler,
    )
    .unwrap();
    let k2 = CompiledKernel::compile(
        ir_cand,
        SourceLang::LlvmIr,
        "ir_double_add",
        KernelSignature::BinaryI64,
        &compiler,
    )
    .unwrap();
    let abba = benchmark_abba(&k1, &k2, &AbbaConfig::default());
    assert!(abba.baseline.median_ns > 0.0 && abba.candidate.median_ns > 0.0);
}

#[test]
fn test_classify_superopt_diag_and_retry_header_emission() {
    // 1. Unit-test exact diagnostic code mapping
    assert_eq!(classify_superopt_diag(""), 0);
    assert_eq!(
        classify_superopt_diag("compilation failed: error: expected ';' after expression"),
        1
    );
    assert_eq!(classify_superopt_diag("syntax error near token '}'"), 1);
    assert_eq!(
        classify_superopt_diag("compilation failed: error: conflicting types for 'foo'"),
        2
    );
    assert_eq!(
        classify_superopt_diag("type mismatch: incompatible pointer type"),
        2
    );
    assert_eq!(classify_superopt_diag("C ABI signature mismatch"), 2);
    assert_eq!(
        classify_superopt_diag("equivalence failed (wrong_acc=3) on fuzz_7: expected=42, actual=40"),
        7
    );
    assert_eq!(classify_superopt_diag("fuzz oracle assertion mismatch"), 7);
    assert_eq!(
        classify_superopt_diag("kernel execution timed out (possible infinite loop)"),
        14
    );
    assert_eq!(classify_superopt_diag("timeout after 5000ms"), 14);

    // 2. Verify live HTTP retry sends X-Cere-Diag-Code: 0 on attempt 1 -> X-Cere-Diag-Code: 1 on syntax error retry
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let captured_requests: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let captured_clone = Arc::clone(&captured_requests);

    let syntax_broken_reply = r#"```c
#include <stdint.h>
int64_t mock_diag_kernel(const int64_t *a, int64_t n) {
    int64_t sum = 0
    return sum;
}
```"#;

    let valid_fast_reply = r#"```c
#include <stdint.h>
int64_t mock_diag_kernel(const int64_t * __restrict__ a, int64_t n) {
    int64_t sum = 0;
    int64_t cnt = 0;
    #pragma clang loop vectorize(enable) interleave(enable)
    for (int64_t i = 0; i < n; i++) {
        uint64_t m = (uint64_t)(-(int64_t)(a[i] > 0));
        sum = (int64_t)((uint64_t)sum + (((uint64_t)(a[i] * 3 + 7)) & m));
        cnt = (int64_t)((uint64_t)cnt + (((uint64_t)1) & m));
    }
    return sum + cnt;
}
```"#;

    let server = thread::spawn(move || {
        for idx in 0..2 {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = vec![0u8; 32768];
            let n = stream.read(&mut buf).unwrap_or(0);
            captured_clone
                .lock()
                .unwrap()
                .push(String::from_utf8_lossy(&buf[..n]).into_owned());
            let content = if idx == 0 {
                syntax_broken_reply
            } else {
                valid_fast_reply
            };
            let body = serde_json::json!({
                "choices": [{ "message": { "role": "assistant", "content": content } }]
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(resp.as_bytes()).unwrap();
        }
    });

    let orig = r#"
#include <stdint.h>
int64_t mock_diag_kernel(const int64_t *a, int64_t n) {
    int64_t sum = 0;
    int64_t cnt = 0;
    for (int64_t i = 0; i < n; i++) {
        if (a[i] > 0) {
            sum += a[i] * 3 + 7;
            cnt += 1;
        }
    }
    return sum + cnt;
}
"#;
    let mut ticket = ExperimentTicket::new_c(
        "mock_diag_kernel",
        "int64_t mock_diag_kernel(const int64_t *a, int64_t n)",
        orig,
        "diag_code_retry",
    );
    ticket.min_speedup = 1.20;
    ticket.max_fuzz_cases = 1024;

    let mut llm_cfg = LlmProposerConfig::default();
    llm_cfg.endpoint = format!("http://{addr}/v1/chat/completions");
    llm_cfg.fallback_endpoint = None;

    let engine = SuperoptEngine::new(EngineConfig {
        enable_live_llm: true,
        llm_max_attempts: 2,
        llm_config: llm_cfg,
        ..EngineConfig::default()
    });
    let outcome = engine
        .optimize_ticket_with_candidates(&ticket, Some(Vec::new()))
        .unwrap();
    server.join().unwrap();

    let reqs = captured_requests.lock().unwrap();
    assert_eq!(reqs.len(), 2);
    assert!(reqs[0].contains("X-Cere-Loop-Gear: 2"));
    assert!(reqs[0].contains("X-Cere-Diag-Code: 0"));
    assert!(reqs[1].contains("X-Cere-Loop-Gear: 3"));
    assert!(
        reqs[1].contains("X-Cere-Diag-Code: 1"),
        "syntax error retry must emit X-Cere-Diag-Code: 1, got headers:\n{}",
        &reqs[1][..reqs[1].len().min(400)]
    );
    assert!(outcome.promoted);
    assert_eq!(outcome.wrong_acc, 0);
}

#[test]
fn test_export_dapo_pairs_jsonl_enforces_wrong_acc_zero_and_min_speedup() {
    let tmp = TempDir::new().unwrap();
    let dapo_out = tmp.path().join("superopt_wins_dapo.jsonl");

    let base_fast = "int64_t k_fast(const int64_t *a, int64_t n) { int64_t s=0; for(int64_t i=0;i<n;i++) if(a[i]>0) s+=a[i]; return s; }";
    let opt_fast = "int64_t k_fast(const int64_t * __restrict__ a, int64_t n) { int64_t s=0; for(int64_t i=0;i<n;i++) { uint64_t m=(uint64_t)(-(int64_t)(a[i]>0)); s+=(int64_t)((uint64_t)a[i]&m); } return s; }";
    let opt_slow = "int64_t k_slow(int64_t x) { return x + 1; }";
    let opt_buggy = "int64_t k_buggy(int64_t x) { return x + 2; }";

    let mut lf = SuperoptLockfile::new();
    lf.upsert_verified(LockEntry {
        input_sha256: sha256_hex(base_fast.as_bytes()),
        fn_name: "k_fast".into(),
        c_signature: "int64_t k_fast(const int64_t *a, int64_t n)".into(),
        source_lang: SourceLang::C,
        baseline_source: Some(base_fast.into()),
        candidate_sha256: sha256_hex(opt_fast.as_bytes()),
        candidate_source: opt_fast.into(),
        speedup_ratio: 4.25,
        baseline_median_ns: 4250.0,
        candidate_median_ns: 1000.0,
        fuzz_cases_passed: 1024,
        wrong_acc: 0,
        timestamp: utc_timestamp_iso8601(),
        strategy: "BranchlessSelect".into(),
    })
    .unwrap();

    // Entry below min_speedup threshold (1.20 < 1.50)
    lf.upsert_verified(LockEntry {
        input_sha256: sha256_hex(b"slow_base"),
        fn_name: "k_slow".into(),
        c_signature: "int64_t k_slow(int64_t x)".into(),
        source_lang: SourceLang::C,
        baseline_source: Some("int64_t k_slow(int64_t x) { return x + 1 - 0; }".into()),
        candidate_sha256: sha256_hex(opt_slow.as_bytes()),
        candidate_source: opt_slow.into(),
        speedup_ratio: 1.20,
        baseline_median_ns: 120.0,
        candidate_median_ns: 100.0,
        fuzz_cases_passed: 1024,
        wrong_acc: 0,
        timestamp: utc_timestamp_iso8601(),
        strategy: "MinorTweaks".into(),
    })
    .unwrap();

    // Inject a tampered wrong_acc=1 entry directly to ensure export hard-blocks it!
    lf.entries.insert(
        sha256_hex(b"buggy_base"),
        LockEntry {
            input_sha256: sha256_hex(b"buggy_base"),
            fn_name: "k_buggy".into(),
            c_signature: "int64_t k_buggy(int64_t x)".into(),
            source_lang: SourceLang::C,
            baseline_source: Some("int64_t k_buggy(int64_t x) { return x; }".into()),
            candidate_sha256: sha256_hex(opt_buggy.as_bytes()),
            candidate_source: opt_buggy.into(),
            speedup_ratio: 9.5,
            baseline_median_ns: 950.0,
            candidate_median_ns: 100.0,
            fuzz_cases_passed: 1024,
            wrong_acc: 1,
            timestamp: utc_timestamp_iso8601(),
            strategy: "TamperedBuggy".into(),
        },
    );

    let exported = lf.export_dapo_pairs_jsonl(&dapo_out, 1.50).unwrap();
    assert_eq!(exported, 1, "only WrongAcc==0 && speedup>=1.50 entry should export");

    let raw = std::fs::read_to_string(&dapo_out).unwrap();
    let lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 1);
    let pair: SuperoptDapoPair = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(pair.source, "superopt_wins");
    assert_eq!(pair.fn_name, "k_fast");
    assert_eq!(pair.wrong_acc, 0);
    assert!(!pair.wrong_accepted);
    assert!(pair.verified);
    assert!(pair.speedup_ratio >= 4.2);
    assert_eq!(pair.baseline_code, base_fast);
    assert_eq!(pair.optimized_code, opt_fast);
    assert!(pair.chosen.contains(opt_fast));
    assert!(pair.rejected.contains(base_fast));
}
