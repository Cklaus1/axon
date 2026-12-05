use axon_superopt::compiler::CompilerConfig;
use axon_superopt::engine::{EngineConfig, SuperoptEngine};
use axon_superopt::profiler::AbbaConfig;
use axon_superopt::ticket::{ExperimentTicket, KernelSignature, SourceLang};
use axon_superopt::verify::{verify_sources, VerifyConfig};

#[test]
fn test_tier1_and_tier2_signature_parsing() {
    assert_eq!(
        KernelSignature::parse("float mel_energy(const float *a, int64_t n)").unwrap(),
        KernelSignature::ArrayF32Reduce
    );
    assert_eq!(
        KernelSignature::parse("void resample_scale(const float *in, float *out, int64_t n)")
            .unwrap(),
        KernelSignature::ArrayF32Transform
    );
    assert_eq!(
        KernelSignature::parse("int64_t scan_json_delims(const uint8_t *buf, int64_t n)").unwrap(),
        KernelSignature::BytesScanI64
    );
    assert_eq!(
        KernelSignature::parse("int64_t sum_tokens(const int32_t *a, int64_t n)").unwrap(),
        KernelSignature::ArrayI32Reduce
    );
    assert_eq!(
        KernelSignature::parse(
            "int64_t strip_ws(const uint8_t *in, int64_t in_len, uint8_t *out, int64_t out_cap)"
        )
        .unwrap(),
        KernelSignature::ArenaBytesTransform
    );
    assert_eq!(KernelSignature::ArrayF32Reduce.capability_tier(), 1);
    assert_eq!(KernelSignature::BytesScanI64.capability_tier(), 1);
    assert_eq!(KernelSignature::ArenaBytesTransform.capability_tier(), 2);
}

#[test]
fn test_tier1_f32_audio_energy_superopt_wrong_acc_zero() {
    let mut ticket = ExperimentTicket::new_c(
        "mel_energy_f32",
        "float mel_energy_f32(const float *a, int64_t n)",
        r#"
#include <stdint.h>
float mel_energy_f32(const float *a, int64_t n) {
    float acc = 0.0f;
    for (int64_t i = 0; i < n; i++) {
        float x = a[i];
        acc += x * x;
    }
    return acc;
}
"#,
        "simd",
    );
    ticket.max_fuzz_cases = 256;

    let mut cfg = EngineConfig::default();
    cfg.verify.fuzz_cases = 256;
    cfg.abba = AbbaConfig {
        warmup_rounds: 3,
        abba_rounds: 10,
        min_batch_ns: 100_000,
        array_len: 16_384,
        ..AbbaConfig::default()
    };

    let engine = SuperoptEngine::new(cfg);
    let outcome = engine
        .optimize_ticket(&ticket)
        .expect("Tier 1 f32 superopt failed");
    assert!(
        outcome.candidates_evaluated.iter().any(|c| {
            c.verification
                .as_ref()
                .map(|v| v.passed && v.wrong_acc == 0)
                .unwrap_or(false)
        }),
        "expected at least one verified WrongAcc==0 candidate for f32 energy kernel"
    );
    let best_speedup = outcome
        .candidates_evaluated
        .iter()
        .filter_map(|c| c.abba.as_ref().map(|a| a.speedup_ratio))
        .fold(0.0f64, f64::max);
    println!(
        "[Tier 1 ArrayF32Reduce] mel_energy_f32: {} candidates, best_speedup={:.2}x",
        outcome.candidates_evaluated.len(),
        best_speedup
    );
}

#[test]
fn test_tier1_bytes_scan_and_tier2_arena_bytes_transform_wrong_acc_zero() {
    let compiler = CompilerConfig::default();
    let vcfg = VerifyConfig {
        fuzz_cases: 256,
        ..VerifyConfig::default()
    };

    // Tier 1: BytesScanI64 (branchy baseline vs branchless candidate)
    let scan_base = r#"
#include <stdint.h>
int64_t count_json_braces(const uint8_t *buf, int64_t n) {
    int64_t cnt = 0;
    for (int64_t i = 0; i < n; i++) {
        if (buf[i] == '{' || buf[i] == '}') {
            cnt += 1;
        }
    }
    return cnt;
}
"#;
    let scan_cand = r#"
#include <stdint.h>
int64_t count_json_braces(const uint8_t * __restrict__ buf, int64_t n) {
    int64_t cnt = 0;
    #pragma clang loop vectorize(enable) interleave(enable)
    for (int64_t i = 0; i < n; i++) {
        uint8_t b = buf[i];
        cnt += (int64_t)((b == '{') | (b == '}'));
    }
    return cnt;
}
"#;
    let rep_scan = verify_sources(
        scan_base,
        scan_cand,
        SourceLang::C,
        "count_json_braces",
        KernelSignature::BytesScanI64,
        &compiler,
        &vcfg,
    )
    .expect("BytesScanI64 verify failed");
    assert!(rep_scan.passed && rep_scan.wrong_acc == 0);

    // Tier 2: ArenaBytesTransform (strip ASCII spaces, return -1 on out_cap overflow)
    let arena_base = r#"
#include <stdint.h>
int64_t strip_spaces(const uint8_t *in_buf, int64_t in_len, uint8_t *out_buf, int64_t out_cap) {
    int64_t w = 0;
    for (int64_t i = 0; i < in_len; i++) {
        uint8_t c = in_buf[i];
        if (c != ' ') {
            if (w >= out_cap) return -1;
            out_buf[w++] = c;
        }
    }
    return w;
}
"#;
    let arena_good = r#"
#include <stdint.h>
int64_t strip_spaces(const uint8_t * __restrict__ in_buf, int64_t in_len, uint8_t * __restrict__ out_buf, int64_t out_cap) {
    int64_t w = 0;
    for (int64_t i = 0; i < in_len; i++) {
        uint8_t c = in_buf[i];
        if (c == ' ') continue;
        if (w >= out_cap) return -1;
        out_buf[w] = c;
        w++;
    }
    return w;
}
"#;
    let rep_good = verify_sources(
        arena_base,
        arena_good,
        SourceLang::C,
        "strip_spaces",
        KernelSignature::ArenaBytesTransform,
        &compiler,
        &vcfg,
    )
    .expect("ArenaBytesTransform good verify failed");
    assert!(rep_good.passed && rep_good.wrong_acc == 0);

    // Fail-closed check: buggy candidate that ignores out_cap overflow MUST be rejected (`wrong_acc > 0`)!
    let arena_buggy = r#"
#include <stdint.h>
int64_t strip_spaces(const uint8_t *in_buf, int64_t in_len, uint8_t *out_buf, int64_t out_cap) {
    int64_t w = 0;
    for (int64_t i = 0; i < in_len; i++) {
        if (in_buf[i] != ' ') {
            if (w < out_cap) out_buf[w] = in_buf[i];
            w++;
        }
    }
    return w;
}
"#;
    let rep_buggy = verify_sources(
        arena_base,
        arena_buggy,
        SourceLang::C,
        "strip_spaces",
        KernelSignature::ArenaBytesTransform,
        &compiler,
        &vcfg,
    )
    .expect("ArenaBytesTransform buggy verify failed");
    assert!(!rep_buggy.passed && rep_buggy.wrong_acc > 0);
}
