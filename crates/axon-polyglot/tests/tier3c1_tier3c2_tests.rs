use std::path::Path;
use std::time::Instant;

use axon_polyglot::{
    canonicalize_json_keys, classify_tier3c1_signature, extract_balanced_json_object_swar,
    run_tier3c1_vec_f32_differential_abba, scan_sse_data_frames_swar, AsciiClassLut,
    Tier3C1Family,
};

fn ref_extract_balanced_json(bytes: &[u8], start: usize) -> Option<(usize, usize)> {
    let mut open = None;
    for i in start..bytes.len() {
        if bytes[i] == b'{' {
            open = Some(i);
            break;
        }
    }
    let open = open?;
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for i in open..bytes.len() {
        let b = bytes[i];
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else {
            match b {
                b'"' => in_str = true,
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some((open, i + 1));
                    }
                }
                _ => {}
            }
        }
    }
    None
}

#[test]
fn test_tier3c1_classification_and_real_raii_differential_abba() {
    assert_eq!(
        classify_tier3c1_signature(
            "Vec<f32> resample_48k_to_16k_mono(&self, input_48k: &[f32])",
            "resample_48k_to_16k_mono"
        ),
        Some(Tier3C1Family::MethodSelfF32Slice)
    );
    assert_eq!(
        classify_tier3c1_signature("Result<Vec<PyTok>> lex_python(src: &str)", "lex_python"),
        Some(Tier3C1Family::StrToVecOrResult)
    );
    assert_eq!(
        classify_tier3c1_signature(
            "Option<(usize, usize)> find_first_fn_params(source: &str)",
            "find_first_fn_params"
        ),
        Some(Tier3C1Family::StrToOption)
    );
    assert_eq!(
        classify_tier3c1_signature("void test_dummy()", "test_dummy"),
        None
    );

    let rustc = if Path::new("/root/.cargo/bin/rustc").exists() {
        Path::new("/root/.cargo/bin/rustc")
    } else {
        Path::new("rustc")
    };

    // Baseline: naive push-in-loop Vec<f32> without capacity + branchy clamp
    let base_code = r#"
pub fn audio_soft_clip(xs: &[f32]) -> Vec<f32> {
    let mut out = Vec::new();
    for i in 0..xs.len() {
        let v = xs[i];
        if v > 0.75 {
            out.push(0.75);
        } else if v < -0.75 {
            out.push(-0.75);
        } else {
            out.push(v * 1.125);
        }
    }
    out
}
"#;

    // Candidate: pre-allocated RAII Vec<f32> + branchless clamp
    let cand_code = r#"
pub fn audio_soft_clip(xs: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; xs.len()];
    for (o, &v) in out.iter_mut().zip(xs.iter()) {
        *o = if v > 0.75 { 0.75 } else if v < -0.75 { -0.75 } else { v * 1.125 };
    }
    out
}
"#;

    let rep = run_tier3c1_vec_f32_differential_abba(
        rustc,
        "audio_soft_clip",
        base_code,
        cand_code,
        64,
        8,
    )
    .expect("Tier 3C-1 harness failed");
    assert!(rep.passed && rep.wrong_acc == 0, "rep={rep:?}");
    assert!(rep.cases_verified >= 70);
    println!(
        "[Tier 3C-1 RAII Vec<f32>] audio_soft_clip: base={:.0}ns -> cand={:.0}ns | speedup={:.2}x | wrong_acc=0",
        rep.baseline_median_ns, rep.candidate_median_ns, rep.speedup_ratio
    );

    // Fail-closed check: buggy candidate must be caught (`wrong_acc == 1`)
    let buggy_code = r#"
pub fn audio_soft_clip(xs: &[f32]) -> Vec<f32> {
    vec![0.0f32; xs.len()]
}
"#;
    let rep_buggy = run_tier3c1_vec_f32_differential_abba(
        rustc,
        "audio_soft_clip",
        base_code,
        buggy_code,
        16,
        2,
    )
    .expect("Tier 3C-1 buggy harness failed");
    assert!(!rep_buggy.passed && rep_buggy.wrong_acc == 1);
}

#[test]
fn test_tier3c2_swar_json_canonicalizer_sse_and_lut() {
    // 1. Differential equivalence of SWAR balanced JSON extractor vs char-by-char reference
    let corpus = [
        r#"prefix {"a": 1, "b": "{\"nested}\": true}", "c": {"d": [1, 2, 3]}} trailing"#,
        r#"{"escaped_slash": "\\", "brace_in_str": "}}}}", "ok": 42}"#,
        r#"no braces here at all"#,
        r#"unterminated {"a": "hello"#,
    ];
    for s in corpus {
        let b = s.as_bytes();
        assert_eq!(
            extract_balanced_json_object_swar(b, 0),
            ref_extract_balanced_json(b, 0),
            "mismatch on {s}"
        );
    }

    // Performance check on a 64 KiB JSON payload with long string fields
    let big_str = "x".repeat(4096);
    let big_json = format!(
        "leading noise {{\"prompt\":\"{big_str}\",\"meta\":{{\"escaped\":\"a\\\"b\\\\c\",\"arr\":[1,2,3]}},\"tail\":\"{big_str}\"}} end"
    );
    let big_bytes = big_json.as_bytes();
    assert_eq!(
        extract_balanced_json_object_swar(big_bytes, 0),
        ref_extract_balanced_json(big_bytes, 0)
    );
    let t0 = Instant::now();
    for _ in 0..500 {
        std::hint::black_box(ref_extract_balanced_json(std::hint::black_box(big_bytes), 0));
    }
    let ref_us = t0.elapsed().as_micros();
    let t1 = Instant::now();
    for _ in 0..500 {
        std::hint::black_box(extract_balanced_json_object_swar(
            std::hint::black_box(big_bytes),
            0,
        ));
    }
    let swar_us = t1.elapsed().as_micros().max(1);
    println!(
        "[Tier 3C-2 SWAR JSON] ref={ref_us}us -> swar={swar_us}us | speedup={:.2}x",
        ref_us as f64 / swar_us as f64
    );

    // 2. Deterministic JSON key canonicalization (Signal #7 fix)
    let j1 = r#"{"z": 1, "a": {"d": 4, "b": 2}, "m": [{"k2": 2, "k1": 1}]}"#;
    let j2 = r#"{"a": {"b": 2, "d": 4}, "m": [{"k1": 1, "k2": 2}], "z": 1}"#;
    assert_eq!(canonicalize_json_keys(j1), canonicalize_json_keys(j2));
    assert_eq!(
        canonicalize_json_keys(j1).unwrap(),
        r#"{"a":{"b":2,"d":4},"m":[{"k1":1,"k2":2}],"z":1}"#
    );

    // 3. SWAR SSE frame scanner
    let sse = b"event: delta\ndata: {\"t\":1}\r\n\ndata: {\"t\":2}\ndata: [DONE]\n";
    let frames = scan_sse_data_frames_swar(sse);
    assert_eq!(frames.len(), 3);
    assert_eq!(frames[0], br#"{"t":1}"#);
    assert_eq!(frames[1], br#"{"t":2}"#);
    assert_eq!(frames[2], b"[DONE]");

    // 4. L1-resident branchless ASCII class LUT
    const LUT: AsciiClassLut = AsciiClassLut::compile_standard();
    let sample = b"   foo_bar123   ";
    let ws_end = LUT.scan_while(sample, 0, AsciiClassLut::WS);
    assert_eq!(ws_end, 3);
    let id_end = LUT.scan_while(sample, ws_end, AsciiClassLut::IDENT_CONT);
    assert_eq!(&sample[ws_end..id_end], b"foo_bar123");
}
