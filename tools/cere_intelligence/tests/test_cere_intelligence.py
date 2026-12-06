"""Comprehensive end-to-end pytest suite for the CERE 3-Tier Intelligence Suite."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tools.cere_intelligence import (
    DEFAULT_CERE_MATH_BIN,
    LIBRARY_A,
    LIBRARY_C,
    LIBRARY_D,
    CapabilityAsset,
    compute_content_sha256,
    load_asset_file,
    next_asset_id,
    validate_asset_id,
    write_asset_pair,
)
from tools.cere_intelligence.cere_math_mcp_server import (
    CereMathMCPServer,
    export_openai_tools,
)
from tools.cere_intelligence.tier1_local_causal_miner import (
    AlignmentGateError,
    CausalMediationAnalyzer,
    ConceptGapProfiler,
    ProbeOutcome,
    ProcrustesRidgeAligner,
    load_activation_npz,
    main as tier1_main,
    save_activation_npz,
)
from tools.cere_intelligence.tier2_layer_stream_probe import (
    LayerStreamRunner,
    bf16_bytes_to_f32,
    build_layer_stream_plan,
    f32_to_bf16_bytes,
    main as tier2_main,
    pread_tensor_as_f32,
    read_safetensors_header_pread,
    write_safetensors_file,
)
from tools.cere_intelligence.tier3_verified_extractor import (
    CodeCandidate,
    CognitiveTrace,
    KnowledgeCandidate,
    MathCandidate,
    Tier3VerifiedExtractor,
    WorkflowStep,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# 1. Shared Package Metadata & Capability Asset Schema Tests
# ---------------------------------------------------------------------------


def test_capability_asset_schema_roundtrip(tmp_path: Path) -> None:
    assert validate_asset_id("CERE-MATH-0001")
    assert validate_asset_id("CERE-COG-0042")
    assert validate_asset_id("CERE-KNOW-0100")
    assert not validate_asset_id("BAD-0001")

    asset_id = next_asset_id(LIBRARY_A, registry_dir=tmp_path)
    assert asset_id == "CERE-MATH-0001"

    asset = CapabilityAsset(
        asset_id=asset_id,
        library=LIBRARY_A,
        name="nonnegative_sum_invariant",
        domain="linear_integer_arithmetic",
        description="Sum of two non-negative integers is non-negative",
        donor_model="Qwen/Qwen3.8-27B",
        target_compatibility=["inkling-2-mini", "gpt-oss-20b"],
        verification_status="z3_proved",
        verification_evidence={"raw_verdict": "unsat", "wall_ms": 9},
        payload={"lane": "z3", "smt2": "(check-sat)"},
        tags=["math", "smt2"],
    )
    assert asset.is_verified
    assert asset.provenance["content_sha256"].startswith("sha256:")

    json_path, yaml_path = write_asset_pair(asset, tmp_path)
    assert json_path.is_file() and yaml_path.is_file()

    loaded_json = load_asset_file(json_path)
    loaded_yaml = load_asset_file(yaml_path)
    assert loaded_json.asset_id == "CERE-MATH-0001"
    assert loaded_yaml.asset_id == "CERE-MATH-0001"
    assert loaded_json.provenance["content_sha256"] == loaded_yaml.provenance["content_sha256"]
    assert next_asset_id(LIBRARY_A, registry_dir=tmp_path) == "CERE-MATH-0002"
    assert compute_content_sha256({"b": 2, "a": 1}) == compute_content_sha256({"a": 1, "b": 2})


# ---------------------------------------------------------------------------
# 2. Tier-1 Local Causal Miner (Stages 4, 5, 7, 11)
# ---------------------------------------------------------------------------


def test_tier1_stage4_concept_gap_profiler(tmp_path: Path) -> None:
    outcomes = [
        # Factual knowledge gap: target fails 1-step factual recall probes, passes multi-step once given formula
        ProbeOutcome("f1", "math", "euler_totient_table", "factual", True, False, 1.0, 0.0, 1),
        ProbeOutcome("f2", "math", "euler_totient_table", "factual", True, False, 1.0, 0.0, 1),
        ProbeOutcome("f3", "math", "euler_totient_table", "factual", True, False, 1.0, 0.0, 1),
        ProbeOutcome("f4", "math", "euler_totient_table", "multi_step", True, True, 1.0, 1.0, 3),
        # Multi-step computational gap: target knows base fact, fails multi-step proofs/code
        ProbeOutcome("m1", "math", "modular_inverse_chain", "factual", True, True, 1.0, 1.0, 1),
        ProbeOutcome("m2", "math", "modular_inverse_chain", "multi_step", True, False, 1.0, 0.0, 5),
        ProbeOutcome("m3", "math", "modular_inverse_chain", "multi_step", True, False, 1.0, 0.0, 6),
        ProbeOutcome("m4", "math", "modular_inverse_chain", "formal", True, False, 1.0, 0.0, 4),
        # No gap: target matches donor
        ProbeOutcome("n1", "coding", "binary_search", "code", True, True, 1.0, 1.0, 2),
        ProbeOutcome("n2", "coding", "binary_search", "code", True, True, 1.0, 1.0, 2),
    ]
    report = ConceptGapProfiler().profile(
        outcomes, donor_model="Qwen3.8-27B", target_model="Inkling-2-Mini"
    )
    assert report.total_probes == 10
    assert report.overall_donor_pass_rate == pytest.approx(1.0)
    assert report.overall_target_pass_rate == pytest.approx(0.4)
    assert report.overall_gap_rate == pytest.approx(0.6)

    by_name = {c.concept: c for c in report.all_concepts}
    assert by_name["euler_totient_table"].gap_classification == "factual_knowledge_gap"
    assert by_name["euler_totient_table"].recommended_library == "D_knowledge"
    assert by_name["modular_inverse_chain"].gap_classification == "multi_step_computational_gap"
    assert by_name["modular_inverse_chain"].recommended_library == "A_mathematical"
    assert by_name["binary_search"].gap_classification == "no_gap"
    assert len(report.missing_concepts) == 2

    # CLI round-trip
    in_json = tmp_path / "outcomes.json"
    out_json = tmp_path / "gap_report.json"
    in_json.write_text(
        json.dumps([o.__dict__ for o in outcomes], indent=2), encoding="utf-8"
    )
    rc = tier1_main(["--mode", "gap-profile", "--input", str(in_json), "--out", str(out_json)])
    assert rc == 0
    cli_rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(cli_rep["missing_concepts"]) == 2


def test_tier1_stages5_7_causal_localization_layer_and_head(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    n_probes, n_layers, d_model = 60, 6, 32
    labels = np.array([i < 30 for i in range(n_probes)], dtype=bool)
    clean = rng.normal(0.0, 0.5, size=(n_probes, n_layers, d_model))
    corrupted = rng.normal(0.0, 0.5, size=(n_probes, n_layers, d_model))

    # Plant strong coherent causal direction exclusively in layer 3
    planted_dir = rng.normal(0.0, 1.0, size=(d_model,))
    planted_dir /= np.linalg.norm(planted_dir)
    clean[labels, 3, :] += 4.0 * planted_dir
    clean[~labels, 3, :] -= 1.0 * planted_dir

    # Save & reload via .npz
    npz_path = tmp_path / "acts.npz"
    save_activation_npz(npz_path, clean, labels, corrupted_activations=corrupted)
    loaded = load_activation_npz(npz_path)

    analyzer = CausalMediationAnalyzer(seed=7)
    report = analyzer.analyze(
        loaded["clean_activations"],
        loaded["probe_labels"],
        corrupted_activations=loaded["corrupted_activations"],
        donor_model="Qwen3.8-27B",
        concept="modular_arithmetic",
    )
    assert report.top_component is not None
    assert report.top_component["layer"] == 3
    assert report.top_component["identifiable"] is True
    assert report.top_component["cie"] > 0.35
    assert report.top_component["snr"] > 4.0
    assert report.top_component["coherence"] > 0.90
    assert report.top_component["welch_p"] < 1e-6
    assert report.identifiable_layers == [3]

    # Verify recovered steering direction aligns with planted unit vector
    recovered = np.array(report.steering_directions["L3"], dtype=np.float64)
    assert abs(float(np.dot(recovered, planted_dir))) > 0.95

    # Per-head 4D localization test: plant signal in (layer=1, head=2)
    n_heads, d_head = 4, 16
    clean_4d = rng.normal(0.0, 0.4, size=(n_probes, 3, n_heads, d_head))
    head_dir = rng.normal(0.0, 1.0, size=(d_head,))
    head_dir /= np.linalg.norm(head_dir)
    clean_4d[labels, 1, 2, :] += 3.5 * head_dir
    rep_4d = analyzer.analyze(clean_4d, labels, donor_model="GPT-OSS-20B", concept="induction_head")
    assert rep_4d.num_heads == 4
    assert rep_4d.top_component is not None
    assert rep_4d.top_component["layer"] == 1
    assert rep_4d.top_component["head"] == 2
    assert rep_4d.top_component["identifiable"] is True

    # CLI test
    out_json = tmp_path / "causal.json"
    rc = tier1_main(["--mode", "causal-localize", "--input", str(npz_path), "--out", str(out_json)])
    assert rc == 0
    cli_rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert cli_rep["identifiable_layers"] == [3]


def test_tier1_stage11_procrustes_ridge_exact_and_fail_closed(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)

    # Case A: Planted square orthogonal rotation Q ∈ O(32) -> R^2 > 0.99, cos > 0.99, norm ≈ 1.0
    n_samples, d = 250, 32
    h_donor = rng.normal(0.0, 1.0, size=(n_samples, d)) + 0.5
    q_mat, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d, d)))
    h_target = h_donor @ q_mat.T

    aligner = ProcrustesRidgeAligner(train_ratio=0.80, ridge_lambda=1e-4, seed=42)
    res_sq = aligner.fit(h_donor, h_target, donor_model="Qwen3.8-27B", target_model="Inkling-2-Mini")
    assert res_sq.passed is True
    assert res_sq.status == "verified_alignment"
    assert res_sq.fail_closed_reason is None
    assert res_sq.num_train == 200 and res_sq.num_heldout == 50
    assert res_sq.heldout_r2 > 0.99
    assert res_sq.heldout_mean_cosine > 0.99
    assert 0.97 <= res_sq.norm_preservation_ratio <= 1.03

    # Verify projection + save_npz succeeds on verified alignment
    projected = res_sq.project(h_donor[:5])
    assert np.allclose(projected, h_target[:5], atol=1e-2)
    saved = res_sq.save_npz(tmp_path / "w_align.npz")
    assert saved.is_file()

    # Case B: Rectangular planted semi-orthogonal projection (d_donor=48 -> d_target=24)
    h_d_rect = rng.normal(0.0, 1.0, size=(300, 48))
    q_rect_full, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(48, 48)))
    q_rect = q_rect_full[:24, :]  # (24, 48), orthonormal rows
    h_t_rect = h_d_rect @ q_rect.T
    res_rect = aligner.fit(h_d_rect, h_t_rect)
    assert res_rect.passed is True
    assert res_rect.heldout_r2 > 0.99
    assert res_rect.heldout_mean_cosine > 0.99

    # Case C: Pure independent noise -> MUST FAIL CLOSED (heldout_mean_cosine < 0.70)
    h_noise_d = rng.normal(0.0, 1.0, size=(200, 32))
    h_noise_t = rng.normal(0.0, 1.0, size=(200, 32))
    res_noise = aligner.fit(h_noise_d, h_noise_t)
    assert res_noise.passed is False
    assert res_noise.status == "rejected_low_alignment"
    assert res_noise.heldout_mean_cosine < 0.70
    assert res_noise.fail_closed_reason is not None

    with pytest.raises(AlignmentGateError):
        res_noise.project(h_noise_d[:4])
    with pytest.raises(AlignmentGateError):
        res_noise.save_npz(tmp_path / "blocked.npz")

    # CLI must return non-zero (2) on fail-closed noise alignment
    noise_npz = tmp_path / "noise_pair.npz"
    np.savez(noise_npz, h_donor=h_noise_d, h_target=h_noise_t)
    out_noise = tmp_path / "noise_report.json"
    rc = tier1_main(["--mode", "procrustes-align", "--input", str(noise_npz), "--out", str(out_noise)])
    assert rc == 2
    assert json.loads(out_noise.read_text(encoding="utf-8"))["passed"] is False


# ---------------------------------------------------------------------------
# 3. Tier-2 Zero-OOM 1-Layer SafeTensors Streaming Probe (Stages 5 & 7)
# ---------------------------------------------------------------------------


def _build_synthetic_moe_checkpoint(ckpt_dir: Path) -> Path:
    """Create a realistic 3-shard, 4-layer MoE SafeTensors checkpoint with BF16 & F32."""
    rng = np.random.default_rng(77)
    d_model = 16
    d_ff = 24
    n_layers = 4
    n_experts = 4
    top_k = 2
    n_heads = 4
    n_kv_heads = 2

    config = {
        "model_type": "synthetic_moe",
        "architectures": ["SyntheticMoEForCausalLM"],
        "hidden_size": d_model,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": d_model // n_heads,
        "num_local_experts": n_experts,
        "num_experts_per_tok": top_k,
        "rms_norm_eps": 1e-6,
    }
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    shard_tensors: dict[str, dict[str, tuple[np.ndarray, str]]] = {
        "model-00001-of-00003.safetensors": {},
        "model-00002-of-00003.safetensors": {},
        "model-00003-of-00003.safetensors": {},
    }
    shard_tensors["model-00001-of-00003.safetensors"]["model.embed_tokens.weight"] = (
        rng.normal(0.0, 0.02, size=(64, d_model)).astype(np.float32),
        "BF16",
    )
    shard_tensors["model-00003-of-00003.safetensors"]["lm_head.weight"] = (
        rng.normal(0.0, 0.02, size=(64, d_model)).astype(np.float32),
        "BF16",
    )

    for layer in range(n_layers):
        shard_name = (
            "model-00001-of-00003.safetensors"
            if layer == 0
            else "model-00002-of-00003.safetensors"
            if layer in (1, 2)
            else "model-00003-of-00003.safetensors"
        )
        prefix = f"model.layers.{layer}"
        bucket = shard_tensors[shard_name]
        bucket[f"{prefix}.input_layernorm.weight"] = (np.ones((d_model,), dtype=np.float32), "F32")
        bucket[f"{prefix}.post_attention_layernorm.weight"] = (np.ones((d_model,), dtype=np.float32), "F32")
        bucket[f"{prefix}.self_attn.q_proj.weight"] = (
            rng.normal(0.0, 0.1, size=(d_model, d_model)).astype(np.float32),
            "BF16",
        )
        bucket[f"{prefix}.self_attn.k_proj.weight"] = (
            rng.normal(0.0, 0.1, size=(d_model // 2, d_model)).astype(np.float32),
            "BF16",
        )
        bucket[f"{prefix}.self_attn.v_proj.weight"] = (
            rng.normal(0.0, 0.1, size=(d_model // 2, d_model)).astype(np.float32),
            "BF16",
        )
        bucket[f"{prefix}.self_attn.o_proj.weight"] = (
            rng.normal(0.0, 0.1, size=(d_model, d_model)).astype(np.float32),
            "BF16",
        )

        # Layer 0: strongly specialized router (expert 1 heavily favored -> low entropy)
        # Layer 1: near-uniform router (all experts balanced -> high normalized entropy)
        if layer == 0:
            router_w = np.zeros((n_experts, d_model), dtype=np.float32)
            router_b = np.array([-4.0, 8.0, -4.0, -4.0], dtype=np.float32)
        elif layer == 1:
            router_w = rng.normal(0.0, 0.01, size=(n_experts, d_model)).astype(np.float32)
            router_b = np.zeros((n_experts,), dtype=np.float32)
        else:
            router_w = rng.normal(0.0, 0.4, size=(n_experts, d_model)).astype(np.float32)
            router_b = np.zeros((n_experts,), dtype=np.float32)

        bucket[f"{prefix}.mlp.router.weight"] = (router_w, "BF16")
        bucket[f"{prefix}.mlp.router.bias"] = (router_b, "F32")

        for exp_id in range(n_experts):
            ep = f"{prefix}.mlp.experts.{exp_id}"
            bucket[f"{ep}.gate_proj.weight"] = (
                rng.normal(0.0, 0.12, size=(d_ff, d_model)).astype(np.float32),
                "BF16",
            )
            bucket[f"{ep}.up_proj.weight"] = (
                rng.normal(0.0, 0.12, size=(d_ff, d_model)).astype(np.float32),
                "BF16",
            )
            bucket[f"{ep}.down_proj.weight"] = (
                rng.normal(0.0, 0.12, size=(d_model, d_ff)).astype(np.float32),
                "BF16",
            )

    weight_map: dict[str, str] = {}
    for shard_name, tensors in shard_tensors.items():
        write_safetensors_file(ckpt_dir / shard_name, tensors)
        for tname in tensors:
            weight_map[tname] = shard_name

    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    return ckpt_dir


def test_tier2_bf16_roundtrip_and_zero_mmap_pread(tmp_path: Path) -> None:
    arr = np.array([[1.5, -2.25, 0.0, 3.125], [100.0, -0.0625, 42.5, -7.75]], dtype=np.float32)
    decoded = bf16_bytes_to_f32(f32_to_bf16_bytes(arr), arr.shape)
    assert np.allclose(decoded, arr, rtol=1e-2, atol=1e-3)

    shard = tmp_path / "test.safetensors"
    write_safetensors_file(shard, {"w": (arr, "BF16")})
    header, data_start = read_safetensors_header_pread(shard)
    assert "w" in header
    assert data_start > 8


def test_tier2_layer_stream_plan_and_moe_probe(tmp_path: Path) -> None:
    ckpt_dir = _build_synthetic_moe_checkpoint(tmp_path / "moe_ckpt")
    plan = build_layer_stream_plan(ckpt_dir, batch_size=4, seq_len=8)

    assert plan.num_layers == 4
    assert plan.shard_count == 3
    assert plan.hidden_size == 16
    assert plan.num_experts == 4
    assert plan.num_experts_per_tok == 2
    assert plan.peak_resident_vram_gb == pytest.approx(
        plan.max_single_layer_gb + plan.activation_buffer_gb, abs=1e-6
    )
    assert plan.vram_reduction_factor > 1.5
    assert plan.layers[0].shard_files == ["model-00001-of-00003.safetensors"]
    assert plan.layers[1].shard_files == ["model-00002-of-00003.safetensors"]
    assert all(layer.has_moe_router for layer in plan.layers)

    # Verify single tensor pread directly
    router_loc = plan.tensor_locations["model.layers.0.mlp.router.bias"]
    router_bias = pread_tensor_as_f32(ckpt_dir, router_loc)
    assert router_bias.shape == (4,)
    assert router_bias[1] == pytest.approx(8.0)

    # Stream all 4 layers over diagnostic probe activations
    rng = np.random.default_rng(99)
    probes = rng.normal(0.0, 1.0, size=(4, 8, 16)).astype(np.float32)
    runner = LayerStreamRunner(plan, backend="numpy")
    report, final_h = runner.run_probe(probes, probe_groups=["math", "math", "code", "code"])

    assert final_h.shape == probes.shape
    assert np.all(np.isfinite(final_h))
    assert len(report.layer_metrics) == 4
    assert report.peak_loaded_layer_bytes <= plan.max_single_layer_bytes
    assert all(m.freed_after_layer for m in report.layer_metrics)
    assert all(m.residual_delta_norm > 0.0 for m in report.layer_metrics)

    # Layer 0 had strongly specialized router (expert 1 dominated -> low entropy)
    m0 = report.layer_metrics[0]
    m1 = report.layer_metrics[1]
    assert m0.router_normalized_entropy is not None and m0.router_normalized_entropy < 0.05
    assert m0.top_k_expert_counts[1] == 4 * 8  # every token selects expert 1 in top-2
    assert "math" in m0.group_top_experts and m0.group_top_experts["math"][0] == 1

    # Layer 1 had near-uniform router -> high normalized entropy
    assert m1.router_normalized_entropy is not None and m1.router_normalized_entropy > 0.95
    assert m1.active_expert_count >= 3

    # CLI test for both plan & probe modes
    plan_out = tmp_path / "plan.json"
    probe_out = tmp_path / "probe.json"
    assert tier2_main(["--checkpoint", str(ckpt_dir), "--mode", "plan", "--out", str(plan_out)]) == 0
    assert (
        tier2_main(
            [
                "--checkpoint",
                str(ckpt_dir),
                "--mode",
                "probe",
                "--batch-size",
                "2",
                "--seq-len",
                "6",
                "--layers",
                "0,1",
                "--out",
                str(probe_out),
            ]
        )
        == 0
    )
    assert len(json.loads(probe_out.read_text(encoding="utf-8"))["layer_metrics"]) == 2


def test_tier2_real_nas_gpt_oss_20b_plan_if_available() -> None:
    nas_ckpt = Path("/mnt/nas/Models/hf-research/openai--gpt-oss-20b")
    if not (nas_ckpt / "config.json").is_file():
        pytest.skip("NAS gpt-oss-20b checkpoint not mounted")
    plan = build_layer_stream_plan(nas_ckpt, batch_size=2, seq_len=64)
    assert plan.num_layers == 24
    assert plan.shard_count == 3
    assert plan.max_single_layer_gb < 2.0
    assert plan.peak_resident_vram_gb < 2.5
    assert plan.vram_reduction_factor > 10.0


# ---------------------------------------------------------------------------
# 4. Tier-3 Independent Verification & Asset Extraction (Live cere-math!)
# ---------------------------------------------------------------------------


VALID_SMT2 = """(set-logic QF_LIA)
(declare-const x Int)
(declare-const y Int)
; Prove: (x >= 0 and y >= 0) => (x + y >= 0) by refuting its negation
(assert (not (=> (and (>= x 0) (>= y 0)) (>= (+ x y) 0))))
(check-sat)
"""

FALSE_SMT2 = """(set-logic QF_LIA)
(declare-const x Int)
; False donor claim: (x >= 0) => (x > 10); Z3 must find counterexample (sat)
(assert (not (=> (>= x 0) (> x 10))))
(check-sat)
"""

VALID_CBMC_C = """#include <assert.h>
#include <stdint.h>
int main(void) {
    uint32_t a = 100u;
    uint32_t b = 250u;
    uint32_t s = a + b;
    assert(s == 350u);
    assert(s >= a && s >= b);
    return 0;
}
"""

INVALID_CBMC_C = """#include <assert.h>
int main(void) {
    int x = 3;
    assert(x > 10);
    return 0;
}
"""


@pytest.mark.skipif(
    not DEFAULT_CERE_MATH_BIN.is_file(),
    reason="live cere-math binary not found",
)
def test_tier3_live_cere_math_z3_cbmc_and_libraries_acd(tmp_path: Path) -> None:
    registry = tmp_path / "registry"
    dpo_jsonl = tmp_path / "dpo_pairs.jsonl"
    extractor = Tier3VerifiedExtractor(registry_dir=registry, cere_math_bin=DEFAULT_CERE_MATH_BIN)

    # 1. Valid Z3 invariant -> z3_proved + emits CERE-MATH-0001.json/.yaml
    valid_math = MathCandidate(
        claim_id="m-valid",
        name="nonnegative_addition_closure",
        domain="linear_integer_arithmetic",
        donor_model="DeepSeek-R1-671B",
        statement="For all integers x, y >= 0, x + y >= 0.",
        lane="z3",
        source_code=VALID_SMT2,
    )
    # 2. False donor claim -> MUST BE REJECTED (rejected_unverified)
    false_math = MathCandidate(
        claim_id="m-false",
        name="bogus_lower_bound_claim",
        domain="linear_integer_arithmetic",
        donor_model="hallucinating-donor",
        statement="Every non-negative integer is greater than 10.",
        lane="z3",
        source_code=FALSE_SMT2,
    )
    # 3. Valid CBMC C invariant -> cbmc_bounded_safe
    valid_cbmc = MathCandidate(
        claim_id="c-valid",
        name="uint32_bounded_sum_safe",
        domain="systems_bounds",
        donor_model="Qwen3.8-27B",
        statement="Bounded uint32 addition has no overflow and preserves monotonicity.",
        lane="cbmc",
        source_code=VALID_CBMC_C,
    )
    # 4. Invalid CBMC C assertion -> MUST BE REJECTED
    invalid_cbmc = MathCandidate(
        claim_id="c-bad",
        name="broken_c_assertion",
        domain="systems_bounds",
        donor_model="hallucinating-donor",
        statement="3 > 10",
        lane="cbmc",
        source_code=INVALID_CBMC_C,
    )

    # 5. Sandboxed Python code (1 passing, 1 failing)
    good_code = CodeCandidate(
        claim_id="code-good",
        name="extended_gcd",
        domain="number_theory",
        donor_model="Kimi-K2-1T",
        language="python",
        source_code=(
            "def egcd(a, b):\n"
            "    if b == 0:\n"
            "        return a, 1, 0\n"
            "    g, x, y = egcd(b, a % b)\n"
            "    return g, y, x - (a // b) * y\n"
        ),
        test_code=(
            "g, x, y = egcd(240, 46)\n"
            "assert g == 2 and 240 * x + 46 * y == g\n"
        ),
    )
    bad_code = CodeCandidate(
        claim_id="code-bad",
        name="broken_gcd",
        domain="number_theory",
        donor_model="hallucinating-donor",
        language="python",
        source_code="def egcd(a, b): return 999, 0, 0\n",
        test_code="g, x, y = egcd(240, 46)\nassert g == 2\n",
    )

    # 6. Library C cognitive workflow (1 valid positive delta, 1 rejected negative delta)
    good_cog = CognitiveTrace(
        trace_id="cog-good",
        name="smt_counterexample_repair_loop",
        domain="formal_verification",
        donor_model="DeepSeek-R1-671B",
        problem_class="loop_invariant_synthesis",
        description="Decompose invariant, query Z3, repair from counterexample model, re-verify.",
        steps=[
            WorkflowStep("decomposition", "Split safety condition into base & inductive clauses", "clauses_enumerated"),
            WorkflowStep("invariant_check", "Encode negated invariant in SMT2 and call cere_verify_smt2", "solver_verdict_received", "cere_verify_smt2"),
            WorkflowStep("counterexample_repair", "Strengthen invariant using sat witness", "candidate_updated"),
            WorkflowStep("verification_strategy", "Confirm unsat with zero timeouts", "z3_proved"),
        ],
        baseline_pass_rate=0.45,
        workflow_pass_rate=0.80,
        n_eval_tasks=20,
        failure_recovery_rate=0.72,
    )
    bad_cog = CognitiveTrace(
        trace_id="cog-bad",
        name="no_lift_workflow",
        domain="formal_verification",
        donor_model="weak-donor",
        problem_class="loop_invariant_synthesis",
        description="Unverified guess.",
        steps=[WorkflowStep("decomposition", "Guess answer", "done")],
        baseline_pass_rate=0.50,
        workflow_pass_rate=0.48,
        n_eval_tasks=20,
    )

    # 7. Library D knowledge (1 Z3-backed verified, 1 unverified prose rejected)
    good_know = KnowledgeCandidate(
        claim_id="know-good",
        concept="nonnegative_int_monoid",
        domain="algebra",
        donor_model="Qwen3.8-27B",
        statement="Non-negative integers are closed under addition.",
        verification_lane="z3",
        verification_artifact=VALID_SMT2,
    )
    bad_know = KnowledgeCandidate(
        claim_id="know-unverified",
        concept="unbacked_prose_claim",
        domain="algebra",
        donor_model="hallucinating-donor",
        statement="Trust me, this theorem is true without proof.",
        verification_lane="none",
        verification_artifact="",
    )

    summary = extractor.run_batch(
        math_candidates=[valid_math, false_math, valid_cbmc, invalid_cbmc],
        code_candidates=[good_code, bad_code],
        cognitive_traces=[good_cog, bad_cog],
        knowledge_candidates=[good_know, bad_know],
        persist=True,
        dpo_out_jsonl=dpo_jsonl,
    )

    assert summary["total_candidates"] == 10
    assert summary["verified_count"] == 5
    assert summary["rejected_count"] == 5

    by_id = {row["claim_id"]: row for row in summary["outcomes"]}
    assert by_id["m-valid"]["verified"] is True
    assert by_id["m-valid"]["verification_status"] == "z3_proved"
    assert by_id["m-valid"]["asset_id"].startswith("CERE-MATH-")
    assert by_id["m-false"]["verified"] is False
    assert by_id["m-false"]["verification_status"] == "rejected_unverified"
    assert by_id["m-false"]["asset_id"] is None

    assert by_id["c-valid"]["verified"] is True
    assert by_id["c-valid"]["verification_status"] == "cbmc_bounded_safe"
    assert by_id["c-bad"]["verified"] is False

    assert by_id["code-good"]["verified"] is True
    assert by_id["code-good"]["verification_status"] == "compiler_and_tests_passed"
    assert by_id["code-bad"]["verified"] is False

    assert by_id["cog-good"]["verified"] is True
    assert by_id["cog-good"]["asset_id"].startswith("CERE-COG-")
    assert by_id["cog-bad"]["verified"] is False

    assert by_id["know-good"]["verified"] is True
    assert by_id["know-good"]["asset_id"].startswith("CERE-KNOW-")
    assert by_id["know-unverified"]["verified"] is False

    # Verify JSON + YAML asset files were emitted ONLY for verified candidates
    json_assets = sorted(registry.glob("*.json"))
    yaml_assets = sorted(registry.glob("*.yaml"))
    assert len(json_assets) == 5
    assert len(yaml_assets) == 5

    # Verify RLVR/DPO JSONL pairs
    dpo_lines = [json.loads(line) for line in dpo_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(dpo_lines) == 4  # 2 math + 1 code + 1 cognitive
    assert all(rec["reward_chosen"] > rec["reward_rejected"] for rec in dpo_lines)


# ---------------------------------------------------------------------------
# 5. Library A Live MCP Server + OpenAI Tool-Calling Bridge
# ---------------------------------------------------------------------------


def test_mcp_openai_export_and_protocol_handlers(tmp_path: Path) -> None:
    openai_tools = export_openai_tools()
    tool_names = {t["function"]["name"] for t in openai_tools}
    assert tool_names == {
        "cere_verify_smt2",
        "cere_verify_c_cbmc",
        "cere_audit_checkpoint",
        "cere_mine_plan",
        "cere_registry_search",
    }
    for t in openai_tools:
        assert t["type"] == "function"
        assert "parameters" in t["function"]

    # Populate a test registry with two assets
    registry = tmp_path / "registry"
    write_asset_pair(
        CapabilityAsset(
            asset_id="CERE-MATH-0001",
            library=LIBRARY_A,
            name="nonnegative_sum",
            domain="arithmetic",
            description="Z3-proved non-negative integer sum closure",
            donor_model="DeepSeek-R1",
            target_compatibility=["inkling-2-mini", "qwen3.8-27b"],
            verification_status="z3_proved",
            tags=["z3", "invariant"],
        ),
        registry,
    )
    write_asset_pair(
        CapabilityAsset(
            asset_id="CERE-COG-0001",
            library=LIBRARY_C,
            name="counterexample_repair",
            domain="formal_verification",
            description="Iterative counterexample-guided invariant strengthening",
            donor_model="DeepSeek-R1",
            target_compatibility=["qwen3.8-27b"],
            verification_status="empirical_verified",
            tags=["workflow", "repair"],
        ),
        registry,
    )

    server = CereMathMCPServer(cere_math_bin=DEFAULT_CERE_MATH_BIN, registry_dir=registry)

    # initialize
    init_resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "cere-math-library-a"
    assert "tools" in init_resp["result"]["capabilities"]

    # notifications/initialized -> None
    assert server.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    # tools/list
    list_resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert list_resp is not None
    assert len(list_resp["result"]["tools"]) == 5

    # tools/call: cere_registry_search filtered by library + target_model
    search_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "cere_registry_search",
                "arguments": {
                    "library": "A_mathematical",
                    "query": "nonnegative",
                    "target_model": "inkling-2-mini",
                },
            },
        }
    )
    assert search_resp is not None
    assert search_resp["result"]["isError"] is False
    search_payload = search_resp["result"]["structuredContent"]
    assert search_payload["total_matches"] == 1
    assert search_payload["assets"][0]["asset_id"] == "CERE-MATH-0001"

    # Validation / security checks: invalid lane, unknown tool, missing dir
    bad_lane = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "cere_verify_smt2", "arguments": {"smt2_code": "(check-sat)", "lane": "bash"}},
        }
    )
    assert bad_lane is not None and bad_lane["error"]["code"] == -32602

    unknown_tool = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "exec_shell", "arguments": {}},
        }
    )
    assert unknown_tool is not None and unknown_tool["error"]["code"] == -32601

    missing_ckpt = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "cere_audit_checkpoint",
                "arguments": {"checkpoint_dir": str(tmp_path / "does_not_exist")},
            },
        }
    )
    assert missing_ckpt is not None and missing_ckpt["error"]["code"] == -32602


@pytest.mark.skipif(
    not DEFAULT_CERE_MATH_BIN.is_file(),
    reason="live cere-math binary not found",
)
def test_mcp_live_z3_cbmc_and_stdio_subprocess(tmp_path: Path) -> None:
    registry = tmp_path / "registry"
    write_asset_pair(
        CapabilityAsset(
            asset_id="CERE-MATH-0001",
            library=LIBRARY_A,
            name="live_test_invariant",
            domain="arithmetic",
            description="Test asset for stdio MCP search",
            donor_model="Qwen3.8-27B",
            target_compatibility=["inkling-2-mini"],
            verification_status="z3_proved",
            tags=["z3"],
        ),
        registry,
    )

    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "cere_verify_smt2",
                "arguments": {"smt2_code": VALID_SMT2, "lane": "z3"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "cere_verify_smt2",
                "arguments": {"smt2_code": FALSE_SMT2, "lane": "z3"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "cere_verify_c_cbmc",
                "arguments": {"c_code": VALID_CBMC_C},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "cere_registry_search",
                "arguments": {"query": "live_test_invariant"},
            },
        },
    ]

    stdin_payload = "\n".join(json.dumps(req) for req in requests) + "\n"
    server_script = REPO_ROOT / "tools" / "cere_intelligence" / "cere_math_mcp_server.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(server_script),
            "--cere-math-bin",
            str(DEFAULT_CERE_MATH_BIN),
            "--registry-dir",
            str(registry),
        ],
        input=stdin_payload,
        capture_output=True,
        text=True,
        timeout=60,
        shell=False,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    responses = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert len(responses) == 6  # notification produces no response

    by_id = {resp["id"]: resp for resp in responses}
    assert by_id[1]["result"]["protocolVersion"] == "2024-11-05"
    assert len(by_id[2]["result"]["tools"]) == 5

    # id=3: valid SMT2 -> live Z3 proved
    z3_ok = by_id[3]["result"]["structuredContent"]
    assert z3_ok["verified"] is True
    assert z3_ok["verification_status"] == "z3_proved"
    assert z3_ok["raw_verdict"] == "unsat"
    assert z3_ok["proof_artifact_digest"].startswith("sha256:")

    # id=4: false SMT2 -> live Z3 refuted
    z3_bad = by_id[4]["result"]["structuredContent"]
    assert z3_bad["verified"] is False
    assert z3_bad["verification_status"] == "rejected_unverified"
    assert z3_bad["raw_verdict"] == "sat"

    # id=5: valid C -> live CBMC bounded_safe
    cbmc_ok = by_id[5]["result"]["structuredContent"]
    assert cbmc_ok["verified"] is True
    assert cbmc_ok["verification_status"] == "cbmc_bounded_safe"

    # id=6: registry search returns CERE-MATH-0001
    reg_res = by_id[6]["result"]["structuredContent"]
    assert reg_res["total_matches"] == 1
    assert reg_res["assets"][0]["asset_id"] == "CERE-MATH-0001"


def test_mcp_dynamic_synthesized_tools_loading_isolated_exec_and_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib

    synth_dir = tmp_path / "synthesized_tools"
    synth_dir.mkdir(parents=True, exist_ok=True)

    good_mod = synth_dir / "cere_synth_test_adder.py"
    good_mod.write_text(
        "def add_checked(a: int, b: int) -> dict:\n"
        "    return {'sum': int(a) + int(b), 'ok': True}\n",
        encoding="utf-8",
    )
    good_sha = "sha256:" + hashlib.sha256(good_mod.read_bytes()).hexdigest()

    slow_mod = synth_dir / "cere_synth_slow_tool.py"
    slow_mod.write_text(
        "import time\n"
        "def hang_briefly() -> dict:\n"
        "    time.sleep(2.0)\n"
        "    return {'done': True}\n",
        encoding="utf-8",
    )
    slow_sha = "sha256:" + hashlib.sha256(slow_mod.read_bytes()).hexdigest()

    tampered_mod = synth_dir / "cere_synth_tampered.py"
    tampered_mod.write_text("def bad() -> dict:\n    return {'bad': True}\n", encoding="utf-8")

    manifest_path = tmp_path / "synthesized_mcp_tools.json"
    manifest_payload = {
        "schema": "cere.intelligence.synthesized_mcp_tools/v1",
        "tools": [
            {
                "name": "cere_synth_test_adder",
                "description": "Deterministic integer adder test tool.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "a": {"type": "integer"},
                        "b": {"type": "integer"},
                    },
                    "required": ["a", "b"],
                    "additionalProperties": False,
                },
                "x_cere_metadata": {
                    "capability_id": "cap_test_adder",
                    "domain": "formal_invariants_and_smt_logic",
                    "entry_fn": "add_checked",
                    "module_path": str(good_mod),
                    "module_sha256": good_sha,
                },
            },
            {
                "name": "cere_synth_slow_tool",
                "description": "Tool used to verify strict <5s subprocess timeout.",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                    "additionalProperties": False,
                },
                "x_cere_metadata": {
                    "capability_id": "cap_slow_tool",
                    "domain": "formal_invariants_and_smt_logic",
                    "entry_fn": "hang_briefly",
                    "module_path": str(slow_mod),
                    "module_sha256": slow_sha,
                },
            },
            {
                "name": "cere_synth_tampered",
                "description": "Must be rejected fail-closed due to SHA-256 mismatch.",
                "inputSchema": {"type": "object", "properties": {}, "required": []},
                "x_cere_metadata": {
                    "capability_id": "cap_tampered",
                    "domain": "formal_invariants_and_smt_logic",
                    "entry_fn": "bad",
                    "module_path": str(tampered_mod),
                    "module_sha256": "sha256:" + ("0" * 64),
                },
            },
        ],
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    reg_dir = tmp_path / "registry"
    reg_dir.mkdir(parents=True, exist_ok=True)
    server = CereMathMCPServer(
        cere_math_bin=DEFAULT_CERE_MATH_BIN,
        registry_dir=reg_dir,
        synthesized_tools_manifest=manifest_path,
        synthesized_tool_timeout_sec=0.35,
    )

    # tools/list exposes 5 built-in + 2 verified synthesized tools (tampered rejected fail-closed!)
    list_resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert list_resp is not None
    listed_names = [t["name"] for t in list_resp["result"]["tools"]]
    assert len(listed_names) == 7
    assert "cere_synth_test_adder" in listed_names
    assert "cere_synth_slow_tool" in listed_names
    assert "cere_synth_tampered" not in listed_names

    # tools/call executes in isolated python3 -I subprocess via JSON stdin/stdout bridge
    call_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "cere_synth_test_adder",
                "arguments": {"a": 17, "b": 25},
            },
        }
    )
    assert call_resp is not None
    assert call_resp["result"]["isError"] is False
    sc = call_resp["result"]["structuredContent"]
    assert sc["ok"] is True
    assert sc["synthesized"] is True
    assert sc["result"] == {"sum": 42, "ok": True}

    # Schema validation rejects missing required & unexpected args with JSON-RPC -32602
    missing_arg = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "cere_synth_test_adder", "arguments": {"a": 1}},
        }
    )
    assert missing_arg is not None and missing_arg["error"]["code"] == -32602

    extra_arg = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "cere_synth_test_adder", "arguments": {"a": 1, "b": 2, "c": 3}},
        }
    )
    assert extra_arg is not None and extra_arg["error"]["code"] == -32602

    # Timeout fails closed
    slow_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "cere_synth_slow_tool", "arguments": {}},
        }
    )
    assert slow_resp is not None
    assert slow_resp["result"]["structuredContent"]["ok"] is False
    assert slow_resp["result"]["structuredContent"]["timed_out"] is True

    # OpenAI export includes synthesized tools when manifest is passed
    oa_tools = export_openai_tools(synthesized_tools_manifest=manifest_path)
    oa_names = {t["function"]["name"] for t in oa_tools}
    assert "cere_synth_test_adder" in oa_names
    assert "cere_synth_tampered" not in oa_names

    # Env override CERE_SYNTHESIZED_MCP_TOOLS loads dynamically without constructor arg
    monkeypatch.setenv("CERE_SYNTHESIZED_MCP_TOOLS", str(manifest_path))
    env_server = CereMathMCPServer(cere_math_bin=DEFAULT_CERE_MATH_BIN, registry_dir=reg_dir)
    assert "cere_synth_test_adder" in env_server.list_synthesized_tool_names()
