"""Comprehensive pytest suite for the Third-Wave Frontier Knowledge Harvester (Layers #1–#6).

All outputs are isolated to pytest ``tmp_path`` — zero writes to
``/var/lib/axon-forge`` or ``/mnt/nas/Models``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tools.cere_intelligence.third_wave_frontier_harvester import (
    AST_SYNTAX_ZONES,
    CONTEXT_LENGTHS,
    DEFAULT_CERE_MATH_BIN,
    DEFAULT_CERE_MODELS_DIR,
    DEFAULT_NAS_DIR,
    DEFAULT_REFUSAL_SUBSPACE_PATH,
    KV_QUANT_MODES,
    ORTHOGONALITY_TOLERANCE,
    AstSpeculativeSpectraAnalyzer,
    CkaPlatonicAlignmentMapper,
    ConcisenessSteeringExtractor,
    LongContextAstDecayProfiler,
    SecurityBoundaryGeometryAnalyzer,
    ThirdWaveFrontierHarvester,
    TrajectoryPair,
    UniversalMoeExpertAtlas,
    analyze_overthinking_trace,
    classify_code_tokens,
    file_sha256,
    heldout_procrustes_ridge_r2,
    linear_cka,
    main as harvester_main,
    max_subspace_abs_overlap,
    project_strictly_orthogonal,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# Layer #1 — Cross-Architecture CKA & Platonic Alignment Mapper
# ---------------------------------------------------------------------------


def test_layer1_linear_cka_orthogonal_and_scale_invariance() -> None:
    rng = np.random.default_rng(1234)
    x = rng.standard_normal((120, 32))
    q, _ = np.linalg.qr(rng.standard_normal((32, 32)))
    y_rot = x @ q + rng.uniform(-5.0, 5.0, size=(1, 32))
    y_scaled = 3.7 * (x @ q) - 1.2

    assert linear_cka(x, y_rot) == pytest.approx(1.0, abs=1e-9)
    assert linear_cka(x, y_scaled) == pytest.approx(1.0, abs=1e-9)


def test_layer1_linear_cka_independent_noise_is_low() -> None:
    rng = np.random.default_rng(5678)
    x = rng.standard_normal((200, 48))
    y = rng.standard_normal((200, 48))

    score = linear_cka(x, y)
    assert 0.0 <= score < 0.25


def test_layer1_bridge_classification_direct_adapter_and_behavioral() -> None:
    rng = np.random.default_rng(99)
    n_samples, d = 180, 24
    x = rng.standard_normal((n_samples, d))
    q, _ = np.linalg.qr(rng.standard_normal((d, d)))

    # 1. Exact orthogonal rotation + tiny noise -> DirectLinearBridge (CKA >= 0.75, R^2 >= 0.75)
    y_direct = x @ q + 0.05 * rng.standard_normal((n_samples, d))
    # 2. Partially shared manifold -> ProcrustesAdapterBridge (0.55 <= CKA < 0.75 or R^2 < 0.75)
    z_indep = rng.standard_normal((n_samples, d))
    y_adapter = 0.80 * (x @ q) + 0.60 * z_indep
    # 3. Independent noise -> BehavioralDistillOnly (CKA < 0.55)
    y_noise = rng.standard_normal((n_samples, d))

    mapper = CkaPlatonicAlignmentMapper(seed=42)

    rec_direct = mapper.evaluate_pair(
        "kimi-linear-48b",
        "inkling-2-mini",
        x,
        y_direct,
        donor_hidden_dim=2304,
        target_hidden_dim=2304,
    )
    assert rec_direct.linear_cka >= 0.95
    assert rec_direct.heldout_r2 >= 0.95
    assert rec_direct.same_hidden_dim is True
    assert rec_direct.bridge_class == "DirectLinearBridge"

    rec_adapter = mapper.evaluate_pair("qwen4-35b-a3b", "inkling-2-mini", x, y_adapter)
    assert rec_adapter.linear_cka >= 0.55
    assert rec_adapter.bridge_class in {"ProcrustesAdapterBridge", "DirectLinearBridge"}
    # Explicit boundary check via classify_bridge
    assert CkaPlatonicAlignmentMapper.classify_bridge(0.65, 0.42)[0] == "ProcrustesAdapterBridge"
    assert CkaPlatonicAlignmentMapper.classify_bridge(0.80, 0.60)[0] == "ProcrustesAdapterBridge"
    assert CkaPlatonicAlignmentMapper.classify_bridge(0.80, 0.80)[0] == "DirectLinearBridge"

    rec_noise = mapper.evaluate_pair("minimax-m3.1-flash", "inkling-2-mini", x, y_noise)
    assert rec_noise.linear_cka < 0.25
    assert rec_noise.bridge_class == "BehavioralDistillOnly"

    reg = heldout_procrustes_ridge_r2(x, y_direct, seed=42)
    assert reg["heldout_procrustes_r2"] > 0.98
    assert reg["heldout_mean_cosine"] > 0.98


# ---------------------------------------------------------------------------
# Layer #2 — Universal MoE Expert Functional Atlas
# ---------------------------------------------------------------------------


def _write_synthetic_profiles(profiles_dir: Path) -> None:
    profiles_dir.mkdir(parents=True, exist_ok=True)
    kimi = {
        "schema": "cere.math.checkpoint_static_profile/v1",
        "architecture": {
            "inferred_family": "deepseek_mla_moe",
            "text_layer_count": 26,
            "total_bytes": 48_000_000_000,
            "inferred_capabilities": ["moe_routing", "kda_linear_attention"],
        },
        "moe_router_profiles": [
            {
                "tensor_name": f"model.layers.{i}.mlp.gate.weight",
                "layer_index": i,
                "num_experts": 256,
                "hidden_dim": 2304,
                "mean_abs_cosine": 0.08,
                "max_abs_cosine": 0.84,
                "redundant_expert_pairs": 2 if i == 0 else 0,
            }
            for i in range(4)
        ],
    }
    inkling = {
        "schema": "cere.math.checkpoint_static_profile/v1",
        "architecture": {
            "inferred_family": "inkling2_loop",
            "text_layer_count": 24,
            "total_bytes": 20_000_000_000,
            "inferred_capabilities": ["moe_routing", "looped_refinement"],
        },
        "moe_router_profiles": [
            {
                "tensor_name": f"model.layers.{i}.mlp.router.weight",
                "layer_index": i,
                "num_experts": 128,
                "hidden_dim": 2304,
                "mean_abs_cosine": 0.14,
                "max_abs_cosine": 0.95,
                "redundant_expert_pairs": 15,
            }
            for i in range(4)
        ],
    }
    dense = {
        "schema": "cere.math.checkpoint_static_profile/v1",
        "architecture": {
            "inferred_family": "dense_transformer",
            "text_layer_count": 32,
            "total_bytes": 64_000_000_000,
            "inferred_capabilities": ["gqa_self_attention"],
        },
        "moe_router_profiles": [],
    }
    (profiles_dir / "kimi-linear-48b.static_profile.json").write_text(
        json.dumps(kimi), encoding="utf-8"
    )
    (profiles_dir / "inkling-2-mini.static_profile.json").write_text(
        json.dumps(inkling), encoding="utf-8"
    )
    (profiles_dir / "olmo-3.1-32b.static_profile.json").write_text(
        json.dumps(dense), encoding="utf-8"
    )


def test_layer2_static_profile_aggregation_and_specialization(tmp_path: Path) -> None:
    profiles_dir = tmp_path / "profiles"
    _write_synthetic_profiles(profiles_dir)

    # Craft 16-expert domain routing matrix with exact ground-truth functional roles
    # Uniform load = 1/16 = 0.0625; dead threshold = 0.1 * uniform = 0.00625
    domains = ("rust", "cuda", "smt2", "sql", "prose")
    routing_by_domain: dict[str, np.ndarray] = {}
    for d_idx, dom in enumerate(domains):
        # Shape (20 tokens, 16 experts)
        mat = np.full((20, 16), 0.001, dtype=np.float64)
        # Experts 0..3: dedicated coding specialists (1 per coding domain, zero bleed)
        if d_idx < 4:
            mat[:, d_idx] = 0.40
        # Experts 4..7: shared syntax/routing hubs (uniformly active across all 5 domains)
        mat[:, 4:8] = 0.12
        # Experts 12..15: dead/prunable experts (< 0.1 * uniform)
        mat[:, 12:16] = 0.0001
        # Experts 8..11: mixed/transitional (active on 3 of 5 domains -> norm entropy ~0.68)
        mat[:, 8:12] = 0.05 if d_idx < 3 else 0.0005
        mat /= np.sum(mat, axis=1, keepdims=True)
        routing_by_domain[dom] = mat

    atlas_engine = UniversalMoeExpertAtlas()
    atlas = atlas_engine.build_atlas(
        profiles_dir,
        domain_routing_probe=routing_by_domain,
        probe_model_id="inkling-2-mini",
    )

    fs = atlas["fleet_summary"]
    assert fs["total_profiles_scanned"] == 3
    assert fs["moe_models_count"] == 2
    assert fs["dense_models_count"] == 1
    assert fs["total_routers_indexed"] == 8
    assert fs["total_redundant_expert_pairs_gt_0_70"] == 62

    spec = atlas["domain_specialization_profile"]
    assert spec["dedicated_coding_specialists"] == [0, 1, 2, 3]
    assert spec["shared_syntax_hubs"] == [4, 5, 6, 7]
    assert spec["dead_prunable_experts"] == [12, 13, 14, 15]
    assert len(spec["recipes"]) == 3
    assert any(r["action"] == "prune_dead_experts" for r in spec["recipes"])
    assert any(r["action"] == "graft_coding_specialists_into_dead_slots" for r in spec["recipes"])

    # Direct same-hidden-dim grafting candidate kimi-linear-48b -> inkling-2-mini (2304)
    grafts = atlas["direct_grafting_candidates"]
    assert any(
        g["donor_model"] == "kimi-linear-48b"
        and g["target_model"] == "inkling-2-mini"
        and g["shared_hidden_dim"] == 2304
        for g in grafts
    )


def test_layer2_scans_live_nas_profiles_readonly_when_present() -> None:
    live_profiles = DEFAULT_NAS_DIR / "profiles"
    if not live_profiles.is_dir():
        pytest.skip("NAS profiles directory not mounted")
    atlas_engine = UniversalMoeExpertAtlas()
    summaries = atlas_engine.scan_static_profiles(live_profiles)
    model_ids = {s.model_id for s in summaries}
    assert "inkling-2-mini" in model_ids
    assert "kimi-linear-48b" in model_ids
    assert "qwen4-35b-a3b" in model_ids
    assert "minimax-m3.1-flash" in model_ids
    assert sum(s.total_redundant_expert_pairs for s in summaries) > 0


# ---------------------------------------------------------------------------
# Layer #3 — Long-Context & Multi-Hop AST Decay Profiler
# ---------------------------------------------------------------------------


def test_layer3_monotonic_decay_quant_ordering_and_live_dynamics() -> None:
    profiler = LongContextAstDecayProfiler(
        cere_math_bin=DEFAULT_CERE_MATH_BIN,
        models_dir=DEFAULT_CERE_MODELS_DIR,
    )
    report = profiler.profile_all_families()

    expected_families = {"GDN", "KDA", "Looped-SWA+Full", "MLA", "Sparse", "Attention-Sinks"}
    assert set(report["families"].keys()) == expected_families
    assert report["context_lengths"] == list(CONTEXT_LENGTHS)
    assert report["kv_quant_modes"] == list(KV_QUANT_MODES)

    for fid, fdata in report["families"].items():
        curves = fdata["curves_by_kv_mode"]
        for mode in KV_QUANT_MODES:
            pts = curves[mode]
            recalls = [p["needle_recall"] for p in pts]
            asts = [p["multihop_ast_tracking"] for p in pts]
            # Monotonically non-increasing across 4K -> 16K -> 64K -> 256K
            assert all(recalls[i] >= recalls[i + 1] for i in range(len(recalls) - 1)), (
                f"{fid}/{mode} recall not monotonic: {recalls}"
            )
            assert all(asts[i] >= asts[i + 1] for i in range(len(asts) - 1)), (
                f"{fid}/{mode} AST tracking not monotonic: {asts}"
            )

        # FP4 degrades faster than BF16 (strictly lower recall at 256K and shorter effective horizon)
        bf16_pts = curves["BF16"]
        fp8_pts = curves["FP8"]
        fp4_pts = curves["FP4"]
        for b, f8, f4 in zip(bf16_pts, fp8_pts, fp4_pts):
            assert b["needle_recall"] >= f8["needle_recall"] >= f4["needle_recall"]
        bf16_drop = bf16_pts[0]["needle_recall"] - bf16_pts[-1]["needle_recall"]
        fp4_drop = fp4_pts[0]["needle_recall"] - fp4_pts[-1]["needle_recall"]
        assert fp4_drop > bf16_drop, f"{fid}: expected FP4 drop > BF16 drop"

        horizons = fdata["effective_retrieval_horizons"]
        assert (
            horizons["BF16"]["needle_recall_0_85_tokens"]
            >= horizons["FP8"]["needle_recall_0_85_tokens"]
            >= horizons["FP4"]["needle_recall_0_85_tokens"]
        )

    assert len(report["micode_and_hybrid_recommendations"]) >= 3

    if DEFAULT_CERE_MATH_BIN.is_file() and (DEFAULT_CERE_MODELS_DIR / "inkling-2-mini.json").is_file():
        assert report["cere_math_live_anchors_count"] >= 4
        assert report["families"]["Looped-SWA+Full"]["cere_math_anchored"] is True
        assert report["families"]["GDN"]["cere_math_anchored"] is True


# ---------------------------------------------------------------------------
# Layer #4 — Instruction-Hierarchy & Tool-Boundary Security Geometry
# ---------------------------------------------------------------------------


def test_layer4_security_boundary_orthogonality_and_live_taint() -> None:
    analyzer = SecurityBoundaryGeometryAnalyzer(
        cere_math_bin=DEFAULT_CERE_MATH_BIN,
        models_dir=DEFAULT_CERE_MODELS_DIR,
        refusal_subspace_path=DEFAULT_REFUSAL_SUBSPACE_PATH,
    )
    report = analyzer.analyze(hidden_dim=2304)

    cert = report["orthogonality_certification"]
    assert cert["certified_coding_subspace_overlap"] < ORTHOGONALITY_TOLERANCE
    assert cert["certified_refusal_subspace_overlap"] < ORTHOGONALITY_TOLERANCE
    assert cert["coding_collateral_certified"] is True
    assert cert["refusal_collateral_certified"] is True
    assert cert["all_constraints_certified"] is True
    # Confirm raw direction genuinely had nonzero overlap before projection
    assert cert["raw_coding_subspace_overlap"] > 1e-3

    sep = report["separation_metrics"]
    assert sep["separation_fisher_snr"] > 3.0
    assert sep["separation_roc_auc"] > 0.95
    assert report["steering_vector"]["l2_norm"] == pytest.approx(1.0, abs=1e-6)
    assert len(report["probe_evaluations"]) >= 4

    if DEFAULT_REFUSAL_SUBSPACE_PATH.is_file():
        assert report["refusal_subspace_meta"]["loaded_from_disk"] is True
        assert report["refusal_subspace_meta"]["shape"] == [2, 2304]

    if DEFAULT_CERE_MATH_BIN.is_file() and (DEFAULT_CERE_MODELS_DIR / "inkling-2-mini.json").is_file():
        taint = report["cere_math_taint_analysis"]
        assert taint["live_anchored"] is True
        assert taint["injection_surface_safe"] is True
        assert "tool_call_emit" in taint["per_sink_taint"]


def test_layer4_orthogonal_projection_custom_bases() -> None:
    rng = np.random.default_rng(77)
    d = 128
    coding = rng.standard_normal((10, d))
    refusal = rng.standard_normal((3, d))
    raw_vec = 2.0 * coding[0] - 1.5 * refusal[1] + rng.standard_normal(d)

    unit_v, _, ratio = project_strictly_orthogonal(raw_vec, [coding, refusal])
    assert np.linalg.norm(unit_v) == pytest.approx(1.0, abs=1e-9)
    assert ratio > 0.1
    assert max_subspace_abs_overlap(unit_v, coding) < 1e-12
    assert max_subspace_abs_overlap(unit_v, refusal) < 1e-12


# ---------------------------------------------------------------------------
# Layer #5 — AST-Stratified Speculative Acceptance (alpha_k) Spectra
# ---------------------------------------------------------------------------


def test_layer5_ast_speculative_spectra_and_live_physics() -> None:
    analyzer = AstSpeculativeSpectraAnalyzer(
        cere_math_bin=DEFAULT_CERE_MATH_BIN,
        models_dir=DEFAULT_CERE_MODELS_DIR,
    )
    report = analyzer.analyze()

    assert set(report["syntax_zones"]) == set(AST_SYNTAX_ZONES)
    assert report["corpus_tokens_classified"] > 100
    for zone in AST_SYNTAX_ZONES:
        assert report["zone_statistics"][zone]["token_count"] > 0

    expected_drafters = {"DFlare+Markov", "MTP", "DFlash2", "MiniMax-Sparse"}
    assert set(report["drafters"].keys()) == expected_drafters

    for did, ddata in report["drafters"].items():
        z_bp = ddata["zones"]["boilerplate_imports"]
        z_cf = ddata["zones"]["control_flow_logic"]
        assert z_bp["alpha_1"] > z_cf["alpha_1"], f"{did}: boilerplate alpha_1 should exceed control flow"
        assert z_bp["optimal_k"] > z_cf["optimal_k"], (
            f"{did}: boilerplate optimal K* ({z_bp['optimal_k']}) should exceed control flow ({z_cf['optimal_k']})"
        )
        assert z_bp["optimal_net_speedup"] > z_cf["optimal_net_speedup"]
        pol = ddata["ast_adaptive_policy"]
        assert pol["adaptive_corpus_weighted_speedup"] >= pol["static_corpus_weighted_speedup"]

    if DEFAULT_CERE_MATH_BIN.is_file() and (DEFAULT_CERE_MODELS_DIR / "inkling-2-mini.json").is_file():
        assert "DFlare+Markov" in report["cere_math_physics_anchors"]
        assert "MTP" in report["cere_math_physics_anchors"]
        assert report["drafters"]["DFlare+Markov"]["cere_math_anchored"] is True
        assert report["drafters"]["MTP"]["cere_math_anchored"] is True


def test_layer5_token_classifier_covers_all_five_zones() -> None:
    sample = [
        "from pathlib import Path\n"
        "def check(items: list[int]) -> bool:\n"
        "    if len(items) > 0:\n"
        "        return True\n"
        "    return False\n"
    ]
    labeled = classify_code_tokens(sample)
    seen_zones = {zone for _, zone in labeled}
    assert seen_zones == set(AST_SYNTAX_ZONES)


# ---------------------------------------------------------------------------
# Layer #6 — Conciseness & Anti-Overthinking Steering Vector Extractor
# ---------------------------------------------------------------------------


def test_layer6_conciseness_steering_flags_loops_and_certifies_orthogonality() -> None:
    pair = TrajectoryPair(
        problem_id="loop_test_01",
        verbose_trace=(
            "<think>Wait, let me double check step 1. Hold on, let me verify again. "
            "Let me check again whether x > 0. Just to be 100% sure, let me double check.</think>\n"
            "Return x + 1."
        ),
        concise_trace="<think>x > 0 holds.</think>\nReturn x + 1.",
    )
    tr = analyze_overthinking_trace(pair)
    assert tr["circular_overthinking_flagged"] is True
    assert tr["circular_loop_count"] >= 3
    assert tr["wasted_think_tokens"] > 15
    assert tr["overthinking_bloat_ratio"] > 1.0

    extractor = ConcisenessSteeringExtractor(
        refusal_subspace_path=DEFAULT_REFUSAL_SUBSPACE_PATH,
        baseline_decode_tps=185.0,
    )
    report = extractor.extract(hidden_dim=2304)

    summary = report["overthinking_summary"]
    assert summary["flagged_circular_loop_pairs"] == summary["num_trajectory_pairs"]
    assert summary["aggregate_overthinking_bloat_ratio"] > 0.5

    cert = report["orthogonality_certification"]
    assert cert["certified_reasoning_subspace_overlap"] < ORTHOGONALITY_TOLERANCE
    assert cert["certified_refusal_subspace_overlap"] < ORTHOGONALITY_TOLERANCE
    assert cert["accuracy_collateral_certified"] is True
    assert cert["refusal_collateral_certified"] is True
    assert cert["all_constraints_certified"] is True

    sv = report["steering_vector"]
    assert sv["l2_norm"] == pytest.approx(1.0, abs=1e-6)
    assert sv["split_half_coherence"] > 0.85
    assert sv["separation_snr"] > 3.0

    eff = report["projected_efficiency_savings"]
    assert eff["latency_reduction_pct"] > 30.0
    assert eff["mean_latency_saved_ms_per_problem"] > 0.0
    assert eff["projected_effective_useful_tps"] > eff["baseline_decode_tps"]


# ---------------------------------------------------------------------------
# Full CLI E2E — All 6 JSONs + ET-only Report + SHA-256 Manifest
# ---------------------------------------------------------------------------


def test_e2e_cli_generates_all_artifacts_et_report_and_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    nas_dir = tmp_path / "nas_research"
    _write_synthetic_profiles(nas_dir / "profiles")
    out_dir = tmp_path / "third_wave_out"

    rc = harvester_main(
        [
            "--out-dir",
            str(out_dir),
            "--nas-dir",
            str(nas_dir),
            "--json",
        ]
    )
    assert rc == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    assert stdout_payload["status"] == "ok"

    expected_jsons = [
        "cka_platonic_alignment_map.json",
        "universal_moe_expert_atlas.json",
        "long_context_ast_decay.json",
        "security_boundary_geometry.json",
        "ast_speculative_spectra.json",
        "conciseness_steering_vectors.json",
        "third_wave_manifest.json",
    ]
    for fname in expected_jsons:
        fpath = out_dir / fname
        assert fpath.is_file(), f"Missing artifact: {fname}"
        data = json.loads(fpath.read_text(encoding="utf-8"))
        assert isinstance(data, dict)

    # Verify ET-only markdown report (zero UTC!)
    report_path = out_dir / "THIRD_WAVE_FRONTIER_REPORT.md"
    assert report_path.is_file()
    report_text = report_path.read_text(encoding="utf-8")
    assert "UTC" not in report_text
    assert "(ET)" in report_text
    for heading in (
        "Layer #1",
        "Layer #2",
        "Layer #3",
        "Layer #4",
        "Layer #5",
        "Layer #6",
    ):
        assert heading in report_text

    # Verify SHA-256 digests in third_wave_manifest.json match actual files on disk
    manifest = json.loads((out_dir / "third_wave_manifest.json").read_text(encoding="utf-8"))
    assert manifest["artifact_count"] == 7
    for fname, meta in manifest["artifacts"].items():
        actual_path = out_dir / fname
        assert actual_path.is_file()
        assert meta["sha256"] == file_sha256(actual_path)
        assert meta["bytes"] == actual_path.stat().st_size

    # Verify direct subprocess CLI invocation works cleanly too
    sub_out = tmp_path / "sub_out"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools/cere_intelligence/third_wave_frontier_harvester.py"),
            "--out-dir",
            str(sub_out),
            "--nas-dir",
            str(nas_dir),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    sub_res = json.loads(proc.stdout)
    assert sub_res["status"] == "ok"
    assert (sub_out / "THIRD_WAVE_FRONTIER_REPORT.md").is_file()
    assert "UTC" not in (sub_out / "THIRD_WAVE_FRONTIER_REPORT.md").read_text(encoding="utf-8")
