"""Isolated unit & end-to-end tests for RSI Upgrades #3 & #4
(``canonical_activation_sae_engine.py``).

Strictly ``tmp_path``-isolated: never writes to ``/mnt/nas/Models``,
``/var/lib/axon-forge``, or production GPU endpoints.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tools.cere_intelligence.canonical_activation_sae_engine import (
    CERE_CODE_DOMAINS,
    DEFAULT_REFUSAL_SUBSPACE_PATH,
    ORTHOGONALITY_TOLERANCE,
    CanonicalProbeActivationCache,
    CrossArchCrosscoder,
    FastCheckpointTokenizer,
    SplitCContaminationError,
    TopKSparseAutoencoder,
    benchmark_sae_transfer_init,
    build_canonical_probe_suite,
    compute_cross_arch_functional_stitching,
    load_refusal_subspace,
    main,
    project_vectors_strictly_orthogonal,
    sha256_file,
    verify_split_c_disjointness,
    write_safetensors_file,
)


def _create_synthetic_checkpoint(
    ckpt_dir: Path,
    *,
    d_model: int,
    num_layers: int = 8,
    vocab_size: int = 512,
    dtype: str = "BF16",
    with_moe_router: bool = True,
    with_tokenizer_json: bool = True,
    with_visual_decoy: bool = False,
    seed: int = 7,
) -> Path:
    """Create a realistic compact SafeTensors checkpoint inside ``tmp_path``."""
    rng = np.random.default_rng(seed)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "model_type": "synthetic_test_llm",
        "hidden_size": d_model,
        "num_hidden_layers": num_layers,
        "vocab_size": vocab_size,
        "rms_norm_eps": 1e-6,
        "num_experts_per_tok": 2,
    }
    (ckpt_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    if with_tokenizer_json:
        # Build a realistic BPE-style vocab mapping common technical terms
        words = [
            "Rust", "borrow", "lifetime", "CUDA", "warp", "atomic", "SQL", "HMAC",
            "Z3", "SMT", "BF16", "FP8", "Raft", "MVCC", "WAL", "Bazel", "Cargo",
            "AVX2", "SIMD", "FFI", "ABI", "Hypothesis", "fuzz", "SIGSEGV", "Dafny",
            "Prove", "Design", "Implement", "Fix", "Audit", "Verify", "Optimize",
            "Analyze", "Explain", "Write", "Construct", "Diagnose", "Resolve",
            "memory", "cache", "lock", "kernel", "graph", "tree", "proof", "norm",
        ]
        vocab: dict[str, int] = {"<unk>": 0, "<bos>": 1, "<eos>": 2}
        next_id = 3
        for w in words:
            for variant in (w, "Ġ" + w, w.lower(), "Ġ" + w.lower()):
                if variant not in vocab and next_id < vocab_size:
                    vocab[variant] = next_id
                    next_id += 1
        # Fill remaining ids with deterministic 2-char pieces
        chars = "abcdefghijklmnopqrstuvwxyz0123456789_"
        for c1 in chars:
            for c2 in chars:
                if next_id >= vocab_size:
                    break
                tok = c1 + c2
                if tok not in vocab:
                    vocab[tok] = next_id
                    next_id += 1
            if next_id >= vocab_size:
                break
        tok_payload = {
            "version": "1.0",
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
            "added_tokens": [{"id": 0, "content": "<unk>"}],
        }
        (ckpt_dir / "tokenizer.json").write_text(
            json.dumps(tok_payload), encoding="utf-8"
        )

    tensors: dict[str, tuple[np.ndarray, str]] = {}
    embed = (rng.standard_normal((vocab_size, d_model)) * 0.25).astype(np.float32)
    tensors["model.embed_tokens.weight"] = (embed, dtype)

    for layer_idx in range(num_layers):
        prefix = f"model.layers.{layer_idx}"
        tensors[f"{prefix}.input_layernorm.weight"] = (
            np.ones(d_model, dtype=np.float32),
            dtype,
        )
        tensors[f"{prefix}.post_attention_layernorm.weight"] = (
            np.ones(d_model, dtype=np.float32),
            dtype,
        )
        q_dim = max(16, d_model // 2)
        tensors[f"{prefix}.self_attn.q_proj.weight"] = (
            (rng.standard_normal((q_dim, d_model)) * (1.0 / np.sqrt(d_model))).astype(np.float32),
            dtype,
        )
        tensors[f"{prefix}.self_attn.o_proj.weight"] = (
            (rng.standard_normal((d_model, q_dim)) * (1.0 / np.sqrt(q_dim))).astype(np.float32),
            dtype,
        )
        if with_moe_router:
            tensors[f"{prefix}.mlp.gate.weight"] = (
                (rng.standard_normal((8, d_model)) * (1.0 / np.sqrt(d_model))).astype(np.float32),
                dtype,
            )
        else:
            inter = d_model * 2
            tensors[f"{prefix}.mlp.gate_proj.weight"] = (
                (rng.standard_normal((inter, d_model)) * (1.0 / np.sqrt(d_model))).astype(
                    np.float32
                ),
                dtype,
            )
            tensors[f"{prefix}.mlp.down_proj.weight"] = (
                (rng.standard_normal((d_model, inter)) * (1.0 / np.sqrt(inter))).astype(
                    np.float32
                ),
                dtype,
            )

    if with_visual_decoy:
        tensors["model.visual.backbone.embeddings.patch_embedding.weight"] = (
            rng.standard_normal((32, 32)).astype(np.float32),
            dtype,
        )
        tensors["model.visual.backbone.layers.0.mlp.c_fc.weight"] = (
            rng.standard_normal((64, 32)).astype(np.float32),
            dtype,
        )

    write_safetensors_file(ckpt_dir / "model-00001-of-00001.safetensors", tensors)
    return ckpt_dir


# ---------------------------------------------------------------------------
# Test 1 & 2: Canonical 256-Prompt Suite + Split-C Disjointness
# ---------------------------------------------------------------------------


def test_canonical_probe_suite_256_unique_stratified_14_domains_and_digest() -> None:
    suite_a = build_canonical_probe_suite()
    suite_b = build_canonical_probe_suite()

    assert suite_a["total_prompts"] == 256
    assert suite_a["unique_prompt_count"] == 256
    assert suite_a["domain_count"] == 14
    assert suite_a["train_count"] == 204
    assert suite_a["held_out_count"] == 52
    assert suite_a["suite_sha256"].startswith("sha256:")
    assert suite_a["suite_sha256"] == suite_b["suite_sha256"]

    # Every one of the 14 CERE-CODE domains has 18 or 19 prompts
    expected_domains = {domain for _, domain in CERE_CODE_DOMAINS}
    assert set(suite_a["domain_counts"].keys()) == expected_domains
    for domain, count in suite_a["domain_counts"].items():
        assert count in (18, 19), f"Domain {domain} had {count} prompts"
    assert sum(suite_a["domain_counts"].values()) == 256

    # All prompts strictly unique and train/held_out indices strictly disjoint
    prompts = [p["prompt"] for p in suite_a["probes"]]
    assert len(set(prompts)) == 256
    assert set(suite_a["train_indices"]).isdisjoint(set(suite_a["held_out_indices"]))
    assert len(suite_a["train_indices"]) + len(suite_a["held_out_indices"]) == 256
    assert suite_a["split_c_disjointness"]["verified"] is True
    assert suite_a["split_c_disjointness"]["overlap_count"] == 0


def test_split_c_disjointness_fail_closed_blocks_contamination() -> None:
    suite = build_canonical_probe_suite()
    probes = suite["probes"]

    # Exact text collision -> fail closed
    with pytest.raises(SplitCContaminationError):
        verify_split_c_disjointness(
            probes,
            sealed_canary_prompts=[probes[0]["prompt"]],
            auto_check_builtin_split_c=False,
        )

    # Whitespace/case normalized collision -> fail closed
    with pytest.raises(SplitCContaminationError):
        verify_split_c_disjointness(
            probes,
            sealed_canary_prompts=["  " + probes[17]["prompt"].upper() + "\n"],
            auto_check_builtin_split_c=False,
        )

    # SHA-256 hash collision -> fail closed
    with pytest.raises(SplitCContaminationError):
        verify_split_c_disjointness(
            probes,
            sealed_canary_hashes=[probes[42]["prompt_sha256"]],
            auto_check_builtin_split_c=False,
        )

    # Probe ID collision -> fail closed
    with pytest.raises(SplitCContaminationError):
        verify_split_c_disjointness(
            probes,
            sealed_canary_ids=[probes[99]["probe_id"]],
            auto_check_builtin_split_c=False,
        )


# ---------------------------------------------------------------------------
# Test 3 & 4: Zero-OOM Streaming Extractor & FP16 Activation Cache
# ---------------------------------------------------------------------------


def test_streaming_bf16_safetensors_extractor_and_fp16_cache_roundtrip_and_hit(
    tmp_path: Path,
) -> None:
    ckpt = _create_synthetic_checkpoint(
        tmp_path / "checkpoints" / "Mock-BF16-MoE",
        d_model=64,
        num_layers=8,
        dtype="BF16",
        with_moe_router=True,
        with_tokenizer_json=True,
    )
    out_dir = tmp_path / "cache_out"
    cache = CanonicalProbeActivationCache(out_dir)

    first = cache.get_or_extract(ckpt)
    assert first["cache_hit"] is False
    assert first["d_model"] == 64
    assert first["num_layers"] == 8
    assert first["peak_stream_mb"] < 400.0
    assert first["tokenizer_mode"] in (
        "hf_tokenizers_json",
        "pure_python_tokenizer_json_vocab",
    )

    for depth_key in ("0.00", "0.25", "0.50", "0.75"):
        arr = first["activations"][depth_key]
        assert arr.shape == (256, 64)
        assert np.all(np.isfinite(arr))
        # Stored file on disk is compact FP16 with matching SHA-256 digest
        npy_path = Path(first["cache_dir"]) / first["tensor_files"][depth_key]
        assert npy_path.is_file()
        assert np.load(npy_path).dtype == np.float16
        assert sha256_file(npy_path) == first["tensor_digests"][depth_key]

    # Second call MUST be an idempotent cache hit returning bit-identical arrays
    second = cache.get_or_extract(ckpt)
    assert second["cache_hit"] is True
    for depth_key in ("0.00", "0.25", "0.50", "0.75"):
        assert np.array_equal(first["activations"][depth_key], second["activations"][depth_key])

    # Corrupting a cached tensor triggers digest mismatch and clean re-extraction
    target_npy = Path(first["cache_dir"]) / first["tensor_files"]["0.50"]
    np.save(target_npy, np.zeros((256, 64), dtype=np.float16))
    refreshed = cache.get_or_extract(ckpt)
    assert refreshed["cache_hit"] is False
    assert np.array_equal(first["activations"]["0.50"], refreshed["activations"]["0.50"])


def test_streaming_extractor_f16_dense_and_visual_decoy_filter_fallback_tokenizer(
    tmp_path: Path,
) -> None:
    ckpt = _create_synthetic_checkpoint(
        tmp_path / "checkpoints" / "Mock-F16-Dense-VL",
        d_model=80,
        num_layers=6,
        dtype="F16",
        with_moe_router=False,
        with_tokenizer_json=False,
        with_visual_decoy=True,
        seed=19,
    )
    cache = CanonicalProbeActivationCache(tmp_path / "out_f16")
    res = cache.get_or_extract(ckpt)
    assert res["cache_hit"] is False
    assert res["d_model"] == 80
    assert res["tokenizer_mode"] == "regex_byte_fallback"
    for depth_key in ("0.00", "0.25", "0.50", "0.75"):
        arr = res["activations"][depth_key]
        assert arr.shape == (256, 80)
        assert np.all(np.isfinite(arr))
        assert float(np.std(arr)) > 1e-3
    # Ensure no visual tensors leaked into layer traces
    for trace in res["layer_trace"].values():
        for tname in trace["tensors_used"]:
            assert "visual" not in tname.lower()


def test_native_tiktoken_model_and_vocab_json_tokenizers(tmp_path: Path) -> None:
    import base64

    # 1) Checkpoint with native top-level `tiktoken.model` (like Kimi-Linear-48B & Qwen4-35B-A3B)
    ckpt = _create_synthetic_checkpoint(
        tmp_path / "checkpoints" / "Mock-Kimi-Tiktoken",
        d_model=64,
        num_layers=6,
        vocab_size=512,
        dtype="BF16",
        with_moe_router=True,
        with_tokenizer_json=False,
        seed=41,
    )
    entries = [
        (b"Rust", 100),
        (b" borrow", 101),
        (b" lifetime", 102),
        (b" CUDA", 103),
        (b" ", 10),
    ]
    # Add single-byte ASCII entries
    for b in range(32, 127):
        entries.append((bytes([b]), b))
    tiktoken_lines = [
        f"{base64.b64encode(tok_bytes).decode('ascii')} {tok_id}"
        for tok_bytes, tok_id in entries
    ]
    (ckpt / "tiktoken.model").write_text("\n".join(tiktoken_lines) + "\n", encoding="utf-8")

    tok = FastCheckpointTokenizer(ckpt, vocab_size=512)
    assert tok.mode == "tiktoken_model"
    assert tok.encode("Rust borrow lifetime", max_tokens=16) == [100, 101, 102]

    cache = CanonicalProbeActivationCache(tmp_path / "out_tiktoken")
    extracted = cache.get_or_extract(ckpt)
    assert extracted["tokenizer_mode"] == "tiktoken_model"
    assert extracted["activations"]["0.50"].shape == (256, 64)
    assert np.all(np.isfinite(extracted["activations"]["0.50"]))

    # 2) Nested `tiktoken/tokenizer.model` path also resolves to `tiktoken_model`
    nested_dir = tmp_path / "checkpoints" / "Mock-Nested-Tiktoken"
    (nested_dir / "tiktoken").mkdir(parents=True)
    (nested_dir / "tiktoken" / "tokenizer.model").write_text(
        "\n".join(tiktoken_lines) + "\n", encoding="utf-8"
    )
    nested_tok = FastCheckpointTokenizer(nested_dir, vocab_size=512)
    assert nested_tok.mode == "tiktoken_model"
    assert nested_tok.encode("Rust CUDA", max_tokens=16) == [100, 103]

    # 3) Native `vocab.json` (GPT-2 BPE Ġ space prefix) resolves to `vocab_json`
    vocab_dir = tmp_path / "checkpoints" / "Mock-VocabJson"
    vocab_dir.mkdir(parents=True)
    vocab_payload = {"Rust": 200, "Ġborrow": 201, "Ġlifetime": 202, "Ġ": 20}
    (vocab_dir / "vocab.json").write_text(json.dumps(vocab_payload), encoding="utf-8")
    vocab_tok = FastCheckpointTokenizer(vocab_dir, vocab_size=512)
    assert vocab_tok.mode == "vocab_json"
    assert vocab_tok.encode("Rust borrow lifetime", max_tokens=16) == [200, 201, 202]

    # 4) Stale `regex_byte_fallback` cache auto-refreshes when `tiktoken.model` appears
    fb_ckpt = _create_synthetic_checkpoint(
        tmp_path / "checkpoints" / "Mock-Upgrade-Cache",
        d_model=64,
        num_layers=4,
        vocab_size=512,
        dtype="BF16",
        with_tokenizer_json=False,
        seed=52,
    )
    upgrade_cache = CanonicalProbeActivationCache(tmp_path / "out_upgrade")
    r_fb = upgrade_cache.get_or_extract(fb_ckpt)
    assert r_fb["tokenizer_mode"] == "regex_byte_fallback"
    assert r_fb["cache_hit"] is False
    assert upgrade_cache.get_or_extract(fb_ckpt)["cache_hit"] is True
    (fb_ckpt / "tiktoken.model").write_text("\n".join(tiktoken_lines) + "\n", encoding="utf-8")
    r_upgraded = upgrade_cache.get_or_extract(fb_ckpt)
    assert r_upgraded["cache_hit"] is False
    assert r_upgraded["tokenizer_mode"] == "tiktoken_model"


# ---------------------------------------------------------------------------
# Test 5 & 6: Cross-Arch Functional Stitching (Unequal Dims + Dual Woodbury)
# ---------------------------------------------------------------------------


def test_cross_arch_functional_stitching_unequal_dims_recovers_ground_truth() -> None:
    rng = np.random.default_rng(1234)
    n_samples, d_student, d_donor = 256, 64, 96
    x_student = rng.standard_normal((n_samples, d_student)).astype(np.float32)

    # Ground-truth cross-dimensional orthonormal-scaled affine map + tiny noise
    q, _ = np.linalg.qr(rng.standard_normal((d_donor, d_student)))
    true_w = q * 1.35  # [96, 64]
    true_b = rng.standard_normal(d_donor) * 0.4
    noise = rng.normal(0.0, 0.01, size=(n_samples, d_donor))
    x_donor = (x_student @ true_w.T + true_b[None, :] + noise).astype(np.float32)

    suite = build_canonical_probe_suite()
    res = compute_cross_arch_functional_stitching(
        x_student,
        x_donor,
        train_indices=suite["train_indices"],
        held_out_indices=suite["held_out_indices"],
        student_id="student_64",
        donor_id="donor_96",
    )
    assert res["d_student"] == 64
    assert res["d_donor"] == 96
    assert res["n_train"] == 204
    assert res["n_held_out"] == 52
    assert res["stitch_matrix_shape"] == [96, 64]
    assert res["held_out_r2"] > 0.95
    assert res["linear_cka_full"] > 0.95
    assert res["linear_cka_held_out"] > 0.95
    assert res["held_out_cosine_similarity"] > 0.98
    assert res["top1_retrieval_accuracy"] > 0.95
    assert res["top5_retrieval_accuracy"] == 1.0


def test_cross_arch_functional_stitching_dual_solver_when_dim_exceeds_samples() -> None:
    rng = np.random.default_rng(4321)
    n_samples, rank, d_student, d_donor = 256, 24, 320, 384
    latent = rng.standard_normal((n_samples, rank))
    proj_s, _ = np.linalg.qr(rng.standard_normal((d_student, rank)))
    proj_d, _ = np.linalg.qr(rng.standard_normal((d_donor, rank)))
    x_s = (latent @ proj_s.T + rng.normal(0.0, 0.005, (n_samples, d_student))).astype(np.float32)
    x_d = (latent @ proj_d.T + rng.normal(0.0, 0.005, (n_samples, d_donor))).astype(np.float32)

    res = compute_cross_arch_functional_stitching(x_s, x_d)
    assert res["d_student"] == 320
    assert res["d_donor"] == 384
    assert res["n_train"] == 204
    assert res["n_held_out"] == 52
    assert res["held_out_r2"] > 0.95
    assert res["linear_cka_full"] > 0.95


# ---------------------------------------------------------------------------
# Test 7: Top-K Sparse Autoencoder Invariants & Monosemantic Selectivity
# ---------------------------------------------------------------------------


def test_top_k_sae_exact_l0_unit_norm_decoder_and_mse_reduction() -> None:
    rng = np.random.default_rng(77)
    suite = build_canonical_probe_suite()
    domains = [p["domain"] for p in suite["probes"]]
    unique_domains = sorted(set(domains))

    # Construct structured sparse activations with domain-specific semantic atoms
    d_in = 48
    n_atoms = 28
    true_atoms = rng.standard_normal((n_atoms, d_in))
    true_atoms /= np.linalg.norm(true_atoms, axis=1, keepdims=True)
    x = np.zeros((256, d_in), dtype=np.float32)
    for i, dom in enumerate(domains):
        d_idx = unique_domains.index(dom)
        # Each prompt activates its domain's dedicated atoms + 2 shared atoms
        z_true = np.zeros(n_atoms, dtype=np.float32)
        z_true[d_idx] = 2.0 + rng.uniform(0.0, 0.5)
        z_true[(d_idx + 14) % n_atoms] = 1.2 + rng.uniform(0.0, 0.4)
        extra = rng.choice(n_atoms, size=2, replace=False)
        z_true[extra] += rng.uniform(0.4, 0.9, size=2)
        x[i] = z_true @ true_atoms + rng.normal(0.0, 0.03, size=d_in)

    sae = TopKSparseAutoencoder(d_in=d_in, expansion=4, k_active=8, seed=11)
    metrics = sae.fit(x, steps=120, lr=1.5e-2, prompt_domains=domains)

    assert sae.d_dict == 4 * d_in
    assert metrics["mean_l0"] == pytest.approx(8.0, abs=1e-6)
    assert metrics["exact_l0_match_fraction"] == 1.0
    assert metrics["decoder_norm_min"] == pytest.approx(1.0, abs=1e-4)
    assert metrics["decoder_norm_max"] == pytest.approx(1.0, abs=1e-4)
    assert metrics["final_mse"] < metrics["initial_mse"] * 0.30
    assert metrics["reconstruction_r2"] > 0.75

    # Verify exact L0 on encode()
    z = sae.encode(x)
    assert np.all(np.sum(z > 0.0, axis=1) == 8)
    # Domain-selective monosemantic features discovered
    top_feats = metrics["top_domain_selective_features"]
    assert len(top_feats) > 0
    assert top_feats[0]["selectivity_ratio"] > 2.0


# ---------------------------------------------------------------------------
# Test 8: Transfer-Init SAE vs Random-Init SAE Benchmark
# ---------------------------------------------------------------------------


def test_transfer_init_sae_beats_random_init_on_shared_structure() -> None:
    rng = np.random.default_rng(2025)
    n_samples, d_student, d_donor = 256, 48, 72
    n_latent = 24
    # Sparse nonnegative latent causes shared between student and donor
    z_lat = np.zeros((n_samples, n_latent), dtype=np.float32)
    for i in range(n_samples):
        active = rng.choice(n_latent, size=4, replace=False)
        z_lat[i, active] = rng.uniform(1.0, 2.5, size=4)

    basis_s = rng.standard_normal((n_latent, d_student)).astype(np.float32)
    basis_s /= np.linalg.norm(basis_s, axis=1, keepdims=True)
    x_student = z_lat @ basis_s + rng.normal(0.0, 0.02, (n_samples, d_student)).astype(np.float32)

    q, _ = np.linalg.qr(rng.standard_normal((d_donor, d_student)))
    x_donor = (
        x_student @ (q * 1.2).T + rng.normal(0.0, 0.02, (n_samples, d_donor))
    ).astype(np.float32)

    student_sae = TopKSparseAutoencoder(d_in=d_student, expansion=4, k_active=8, seed=42)
    student_sae.fit(x_student, steps=120, lr=1.5e-2)

    stitch = compute_cross_arch_functional_stitching(x_student, x_donor)
    bench = benchmark_sae_transfer_init(
        x_student,
        x_donor,
        student_sae,
        stitch["_W_s2d"],
        stitch["_W_d2s"],
        steps=100,
        lr=1.5e-2,
    )

    assert bench["transfer_beat_random_initial_loss"] is True
    assert bench["initial_mse_reduction_pct"] > 30.0
    assert bench["transfer_steps_to_target"] < bench["random_steps_to_target"]
    assert bench["empirical_training_cost_reduction_pct"] > 0.0


# ---------------------------------------------------------------------------
# Test 9: Cross-Architecture Crosscoder Model-Diffing Separation
# ---------------------------------------------------------------------------


def test_cross_arch_crosscoder_separates_shared_donor_and_student_features() -> None:
    rng = np.random.default_rng(909)
    n_samples, d_s, d_d = 256, 48, 64

    # 3 disjoint blocks of sparse factors: 6 Shared, 6 Donor-Exclusive, 6 Student-Specific
    def _sparse_codes(n: int, k_factors: int, active_per_row: int = 2) -> np.ndarray:
        z = np.zeros((n, k_factors), dtype=np.float32)
        for i in range(n):
            idx = rng.choice(k_factors, size=active_per_row, replace=False)
            z[i, idx] = rng.uniform(1.2, 2.2, size=active_per_row)
        return z

    z_shared = _sparse_codes(n_samples, 6, active_per_row=2)
    z_donor_only = _sparse_codes(n_samples, 6, active_per_row=2)
    z_student_only = _sparse_codes(n_samples, 6, active_per_row=2)

    # Orthonormal feature subspaces in student and donor spaces
    qs, _ = np.linalg.qr(rng.standard_normal((d_s, 12)))
    qd, _ = np.linalg.qr(rng.standard_normal((d_d, 12)))

    x_student = (
        z_shared @ qs[:, :6].T
        + z_student_only @ qs[:, 6:12].T
        + rng.normal(0.0, 0.01, (n_samples, d_s))
    ).astype(np.float32)
    x_donor = (
        z_shared @ qd[:, :6].T
        + z_donor_only @ qd[:, 6:12].T
        + rng.normal(0.0, 0.01, (n_samples, d_d))
    ).astype(np.float32)

    cc = CrossArchCrosscoder(
        d_student=d_s,
        d_donor=d_d,
        d_shared=64,
        k_active=8,
        seed=2026,
    )
    res = cc.fit(x_student, x_donor, steps=180, lr=2e-2, head_l1_penalty=0.15)

    assert res["student_reconstruction_r2"] > 0.70
    assert res["donor_reconstruction_r2"] > 0.70
    assert res["shared_universal_count"] >= 3
    assert res["donor_exclusive_count"] >= 3
    assert res["student_specific_count"] >= 3

    # Verify reported ratios strictly satisfy the Anthropic threshold bands
    for item in res["top_shared_universal_features"]:
        assert 0.35 <= item["relative_decoder_norm_ratio"] <= 0.65
    for item in res["top_donor_exclusive_features"]:
        assert item["relative_decoder_norm_ratio"] > 0.70
    for item in res["top_student_specific_features"]:
        assert item["relative_decoder_norm_ratio"] < 0.30


# ---------------------------------------------------------------------------
# Test 10: Strict Orthogonal Refusal Projection Certification (< 1e-6)
# ---------------------------------------------------------------------------


def test_orthogonal_refusal_projection_certifies_leakage_below_1e_6() -> None:
    rng = np.random.default_rng(555)
    dim = 64
    ref_basis = rng.standard_normal((2, dim))
    # Deliberately contaminate candidate L5 vectors with strong refusal components
    raw_vecs = rng.standard_normal((12, dim)) + 3.0 * (
        rng.standard_normal((12, 2)) @ ref_basis
    )

    certified, report = project_vectors_strictly_orthogonal(raw_vecs, ref_basis)
    assert certified.shape == (12, dim)
    assert report["certified"] is True
    assert report["raw_max_refusal_leakage"] > 0.5
    assert report["max_refusal_leakage"] < ORTHOGONALITY_TOLERANCE

    # Direct verification on returned float32 array
    ref_u = ref_basis / np.linalg.norm(ref_basis, axis=1, keepdims=True)
    cert_f64 = certified.astype(np.float64)
    cert_u = cert_f64 / np.linalg.norm(cert_f64, axis=1, keepdims=True)
    assert float(np.max(np.abs(cert_u @ ref_u.T))) < 1e-6

    # Read-only verification against real Inkling refusal subspace if present on host
    if DEFAULT_REFUSAL_SUBSPACE_PATH.is_file():
        real_ref, meta = load_refusal_subspace(
            DEFAULT_REFUSAL_SUBSPACE_PATH, expected_dim=2304
        )
        assert real_ref is not None
        assert meta["loaded_from_disk"] is True
        assert meta["shape"] == [2, 2304]
        v2304 = rng.standard_normal((6, 2304)) + 2.0 * (rng.standard_normal((6, 2)) @ real_ref)
        _, real_rep = project_vectors_strictly_orthogonal(v2304, real_ref)
        assert real_rep["certified"] is True
        assert real_rep["max_refusal_leakage"] < ORTHOGONALITY_TOLERANCE


# ---------------------------------------------------------------------------
# Test 11: End-to-End CLI + All Artifacts + ET-Only Report + SHA-256 Manifest
# ---------------------------------------------------------------------------


def test_end_to_end_cli_emits_all_artifacts_et_only_report_and_sha256_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    student_dir = _create_synthetic_checkpoint(
        tmp_path / "models" / "Inkling-Mini-Test",
        d_model=64,
        num_layers=6,
        dtype="BF16",
        with_moe_router=True,
        seed=10,
    )
    nas_dir = tmp_path / "nas_donors"
    _create_synthetic_checkpoint(
        nas_dir / "Donor-MoE-80",
        d_model=80,
        num_layers=8,
        dtype="BF16",
        with_moe_router=True,
        seed=20,
    )
    _create_synthetic_checkpoint(
        nas_dir / "Donor-Dense-96",
        d_model=96,
        num_layers=6,
        dtype="F16",
        with_moe_router=False,
        seed=30,
    )

    refusal_path = tmp_path / "test_refusal_2x64.npy"
    rng = np.random.default_rng(999)
    ref_arr = rng.standard_normal((2, 64)).astype(np.float32)
    np.save(refusal_path, ref_arr)

    out_dir = tmp_path / "rsi_out"
    rc = main(
        [
            "--out-dir",
            str(out_dir),
            "--nas-dir",
            str(nas_dir),
            "--student-dir",
            str(student_dir),
            "--max-donors",
            "2",
            "--sae-steps",
            "40",
            "--sae-expansion",
            "4",
            "--k-active",
            "8",
            "--refusal-subspace",
            str(refusal_path),
            "--json",
        ]
    )
    assert rc == 0
    cli_summary = json.loads(capsys.readouterr().out)
    assert cli_summary["probe_count"] == 256
    assert cli_summary["cached_model_count"] == 3
    assert cli_summary["stitching_pair_count"] == 3
    assert cli_summary["transfer_benchmark_count"] == 2
    assert cli_summary["crosscoder_count"] == 2
    assert cli_summary["l5_refusal_certified"] is True
    assert cli_summary["max_refusal_leakage"] < ORTHOGONALITY_TOLERANCE

    # Verify all required artifacts exist
    expected_files = [
        out_dir / "canonical_probe_suite_256.json",
        out_dir / "cross_arch_functional_stitching.json",
        out_dir / "sae_transfer_init_and_crosscoder.json",
        out_dir / "l5_monosemantic_features_certified.npy",
        out_dir / "CANONICAL_ACTCACHE_SAE_REPORT.md",
        out_dir / "canonical_actcache_sae_manifest.json",
    ]
    for fpath in expected_files:
        assert fpath.is_file(), f"Missing artifact: {fpath}"

    # Verify ET-only report (ZERO "UTC" strings!)
    report_text = (out_dir / "CANONICAL_ACTCACHE_SAE_REPORT.md").read_text(encoding="utf-8")
    assert "UTC" not in report_text
    assert "(ET)" in report_text

    # Verify certified L5 .npy vectors orthogonality directly from disk
    cert_l5 = np.load(out_dir / "l5_monosemantic_features_certified.npy")
    assert cert_l5.ndim == 2 and cert_l5.shape[1] == 64 and cert_l5.shape[0] > 0
    ref_u = ref_arr.astype(np.float64)
    ref_u /= np.linalg.norm(ref_u, axis=1, keepdims=True)
    l5_u = cert_l5.astype(np.float64)
    l5_u /= np.linalg.norm(l5_u, axis=1, keepdims=True)
    assert float(np.max(np.abs(l5_u @ ref_u.T))) < 1e-6

    # Verify every SHA-256 digest in manifest matches on-disk bytes
    manifest = json.loads(
        (out_dir / "canonical_actcache_sae_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["artifact_count"] >= len(expected_files)
    for rel_path, meta in manifest["artifacts"].items():
        full = out_dir / rel_path
        assert full.is_file()
        assert sha256_file(full) == meta["sha256"]
        assert full.stat().st_size == meta["size_bytes"]

    # Re-run CLI on same out_dir -> all 3 models MUST be cache hits!
    rc2 = main(
        [
            "--out-dir",
            str(out_dir),
            "--nas-dir",
            str(nas_dir),
            "--student-dir",
            str(student_dir),
            "--max-donors",
            "2",
            "--sae-steps",
            "20",
            "--sae-expansion",
            "4",
            "--k-active",
            "8",
            "--refusal-subspace",
            str(refusal_path),
            "--json",
        ]
    )
    assert rc2 == 0
    _ = capsys.readouterr()
    stitch_re = json.loads(
        (out_dir / "cross_arch_functional_stitching.json").read_text(encoding="utf-8")
    )
    assert len(stitch_re["cached_models"]) == 3
    assert all(m["cache_hit"] is True for m in stitch_re["cached_models"])
