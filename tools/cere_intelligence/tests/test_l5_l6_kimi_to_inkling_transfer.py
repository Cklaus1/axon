"""Isolated tmp_path pytest suite for L5 -> L6 Cross-Model Transfer Probe."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tools.cere_intelligence.l5_l6_kimi_to_inkling_transfer import (
    REFUSAL_LEAKAGE_THRESHOLD,
    SCHEMA_L5_L6_MANIFEST,
    SCHEMA_L5_L6_REPORT,
    SCHEMA_L6_GRAFT_PLAN,
    RefusalSubspaceGuard,
    StreamingSafeTensorsCheckpoint,
    _gpt2_bytes_to_unicode,
    bf16_bytes_to_f32,
    compute_linear_cka,
    decode_safetensors_bytes,
    f32_to_bf16_bytes,
    fit_and_evaluate_l5_alignment,
    load_checkpoint_vocab,
    main,
    run_l5_l6_transfer_probe,
    sha256_file,
    write_safetensors_file,
)


def _encode_bytelevel(b: bytes) -> str:
    table = _gpt2_bytes_to_unicode()
    return "".join(table[x] for x in b)


def _random_orthogonal(dim: int, rng: np.random.Generator) -> np.ndarray:
    mat = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(mat)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    return q * signs[None, :]


def _build_synthetic_checkpoints(
    tmp_path: Path,
    *,
    dim: int = 32,
    vocab_size: int = 160,
    seed: int = 7,
) -> dict[str, Any]:
    """Create realistic mini BF16 donor (sharded + tiktoken) & student (ByteLevel) checkpoints."""
    rng = np.random.default_rng(seed)
    donor_dir = tmp_path / "donor_kimi_mini"
    student_dir = tmp_path / "student_inkling_mini"
    donor_dir.mkdir(parents=True, exist_ok=True)
    student_dir.mkdir(parents=True, exist_ok=True)

    # Shared ASCII tokens + model-specific tokens
    tokens: list[bytes] = []
    for i in range(vocab_size):
        prefix = " " if (i % 3 == 0) else ""
        tokens.append(f"{prefix}tok_{i:04d}".encode("ascii"))

    # Donor uses tiktoken.model; student uses ByteLevel tokenizer.json with permuted IDs
    perm_student = rng.permutation(vocab_size)
    tiktoken_lines: list[str] = []
    for tid, tok in enumerate(tokens):
        b64 = base64.b64encode(tok).decode("ascii")
        tiktoken_lines.append(f"{b64} {tid}")
    (donor_dir / "tiktoken.model").write_text("\n".join(tiktoken_lines) + "\n", encoding="utf-8")

    hf_vocab: dict[str, int] = {}
    for donor_id, tok in enumerate(tokens):
        student_id = int(perm_student[donor_id])
        hf_vocab[_encode_bytelevel(tok)] = student_id
    hf_tok_json = {
        "version": "1.0",
        "decoder": {"type": "ByteLevel", "add_prefix_space": True},
        "model": {"type": "BPE", "vocab": hf_vocab, "merges": []},
    }
    (student_dir / "tokenizer.json").write_text(json.dumps(hf_tok_json), encoding="utf-8")

    # Ground-truth orthogonal map Q_true: Y_tok = X_tok @ Q_true (exact in BF16 precision)
    q_true = _random_orthogonal(dim, rng)
    x_emb = rng.standard_normal((vocab_size, dim)).astype(np.float32) * 0.5
    # Align student rows to the permuted student token IDs
    y_emb = np.zeros((vocab_size, dim), dtype=np.float32)
    y_aligned = (x_emb.astype(np.float64) @ q_true).astype(np.float32)
    for donor_id in range(vocab_size):
        y_emb[int(perm_student[donor_id])] = y_aligned[donor_id]

    # Refusal subspace (2 x dim)
    ref_raw = rng.standard_normal((2, dim))
    ref_q, _ = np.linalg.qr(ref_raw.T)
    refusal_basis = ref_q.T[:2].astype(np.float32)
    refusal_path = tmp_path / "inkling_refusal_subspace.npy"
    np.save(refusal_path, refusal_basis)

    # MoE routers: donor layers 1..4 (24 experts x dim), student layers 0..3 (16 experts x dim)
    # Share a planted subspace rotated by Q_true, plus inject redundant expert pairs in student!
    donor_shard1: dict[str, tuple[np.ndarray, str]] = {
        "model.embed_tokens.weight": (x_emb, "BF16"),
    }
    donor_shard2: dict[str, tuple[np.ndarray, str]] = {}
    student_tensors: dict[str, tuple[np.ndarray, str]] = {
        "model.llm.embed.weight": (y_emb, "BF16"),
    }

    profile_router_rows: list[dict[str, Any]] = []
    planted_subspace_rank = 6
    base_sub = _random_orthogonal(dim, rng)[:planted_subspace_rank]  # [6, dim]

    for layer_i in range(4):
        d_layer = layer_i + 1
        s_layer = layer_i

        # Donor router has strong energy in base_sub (in donor coordinates) + refusal component
        coeff_d = rng.standard_normal((24, planted_subspace_rank))
        g_d = (coeff_d @ base_sub + 0.15 * rng.standard_normal((24, dim))).astype(np.float32)
        # Deliberately inject a refusal component (in rotated coords) to prove guard removes it!
        ref_in_donor = refusal_basis.astype(np.float64) @ q_true.T
        g_d += (0.4 * rng.standard_normal((24, 2)) @ ref_in_donor).astype(np.float32)

        d_name = f"model.layers.{d_layer}.block_sparse_moe.gate.weight"
        if layer_i < 2:
            donor_shard1[d_name] = (g_d, "BF16")
        else:
            donor_shard2[d_name] = (g_d, "BF16")

        # Student router shares rotated base_sub @ q_true + distinct orthogonal experts
        # Build near-orthogonal base experts so only planted pairs are redundant
        orth_rows = _random_orthogonal(dim, rng)[:16]
        g_s = (
            0.35 * (rng.standard_normal((16, planted_subspace_rank)) @ (base_sub @ q_true))
            + 0.9 * orth_rows
        ).astype(np.float32)
        # Normalize rows
        g_s /= np.maximum(np.linalg.norm(g_s, axis=1, keepdims=True), 1e-8)

        # Plant explicit high-redundancy pairs on layers 2 and 3
        if s_layer == 2:
            # 2 pairs with |cos| > 0.90
            g_s[1] = g_s[0] + 0.05 * orth_rows[15]
            g_s[3] = g_s[2] + 0.08 * orth_rows[14]
        elif s_layer == 3:
            # 1 pair > 0.95 and 1 pair ~ 0.78
            g_s[5] = g_s[4] + 0.03 * orth_rows[13]
            g_s[7] = 0.80 * g_s[6] + 0.60 * orth_rows[12]

        g_s /= np.maximum(np.linalg.norm(g_s, axis=1, keepdims=True), 1e-8)
        s_name = f"model.llm.layers.{s_layer}.mlp.gate.weight"
        student_tensors[s_name] = (g_s, "BF16")

        # Compute exact BF16 post-quantization redundant count for static profile cross-check
        g_s_bf16 = bf16_bytes_to_f32(f32_to_bf16_bytes(g_s), g_s.shape).astype(np.float64)
        g_s_u = g_s_bf16 / np.maximum(np.linalg.norm(g_s_bf16, axis=1, keepdims=True), 1e-12)
        cos = np.abs(g_s_u @ g_s_u.T)
        iu = np.triu_indices(16, k=1)
        red_cnt = int(np.sum(cos[iu] > 0.70))
        profile_router_rows.append(
            {
                "tensor_name": s_name,
                "layer_index": s_layer,
                "num_experts": 16,
                "hidden_dim": dim,
                "dtype": "BF16",
                "redundant_expert_pairs": red_cnt,
            }
        )

    write_safetensors_file(donor_dir / "model-00001-of-00002.safetensors", donor_shard1)
    write_safetensors_file(donor_dir / "model-00002-of-00002.safetensors", donor_shard2)
    donor_weight_map = {k: "model-00001-of-00002.safetensors" for k in donor_shard1}
    donor_weight_map.update({k: "model-00002-of-00002.safetensors" for k in donor_shard2})
    (donor_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": donor_weight_map}), encoding="utf-8"
    )

    write_safetensors_file(student_dir / "model-00001-of-00001.safetensors", student_tensors)
    student_weight_map = {k: "model-00001-of-00001.safetensors" for k in student_tensors}
    (student_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": student_weight_map}), encoding="utf-8"
    )

    student_profile_path = tmp_path / "student.static_profile.json"
    student_profile_path.write_text(
        json.dumps(
            {
                "schema": "cere.math.checkpoint_static_profile/v1",
                "profile_digest": "sha256:synthetic",
                "moe_router_profiles": profile_router_rows,
            }
        ),
        encoding="utf-8",
    )

    return {
        "donor_dir": donor_dir,
        "student_dir": student_dir,
        "refusal_path": refusal_path,
        "student_profile_path": student_profile_path,
        "q_true": q_true,
        "dim": dim,
        "expected_redundant_total": sum(r["redundant_expert_pairs"] for r in profile_router_rows),
    }


def test_streaming_bf16_row_slice_exactness_and_byte_budget(tmp_path: Path) -> None:
    """Row-sliced BF16 reads must match full-tensor decode bit-for-bit with minimal I/O."""
    rng = np.random.default_rng(123)
    mat = rng.standard_normal((512, 64)).astype(np.float32)
    ckpt_dir = tmp_path / "ckpt_bf16"
    write_safetensors_file(
        ckpt_dir / "model-00001-of-00001.safetensors",
        {
            "model.embed_tokens.weight": (mat, "BF16"),
            "other.f16.weight": (mat[:8], "F16"),
            "other.f32.weight": (mat[:8], "F32"),
        },
    )

    ckpt = StreamingSafeTensorsCheckpoint(ckpt_dir)
    # Non-contiguous, unsorted, with duplicate indices
    row_ids = [500, 3, 4, 5, 210, 3, 0, 511, 42]
    sliced = ckpt.read_tensor_rows("model.embed_tokens.weight", row_ids, out_dtype=np.float32)

    # Only 8 unique rows x 64 cols x 2 bytes = 1024 bytes should be read from disk!
    assert ckpt.bytes_read == 8 * 64 * 2

    full = ckpt.read_tensor("model.embed_tokens.weight", out_dtype=np.float32)
    np.testing.assert_array_equal(sliced, full[row_ids])

    # Verify BF16 round-trip precision (< 1% relative error for normal values)
    expected_bf16 = bf16_bytes_to_f32(f32_to_bf16_bytes(mat), mat.shape)
    np.testing.assert_array_equal(full, expected_bf16)

    # Verify F16, F32, and F8_E4M3 decoding
    np.testing.assert_allclose(
        ckpt.read_tensor("other.f16.weight"), mat[:8].astype(np.float16).astype(np.float32)
    )
    np.testing.assert_array_equal(ckpt.read_tensor("other.f32.weight"), mat[:8])
    fp8_one = bytes([0x38])  # E4M3FN: exp=7 (bias 7 -> 2^0), mant=0 -> 1.0
    np.testing.assert_allclose(decode_safetensors_bytes(fp8_one, "F8_E4M3", (1,)), [1.0])


def test_l5_procrustes_recovers_ground_truth_orthogonal_rotation() -> None:
    """Exact Orthogonal Procrustes must recover Q_true with R^2 > 0.99 & Top-1 == 1.0."""
    rng = np.random.default_rng(101)
    dim = 48
    n_train, n_test = 320, 80
    q_true = _random_orthogonal(dim, rng)

    x_all = rng.standard_normal((n_train + n_test, dim))
    y_all = x_all @ q_true + 1e-4 * rng.standard_normal((n_train + n_test, dim))

    q_est, _w, summary = fit_and_evaluate_l5_alignment(
        x_all[:n_train],
        y_all[:n_train],
        x_all[n_train:],
        y_all[n_train:],
    )

    assert summary["procrustes_r2"] > 0.99
    assert summary["procrustes_mean_cos"] > 0.99
    assert summary["procrustes_top1_retrieval"] == 1.0
    assert summary["procrustes_top10_retrieval"] == 1.0
    assert summary["procrustes_cka"] > 0.99
    assert summary["procrustes_diagnostics"]["ortho_frobenius_error"] < 1e-10
    assert summary["transfer_verdict"] == "DirectLinearBridge"
    np.testing.assert_allclose(q_est, q_true, atol=1e-2)


def test_l5_ridge_affine_recovers_non_orthogonal_anisotropic_map() -> None:
    """Ridge affine stitching must recover a non-orthogonal affine map where Procrustes lags."""
    rng = np.random.default_rng(202)
    dim = 40
    n_train, n_test = 400, 100

    # Strongly anisotropic non-orthogonal linear map (different singular scales + shear)
    u = _random_orthogonal(dim, rng)
    v = _random_orthogonal(dim, rng)
    scales = np.geomspace(12.0, 0.05, num=dim)
    a_true = u @ np.diag(scales) @ v.T
    bias_true = rng.standard_normal(dim) * 0.7

    x_all = rng.standard_normal((n_train + n_test, dim))
    y_all = x_all @ a_true + bias_true + 0.01 * rng.standard_normal((n_train + n_test, dim))

    _q, _w, summary = fit_and_evaluate_l5_alignment(
        x_all[:n_train],
        y_all[:n_train],
        x_all[n_train:],
        y_all[n_train:],
    )

    # Ridge must recover the non-orthogonal map cleanly and outperform Procrustes
    assert summary["ridge_r2"] > 0.95
    assert summary["ridge_mean_cos"] > 0.98
    assert summary["ridge_top1_retrieval"] == 1.0
    assert summary["ridge_r2"] > summary["procrustes_r2"] + 0.15
    assert summary["ridge_mean_cos"] > summary["procrustes_mean_cos"] + 0.10
    # Raw-scale centered R^2 must also be near 1.0 for ridge
    assert summary["centered_raw_scale"]["ridge"]["r2"] > 0.99
    assert compute_linear_cka(x_all[n_train:], x_all[n_train:] @ u) == pytest.approx(1.0, abs=1e-9)


def test_refusal_subspace_guard_orthogonality_and_fail_closed() -> None:
    """Refusal guard must enforce < 1e-6 leakage and raise RuntimeError if violated."""
    rng = np.random.default_rng(303)
    dim = 64
    basis = rng.standard_normal((2, dim))
    guard = RefusalSubspaceGuard(basis)

    # Construct vectors heavily contaminated with refusal subspace
    raw_vecs = rng.standard_normal((32, dim))
    raw_vecs += 5.0 * (rng.standard_normal((32, 2)) @ guard.basis)

    pre_leak_check = guard.max_leakage(raw_vecs)
    assert pre_leak_check > 0.5

    proj_vecs, pre_leak, post_leak = guard.project_orthogonal(raw_vecs)
    assert pre_leak == pytest.approx(pre_leak_check, rel=1e-9)
    assert post_leak < REFUSAL_LEAKAGE_THRESHOLD
    assert post_leak < 1e-14
    assert guard.max_leakage(proj_vecs) < 1e-14

    # Fail-closed check: impossible negative threshold must raise RuntimeError
    strict_guard = RefusalSubspaceGuard(basis, leakage_threshold=-1.0)
    with pytest.raises(RuntimeError, match="FAIL-CLOSED REFUSAL GUARD VIOLATION"):
        strict_guard.project_orthogonal(raw_vecs)


def test_end_to_end_l5_l6_pipeline_manifest_et_and_graft_plan(tmp_path: Path) -> None:
    """Full end-to-end pipeline over synthetic BF16 checkpoints, ET-only report, & SHA-256 manifest."""
    fixture = _build_synthetic_checkpoints(tmp_path, dim=32, vocab_size=160, seed=17)
    out_dir = tmp_path / "l5_l6_out"

    # Verify multi-format tokenizer loaders agree
    d_vocab, d_src, d_fmt = load_checkpoint_vocab(fixture["donor_dir"])
    s_vocab, s_src, s_fmt = load_checkpoint_vocab(fixture["student_dir"])
    assert d_fmt == "tiktoken_bpe" and d_src == "tiktoken.model"
    assert s_fmt == "hf_tokenizer_json" and s_src == "tokenizer.json"
    assert len(set(d_vocab) & set(s_vocab)) == 160

    report = run_l5_l6_transfer_probe(
        donor_dir=fixture["donor_dir"],
        student_dir=fixture["student_dir"],
        out_dir=out_dir,
        refusal_subspace_path=fixture["refusal_path"],
        student_profile_path=fixture["student_profile_path"],
        max_shared_tokens=160,
        max_router_layers=4,
        subspace_rank=6,
        max_graft_slots=8,
        seed=42,
        save_matrix=True,
        matrix_dtype="float32",
    )

    assert report["schema"] == SCHEMA_L5_L6_REPORT
    assert report["timezone"] == "America/New_York"

    # L5 metrics must recover planted Q_true even through BF16 quantization
    l5 = report["l5_embedding_alignment"]
    assert l5["procrustes_r2"] > 0.99
    assert l5["procrustes_mean_cos"] > 0.99
    assert l5["procrustes_top1_retrieval"] == 1.0
    assert l5["transfer_verdict"] == "DirectLinearBridge"

    # Router subspace overlap must increase substantially after Q rotation
    rs = report["l5_l6_router_alignment"]["summary"]
    assert rs["pairs_evaluated"] == 4
    assert rs["mean_subspace_overlap_cos2_after"] > rs["mean_subspace_overlap_cos2_before"] + 0.15
    assert rs["max_refusal_leakage_after_projection"] < REFUSAL_LEAKAGE_THRESHOLD

    # Check all expected output artifacts exist
    report_json_p = out_dir / "l5_l6_kimi_to_inkling_report.json"
    report_md_p = out_dir / "L5_L6_KIMI_TO_INKLING_REPORT.md"
    graft_plan_p = out_dir / "l6_certified_graft_plan.json"
    matrix_p = out_dir / "l5_procrustes_Q_32x32.npy"
    manifest_p = out_dir / "l5_l6_manifest.json"
    for p in (report_json_p, report_md_p, graft_plan_p, matrix_p, manifest_p):
        assert p.is_file(), f"Missing artifact: {p}"

    # Verify saved Procrustes Q matrix is orthogonal
    q_loaded = np.load(matrix_p)
    assert q_loaded.shape == (32, 32)
    np.testing.assert_allclose(q_loaded.T @ q_loaded, np.eye(32), atol=1e-5)

    # Verify ET-only policy: ZERO 'UTC' strings anywhere in Markdown or JSON outputs
    md_text = report_md_p.read_text(encoding="utf-8")
    assert "UTC" not in md_text
    assert "America/New_York" in md_text
    assert "UTC" not in report_json_p.read_text(encoding="utf-8")
    assert "UTC" not in graft_plan_p.read_text(encoding="utf-8")
    assert "UTC" not in manifest_p.read_text(encoding="utf-8")

    # Verify L6 graft plan details & static profile cross-check
    graft_plan = json.loads(graft_plan_p.read_text(encoding="utf-8"))
    assert graft_plan["schema"] == SCHEMA_L6_GRAFT_PLAN
    assert graft_plan["measured_redundant_pairs_total"] == fixture["expected_redundant_total"]
    assert graft_plan["student_static_profile_crosscheck"]["exact_count_match"] is True
    assert graft_plan["refusal_guard"]["certified_fail_closed"] is True
    assert graft_plan["refusal_guard"]["max_certified_refusal_leakage"] < REFUSAL_LEAKAGE_THRESHOLD
    assert graft_plan["total_candidate_graft_slots"] >= 3
    assert graft_plan["tier1_gt_0.85_slots"] >= 3

    # Verify no target slot overlaps with a retained twin slot in the same layer
    targets = {(c["student_layer"], c["target_expert_slot"]) for c in graft_plan["candidates"]}
    twins = {(c["student_layer"], c["retained_twin_expert_slot"]) for c in graft_plan["candidates"]}
    assert targets.isdisjoint(twins)
    for cand in graft_plan["candidates"]:
        assert cand["certified_refusal_leakage"] < REFUSAL_LEAKAGE_THRESHOLD
        assert cand["refusal_guard_status"] == "CERTIFIED_ORTHOGONAL"
        assert "--verify-graft-slot" in cand["citb_verification_command"]

    # Verify SHA-256 manifest matches every artifact on disk
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert manifest["schema"] == SCHEMA_L5_L6_MANIFEST
    assert set(manifest["files"].keys()) == {
        "l5_l6_kimi_to_inkling_report.json",
        "L5_L6_KIMI_TO_INKLING_REPORT.md",
        "l6_certified_graft_plan.json",
        "l5_procrustes_Q_32x32.npy",
    }
    for fname, entry in manifest["files"].items():
        fpath = out_dir / fname
        assert sha256_file(fpath) == entry["sha256"]
        assert fpath.stat().st_size == entry["bytes"]

    # Verify CLI --verify-graft-slot and --json flags
    rc_verify = main(
        [
            "--verify-graft-slot",
            "L6-GRAFT-001",
            "--graft-plan",
            str(graft_plan_p),
            "--refusal-subspace",
            str(fixture["refusal_path"]),
        ]
    )
    assert rc_verify == 0

    cli_out = tmp_path / "cli_out"
    rc_cli = main(
        [
            "--donor-dir",
            str(fixture["donor_dir"]),
            "--student-dir",
            str(fixture["student_dir"]),
            "--out-dir",
            str(cli_out),
            "--refusal-subspace",
            str(fixture["refusal_path"]),
            "--student-profile",
            str(fixture["student_profile_path"]),
            "--max-shared-tokens",
            "120",
            "--no-save-matrix",
            "--json",
        ]
    )
    assert rc_cli == 0
    assert not (cli_out / "l5_procrustes_Q_32x32.npy").exists()
    assert (cli_out / "l5_l6_manifest.json").is_file()
