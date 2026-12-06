"""Isolated pytest suite for RSI Research Upgrades #5 & #6.

All tests are strictly isolated inside pytest's ``tmp_path`` and NEVER touch
``/mnt/nas/Models``, prod GPU 1 (``:18307``), or any live forge directory.
"""

from __future__ import annotations

import http.server
import json
import math
import socketserver
import struct
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tools.cere_intelligence.editswap_composition_and_microlab import (
    INIT_REGIMES,
    MOTIF_NAMES,
    REFUSAL_LEAKAGE_LIMIT,
    SCHEMA_ADAPTER_INTERFERENCE,
    SCHEMA_COMPOSITION_LOO_AUDIT,
    SCHEMA_COMPOSITION_MICROLAB_MANIFEST,
    SCHEMA_MICROLAB_ABLATION,
    CereMicroLabRunner,
    EditSwapCompositionPruner,
    LiveDevEditSwapVerifier,
    MicroTransformerModel,
    ProdEndpointBlockedError,
    assert_non_prod_editswap_url,
    compute_pairwise_interference,
    generate_multihop_symbol_depth_dataset,
    load_mined_init_scaling_laws,
    main,
    sha256_file,
    stream_safetensors_tensors,
    write_safetensors_f32,
)


# ---------------------------------------------------------------------------
# Helpers for synthetic LoRA / steering .safetensors fixtures in tmp_path
# ---------------------------------------------------------------------------


def _make_lora_dir(
    root: Path,
    name: str,
    b_mat: np.ndarray,
    a_mat: np.ndarray,
    *,
    lora_alpha: float | None = None,
    eval_score: float | None = None,
    layer_idx: int = 4,
) -> Path:
    d_out, rank = b_mat.shape
    assert a_mat.shape[0] == rank
    out_dir = root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = {
        f"base_model.model.model.llm.layers.{layer_idx}.attn.wo_ud.lora_B.weight": b_mat.astype(np.float32),
        f"base_model.model.model.llm.layers.{layer_idx}.attn.wo_ud.lora_A.weight": a_mat.astype(np.float32),
    }
    write_safetensors_f32(
        out_dir / "adapter_model.safetensors",
        tensors,
        metadata={"format": "pt", "test_asset": name},
    )
    cfg = {
        "peft_type": "LORA",
        "r": int(rank),
        "lora_alpha": float(lora_alpha if lora_alpha is not None else rank),
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    if eval_score is not None:
        (out_dir / "eval_manifest.json").write_text(
            json.dumps({"eval_score": float(eval_score)}), encoding="utf-8"
        )
    return out_dir


def _write_bf16_safetensors(path: Path, name: str, arr_f32: np.ndarray) -> None:
    """Write a BF16 tensor in standard safetensors binary format without PyTorch."""
    u32 = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    bf16_u16 = (u32 >> 16).astype("<u2")
    raw = bf16_u16.tobytes()
    header = {
        name: {
            "dtype": "BF16",
            "shape": list(arr_f32.shape),
            "data_offsets": [0, len(raw)],
        }
    }
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + raw)


def _orthonormal_columns(d: int, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(d, k)), mode="reduced")
    return q[:, :k]


# ---------------------------------------------------------------------------
# Test 1: Pure-Python Streaming SafeTensors Reader (F32, BF16, Steering)
# ---------------------------------------------------------------------------


def test_streaming_safetensors_reads_f32_bf16_and_steering(tmp_path: Path) -> None:
    arr = np.array([[1.5, -2.25, 0.5], [3.0, 0.0, -0.75]], dtype=np.float32)
    f32_path = tmp_path / "f32.safetensors"
    write_safetensors_f32(f32_path, {"w.f32": arr}, metadata={"origin": "unit_test"})
    loaded_f32, meta = stream_safetensors_tensors(f32_path)
    assert meta["origin"] == "unit_test"
    np.testing.assert_allclose(loaded_f32["w.f32"], arr, atol=1e-6)

    bf16_path = tmp_path / "bf16.safetensors"
    _write_bf16_safetensors(bf16_path, "w.bf16", arr)
    loaded_bf16, _ = stream_safetensors_tensors(bf16_path)
    np.testing.assert_allclose(loaded_bf16["w.bf16"], arr, atol=1e-2)

    steer_path = tmp_path / "per_visit_editswap" / "steer.safetensors"
    steer_tensor = np.zeros((2, 4, 32), dtype=np.float32)
    steer_tensor[0, 0, 0] = 2.0
    steer_tensor[1, 2, 1] = 1.5
    write_safetensors_f32(steer_path, {"editswap.per_visit.dirs": steer_tensor})

    pruner = EditSwapCompositionPruner(refusal_subspace_path=None, max_rank=8)
    assets, _, _ = pruner.load_assets_from_paths([steer_path])
    assert len(assets) == 1
    assert assets[0].asset_kind == "per_visit_steering"
    assert assets[0].ambient_dim == 32
    assert assets[0].effective_rank == 2


# ---------------------------------------------------------------------------
# Test 2: Pairwise Interference Separates Orthogonal (<0.05) vs Colliding (>0.85)
# ---------------------------------------------------------------------------


def test_pairwise_interference_separates_orthogonal_vs_colliding(tmp_path: Path) -> None:
    d, r, d_in = 64, 4, 32
    basis = _orthonormal_columns(d, 16, seed=101)
    u_a = basis[:, 0:4]
    u_b_orth = basis[:, 4:8]
    # Colliding adapter C shares >95% subspace with A
    u_c_colliding = 0.96 * u_a + 0.28 * basis[:, 8:12]
    a_fixed = np.eye(r, d_in, dtype=np.float64)

    dir_a = _make_lora_dir(tmp_path, "adapter_a", u_a * 2.0, a_fixed, eval_score=0.9)
    dir_b = _make_lora_dir(tmp_path, "adapter_b_orth", u_b_orth * 2.0, a_fixed, eval_score=0.85)
    dir_c = _make_lora_dir(tmp_path, "adapter_c_collide", u_c_colliding * 2.0, a_fixed, eval_score=0.6)

    pruner = EditSwapCompositionPruner(refusal_subspace_path=None)
    assets, _, _ = pruner.load_assets_from_paths(
        [
            dir_a / "adapter_model.safetensors",
            dir_b / "adapter_model.safetensors",
            dir_c / "adapter_model.safetensors",
        ]
    )
    by_id = {a.asset_id: a for a in assets}

    pair_ab = compute_pairwise_interference(by_id["adapter_a"], by_id["adapter_b_orth"])
    pair_ac = compute_pairwise_interference(by_id["adapter_a"], by_id["adapter_c_collide"])

    assert pair_ab["max_principal_cosine"] < 0.05
    assert pair_ab["frobenius_overlap"] < 0.05
    assert pair_ab["destructive_interference"] is False
    assert pair_ab["grassmannian_chordal_distance"] > 1.9

    assert pair_ac["max_principal_cosine"] > 0.85
    assert pair_ac["frobenius_overlap"] > 0.85
    assert pair_ac["cos_theta_max"] > 0.85
    assert pair_ac["destructive_interference"] is True
    assert pair_ac["norm_ratio_interference"] > 0.80


# ---------------------------------------------------------------------------
# Test 3: LOO & Exact Shapley Attribution Classifies KEEP, CONSOLIDATE, PRUNE
# ---------------------------------------------------------------------------


def test_loo_and_shapley_classifies_keep_consolidate_and_prune(tmp_path: Path) -> None:
    d, r, d_in = 64, 3, 24
    basis = _orthonormal_columns(d, 20, seed=202)
    # Refusal subspace occupies columns 18:20
    q_ref = basis[:, 18:20].T  # shape (2, 64)
    a_fixed = np.eye(r, d_in, dtype=np.float64)

    # 1. keep_orth: strictly orthogonal to everything else & refusal-free -> KEEP
    u_keep = basis[:, 0:3]
    # 2 & 3. syn_a & syn_b: overlap ~0.55 (in [0.35, 0.75)) -> CONSOLIDATE
    u_syn_a = basis[:, 3:6]
    u_syn_b = math.sqrt(0.30) * basis[:, 3:6] + math.sqrt(0.70) * basis[:, 6:9]  # cos = sqrt(0.30) ~= 0.548
    # 4. redundant_collide: nearly identical to keep_orth (overlap > 0.95) -> PRUNE
    u_collide = 0.99 * u_keep + 0.14 * basis[:, 9:12]
    # 5. refusal_leaker: aligns with refusal subspace -> PRUNE
    u_refuse = 0.5 * basis[:, 12:15] + 0.5 * np.hstack([basis[:, 18:20], basis[:, 15:16]])

    d1 = _make_lora_dir(tmp_path, "keep_orth", u_keep * 2.0, a_fixed, eval_score=1.0)
    d2 = _make_lora_dir(tmp_path, "syn_a", u_syn_a * 1.8, a_fixed, eval_score=0.9)
    d3 = _make_lora_dir(tmp_path, "syn_b", u_syn_b * 1.8, a_fixed, eval_score=0.85)
    d4 = _make_lora_dir(tmp_path, "redundant_collide", u_collide * 1.0, a_fixed, eval_score=0.4)
    d5 = _make_lora_dir(tmp_path, "refusal_leaker", u_refuse * 1.5, a_fixed, eval_score=0.95)

    pruner = EditSwapCompositionPruner(refusal_subspace_path=None, max_rank=8)
    audit = pruner.run_audit(
        adapter_dirs=[d1, d2, d3, d4, d5],
        out_dir=tmp_path / "out",
        refusal_subspace_matrix=q_ref,
    )

    assert audit["schema"] == SCHEMA_COMPOSITION_LOO_AUDIT
    assert audit["pairwise_interference"]["schema"] == SCHEMA_ADAPTER_INTERFERENCE

    loo = audit["loo_and_shapley"]
    assert loo["exact_shapley"] is True
    assert loo["shapley_efficiency_error"] < 1e-9

    decisions = {row["asset_id"]: row["decision"] for row in loo["per_asset"]}
    loo_deltas = {row["asset_id"]: row["loo_delta"] for row in loo["per_asset"]}

    assert decisions["keep_orth"] == "KEEP"
    assert loo_deltas["keep_orth"] > 0.0
    assert decisions["syn_a"] == "CONSOLIDATE"
    assert decisions["syn_b"] == "CONSOLIDATE"
    assert decisions["redundant_collide"] == "PRUNE"
    assert loo_deltas["redundant_collide"] <= 0.0
    assert decisions["refusal_leaker"] == "PRUNE"


# ---------------------------------------------------------------------------
# Test 4: SVD Consolidation Preserves >=90% Energy & Certifies <1e-6 Refusal Leakage
# ---------------------------------------------------------------------------


def test_svd_consolidation_energy_and_refusal_projection_certified(tmp_path: Path) -> None:
    d, r, d_in = 64, 4, 24
    basis = _orthonormal_columns(d, 20, seed=303)
    q_ref_rows = basis[:, 18:20].T  # (2, 64)
    a_fixed = np.eye(r, d_in, dtype=np.float64)

    # Deliberately inject refusal leakage into inputs and consolidate directly
    u1 = basis[:, 0:4] + 0.15 * np.hstack([basis[:, 18:20], basis[:, 18:20]])
    u2 = basis[:, 4:8] + 0.10 * np.hstack([basis[:, 18:20], np.zeros((d, 2))])
    # Dominant singular values concentrated in top 6 modes so max_rank=6 retains >= 90% energy
    s1 = np.diag([4.0, 3.0, 2.0, 0.2])
    s2 = np.diag([3.5, 2.5, 1.5, 0.15])

    d1 = _make_lora_dir(tmp_path, "asset_1", u1 @ s1, a_fixed, eval_score=0.9)
    d2 = _make_lora_dir(tmp_path, "asset_2", u2 @ s2, a_fixed, eval_score=0.85)

    pruner = EditSwapCompositionPruner(refusal_subspace_path=None, max_rank=6)
    assets, q_ref, _ = pruner.load_assets_from_paths(
        [d1 / "adapter_model.safetensors", d2 / "adapter_model.safetensors"],
        refusal_subspace_matrix=q_ref_rows,
    )
    cons_path = tmp_path / "consolidated.safetensors"
    cons = pruner.consolidate_svd_with_refusal_projection(
        assets, q_ref=q_ref, max_rank=6, out_safetensors_path=cons_path
    )

    assert cons["pre_projection_refusal_leakage"] > 1e-2
    assert cons["post_projection_refusal_leakage"] < REFUSAL_LEAKAGE_LIMIT
    assert cons["refusal_projection_certified"] is True
    assert cons["energy_retained"] >= 0.90
    assert cons["consolidated_rank"] == 6
    assert cons["compression_ratio"] == pytest.approx(8.0 / 6.0, rel=1e-4)
    assert cons_path.exists()
    assert cons["artifact_sha256"] == sha256_file(cons_path)


# ---------------------------------------------------------------------------
# Test 5: Live Dev EditSwap Verifier Guarantees Reset on Success & Error
# ---------------------------------------------------------------------------


def test_live_dev_editswap_verifier_guarantees_reset_even_on_error() -> None:
    recorded: list[tuple[str, str]] = []
    fail_on_second = {"enabled": False}

    class _MockEditSwapHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            recorded.append(("GET", self.path))
            if self.path == "/v1/cere/edits":
                payload = json.dumps({"edits": ["edit-a", "edit-b"]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            recorded.append(("POST", self.path))
            if fail_on_second["enabled"] and "/edit-b/on" in self.path:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":"simulated_activation_fault"}')
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')

    class _ReusableServer(socketserver.ThreadingTCPServer):
        allow_reuse_address = True

    server = _ReusableServer(("127.0.0.1", 0), _MockEditSwapHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        verifier = LiveDevEditSwapVerifier(base_url=f"http://127.0.0.1:{port}", operator_token="tok-dev")

        # 1) Happy path
        res = verifier.verify_stack(
            ["edit-a", "edit-b"],
            expected_sha256_map={"edit-a": "sha256:abc123"},
            probe_fn=lambda: {"score": 0.92},
        )
        assert res["ok"] is True
        assert res["reset_called"] is True
        assert res["reset_status"] == 200
        assert ("GET", "/v1/cere/edits") in recorded
        assert ("POST", "/v1/cere/edits/edit-a/on?expected_sha256=abc123") in recorded
        assert recorded[-1] == ("POST", "/v1/cere/edits/reset")

        # 2) Error during activation -> reset MUST still be called!
        recorded.clear()
        fail_on_second["enabled"] = True
        with pytest.raises(RuntimeError, match="edit-b"):
            verifier.verify_stack(["edit-a", "edit-b"])
        assert recorded[-1] == ("POST", "/v1/cere/edits/reset")

        # 3) Error during probe_fn -> reset MUST still be called!
        recorded.clear()
        fail_on_second["enabled"] = False
        with pytest.raises(ValueError, match="probe_boom"):
            verifier.verify_stack(["edit-a"], probe_fn=lambda: (_ for _ in ()).throw(ValueError("probe_boom")))
        assert recorded[-1] == ("POST", "/v1/cere/edits/reset")
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# Test 6: Prod GPU 1 (:18307) Hard-Block Guard
# ---------------------------------------------------------------------------


def test_prod_gpu1_port_18307_strictly_hard_blocked() -> None:
    with pytest.raises(ProdEndpointBlockedError):
        assert_non_prod_editswap_url("http://127.0.0.1:18307")
    with pytest.raises(ProdEndpointBlockedError):
        LiveDevEditSwapVerifier(base_url="http://127.0.0.1:18307/v1/cere/edits")
    with pytest.raises(ProdEndpointBlockedError):
        LiveDevEditSwapVerifier(base_url="http://prod-t4.local:18309")


# ---------------------------------------------------------------------------
# Test 7: Exact Analytical Gradients Verified Against Finite Differences (All 4 Motifs)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("motif", MOTIF_NAMES)
def test_microlab_analytical_gradients_match_finite_diff(motif: str) -> None:
    ds = generate_multihop_symbol_depth_dataset(n_train=6, n_val=4, seed=19)
    x, y = ds["train_x"][:2], ds["train_y"][:2]
    pw, qm = ds["pos_weights"], ds["query_mask"]

    model = MicroTransformerModel(
        motif=motif,
        init_regime="cere_opt_mined_depth_law",
        d_model=16,
        n_layers=2,
        n_heads=2,
        seq_len=15,
        seed=23,
    )
    loss, _, grads = model.forward_and_loss(x, y, pw, qm, need_grads=True)
    assert math.isfinite(loss)
    assert grads is not None

    eps = 1e-5
    rng = np.random.default_rng(77)
    max_rel_err = 0.0
    for name, p in model.params.items():
        flat_p = p.ravel()
        flat_g = grads[name].ravel()
        idxs = rng.choice(len(flat_p), size=min(3, len(flat_p)), replace=False)
        for idx in idxs:
            orig = flat_p[idx]
            flat_p[idx] = orig + eps
            lp, _, _ = model.forward_and_loss(x, y, pw, qm, need_grads=False)
            flat_p[idx] = orig - eps
            lm, _, _ = model.forward_and_loss(x, y, pw, qm, need_grads=False)
            flat_p[idx] = orig
            num_g = (lp - lm) / (2.0 * eps)
            ana_g = flat_g[idx]
            rel_err = abs(num_g - ana_g) / max(1e-7, abs(num_g) + abs(ana_g))
            max_rel_err = max(max_rel_err, rel_err)
    assert max_rel_err < 1e-5, f"Gradient mismatch for {motif}: max_rel_err={max_rel_err:.2e}"


# ---------------------------------------------------------------------------
# Test 8: Micro-Lab Trains All 4 Motifs x 2 Init Regimes (Finite, Decreasing Loss)
# ---------------------------------------------------------------------------


def test_microlab_trains_all_four_motifs_and_both_init_regimes(tmp_path: Path) -> None:
    # Provide an isolated mock empirical_init_scaling_laws.json in tmp_path
    fw_dir = tmp_path / "fourth_wave"
    fw_dir.mkdir(parents=True, exist_ok=True)
    (fw_dir / "empirical_init_scaling_laws.json").write_text(
        json.dumps(
            {
                "cere_math_synthesize_priors": {
                    "subsystems": {
                        "attention_and_norms": {"depth_log_norm_slope": -0.758477},
                        "linear_recurrent_attention": {"depth_log_norm_slope": -0.129381},
                        "moe_router_and_shared_expert": {"depth_log_norm_slope": -1.241229},
                        "dense_mlp": {"depth_log_norm_slope": 0.0},
                    }
                },
                "moe_router_priors": {"d_log_router_norm_d_depth_frac": -0.623232},
            }
        ),
        encoding="utf-8",
    )

    runner = CereMicroLabRunner(
        nas_dir=tmp_path,
        d_model=32,
        n_layers=3,
        n_heads=4,
        steps=24,
        batch_size=32,
        seed=42,
    )
    report = runner.run_ablation()
    assert report["schema"] == SCHEMA_MICROLAB_ABLATION
    assert str(fw_dir / "empirical_init_scaling_laws.json") == report["empirical_init_laws"]["source"]
    assert len(report["runs"]) == len(MOTIF_NAMES) * len(INIT_REGIMES) == 8

    seen_pairs = set()
    for row in report["runs"]:
        seen_pairs.add((row["motif"], row["init_regime"]))
        assert row["all_gradients_finite"] is True
        assert row["max_grad_norm"] > 0.0
        assert row["final_val_loss"] < row["initial_val_loss"]
        assert row["wall_clock_ms"] > 0.0
        assert row["effective_tok_per_sec"] > 0.0
        assert row["verdict"] in ("PROMOTE_TO_CERE_ARCH_OPT", "REJECT")
        # Matched parameter budget within 25% of baseline
        assert 0.75 <= row["param_ratio_vs_baseline"] <= 1.25

    assert seen_pairs == {(m, r) for m in MOTIF_NAMES for r in INIT_REGIMES}
    assert len(report["init_law_comparisons"]) == 4


# ---------------------------------------------------------------------------
# Test 9: Micro-Lab Deterministic Seeded Reproducibility & Init-Law Loading
# ---------------------------------------------------------------------------


def test_microlab_deterministic_seeded_reproducibility(tmp_path: Path) -> None:
    laws = load_mined_init_scaling_laws(tmp_path / "nonexistent_nas")
    assert laws["slopes"]["attention_and_norms"] == pytest.approx(-0.758477, rel=1e-6)
    assert laws["slopes"]["moe_router"] == pytest.approx(-0.623232, rel=1e-6)

    r1 = CereMicroLabRunner(nas_dir=tmp_path, d_model=24, n_layers=2, n_heads=4, steps=12, seed=99).run_ablation()
    r2 = CereMicroLabRunner(nas_dir=tmp_path, d_model=24, n_layers=2, n_heads=4, steps=12, seed=99).run_ablation()

    for a, b in zip(r1["runs"], r2["runs"]):
        assert a["motif"] == b["motif"]
        assert a["init_regime"] == b["init_regime"]
        assert a["final_val_loss"] == b["final_val_loss"]
        assert a["val_exact_match_accuracy"] == b["val_exact_match_accuracy"]
        assert a["max_grad_norm"] == b["max_grad_norm"]
        assert a["verdict"] == b["verdict"]


# ---------------------------------------------------------------------------
# Test 10: Fail-Closed Rejection on Unstable Gradient Norm Threshold
# ---------------------------------------------------------------------------


def test_microlab_fail_closed_rejects_unstable_gradients(tmp_path: Path) -> None:
    # Set absurdly tight max_stable_grad_norm so every candidate MUST be rejected fail-closed!
    runner = CereMicroLabRunner(
        nas_dir=tmp_path,
        d_model=24,
        n_layers=2,
        n_heads=4,
        steps=10,
        seed=7,
        max_stable_grad_norm=1e-6,
    )
    report = runner.run_ablation()
    assert report["promoted_candidates"] == []
    for row in report["runs"]:
        assert row["verdict"] == "REJECT"
        assert any("max_grad_norm" in reason for reason in row["rejection_reasons"])


# ---------------------------------------------------------------------------
# Test 11: End-to-End CLI Emits JSONs, ET-Only Report (Zero UTC), & SHA-256 Manifest
# ---------------------------------------------------------------------------


def test_end_to_end_cli_emits_all_artifacts_et_only_and_sha256_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d, r, d_in = 48, 3, 24
    basis = _orthonormal_columns(d, 14, seed=505)
    a_fixed = np.eye(r, d_in, dtype=np.float64)

    adapters_root = tmp_path / "adapters"
    _make_lora_dir(adapters_root, "adapter_iter_001", basis[:, 0:3] * 2.0, a_fixed, eval_score=0.92)
    _make_lora_dir(adapters_root, "adapter_iter_002", basis[:, 3:6] * 1.9, a_fixed, eval_score=0.88)

    refusal_path = tmp_path / "refusal_2x48.npy"
    np.save(refusal_path, basis[:, 12:14].T.astype(np.float32))

    out_dir = tmp_path / "artifacts"
    rc = main(
        [
            "--out-dir",
            str(out_dir),
            "--nas-dir",
            str(tmp_path / "isolated_nas"),
            "--adapter-dirs",
            str(adapters_root),
            "--refusal-subspace",
            str(refusal_path),
            "--steps",
            "15",
            "--d-model",
            "24",
            "--n-layers",
            "2",
            "--max-rank",
            "4",
            "--seed",
            "42",
            "--json",
        ]
    )
    assert rc == 0
    stdout_json = json.loads(capsys.readouterr().out)
    assert "microlab_winner" in stdout_json
    assert stdout_json["svd_consolidation"]["refusal_projection_certified"] is True

    comp_file = out_dir / "editswap_composition_loo_audit.json"
    micro_file = out_dir / "microlab_arch_init_ablation.json"
    report_file = out_dir / "COMPOSITION_AND_MICROLAB_REPORT.md"
    manifest_file = out_dir / "composition_microlab_manifest.json"

    for f in (comp_file, micro_file, report_file, manifest_file):
        assert f.exists(), f"Missing expected artifact: {f}"

    report_text = report_file.read_text(encoding="utf-8")
    assert "UTC" not in report_text
    assert "(ET)" in report_text
    assert "Upgrade #5" in report_text
    assert "Upgrade #6" in report_text

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["schema"] == SCHEMA_COMPOSITION_MICROLAB_MANIFEST
    assert "UTC" not in json.dumps(manifest)
    for name, entry in manifest["artifacts"].items():
        art_path = Path(entry["path"])
        assert art_path.exists(), f"Manifest entry missing on disk: {name}"
        assert entry["sha256"] == sha256_file(art_path)
        assert entry["size_bytes"] == art_path.stat().st_size
