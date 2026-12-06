"""Isolated pytest suite for Item #5:
``tools/cere_intelligence/emo_and_math_v2_autominer.py``.

All tests are strictly ``tmp_path``-isolated: zero writes to ``/mnt/nas/Models``,
zero contact with prod GPU 1 (``:18307``), and zero mutation of protected telemetry.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path

import numpy as np
import pytest

from tools.cere_intelligence import emo_and_math_v2_autominer as am


def _sha256_file(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _make_block_modular_router(
    *,
    num_experts: int = 128,
    hidden_dim: int = 256,
    num_clusters: int = 8,
    noise_scale: float = 0.22,
    seed: int = 42,
) -> np.ndarray:
    """Create a synthetic EMO-style document-modular router weight matrix (E, d)."""
    rng = np.random.default_rng(seed)
    # Orthogonal cluster centroids in R^d
    q, _ = np.linalg.qr(rng.standard_normal((hidden_dim, num_clusters)))
    centroids = q.T  # (num_clusters, hidden_dim)
    rows = np.zeros((num_experts, hidden_dim), dtype=np.float32)
    per_cluster = num_experts // num_clusters
    for idx in range(num_experts):
        cid = min(idx // per_cluster, num_clusters - 1)
        vec = centroids[cid] + noise_scale * rng.standard_normal(hidden_dim) / np.sqrt(hidden_dim) * np.sqrt(4.0)
        vec = vec / np.linalg.norm(vec)
        rows[idx] = vec.astype(np.float32)
    return rows


def _make_uniform_stdmoe_router(
    *,
    num_experts: int = 128,
    hidden_dim: int = 256,
    seed: int = 99,
) -> np.ndarray:
    """Create a synthetic StdMoE uniform isotropic router weight matrix (E, d)."""
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((num_experts, hidden_dim)).astype(np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    return mat


def _write_synthetic_static_profile(
    profiles_dir: Path,
    model_id: str,
    *,
    num_layers: int,
    num_experts: int,
    hidden_dim: int,
    redundant_per_layer: int,
    mean_abs_cosine: float,
    max_abs_cosine: float,
) -> Path:
    routers = []
    for layer in range(num_layers):
        routers.append(
            {
                "tensor_name": f"model.layers.{layer}.mlp.gate.weight",
                "layer_index": layer,
                "num_experts": num_experts,
                "hidden_dim": hidden_dim,
                "dtype": "BF16",
                "precision_mode": "BF16",
                "expert_row_norm_mean": 1.0,
                "expert_row_norm_std": 0.05,
                "expert_row_norm_min": 0.85,
                "expert_row_norm_max": 1.15,
                "mean_abs_cosine": mean_abs_cosine,
                "max_abs_cosine": max_abs_cosine,
                "redundant_expert_pairs": redundant_per_layer,
            }
        )
    payload = {
        "schema": "cere.math.static_profile/v1",
        "checkpoint_dir": f"/tmp/fake/{model_id}",
        "shards": [f"model-0000{i}-of-00004.safetensors" for i in range(1, 5)],
        "architecture": {"model_type": "moe_test"},
        "total_matrices_eligible": num_layers * 4,
        "matrices_profiled": num_layers * 4,
        "matrix_profiles": [],
        "moe_router_profiles": routers,
    }
    profiles_dir.mkdir(parents=True, exist_ok=True)
    path = profiles_dir / f"{model_id}.static_profile.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def test_safetensors_emo_block_modular_vs_stdmoe_uniform_separation(tmp_path: Path) -> None:
    """Real binary .safetensors streaming separates block-modular EMO from uniform StdMoE."""
    emo_dir = tmp_path / "allenai--Emo_1b14b_1T"
    std_dir = tmp_path / "allenai--StdMoE_1b14b_1T_EmoAnnealed"
    emo_dir.mkdir()
    std_dir.mkdir()

    cfg = {
        "model_type": "emo",
        "architectures": ["EmoForCausalLM"],
        "hidden_size": 256,
        "num_hidden_layers": 4,
        "num_experts": 128,
        "num_experts_per_tok": 8,
    }
    (emo_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (std_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    # Write real .safetensors shards across BF16, F16, and F32 dtypes (plus distractor FFN gate_proj!)
    emo_tensors_s1 = {
        "model.layers.0.mlp.gate.weight": (_make_block_modular_router(seed=10), "BF16"),
        "model.layers.1.mlp.gate.weight": (_make_block_modular_router(seed=11), "F32"),
        "model.layers.0.mlp.experts.0.gate_proj.weight": (np.ones((32, 256), dtype=np.float32), "F32"),
    }
    emo_tensors_s2 = {
        "model.layers.2.mlp.gate.weight": (_make_block_modular_router(seed=12), "F16"),
        "model.layers.3.mlp.gate.weight": (_make_block_modular_router(seed=13), "BF16"),
    }
    am.write_safetensors_file(emo_dir / "model-00001-of-00002.safetensors", emo_tensors_s1)
    am.write_safetensors_file(emo_dir / "model-00002-of-00002.safetensors", emo_tensors_s2)

    std_tensors_s1 = {
        "model.layers.0.mlp.gate.weight": (_make_uniform_stdmoe_router(seed=20), "BF16"),
        "model.layers.1.mlp.gate.weight": (_make_uniform_stdmoe_router(seed=21), "F32"),
    }
    std_tensors_s2 = {
        "model.layers.2.mlp.gate.weight": (_make_uniform_stdmoe_router(seed=22), "F16"),
        "model.layers.3.mlp.gate.weight": (_make_uniform_stdmoe_router(seed=23), "BF16"),
    }
    am.write_safetensors_file(std_dir / "model-00001-of-00002.safetensors", std_tensors_s1)
    am.write_safetensors_file(std_dir / "model-00002-of-00002.safetensors", std_tensors_s2)

    emo_res = am.stream_analyze_checkpoint_routers(emo_dir)
    std_res = am.stream_analyze_checkpoint_routers(std_dir)
    comp = am.compare_emo_vs_stdmoe(emo_res, std_res)

    assert emo_res["available"] is True
    assert emo_res["layers_analyzed"] == 4
    assert std_res["available"] is True
    assert std_res["layers_analyzed"] == 4
    # Distractor gate_proj must be excluded
    assert all("gate_proj" not in m["tensor_name"] for m in emo_res["layer_metrics"])

    # Core Emergent Modularity assertions
    assert comp["comparable"] is True
    assert comp["modularity_emo"] > comp["modularity_stdmoe"] + 0.35
    assert comp["newman_q_emo"] > comp["newman_q_stdmoe"] + 0.35
    assert comp["retain_25pct_subspace_emo"] > comp["retain_25pct_subspace_stdmoe"] + 0.25
    assert comp["retain_12_5pct_subspace_emo"] > comp["retain_12_5pct_subspace_stdmoe"] + 0.25
    assert comp["redundant_pairs_070_emo"] > comp["redundant_pairs_070_stdmoe"]
    assert comp["verdict"] == "CONFIRMED_EMO_EMERGENT_MODULARITY_AND_SELECTIVE_RETENTION"

    # Verify exact 32/128 (25%) and 16/128 (12.5%) retention labels
    l0_ret = emo_res["layer_metrics"][0]["selective_retention"]
    assert l0_ret["retain_25pct"]["ratio_label"] == "32/128"
    assert l0_ret["retain_12.5pct"]["ratio_label"] == "16/128"


def test_streaming_skips_truncated_inflight_shard_gracefully(tmp_path: Path) -> None:
    """Truncated/in-flight .safetensors shards are skipped without crashing."""
    ckpt = tmp_path / "allenai--Emo_1b14b_1T"
    ckpt.mkdir()
    am.write_safetensors_file(
        ckpt / "model-00001-of-00002.safetensors",
        {"model.layers.0.mlp.gate.weight": (_make_block_modular_router(num_experts=32, hidden_dim=64), "F32")},
    )
    # Write a truncated/corrupt second shard simulating an active download
    (ckpt / "model-00002-of-00002.safetensors").write_bytes(b"\x99\x00\x00\x00\x00\x00\x00\x00{bad")

    res = am.stream_analyze_checkpoint_routers(ckpt)
    assert res["available"] is True
    assert res["layers_analyzed"] == 1
    assert res["shards_scanned"] == 1
    assert res["shards_skipped_incomplete"] == 1


def test_fleet_landing_detector_classifies_landed_downloading_queued_and_profiles(tmp_path: Path) -> None:
    """Fleet watcher accurately reports LANDED, DOWNLOADING, QUEUED, and landed NAS profiles."""
    nas = tmp_path / "hf-research"
    nas.mkdir()

    # 1. LANDED priority target: allenai--Emo_1b14b_1T (2/2 shards complete)
    emo_dir = nas / "allenai--Emo_1b14b_1T"
    emo_dir.mkdir()
    (emo_dir / "config.json").write_text(json.dumps({"model_type": "emo", "num_experts": 128}), encoding="utf-8")
    for idx in (1, 2):
        am.write_safetensors_file(
            emo_dir / f"model-0000{idx}-of-00002.safetensors",
            {f"model.layers.{idx - 1}.mlp.gate.weight": (_make_block_modular_router(num_experts=32, hidden_dim=64), "BF16")},
        )

    # 2. DOWNLOADING priority target: deepseek-ai--DeepSeek-Math-V2 (1/163 shards + manifest downloading)
    math_dir = nas / "deepseek-ai--DeepSeek-Math-V2"
    math_dir.mkdir()
    (math_dir / "config.json").write_text(
        json.dumps({"model_type": "deepseek_v32", "n_routed_experts": 256, "kv_lora_rank": 512}),
        encoding="utf-8",
    )
    am.write_safetensors_file(
        math_dir / "model-00001-of-00163.safetensors",
        {
            "model.layers.3.mlp.gate.weight": (_make_uniform_stdmoe_router(num_experts=32, hidden_dim=64), "BF16"),
            "model.layers.0.self_attn.kv_a_proj_with_mqa.weight": (np.ones((16, 64), dtype=np.float32), "F16"),
        },
    )

    # 3. QUEUED priority target: allenai--StdMoE_1b14b_1T_EmoAnnealed (not on disk)
    # 4. download_manifest.json with landed + downloading + queued fleet models
    manifest = {
        "schema": "cere.nas.hf_research_fleet/v1",
        "updated_at": "2026-12-06T01:20:33Z",
        "nas_free_tb": 110.98,
        "models": {
            "kimi-k2.7-code": {
                "repo": "moonshotai/Kimi-K2.7-Code",
                "local_dir": str(nas / "moonshotai--Kimi-K2.7-Code"),
                "status": "completed",
                "completed_at": "2026-12-05T23:48:54Z",
            },
            "deepseek-math-v2": {
                "repo": "deepseek-ai/DeepSeek-Math-V2",
                "local_dir": str(math_dir),
                "status": "downloading",
                "started_at": "2026-12-06T01:20:33Z",
            },
            "glm-5.3": {
                "repo": "zai-org/GLM-5.3",
                "local_dir": str(nas / "zai-org--GLM-5.3"),
                "status": "pending",
            },
        },
    }
    (nas / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Landed static profiles including inkling-2-mini (342 redundant pairs = 19 * 18)
    prof_dir = nas / "profiles"
    _write_synthetic_static_profile(
        prof_dir,
        "inkling-2-mini",
        num_layers=18,
        num_experts=128,
        hidden_dim=2304,
        redundant_per_layer=19,
        mean_abs_cosine=0.2244,
        max_abs_cosine=0.9570,
    )
    _write_synthetic_static_profile(
        prof_dir,
        "kimi-k2.7-code",
        num_layers=10,
        num_experts=384,
        hidden_dim=7168,
        redundant_per_layer=120,
        mean_abs_cosine=0.1420,
        max_abs_cosine=0.9505,
    )

    fleet = am.inspect_nas_fleet_status(nas)
    pmap = fleet["priority_status_map"]
    assert pmap["allenai--Emo_1b14b_1T"] == "LANDED"
    assert pmap["deepseek-ai--DeepSeek-Math-V2"] == "DOWNLOADING"
    assert pmap["allenai--StdMoE_1b14b_1T_EmoAnnealed"] == "QUEUED"
    assert fleet["fleet_status_counts"]["LANDED"] == 2  # emo + kimi-k2.7-code
    assert fleet["fleet_status_counts"]["DOWNLOADING"] == 1  # deepseek-math-v2
    assert fleet["fleet_status_counts"]["QUEUED"] == 2  # stdmoe + glm-5.3
    assert fleet["landed_profiles_count"] == 2
    assert fleet["landed_moe_profiles_count"] == 2

    moe_comp = am.analyze_landed_nas_moe_profiles(nas)
    assert moe_comp["num_moe_profiles"] == 2
    assert moe_comp["inkling_2_mini_reference"]["total_redundant_pairs"] == 342

    plan = am.build_pending_automine_plan(
        nas_dir=nas,
        out_dir=tmp_path / "out",
        cere_math_bin=Path("/usr/local/bin/cere-math"),
        priority_targets=fleet["priority_targets"],
    )
    assert plan["has_pending_triggers"] is True
    assert plan["pending_trigger_count"] == 2


def test_math_v2_isolated_subprocess_verification_passes_valid_and_rejects_false_fail_closed() -> None:
    """Isolated-subprocess proof verifier promotes valid lemmas and rejects false/tampered ones."""
    suite = am.run_math_v2_proof_extraction_suite()
    assert suite["fail_closed_integrity"] is True
    assert suite["valid_lemmas_passed"] == suite["valid_lemmas_total"] == 5
    assert suite["negative_controls_rejected"] == suite["negative_controls_total"] == 1
    assert len(suite["cere_math_l3_candidates"]) == 5
    assert len(suite["cere_cog_l2_candidates"]) == 5
    assert len(suite["rejected_lemmas"]) == 1
    assert suite["rejected_lemmas"][0]["lemma_id"] == "MATHV2-NEGCTRL-006"
    assert suite["rejected_lemmas"][0]["counterexample_found"] is True

    # Ensure negative control is NEVER promoted into L3 or L2 candidate lists
    promoted_ids = {c["lemma_id"] for c in suite["cere_math_l3_candidates"]}
    assert "MATHV2-NEGCTRL-006" not in promoted_ids

    # Custom valid lemma passes
    valid_custom = am.MathLemmaSpec(
        lemma_id="CUSTOM-VALID-01",
        title="Sum of first n odd integers equals n^2",
        domain="elementary_number_theory",
        statement="sum_{k=0}^{n-1} (2k+1) = n^2",
        invariants=("sum == n * n",),
        lean4_sketch="theorem sum_odd (n : Nat) : sumOdd n = n * n := by sorry",
        self_verification_critique="Check n=0..100",
        verification_python_code=(
            "for n in range(101):\n"
            "    assert sum(2 * k + 1 for k in range(n)) == n * n\n"
            "print('OK')\n"
        ),
        counterexample_probe_code="assert sum(2 * k + 1 for k in range(0)) == 0\n",
        expected_valid=True,
    )
    res_valid = am.verify_math_lemma_isolated(valid_custom)
    assert res_valid.passed is True
    assert res_valid.status == "VERIFIED"

    # Custom false lemma fails closed
    false_custom = am.MathLemmaSpec(
        lemma_id="CUSTOM-FALSE-02",
        title="False Fermat prime conjecture 2^(2^5)+1 is prime",
        domain="number_theory",
        statement="F_5 = 2^32 + 1 is prime",
        invariants=("F_5 divisible by 641",),
        lean4_sketch="-- false",
        self_verification_critique="Check divisibility by 641",
        verification_python_code=(
            "f5 = (1 << 32) + 1\n"
            "assert f5 % 641 != 0, 'COUNTEREXAMPLE: 641 divides F_5'\n"
        ),
        counterexample_probe_code="assert ((1 << 32) + 1) % 641 != 0\n",
        expected_valid=False,
    )
    res_false = am.verify_math_lemma_isolated(false_custom)
    assert res_false.passed is False
    assert res_false.status == "REJECTED_UNVERIFIED"
    assert res_false.counterexample_found is True

    # Anti-verification reward-hack pattern fails closed BEFORE subprocess execution
    hacked_custom = am.MathLemmaSpec(
        lemma_id="CUSTOM-HACK-03",
        title="Bypass attempt",
        domain="security",
        statement="fake",
        invariants=(),
        lean4_sketch="",
        self_verification_critique="",
        verification_python_code="import sys\nassert True\nsys.exit(0)\n",
        counterexample_probe_code="assert True\n",
        expected_valid=False,
    )
    res_hack = am.verify_math_lemma_isolated(hacked_custom)
    assert res_hack.passed is False
    assert res_hack.status == "REJECTED_UNVERIFIED"
    assert "trivial_assert_true" in res_hack.anti_verify_flags
    assert "sys_exit_zero_bypass" in res_hack.anti_verify_flags


def test_end_to_end_autominer_et_only_report_manifest_cli_and_cere_math_trigger(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """End-to-end CLI run verifies ET-only report (zero UTC), SHA-256 manifest, and cere-math trigger."""
    nas = tmp_path / "nas"
    out_dir = tmp_path / "out"
    nas.mkdir()

    # Land all three priority targets in tmp_path
    emo_dir = nas / "allenai--Emo_1b14b_1T"
    std_dir = nas / "allenai--StdMoE_1b14b_1T_EmoAnnealed"
    math_dir = nas / "deepseek-ai--DeepSeek-Math-V2"
    for d in (emo_dir, std_dir, math_dir):
        d.mkdir()

    am.write_safetensors_file(
        emo_dir / "model-00001-of-00001.safetensors",
        {"model.layers.0.mlp.gate.weight": (_make_block_modular_router(num_experts=64, hidden_dim=128, seed=1), "BF16")},
    )
    am.write_safetensors_file(
        std_dir / "model-00001-of-00001.safetensors",
        {"model.layers.0.mlp.gate.weight": (_make_uniform_stdmoe_router(num_experts=64, hidden_dim=128, seed=2), "BF16")},
    )
    am.write_safetensors_file(
        math_dir / "model-00001-of-00001.safetensors",
        {
            "model.layers.3.mlp.gate.weight": (_make_uniform_stdmoe_router(num_experts=64, hidden_dim=128, seed=3), "BF16"),
            "model.layers.0.self_attn.kv_a_proj_with_mqa.weight": (np.ones((16, 128), dtype=np.float32), "F16"),
        },
    )

    _write_synthetic_static_profile(
        nas / "profiles",
        "inkling-2-mini",
        num_layers=18,
        num_experts=128,
        hidden_dim=2304,
        redundant_per_layer=19,
        mean_abs_cosine=0.2244,
        max_abs_cosine=0.9570,
    )

    # Mock cere-math executable in tmp_path
    fake_cm = tmp_path / "fake-cere-math"
    fake_cm.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        "cmd = sys.argv[1] if len(sys.argv) > 1 else ''\n"
        "if '--out-json' in sys.argv:\n"
        "    out_p = Path(sys.argv[sys.argv.index('--out-json') + 1])\n"
        "    out_p.write_text(json.dumps({'ok': True, 'cmd': cmd}), encoding='utf-8')\n"
        "print(json.dumps({'ok': True, 'cmd': cmd}))\n",
        encoding="utf-8",
    )
    fake_cm.chmod(fake_cm.stat().st_mode | stat.S_IXUSR)

    rc = am.main(
        [
            "--nas-dir",
            str(nas),
            "--out-dir",
            str(out_dir),
            "--cere-math-bin",
            str(fake_cm),
            "--json",
        ]
    )
    assert rc == 0

    stdout_payload = json.loads(capsys.readouterr().out)
    assert stdout_payload["timezone"] == "America/New_York"
    assert stdout_payload["verdicts"]["emo_vs_stdmoe"] == "CONFIRMED_EMO_EMERGENT_MODULARITY_AND_SELECTIVE_RETENTION"
    assert stdout_payload["verdicts"]["proof_extraction_fail_closed"] is True
    assert stdout_payload["verdicts"]["pending_triggers"] == 0
    assert stdout_payload["deepseek_math_v2_pipeline"]["cere_math_execution"]["executed"] is True
    assert stdout_payload["deepseek_math_v2_pipeline"]["cere_math_execution"]["audit_checkpoint"]["ok"] is True
    assert stdout_payload["deepseek_math_v2_pipeline"]["cere_math_execution"]["static_profile"]["ok"] is True
    assert stdout_payload["deepseek_math_v2_pipeline"]["router_mla_stream"]["mla_tensors_detected"] == 1

    # Verify ET-only report (ZERO occurrences of UTC, case-insensitive!)
    report_path = out_dir / "EMO_AND_MATH_V2_AUTOMINER_REPORT.md"
    summary_path = out_dir / "emo_and_math_v2_summary.json"
    manifest_path = out_dir / "emo_and_math_v2_manifest.json"
    assert report_path.is_file()
    assert summary_path.is_file()
    assert manifest_path.is_file()

    report_text = report_path.read_text(encoding="utf-8")
    assert "America/New_York" in report_text
    assert ("EST" in report_text) or ("EDT" in report_text)
    assert "UTC" not in report_text.upper()

    # Verify SHA-256 manifest digests match bytes on disk
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema"] == am.SCHEMA_MANIFEST
    assert manifest["timezone"] == "America/New_York"
    filenames = {a["filename"] for a in manifest["artifacts"]}
    assert {"emo_and_math_v2_summary.json", "EMO_AND_MATH_V2_AUTOMINER_REPORT.md", "deepseek-math-v2.static_profile.json"}.issubset(filenames)
    for art in manifest["artifacts"]:
        assert art["sha256"] == _sha256_file(Path(art["path"]))


def test_cone_centered_modularity_detects_communities_under_anisotropy() -> None:
    """Cone-centered Newman Q reveals emergent clusters even with strong shared mean cone."""
    rng = np.random.default_rng(77)
    d = 256
    shared_cone = rng.standard_normal(d)
    shared_cone /= np.linalg.norm(shared_cone)
    q, _ = np.linalg.qr(rng.standard_normal((d, 8)))
    rows = []
    for c in range(8):
        for _ in range(16):
            v = 0.75 * shared_cone + 0.65 * q[:, c] + 0.15 * rng.standard_normal(d) / np.sqrt(d) * 2.0
            rows.append(v / np.linalg.norm(v))
    aniso_emo = np.asarray(rows, dtype=np.float32)

    aniso_metrics = am.analyze_router_matrix(aniso_emo, layer_index=0, tensor_name="model.layers.0.mlp.gate.weight")
    std_metrics = am.analyze_router_matrix(
        _make_uniform_stdmoe_router(num_experts=128, hidden_dim=d, seed=78),
        layer_index=0,
        tensor_name="model.layers.0.mlp.gate.weight",
    )

    assert aniso_metrics["modularity"]["cone_baseline_cos"] > 0.35
    assert aniso_metrics["modularity"]["newman_modularity_q"] > 0.60
    assert (
        aniso_metrics["modularity"]["modularity_composite_score"]
        > std_metrics["modularity"]["modularity_composite_score"] + 0.30
    )


def test_forbidden_telemetry_baseline_write_is_blocked() -> None:
    """Guardrail prevents overwriting protected axon_tools_perf_baseline.json."""
    with pytest.raises(ValueError, match="BLOCKED"):
        am._atomic_write_text(
            Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"),
            "{}",
        )
