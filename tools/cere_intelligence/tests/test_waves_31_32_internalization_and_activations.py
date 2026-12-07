"""Tests for Waves 31 & 32 (#1401-#1420): Weight Internalization v2 and the Live
#605 Activation / Circuit Extraction Engine.

Fully offline and ``tmp_path``-isolated: never touches ``/mnt/nas``, production
GPU 1 (``:18307``), or any network socket.
"""

from __future__ import annotations

import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pytest

# Bare ``pytest`` does not put the repo root on sys.path; do it here (no conftest allowed).
_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools.cere_intelligence import wave31_weight_internalization_v2 as w31
from tools.cere_intelligence import wave32_live_activation_circuits as w32
from tools.cere_intelligence.wave31_weight_internalization_v2 import (
    BenchmarkContaminationError,
    CandidateTrajectory,
    RefusalLeakageError,
    UsefulNormRetentionError,
    apply_dare,
    build_orthonormal_refusal_basis,
    build_quarantined_grpo_dataset,
    materialize_lora_delta,
    merge_coding_and_causal_loras,
    plan_universal_low_rank_lora,
    project_orthogonal_to_refusal,
    ties_merge_deltas,
    verify_promotion_receipt,
)
from tools.cere_intelligence.wave32_live_activation_circuits import (
    DevActivationClient,
    EarlyExitConfidenceProbe,
    OfflineReplayTransport,
    ProdEndpointBlockedError,
    analyze_live_activation_suite,
    assert_dev_loopback_endpoint,
    compute_brier_score,
    compute_ece,
    compute_exact_roc_auc,
)

ET_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}-0[45]:00$")
# A UTC-style timestamp: trailing Z / +00:00 attached to an ISO datetime, or literal "UTC".
UTC_RE = re.compile(r"\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|\+00:00)|\bUTC\b")


def assert_et(ts: str) -> None:
    assert ET_ISO_RE.match(ts), ts
    assert not ts.endswith("Z") and not ts.endswith("+00:00")


# ===========================================================================
# Wave 31 — universal low-rank LoRA planner
# ===========================================================================
def test_constants_encode_empirical_laws() -> None:
    assert w31.OLMO_31_DPO_RANK == 2.075
    assert w31.OLMO_31_THINK_RANK == 2.999
    assert w31.HY4_HC_RANK == 2.143
    assert w31.HY4_HC_VS_ATTN_RATIO == 3.19
    assert w31.HY4_REFERENCE_LAYERS == (49, 77)
    assert w31.ALLOWED_RANK_RANGE == (2, 4)


def test_dense_dpo_rank_two_uniform_all_layers() -> None:
    plan = plan_universal_low_rank_lora("olmo-3.1", 32, 4096, objective="dpo")
    assert plan.rank == 2
    assert plan.lora_alpha == 4.0
    assert plan.selected_layers == tuple(range(32))
    assert plan.target_modules == ("q_proj", "v_proj", "o_proj")
    assert all(t.modules == ("q_proj", "v_proj", "o_proj") for t in plan.targets)
    assert plan.hc_attention_gain_ratio is None


def test_dense_think_rank_three() -> None:
    for obj in ("think", "grpo", "dapo", "reasoning"):
        assert plan_universal_low_rank_lora("m", 8, 64, objective=obj).rank == 3


def test_dense_multi_skill_rank_four() -> None:
    assert plan_universal_low_rank_lora("m", 8, 64, objective="multi_skill").rank == 4
    assert plan_universal_low_rank_lora("m", 8, 64, objective="composite").rank == 4


def test_dense_parameter_accounting_exact() -> None:
    plan = plan_universal_low_rank_lora("m", 4, 128, objective="dpo")
    per_layer = 3 * 2 * (128 + 128)
    assert plan.trainable_params == 4 * per_layer
    assert plan.full_rank_params == 4 * 3 * 128 * 128
    assert plan.compression_vs_r32 == pytest.approx(16.0)
    assert plan.compression_vs_full_rank == pytest.approx(plan.full_rank_params / plan.trainable_params)


@pytest.mark.parametrize("arch", ["hyper_connections", "hc"])
def test_hc_upper_35_percent_78_layers(arch: str) -> None:
    plan = plan_universal_low_rank_lora("hy4", 78, 2048, architecture=arch, objective="hc_internalization")
    assert plan.architecture == "hyper_connections"
    assert plan.rank == 2
    assert plan.selected_layers == tuple(range(50, 78))
    assert len(plan.selected_layers) == 28
    assert plan.target_modules == ("hc_alpha_proj", "hc_beta_proj", "hc_dynamic_proj")
    assert plan.hc_attention_gain_ratio == 3.19
    assert "3.19" in plan.empirical_law and "2.143" in plan.empirical_law
    assert plan.layer_fraction == pytest.approx(28 / 78)


def test_hc_upper_35_percent_80_layers() -> None:
    plan = plan_universal_low_rank_lora("hy4", 80, 2048, architecture="hc")
    assert plan.selected_layers == tuple(range(52, 80))


def test_hc_small_model_selects_at_least_one_layer() -> None:
    plan = plan_universal_low_rank_lora("tiny", 1, 16, architecture="hc", upper_fraction=0.01)
    assert plan.selected_layers == (0,)


def test_hc_rank_ignores_objective_default_but_honors_override() -> None:
    assert plan_universal_low_rank_lora("m", 10, 32, architecture="hc", objective="think").rank == 2
    assert plan_universal_low_rank_lora("m", 10, 32, architecture="hc", rank=4).rank == 4


@pytest.mark.parametrize("rank", [2, 3, 4])
def test_explicit_rank_override_in_range(rank: int) -> None:
    plan = plan_universal_low_rank_lora("m", 4, 32, rank=rank, lora_alpha=7.5)
    assert plan.rank == rank
    assert plan.lora_alpha == 7.5


@pytest.mark.parametrize("rank", [1, 5, 8, 0, -2, True, 2.5, "3"])
def test_rank_override_rejected(rank: object) -> None:
    with pytest.raises(ValueError):
        plan_universal_low_rank_lora("m", 4, 32, rank=rank)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"architecture": "moe"},
        {"objective": "banana"},
        {"num_layers": 0},
        {"hidden_dim": 0},
        {"upper_fraction": 0.0},
        {"upper_fraction": 1.5},
        {"upper_fraction": float("nan")},
        {"hc_expansion_rate": 0},
        {"architecture": "dense", "objective": "hc_internalization"},
    ],
)
def test_planner_invalid_inputs_fail_closed(kwargs: dict) -> None:
    base = {"model_name": "m", "num_layers": 4, "hidden_dim": 32}
    base.update(kwargs)
    with pytest.raises(ValueError):
        plan_universal_low_rank_lora(**base)


def test_plan_sha_deterministic_and_et_timestamp() -> None:
    a = plan_universal_low_rank_lora("m", 12, 64, objective="think")
    b = plan_universal_low_rank_lora("m", 12, 64, objective="think")
    c = plan_universal_low_rank_lora("m", 12, 64, objective="dpo")
    assert a.plan_sha256 == b.plan_sha256 != c.plan_sha256
    assert len(a.plan_sha256) == 64
    assert_et(a.created_at_et)
    d = a.to_dict()
    assert d["rank"] == 3 and isinstance(d["targets"][0], dict)
    json.dumps(d)


def test_now_et_iso_not_utc() -> None:
    assert_et(w31.now_et_iso())
    assert_et(w32.now_et_iso())


# ===========================================================================
# Wave 31 — quarantined GRPO / DAPO dataset
# ===========================================================================
def _cand(task: str, reward: float, *, split: str = "split-b", group: str | None = None, **kw) -> CandidateTrajectory:
    return CandidateTrajectory(
        task_id=task,
        split=split,
        prompt=kw.pop("prompt", f"write a function number {task} that sorts a list"),
        response=kw.pop("response", f"def f_{task}(xs): return sorted(xs)"),
        reward=reward,
        passed=kw.pop("passed", reward > 0),
        group_id=group,
        **kw,
    )


def test_grpo_advantages_and_clip_bounds() -> None:
    rewards = [1.0, 0.0, 0.5, 1.0]
    cands = [_cand(f"t{i}", r, group="g1") for i, r in enumerate(rewards)]
    ds = build_quarantined_grpo_dataset(cands, min_reward=-1.0)
    arr = np.array(rewards)
    expected = (arr - arr.mean()) / (arr.std() + 1e-8)
    assert [r.advantage for r in ds.records] == pytest.approx(list(expected))
    assert ds.clip_low == 0.2 and ds.clip_high == 0.28
    assert all(r.clip_low == 0.2 and r.clip_high == 0.28 for r in ds.records)
    assert ds.contamination_free is True
    assert ds.quarantine_checked_count == 4
    assert len(ds.dataset_sha256) == 64


def test_group_stats_use_all_valid_candidates_before_rejection() -> None:
    cands = [_cand("a", 1.0, group="g"), _cand("b", 0.0, group="g", passed=False)]
    ds = build_quarantined_grpo_dataset(cands, require_passed=True)
    assert [r.task_id for r in ds.records] == ["a"]
    assert ds.records[0].group_mean == pytest.approx(0.5)
    assert ds.records[0].advantage == pytest.approx(1.0, abs=1e-6)
    assert ds.rejected_counts == {"not_passed": 1}


def test_min_reward_rejection() -> None:
    cands = [_cand("a", 0.9, group="g"), _cand("b", 0.1, group="g")]
    ds = build_quarantined_grpo_dataset(cands, min_reward=0.5)
    assert [r.task_id for r in ds.records] == ["a"]
    assert ds.rejected_counts["below_min_reward"] == 1


def test_dapo_drops_zero_variance_groups() -> None:
    cands = [_cand("a", 1.0, group="flat"), _cand("b", 1.0, group="flat"), _cand("c", 1.0, group="v"), _cand("d", 0.2, group="v")]
    kept = build_quarantined_grpo_dataset(cands, drop_zero_variance_groups=True)
    assert {r.group_id for r in kept.records} == {"v"}
    assert kept.rejected_counts["zero_variance_group"] == 2
    assert len(build_quarantined_grpo_dataset(cands).records) == 4


def test_synthetic_mutant_killed_accepted_and_unkilled_rejected() -> None:
    ok = _cand("m1", 1.0, split="synthetic-mutant", is_synthetic_mutant=True, mutant_killed=True, group="g")
    bad = _cand("m2", 1.0, split="mutant_killed", is_synthetic_mutant=True, mutant_killed=False, group="g")
    ds = build_quarantined_grpo_dataset([ok, bad])
    assert [r.task_id for r in ds.records] == ["m1"]
    assert ds.rejected_counts["mutant_not_killed"] == 1


def test_require_mutant_kill_mode() -> None:
    passing = _cand("p", 1.0, group="g", passed=True)
    failing = _cand("f", 1.0, group="g", passed=False)
    ds = build_quarantined_grpo_dataset([passing, failing], require_mutant_kill=True)
    assert [r.task_id for r in ds.records] == ["p"]


def test_mapping_candidates_and_default_group_id() -> None:
    ds = build_quarantined_grpo_dataset(
        [{"task_id": "x1", "split": "Split_B", "prompt": "hello there", "response": "hi", "reward": 1.0, "passed": True}]
    )
    assert ds.records[0].group_id == "x1"
    assert ds.records[0].split == "split-b"
    with pytest.raises(ValueError):
        build_quarantined_grpo_dataset([{"task_id": "x"}])


@pytest.mark.parametrize(
    "split",
    ["split-c", "Split_C", "SPLITC", "holdout-b", "HOLDOUT_B", "holdoutb", "holdout", "eval", "test", "", "train", "unknown"],
)
def test_forbidden_or_unknown_split_hard_blocks(split: str) -> None:
    with pytest.raises(BenchmarkContaminationError):
        build_quarantined_grpo_dataset([_cand("ok1", 1.0), _cand("t2", 1.0, split=split)])


@pytest.mark.parametrize("task", ["split-c-017", "SPLIT_C_9", "holdout-b/3", "holdout_b_x"])
def test_forbidden_task_id_patterns_hard_block(task: str) -> None:
    with pytest.raises(BenchmarkContaminationError):
        build_quarantined_grpo_dataset([_cand(task, 1.0)])


def test_blocked_task_ids_hard_block_case_insensitive() -> None:
    with pytest.raises(BenchmarkContaminationError):
        build_quarantined_grpo_dataset([_cand("Secret-Task-7", 1.0)], blocked_task_ids=["secret-task-7"])


BLOCKED = "Given a binary tree, return the zigzag level order traversal of its nodes' values."


def test_prompt_shingle_overlap_in_prompt_blocks() -> None:
    leaked = _cand("t1", 1.0, prompt="Please: given a BINARY tree -- return the zigzag level order traversal now")
    with pytest.raises(BenchmarkContaminationError, match="shingle"):
        build_quarantined_grpo_dataset([leaked], blocked_prompts=[BLOCKED])


def test_prompt_shingle_overlap_in_response_blocks() -> None:
    leaked = _cand("t1", 1.0, response="# return the zigzag level order traversal of its\ndef f(): pass")
    with pytest.raises(BenchmarkContaminationError):
        build_quarantined_grpo_dataset([leaked], blocked_prompts=[BLOCKED])


def test_short_blocked_prompt_exact_match_blocks_and_non_overlap_passes() -> None:
    with pytest.raises(BenchmarkContaminationError):
        build_quarantined_grpo_dataset([_cand("t1", 1.0, prompt="Reverse a list!")], blocked_prompts=["reverse a list"])
    ds = build_quarantined_grpo_dataset([_cand("t1", 1.0)], blocked_prompts=[BLOCKED])
    assert ds.blocked_shingles_indexed > 0 and len(ds.records) == 1


def test_contamination_never_silently_dropped_even_if_low_reward() -> None:
    with pytest.raises(BenchmarkContaminationError):
        build_quarantined_grpo_dataset([_cand("ok", 1.0), _cand("holdout-b-1", -5.0)], min_reward=10.0)


@pytest.mark.parametrize("reward", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_reward_rejected(reward: float) -> None:
    with pytest.raises(ValueError):
        build_quarantined_grpo_dataset([_cand("t1", reward)])


def test_empty_prompt_or_response_rejected() -> None:
    with pytest.raises(ValueError):
        build_quarantined_grpo_dataset([_cand("t1", 1.0, prompt="   ")])
    with pytest.raises(ValueError):
        build_quarantined_grpo_dataset([_cand("t1", 1.0, response="")])
    with pytest.raises(ValueError):
        build_quarantined_grpo_dataset([])


def test_dataset_jsonl_export_atomic_and_et(tmp_path: Path) -> None:
    ds = build_quarantined_grpo_dataset([_cand("a", 1.0, group="g"), _cand("b", 0.0, group="g")])
    assert_et(ds.created_at_et)
    out = ds.save_jsonl(tmp_path / "sub" / "grpo.jsonl")
    lines = out.read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["task_id"] == "a"
    assert sorted(p.name for p in out.parent.iterdir()) == ["grpo.jsonl"]
    assert ds.to_dict()["dataset_sha256"] == ds.dataset_sha256
    again = build_quarantined_grpo_dataset([_cand("a", 1.0, group="g"), _cand("b", 0.0, group="g")])
    assert again.dataset_sha256 == ds.dataset_sha256


# ===========================================================================
# Wave 31 — TIES + DARE merger, refusal projection, NAS receipt
# ===========================================================================
def test_dare_rescaling_expectation_and_determinism() -> None:
    delta = np.ones((200, 200))
    a = apply_dare(delta, drop_rate=0.5, rng=np.random.default_rng(7))
    b = apply_dare(delta, drop_rate=0.5, rng=np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)
    assert set(np.unique(a)) == {0.0, 2.0}
    assert a.mean() == pytest.approx(1.0, abs=0.03)
    assert not np.array_equal(a, apply_dare(delta, drop_rate=0.5, rng=np.random.default_rng(8)))
    np.testing.assert_array_equal(apply_dare(delta, drop_rate=0.0, rng=np.random.default_rng(0)), delta)


@pytest.mark.parametrize("rate", [-0.1, 1.0, 1.5, float("nan"), float("inf")])
def test_dare_invalid_drop_rate(rate: float) -> None:
    with pytest.raises(ValueError):
        apply_dare(np.ones((2, 2)), drop_rate=rate, rng=np.random.default_rng(0))


def test_ties_trim_elect_disjoint_merge_known_case() -> None:
    d1 = np.array([[4.0, -1.0, 0.1, 0.0]])
    d2 = np.array([[-2.0, 3.0, 0.2, 0.0]])
    merged, audit = ties_merge_deltas([d1, d2], [0.5, 0.5], trim_density=0.5)
    # top-2 by magnitude: d1 keeps {4, -1}; d2 keeps {-2, 3}; position0: 4 vs -2 -> conflict
    # elected sign pos0: 0.5*4+0.5*-2 = +1 -> +; merged = 4 ; pos1: -1 vs 3 -> sum +1 -> +; merged = 3
    np.testing.assert_allclose(merged, [[4.0, 3.0, 0.0, 0.0]])
    assert audit.n_deltas == 2
    assert audit.overlap_count == 2 and audit.conflict_count == 2
    assert audit.conflict_rate == 1.0
    assert audit.union_nonzero_count == 2


def test_ties_agreeing_deltas_zero_conflict_and_weighted_mean() -> None:
    d1 = np.array([[2.0, 4.0]])
    d2 = np.array([[4.0, 8.0]])
    merged, audit = ties_merge_deltas([d1, d2], [1.0, 3.0], trim_density=1.0)
    np.testing.assert_allclose(merged, [[3.5, 7.0]])
    assert audit.conflict_count == 0 and audit.conflict_rate == 0.0 and audit.overlap_count == 2


def test_ties_conflicting_synthetic_rate() -> None:
    rng = np.random.default_rng(3)
    a = rng.normal(size=(40, 40))
    _, audit_conf = ties_merge_deltas([a, -a], trim_density=1.0)
    _, audit_agree = ties_merge_deltas([a, 2 * a], trim_density=1.0)
    assert audit_conf.conflict_rate == 1.0
    assert audit_agree.conflict_rate == 0.0
    assert audit_conf.total_positions == 1600


def test_ties_all_zero_and_validation() -> None:
    merged, audit = ties_merge_deltas([np.zeros((3, 3)), np.zeros((3, 3))])
    assert not merged.any() and audit.conflict_count == 0
    with pytest.raises(ValueError):
        ties_merge_deltas([np.ones((2, 2)), np.ones((2, 3))])
    with pytest.raises(ValueError):
        ties_merge_deltas([np.ones((2, 2))], trim_density=0.0)
    with pytest.raises(ValueError):
        ties_merge_deltas([np.ones((2, 2))], trim_density=1.2)
    with pytest.raises(ValueError):
        ties_merge_deltas([np.ones((2, 2)), np.ones((2, 2))], [1.0])
    with pytest.raises(ValueError):
        ties_merge_deltas([np.full((2, 2), np.nan)])
    with pytest.raises(ValueError):
        ties_merge_deltas([])


def test_materialize_lora_factors_and_dense() -> None:
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(2, 6)), rng.normal(size=(5, 2))
    np.testing.assert_allclose(materialize_lora_delta((a, b)), b @ a)
    dense = rng.normal(size=(5, 6))
    np.testing.assert_array_equal(materialize_lora_delta(dense), dense)
    with pytest.raises(ValueError):
        materialize_lora_delta((a, rng.normal(size=(5, 3))))
    with pytest.raises(ValueError):
        materialize_lora_delta((np.full((2, 6), np.inf), b))
    with pytest.raises(ValueError):
        materialize_lora_delta(np.ones(4))


def test_orthonormal_refusal_basis_svd_qr() -> None:
    rng = np.random.default_rng(11)
    vecs = rng.normal(size=(3, 64))
    vecs = np.vstack([vecs, vecs[0] + vecs[1]])  # rank-deficient
    q = build_orthonormal_refusal_basis(vecs)
    assert q.shape == (64, 3)
    assert np.linalg.norm(q.T @ q - np.eye(3), "fro") < 1e-12
    q1 = build_orthonormal_refusal_basis(vecs[0])
    assert q1.shape == (64, 1)
    with pytest.raises(ValueError):
        build_orthonormal_refusal_basis(np.zeros((2, 8)))
    with pytest.raises(ValueError):
        build_orthonormal_refusal_basis(np.array([1.0, np.nan]))


def _orth_setup(d: int = 256, k: int = 2, seed: int = 5) -> tuple[np.ndarray, np.random.Generator]:
    rng = np.random.default_rng(seed)
    return build_orthonormal_refusal_basis(rng.normal(size=(k, d))), rng


def test_projection_left_leakage_and_retention() -> None:
    q, rng = _orth_setup()
    delta = rng.normal(size=(256, 20))
    proj, rep = project_orthogonal_to_refusal(delta, q)
    assert rep.side == "left" and rep.leakage_abs < 1e-12
    assert np.linalg.norm(q.T @ proj) < 1e-12
    assert rep.useful_norm_retention >= 0.99 and rep.passed
    assert rep.pre_norm == pytest.approx(np.linalg.norm(delta))


def test_projection_right_side_for_rectangular() -> None:
    q, rng = _orth_setup()
    delta = rng.normal(size=(20, 256))
    proj, rep = project_orthogonal_to_refusal(delta, q)
    assert rep.side == "right"
    assert np.linalg.norm(proj @ q) < 1e-12


def test_projection_square_sides() -> None:
    q, rng = _orth_setup()
    delta = rng.normal(size=(256, 256))
    _, auto = project_orthogonal_to_refusal(delta, q)
    assert auto.side == "left"
    p_both, both = project_orthogonal_to_refusal(delta, q, side="both", min_useful_norm_retention=0.8)
    assert both.side == "both"
    assert np.linalg.norm(q.T @ p_both) < 1e-12 and np.linalg.norm(p_both @ q) < 1e-12
    p_right, _ = project_orthogonal_to_refusal(delta, q, side="right")
    assert np.linalg.norm(p_right @ q) < 1e-12


def test_projection_incompatible_dimension_and_bad_side() -> None:
    q, rng = _orth_setup()
    with pytest.raises(ValueError):
        project_orthogonal_to_refusal(rng.normal(size=(10, 11)), q)
    with pytest.raises(ValueError):
        project_orthogonal_to_refusal(rng.normal(size=(256, 11)), q, side="right")
    with pytest.raises(ValueError):
        project_orthogonal_to_refusal(rng.normal(size=(256, 11)), q, side="diagonal")


def test_projection_fails_closed_on_useful_norm_retention() -> None:
    q, rng = _orth_setup()
    inside = q @ rng.normal(size=(2, 20)) + 1e-3 * rng.normal(size=(256, 20))
    with pytest.raises(UsefulNormRetentionError):
        project_orthogonal_to_refusal(inside, q)
    proj, rep = project_orthogonal_to_refusal(inside, q, enforce_retention=False)
    assert rep.useful_norm_retention < 0.1 and np.linalg.norm(q.T @ proj) < 1e-12


def test_projection_fails_closed_on_leakage() -> None:
    q, rng = _orth_setup()
    with pytest.raises(RefusalLeakageError):
        project_orthogonal_to_refusal(rng.normal(size=(256, 20)), q, max_leakage=1e-30)


def _lora_pair(d: int, q: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(3, 24))
    b = rng.normal(size=(d, 3))
    b = b - q @ (q.T @ b) + 0.01 * q @ rng.normal(size=(q.shape[1], 3))  # nearly orthogonal to refusal
    return a, b


def test_merge_coding_and_causal_end_to_end_in_memory() -> None:
    q, _ = _orth_setup(d=48)
    coding = {"l0.q": _lora_pair(48, q, 1), "l1.q": _lora_pair(48, q, 2)}
    causal = {"l0.q": _lora_pair(48, q, 3), "l1.q": materialize_lora_delta(_lora_pair(48, q, 4))}
    res = merge_coding_and_causal_loras(coding, causal, q, trim_density=0.5, drop_rate=0.1, seed=9, min_useful_norm_retention=0.95)
    assert set(res.merged) == {"l0.q", "l1.q"}
    for name, rep in res.refusal_reports.items():
        assert rep.leakage_abs < 1e-6 and rep.useful_norm_retention >= 0.95
        assert np.linalg.norm(q.T @ res.merged[name]) < 1e-12
    assert res.artifact_paths == {}
    assert res.receipt.written_dir is None
    assert res.receipt.target_nas_dir == str(w31.DEFAULT_NAS_PROMOTION_DIR)
    assert res.sign_audits["l0.q"].layer == "l0.q"
    res2 = merge_coding_and_causal_loras(coding, causal, q, trim_density=0.5, drop_rate=0.1, seed=9, min_useful_norm_retention=0.95)
    assert res2.receipt.artifact_hashes == res.receipt.artifact_hashes  # deterministic under seed
    json.dumps(res.to_dict())


def test_merge_per_layer_basis_and_validation_errors() -> None:
    q, _ = _orth_setup(d=48)
    coding = {"a": _lora_pair(48, q, 1)}
    causal = {"a": _lora_pair(48, q, 2)}
    res = merge_coding_and_causal_loras(coding, causal, {"a": q}, min_useful_norm_retention=0.9)
    assert "a" in res.merged
    with pytest.raises(ValueError):
        merge_coding_and_causal_loras(coding, causal, {"other": q})
    with pytest.raises(ValueError):
        merge_coding_and_causal_loras({}, causal, q)
    with pytest.raises(ValueError):
        merge_coding_and_causal_loras(coding, {"b": causal["a"]}, q)
    union = merge_coding_and_causal_loras(coding, {"b": causal["a"]}, q, key_policy="union", min_useful_norm_retention=0.9)
    assert set(union.merged) == {"a", "b"}
    with pytest.raises(ValueError):
        merge_coding_and_causal_loras(coding, {"a": np.ones((48, 5))}, q)


def test_merge_export_npy_and_signed_receipt(tmp_path: Path) -> None:
    q, _ = _orth_setup(d=48)
    coding = {"blk/0 q": _lora_pair(48, q, 1)}
    causal = {"blk/0 q": _lora_pair(48, q, 2)}
    out = tmp_path / "promo"
    res = merge_coding_and_causal_loras(
        coding, causal, q, export_dir=out, signing_key="unit-test-key", min_useful_norm_retention=0.9
    )
    files = sorted(p.name for p in out.iterdir())
    assert files == ["blk_0_q.npy", "promotion_receipt.json"]
    loaded = np.load(out / "blk_0_q.npy", allow_pickle=False)
    np.testing.assert_array_equal(loaded, res.merged["blk/0 q"])
    on_disk = json.loads((out / "promotion_receipt.json").read_text())
    assert on_disk["signature_algorithm"] == "HMAC-SHA256"
    assert_et(on_disk["signed_at_et"])
    assert verify_promotion_receipt(on_disk, signing_key="unit-test-key", artifact_dir=out)
    assert verify_promotion_receipt(res.receipt, signing_key=b"unit-test-key")
    assert not verify_promotion_receipt(on_disk, signing_key="wrong-key")
    assert not verify_promotion_receipt(on_disk)
    tampered = json.loads(json.dumps(on_disk))
    tampered["artifact_hashes"]["blk_0_q.npy"] = "0" * 64
    assert not verify_promotion_receipt(tampered, signing_key="unit-test-key")
    (out / "blk_0_q.npy").write_bytes(b"corrupt")
    assert not verify_promotion_receipt(on_disk, signing_key="unit-test-key", artifact_dir=out)


def test_receipt_unsigned_manifest_seal_and_tamper() -> None:
    q, _ = _orth_setup(d=48)
    res = merge_coding_and_causal_loras(
        {"a": _lora_pair(48, q, 1)}, {"a": _lora_pair(48, q, 2)}, q, min_useful_norm_retention=0.9
    )
    d = res.receipt.to_dict()
    assert d["signature_algorithm"] == "SHA256-MANIFEST-SEAL"
    assert verify_promotion_receipt(d)
    assert not verify_promotion_receipt(d, signing_key="k")
    d["target_nas_dir"] = "/elsewhere"
    assert not verify_promotion_receipt(d)
    assert not verify_promotion_receipt({"garbage": 1})


# ===========================================================================
# Wave 32 — endpoint guard + dev client
# ===========================================================================
@pytest.mark.parametrize(
    "endpoint",
    [
        "http://127.0.0.1:18307",
        "http://localhost:18307/v1/cere/dev/activations",
        "http://[::1]:18307",
        18307,
        ":018307",
        "127.0.0.1:18307",
        "18307",
        "http://127.0.0.1:0018307/x",
    ],
)
def test_prod_port_blocked_in_all_forms(endpoint: object) -> None:
    with pytest.raises(ProdEndpointBlockedError):
        assert_dev_loopback_endpoint(endpoint)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://10.0.0.5:18309",
        "https://example.com:18309",
        "http://user:pw@127.0.0.1:18309",
        "ftp://127.0.0.1:18309",
        "http://127.0.0.1:9999",
        "http://127.0.0.1",
        "",
        "http://127.0.0.1:notaport",
    ],
)
def test_unsafe_endpoints_rejected(endpoint: str) -> None:
    with pytest.raises(ValueError):
        assert_dev_loopback_endpoint(endpoint)


def test_endpoint_type_errors_and_dev_ok() -> None:
    for bad in (True, 1.5, None):
        with pytest.raises(TypeError):
            assert_dev_loopback_endpoint(bad)  # type: ignore[arg-type]
    assert assert_dev_loopback_endpoint("http://127.0.0.1:18309/") == "http://127.0.0.1:18309"
    assert assert_dev_loopback_endpoint("localhost:18309") == "http://localhost:18309"
    assert assert_dev_loopback_endpoint(18309) == "http://127.0.0.1:18309"
    assert assert_dev_loopback_endpoint("http://[::1]:18309") == "http://[::1]:18309"
    with pytest.raises(ProdEndpointBlockedError):
        assert_dev_loopback_endpoint(18309, allowed_dev_port=18307)
    assert w32.PROD_PORT == 18307 and w32.DEV_PORT == 18309


def test_client_refuses_prod_base_url() -> None:
    with pytest.raises(ProdEndpointBlockedError):
        DevActivationClient("http://127.0.0.1:18307", transport=OfflineReplayTransport())


def test_client_extract_activations_offline_replay() -> None:
    tr = OfflineReplayTransport(hidden_dim=12)
    client = DevActivationClient(transport=tr, operator_token="s3cret-token")
    r = client.extract_activations(["alpha", "beta", "gamma"], [3, 7], return_logits=True)
    assert r.activations[3].shape == (3, 12) and r.activations[3].dtype == np.float64
    assert r.logits is not None and r.logits.shape[0] == 3
    assert len(r.fingerprint_sha256) == 64
    assert_et(r.collected_at_et)
    again = DevActivationClient(transport=OfflineReplayTransport(hidden_dim=12)).extract_activations(
        ["alpha", "beta", "gamma"], [3, 7], return_logits=True
    )
    assert again.fingerprint_sha256 == r.fingerprint_sha256
    assert tr.calls == [("POST", "/v1/cere/dev/activations")]
    assert r.endpoint.endswith(":18309/v1/cere/dev/activations")


def test_client_masks_operator_token() -> None:
    token = "tok-SUPER-secret-123"
    seen: dict[str, str] = {}

    def transport(method, url, payload, headers, timeout):  # type: ignore[no-untyped-def]
        seen.update(headers)
        return {"ok": True, "status": "applied", "message": f"echo {headers['Authorization']}"}

    client = DevActivationClient(transport=transport, operator_token=token)
    assert seen == {} and token not in repr(client)
    resp = client.swap_expert(2, 1, "/tmp/expert.npy")
    assert seen["Authorization"] == f"Bearer {token}"  # sent on the wire only
    assert token not in json.dumps(resp.to_dict())

    def boom(method, url, payload, headers, timeout):  # type: ignore[no-untyped-def]
        raise OSError(f"connection refused with {headers['Authorization']}")

    with pytest.raises(RuntimeError) as ei:
        DevActivationClient(transport=boom, operator_token=token).extract_activations(["p"], [0])
    assert token not in str(ei.value)


def test_client_expert_swap_apply_rollback_status() -> None:
    tr = OfflineReplayTransport()
    client = DevActivationClient(transport=tr)
    applied = client.swap_expert(4, 2, "/tmp/e.npy", mode="apply")
    assert applied.ok and applied.status == "applied" and applied.mode == "apply"
    assert_et(applied.swapped_at_et)
    assert client.swap_expert(4, 2, "", mode="status").status == "active"
    dry = client.swap_expert(4, 3, "/tmp/e2.npy", dry_run=True)
    assert dry.status == "dry_run" and (4, 3) not in tr.slots
    rolled = client.reset_expert_swap(4, 2)
    assert rolled.status == "rolled_back" and rolled.mode == "rollback"
    assert client.swap_expert(4, 2, "", mode="status").status == "base"
    assert [c[1] for c in tr.calls] == ["/v1/cere/dev/expert_swap"] * 5


def test_client_input_validation() -> None:
    client = DevActivationClient(transport=OfflineReplayTransport())
    for prompts, layers in ((["a"], []), ([], [1]), ("abc", [1]), ([""], [1]), (["a"], [-1]), (["a"], [1, 1]), (["a"], [True])):
        with pytest.raises(ValueError):
            client.extract_activations(prompts, layers)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        client.extract_activations(["a"], [1], max_tokens=0)
    with pytest.raises(ValueError):
        client.swap_expert(0, 0, "/x", mode="explode")
    with pytest.raises(ValueError):
        client.swap_expert(-1, 0, "/x")
    with pytest.raises(ValueError):
        client.swap_expert(0, 0, "", mode="apply")


def test_client_rejects_non_finite_activation_payload() -> None:
    def transport(method, url, payload, headers, timeout):  # type: ignore[no-untyped-def]
        return {"activations": {"1": [[1.0, float("nan")]]}}

    with pytest.raises(RuntimeError):
        DevActivationClient(transport=transport).extract_activations(["p"], [1])


def test_default_transport_never_opens_sockets_for_prod(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*a, **k):  # type: ignore[no-untyped-def]
        raise AssertionError("network opened")

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", forbidden)
    with pytest.raises(ProdEndpointBlockedError):
        w32._urllib_transport("POST", "http://127.0.0.1:18307/v1/cere/dev/activations", {}, {}, 1.0)


def test_redirect_handler_blocks_prod_and_all_redirects() -> None:
    h = w32._NoRedirectHandler()
    req = urllib.request.Request("http://127.0.0.1:18309/x")
    with pytest.raises(ProdEndpointBlockedError):
        h.redirect_request(req, None, 302, "Found", {}, "http://127.0.0.1:18307/x")
    with pytest.raises(ValueError):
        h.redirect_request(req, None, 302, "Found", {}, "http://evil.example.com/x")
    with pytest.raises(ProdEndpointBlockedError):
        h.redirect_request(req, None, 302, "Found", {}, "http://127.0.0.1:18309/y")


# ===========================================================================
# Wave 32 — metrics + early-exit probe
# ===========================================================================
def test_roc_auc_exact_cases() -> None:
    y = np.array([0, 0, 1, 1])
    assert compute_exact_roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert compute_exact_roc_auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert compute_exact_roc_auc(y, np.full(4, 0.3)) == 0.5
    # known tie case: pos {0.5, 0.8}, neg {0.5, 0.2}: pairs -> (0.5,0.5)=.5,(0.5,0.2)=1,(0.8,0.5)=1,(0.8,0.2)=1 -> 3.5/4
    assert compute_exact_roc_auc(np.array([1, 1, 0, 0]), np.array([0.5, 0.8, 0.5, 0.2])) == pytest.approx(0.875)


def test_roc_auc_matches_bruteforce_with_ties() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 60)
    y[:2] = [0, 1]
    s = np.round(rng.random(60), 1)
    pos, neg = s[y == 1], s[y == 0]
    brute = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
    assert compute_exact_roc_auc(y, s) == pytest.approx(brute)


def test_roc_auc_validation() -> None:
    with pytest.raises(ValueError):
        compute_exact_roc_auc(np.ones(4), np.arange(4.0))
    with pytest.raises(ValueError):
        compute_exact_roc_auc(np.array([0, 1, 2]), np.arange(3.0))
    with pytest.raises(ValueError):
        compute_exact_roc_auc(np.array([0, 1]), np.array([0.1, np.nan]))
    with pytest.raises(ValueError):
        compute_exact_roc_auc(np.array([0, 1]), np.array([0.1]))


def test_ece_and_brier_exact() -> None:
    y = np.array([1, 1, 0, 0, 1])
    p = np.array([0.9, 0.9, 0.1, 0.1, 0.9])
    # bins: [0.1,0.1] -> acc 0, conf 0.1 -> 0.1 * 2/5 ; [0.9]x3 -> acc 1, conf .9 -> 0.1 * 3/5
    assert compute_ece(y, p) == pytest.approx(0.1)
    assert compute_brier_score(y, p) == pytest.approx(0.01)
    assert compute_ece(np.array([0, 1]), np.array([0.0, 1.0])) == 0.0
    assert compute_ece(np.array([1, 1]), np.array([0.0, 0.0])) == 1.0
    assert compute_ece(np.array([0, 1]), np.array([0.0, 1.0]), n_bins=1) == 0.0
    with pytest.raises(ValueError):
        compute_ece(y, np.array([0.1, 0.2, 0.3, 0.4, 1.5]))
    with pytest.raises(ValueError):
        compute_ece(y, p, n_bins=0)
    with pytest.raises(ValueError):
        compute_brier_score(y, p[:-1])


def _probe_data(n: int = 400, d: int = 32, seed: int = 21) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.5).astype(np.int64)
    direction = np.random.default_rng(1234).normal(size=d)  # fixed task direction across seeds
    direction /= np.linalg.norm(direction)
    x = rng.normal(size=(n, d)) + np.outer(2.0 * y - 1.0, direction) * 2.5 + 3.0  # offset to exercise folding
    return x, y


def test_probe_fit_separable_activations_metrics_and_latency() -> None:
    x, y = _probe_data()
    probe = EarlyExitConfidenceProbe()
    m = probe.fit(x, y)
    assert m.roc_auc >= 0.90 and m.accuracy >= 0.85
    assert m.ece < 0.1 and m.brier_score < 0.15
    assert m.n_samples == 400 and m.mean_latency_ms < 1.0
    assert_et(m.evaluated_at_et)
    xv, yv = _probe_data(seed=22)
    mv = probe.evaluate(xv, yv)
    assert mv.roc_auc >= 0.90
    lats = [probe.predict_one(xv[i]).latency_ms for i in range(50)]
    assert float(np.median(lats)) < 1.0


def test_probe_predict_one_matches_batch_and_folds_standardization() -> None:
    x, y = _probe_data()
    probe = EarlyExitConfidenceProbe()
    probe.fit(x, y)
    batch = probe.predict_proba(x[:10])
    singles = np.array([probe.predict_one(x[i]).probability for i in range(10)])
    np.testing.assert_allclose(batch, singles, atol=1e-12)
    assert probe.predict_proba(x[0]).shape == ()
    dec = probe.predict_one(x[0], threshold=0.5)
    assert dec.should_exit == (dec.probability >= 0.5)
    assert dec.confidence == pytest.approx(max(dec.probability, 1 - dec.probability))
    assert_et(dec.decided_at_et)
    conf = probe.predict_one(x[0], threshold=0.9, mode="confidence")
    assert conf.should_exit == (conf.confidence >= 0.9)


def test_probe_newton_matches_unstandardized_and_high_dim_nesterov() -> None:
    x, y = _probe_data(n=300, d=8)
    raw = EarlyExitConfidenceProbe(standardize=False)
    assert raw.fit(x, y).roc_auc >= 0.90
    rng = np.random.default_rng(4)
    n, d = 200, 300
    yy = (rng.random(n) < 0.5).astype(np.int64)
    direction = rng.normal(size=d)
    direction /= np.linalg.norm(direction)
    xx = rng.normal(size=(n, d)) + np.outer(2.0 * yy - 1.0, direction) * 4.0
    hi = EarlyExitConfidenceProbe()
    assert hi.fit(xx, yy).roc_auc >= 0.90


def test_probe_extreme_logits_no_warnings() -> None:
    x, y = _probe_data()
    probe = EarlyExitConfidenceProbe()
    probe.fit(x, y)
    p = probe.predict_proba(x * 1e6)
    assert np.all(np.isfinite(p)) and p.min() >= 0.0 and p.max() <= 1.0
    d = probe.predict_one(x[0] * 1e6)
    assert 0.0 <= d.probability <= 1.0


def test_probe_serialization_roundtrip() -> None:
    x, y = _probe_data()
    probe = EarlyExitConfidenceProbe(exit_threshold=0.9)
    probe.fit(x, y)
    payload = json.loads(json.dumps(probe.to_dict()))
    clone = EarlyExitConfidenceProbe.from_dict(payload)
    np.testing.assert_array_equal(clone.predict_proba(x), probe.predict_proba(x))
    assert clone.exit_threshold == 0.9 and clone.train_metrics is not None
    with pytest.raises(ValueError):
        EarlyExitConfidenceProbe.from_dict({"kind": "nope"})


def test_probe_validation_errors() -> None:
    x, y = _probe_data(n=40, d=4)
    probe = EarlyExitConfidenceProbe()
    with pytest.raises(RuntimeError):
        probe.predict_proba(x)
    with pytest.raises(RuntimeError):
        probe.predict_one(x[0])
    with pytest.raises(RuntimeError):
        probe.to_dict()
    bad = x.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        probe.fit(bad, y)
    bad[0, 0] = np.inf
    with pytest.raises(ValueError):
        probe.fit(bad, y)
    with pytest.raises(ValueError):
        probe.fit(x, np.zeros_like(y))
    with pytest.raises(ValueError):
        probe.fit(x, y[:-1])
    with pytest.raises(ValueError):
        probe.fit(x[0], y)
    with pytest.raises(ValueError):
        probe.fit(x, y + 2)
    probe.fit(x, y)
    with pytest.raises(ValueError):
        probe.predict_proba(np.ones((3, 5)))
    with pytest.raises(ValueError):
        probe.predict_one(np.ones(5))
    with pytest.raises(ValueError):
        probe.predict_one(x[0], threshold=1.5)
    with pytest.raises(ValueError):
        EarlyExitConfidenceProbe(l2_reg=-1.0)
    with pytest.raises(ValueError):
        EarlyExitConfidenceProbe(exit_threshold=1.0)


# ===========================================================================
# Wave 32 — live activation suite
# ===========================================================================
def _recall_states(layers: int = 12, d: int = 24, seed: int = 2) -> np.ndarray:
    """Early saturation: large initial movement, then (almost) frozen."""
    rng = np.random.default_rng(seed)
    target = rng.normal(size=d)
    start = rng.normal(size=d)
    out = []
    for l in range(layers):
        a = 1.0 - 0.3**l
        out.append(a * target + (1 - a) * start + 1e-4 * rng.normal(size=d))
    return np.stack(out)


def _computation_states(layers: int = 12, d: int = 24, seed: int = 3) -> np.ndarray:
    """Sustained, growing rotation across all layers."""
    rng = np.random.default_rng(seed)
    basis, _ = np.linalg.qr(rng.normal(size=(d, 2)))
    out = []
    for l in range(layers):
        ang = 0.05 * l * l * 0.5 + 0.1 * l
        v = np.cos(ang) * basis[:, 0] + np.sin(ang) * basis[:, 1]
        out.append((1.0 + 0.3 * l) * v + 0.05 * rng.normal(size=d))
    return np.stack(out)


@pytest.mark.parametrize("fallback", [False, True])
def test_trajectory_recall_vs_computation(fallback: bool) -> None:
    rec = analyze_live_activation_suite(_recall_states(), force_fallback=fallback)
    com = analyze_live_activation_suite(_computation_states(), force_fallback=fallback)
    assert rec.trajectory.label == "recall"
    assert com.trajectory.label == "computation"
    assert com.trajectory.late_mean_velocity > rec.trajectory.late_mean_velocity
    assert rec.trajectory.used_subsystem is (not fallback)
    assert rec.used_subsystems["dynamics"] is (not fallback)
    assert rec.trajectory.norm_stabilization_depth <= com.trajectory.norm_stabilization_depth


def test_trajectory_with_provided_entropies_unembed_and_3d_states() -> None:
    h = _computation_states()
    ents = np.linspace(3.0, 0.5, h.shape[0])
    live = analyze_live_activation_suite(h, logit_entropies=ents)
    fb = analyze_live_activation_suite(h, logit_entropies=ents, force_fallback=True)
    assert live.trajectory.label == fb.trajectory.label
    unembed = np.random.default_rng(0).normal(size=(h.shape[1], 30))
    assert analyze_live_activation_suite(h, unembed_matrix=unembed).trajectory.used_subsystem
    h3 = np.stack([h, h + 0.1], axis=1)
    assert analyze_live_activation_suite(h3).trajectory.num_layers == h.shape[0]
    assert analyze_live_activation_suite(h3, force_fallback=True).trajectory.used_subsystem is False


def test_suite_input_validation() -> None:
    h = _recall_states()
    bad = h.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        analyze_live_activation_suite(bad)
    with pytest.raises(ValueError):
        analyze_live_activation_suite(h[:1])
    with pytest.raises(ValueError):
        analyze_live_activation_suite(h, few_shot_acts=np.zeros((2, 2, 2, 2)))
    with pytest.raises(ValueError):
        analyze_live_activation_suite(h, source_model_acts=np.zeros((4, 3)))
    with pytest.raises(ValueError):
        analyze_live_activation_suite(h, localization_units=["a"])
    with pytest.raises(ValueError):
        analyze_live_activation_suite(h, logit_entropies=[1.0, 2.0])
    with pytest.raises(ValueError):
        analyze_live_activation_suite(h, unembed_matrix=np.zeros((3, 3)))
    with pytest.raises(ValueError):
        w32._load_subsystem("nonexistent")


def _fv_data(seed: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, "object"]:
    rng = np.random.default_rng(seed)
    n, layers, heads, dh = 12, 3, 4, 8
    zero = rng.normal(scale=0.1, size=(n, layers, heads, dh))
    vec = np.zeros(dh)
    vec[0] = 3.0
    few = zero.copy()
    few[:, 1, 2, :] += vec  # the causal head
    states = rng.normal(scale=0.1, size=(20, dh))
    targets = np.ones(20, dtype=np.int64)

    def readout(s: np.ndarray) -> np.ndarray:
        return (s[:, 0] > 1.5).astype(np.int64)

    return few, zero, states, targets, readout


@pytest.mark.parametrize("fallback", [False, True])
def test_function_vector_extraction_and_steering_uplift(fallback: bool) -> None:
    few, zero, states, targets, readout = _fv_data()
    rep = analyze_live_activation_suite(
        _recall_states(),
        few_shot_acts=few,
        zero_shot_acts=zero,
        fv_task_name="antonym",
        fv_top_k=1,
        fv_readout_fn=readout,
        fv_zero_shot_states=states,
        fv_zero_shot_targets=targets,
        force_fallback=fallback,
    )
    fv = rep.function_vector
    assert fv is not None and fv.used_subsystem is (not fallback)
    assert fv.top_heads[0][:2] == (1, 2)
    assert fv.vector_norm == pytest.approx(3.0, abs=0.3)
    assert fv.transfer_evaluated and fv.zero_shot_baseline_acc == 0.0
    assert fv.steered_acc is not None and fv.steered_acc > fv.zero_shot_baseline_acc
    assert fv.transfer_gain == pytest.approx(fv.steered_acc - fv.zero_shot_baseline_acc)


def test_function_vector_without_transfer_eval() -> None:
    few, zero, *_ = _fv_data()
    fv = analyze_live_activation_suite(_recall_states(), few_shot_acts=few, zero_shot_acts=zero).function_vector
    assert fv is not None and fv.transfer_evaluated is False and fv.steered_acc is None


@pytest.mark.parametrize("fallback", [False, True])
def test_procrustes_and_cka_on_rotated_activations(fallback: bool) -> None:
    rng = np.random.default_rng(9)
    x = rng.normal(size=(64, 10))
    rot, _ = np.linalg.qr(rng.normal(size=(10, 10)))
    y = 2.0 * (x @ rot)
    rep = analyze_live_activation_suite(
        _recall_states(), source_model_acts=x, target_model_acts=x @ rot, force_fallback=fallback
    )
    st = rep.stitching
    assert st is not None and st.used_subsystem is (not fallback)
    assert st.linear_cka > 0.99 and st.debiased_cka is not None and st.debiased_cka > 0.99
    assert st.procrustes_mse < 1e-20 and st.procrustes_relative_residual < 1e-9
    assert st.procrustes_mean_cosine > 0.999 and st.orthogonality_error < 1e-10
    scaled = analyze_live_activation_suite(_recall_states(), source_model_acts=x, target_model_acts=y, force_fallback=fallback)
    assert scaled.stitching is not None and scaled.stitching.linear_cka > 0.99  # scale-invariant


def test_stitch_small_n_has_no_debiased_cka_and_mismatch_rejected() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(3, 5))
    rep = analyze_live_activation_suite(_recall_states(), source_model_acts=x, target_model_acts=x, force_fallback=True)
    assert rep.stitching is not None and rep.stitching.debiased_cka is None
    with pytest.raises(ValueError):
        analyze_live_activation_suite(_recall_states(), source_model_acts=x, target_model_acts=x[:2])


@pytest.mark.parametrize("fallback", [False, True])
def test_localization_integration(fallback: bool) -> None:
    effects = {"h0": 0.9, "h1": -0.05, "h2": 0.5, "h3": 0.01}
    rep = analyze_live_activation_suite(
        _recall_states(), localization_units=list(effects), localization_effects=effects, force_fallback=fallback
    )
    loc = rep.localization
    assert loc is not None and loc.used_subsystem is (not fallback)
    assert loc.selected_unit_ids == ("h0", "h2")
    assert loc.total_units == 4 and loc.sparsity_fraction == 0.5
    with pytest.raises(ValueError):
        analyze_live_activation_suite(_recall_states(), localization_units=["zz"], localization_effects={}, force_fallback=fallback)


def _decompile_spec(broken: bool = False) -> dict:
    def hl_vars(x):  # type: ignore[no-untyped-def]
        return {"a": x[0], "b": x[1]}

    def hl_out(x, override):  # type: ignore[no-untyped-def]
        v = hl_vars(x)
        v.update(override or {})
        return v["a"] + v["b"]

    def ll_run(x, patch):  # type: ignore[no-untyped-def]
        acts = {"site_a": x[0], "site_b": x[1]}
        if patch:
            acts.update(patch)
        out = acts["site_a"] + (0 if broken else acts["site_b"])
        return out, {"site_a": x[0], "site_b": x[1]}

    pairs = [((1, 2), (5, 7)), ((3, 4), (0, 9)), ((2, 2), (1, 6))]
    return {
        "high_level_vars_fn": hl_vars,
        "high_level_output_fn": hl_out,
        "low_level_run_fn": ll_run,
        "alignment": {"a": "site_a", "b": "site_b"},
        "input_pairs": pairs,
    }


@pytest.mark.parametrize("fallback", [False, True])
def test_decompile_causal_abstraction_integration(fallback: bool) -> None:
    ok = analyze_live_activation_suite(_recall_states(), decompile_spec=_decompile_spec(), force_fallback=fallback)
    ca = ok.causal_abstraction
    assert ca is not None and ca.used_subsystem is (not fallback)
    assert ca.overall_iia == 1.0 and ca.is_faithful and ca.n_interventions == 6
    bad = analyze_live_activation_suite(_recall_states(), decompile_spec=_decompile_spec(broken=True), force_fallback=fallback)
    assert bad.causal_abstraction is not None and not bad.causal_abstraction.is_faithful
    with pytest.raises(ValueError):
        analyze_live_activation_suite(_recall_states(), decompile_spec={"alignment": {}}, force_fallback=fallback)


def test_full_suite_composes_all_real_subsystems() -> None:
    few, zero, states, targets, readout = _fv_data()
    rng = np.random.default_rng(0)
    x = rng.normal(size=(16, 6))
    effects = {"u0": 1.0, "u1": 0.2}
    rep = analyze_live_activation_suite(
        _computation_states(),
        few_shot_acts=few,
        zero_shot_acts=zero,
        fv_readout_fn=readout,
        fv_zero_shot_states=states,
        fv_zero_shot_targets=targets,
        source_model_acts=x,
        target_model_acts=x,
        localization_units=list(effects),
        localization_effects=effects,
        decompile_spec=_decompile_spec(),
    )
    assert rep.used_subsystems == {
        "dynamics": True,
        "learning": True,
        "representation": True,
        "localization": True,
        "decompile": True,
    }
    assert rep.force_fallback is False
    json.dumps(rep.to_dict())


def test_fingerprint_deterministic_and_saved_atomically_in_et(tmp_path: Path) -> None:
    h = _recall_states()
    a = analyze_live_activation_suite(h, model_name="My Model/v1", save_fingerprint=True, fingerprint_dir=tmp_path)
    b = analyze_live_activation_suite(h, model_name="My Model/v1")
    assert a.fingerprint_sha256 == b.fingerprint_sha256 and len(a.activation_sha256) == 64
    assert a.fingerprint_path is not None
    path = Path(a.fingerprint_path)
    assert path.parent == tmp_path and path.name == f"My_Model_v1_{a.fingerprint_sha256[:12]}.json"
    saved = json.loads(path.read_text())
    assert saved["fingerprint_sha256"] == a.fingerprint_sha256
    assert_et(saved["analyzed_at_et"])
    assert [p.name for p in tmp_path.iterdir()] == [path.name]
    other = analyze_live_activation_suite(_computation_states(), model_name="My Model/v1")
    assert other.fingerprint_sha256 != a.fingerprint_sha256
    assert b.fingerprint_path is None


def test_default_fingerprint_dir_constant_not_used_unless_requested(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert w32.DEFAULT_FINGERPRINT_DIR == Path("/mnt/nas/Models/cere-intelligence-library/fingerprints")
    seen: list[Path] = []
    monkeypatch.setattr(w32, "DEFAULT_FINGERPRINT_DIR", tmp_path / "nas_stub")
    rep = analyze_live_activation_suite(_recall_states(), save_fingerprint=True)
    seen.append(Path(rep.fingerprint_path or ""))
    assert seen[0].parent == tmp_path / "nas_stub" and seen[0].exists()


# ===========================================================================
# Global ET-only timestamp hygiene
# ===========================================================================
def test_all_outputs_are_et_only(tmp_path: Path) -> None:
    q, _ = _orth_setup(d=48)
    plan = plan_universal_low_rank_lora("m", 78, 64, architecture="hc")
    ds = build_quarantined_grpo_dataset([_cand("a", 1.0, group="g"), _cand("b", 0.0, group="g")])
    merged = merge_coding_and_causal_loras(
        {"a": _lora_pair(48, q, 1)}, {"a": _lora_pair(48, q, 2)}, q, export_dir=tmp_path / "x", min_useful_norm_retention=0.9
    )
    client = DevActivationClient(transport=OfflineReplayTransport())
    acts = client.extract_activations(["p"], [1])
    swap = client.swap_expert(1, 1, "/tmp/e.npy")
    x, y = _probe_data(n=100, d=6)
    probe = EarlyExitConfidenceProbe()
    metrics = probe.fit(x, y)
    decision = probe.predict_one(x[0])
    suite = analyze_live_activation_suite(_recall_states(), save_fingerprint=True, fingerprint_dir=tmp_path / "fp")

    blobs = [
        json.dumps(plan.to_dict()),
        json.dumps(ds.to_dict()),
        json.dumps(merged.to_dict()),
        (tmp_path / "x" / "promotion_receipt.json").read_text(),
        json.dumps(acts.to_dict()),
        json.dumps(swap.to_dict()),
        json.dumps(metrics.to_dict()),
        json.dumps(decision.to_dict()),
        json.dumps(suite.to_dict()),
        Path(suite.fingerprint_path or "").read_text(),
    ]
    stamps = [
        plan.created_at_et, ds.created_at_et, merged.receipt.signed_at_et, acts.collected_at_et,
        swap.swapped_at_et, metrics.evaluated_at_et, decision.decided_at_et, suite.analyzed_at_et,
    ]
    for ts in stamps:
        assert_et(ts)
    for blob in blobs:
        assert not UTC_RE.search(blob), blob[:200]
        for m in re.finditer(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[^\"\s,}]*", blob):
            assert re.search(r"-0[45]:00$", m.group(0)), m.group(0)


def test_no_secrets_or_prod_port_literals_in_module_defaults() -> None:
    assert w32.DEFAULT_DEV_BASE_URL.endswith(":18309")
    assert "18307" not in w32.DEFAULT_DEV_BASE_URL
    assert str(w31.DEFAULT_NAS_PROMOTION_DIR).startswith("/mnt/nas/")


def _seal_receipt(artifact_hashes: dict, out: Path) -> dict:
    unsigned = {
        "version": 1,
        "layer_count": 1,
        "artifact_hashes": artifact_hashes,
        "sign_conflict_summary": {},
        "refusal_audit_summary": {},
        "target_nas_dir": str(out),
        "written_dir": None,
        "signed_at_et": "2025-01-01T00:00:00-05:00",
        "signature_algorithm": "SHA256-MANIFEST-SEAL",
    }
    manifest = w31._sha256_hex(w31._receipt_payload(unsigned))
    return dict(unsigned, manifest_sha256=manifest, signature=manifest)


def test_client_rejects_logits_row_count_mismatch() -> None:
    def transport(method, url, payload, headers, timeout):  # type: ignore[no-untyped-def]
        return {
            "activations": {"1": [[1.0, 2.0], [3.0, 4.0]]},
            "logits": [[0.1, 0.2, 0.3]],  # 1 row for 2 prompts
        }

    with pytest.raises(ValueError, match="logits"):
        DevActivationClient(transport=transport).extract_activations(
            ["p1", "p2"], [1], return_logits=True
        )


@pytest.mark.parametrize("kind", ["parent", "absolute", "subdir", "backslash", "dotdot"])
def test_verify_receipt_rejects_artifact_path_traversal(tmp_path: Path, kind: str) -> None:
    out = tmp_path / "art"
    out.mkdir()
    outside = tmp_path / "outside.npy"
    outside.write_bytes(b"data")
    digest = w31._sha256_hex(b"data")
    evil = {
        "parent": "../outside.npy",
        "absolute": str(outside),  # absolute path to a real file outside artifact_dir
        "subdir": "sub/x.npy",
        "backslash": "..\\x.npy",
        "dotdot": "..",
    }[kind]
    receipt = _seal_receipt({evil: digest}, out)
    # Seal is valid over the malicious filename, but the artifact_dir check fails closed.
    assert verify_promotion_receipt(receipt)
    assert not verify_promotion_receipt(receipt, artifact_dir=out)

    # Sanity: a benign basename verifies.
    (out / "ok.npy").write_bytes(b"data")
    assert verify_promotion_receipt(_seal_receipt({"ok.npy": digest}, out), artifact_dir=out)


def test_verify_receipt_rejects_symlink_escaping_artifact_dir(tmp_path: Path) -> None:
    out = tmp_path / "art"
    out.mkdir()
    outside = tmp_path / "outside.npy"
    outside.write_bytes(b"data")
    try:
        (out / "link.npy").symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unsupported")
    receipt = _seal_receipt({"link.npy": w31._sha256_hex(b"data")}, out)
    assert not verify_promotion_receipt(receipt, artifact_dir=out)
