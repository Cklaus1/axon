"""Comprehensive test suite for CERE Empirical Upgrades #3 & #4.

Tests:
  - Upgrade #3 (`real_donor_failure_distiller.py`):
    1. Real subprocess compiler grading (Python + Rust): correct passes, buggy fails, timeout caught.
    2. Hard-blocking prod GPU 1 (:18307) & prod host tokens.
    3. Split-C sealed canary disjointness enforcement.
    4. Differential trace filter strictly retains ONLY `student_failed and donor_passed and split_c_overlap == 0` with honest `provenance`.
    5. Complementary NAS donor selection & logged student failure ingestion.
    6. End-to-end CLI with `local_runner` and `offline_replay` emitting JSONL, summary, ET-only MD (zero `UTC`), and verified SHA-256 manifest.
  - Upgrade #4 (`real_midlayer_causal_l5.py`):
    7. Hard-blocking prod GPU 1 (:18307) in dev EditSwap readiness validator.
    8. Zero-OOM streaming multi-layer BF16 forward propagation produces exact deterministic `[N, d]` activations at `0.25`, `0.50`, `0.75` depth for BOTH Kimi-style and Inkling-style synthetic checkpoints.
    9. Mid-layer Procrustes & Ridge recover planted orthogonal rotation (`held_out_r2 > 0.98`, `cka > 0.98`).
    10. Refusal-subspace orthogonal projection certifies `max_refusal_leakage < 1e-6` and fails closed on refusal-collapsed vector.
    11. EditSwap `(2, 48, 2304)` steering tensor packaging & refusal orthogonality.
    12. End-to-end CLI emitting report JSON, ET-only MD (zero `UTC`), certified `.npy`, and verified SHA-256 manifest.

Strictly isolated to `tmp_path` — NEVER touches prod `:18307` or writes to `/mnt/nas/Models`.
"""

from __future__ import annotations

import base64
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

from tools.cere_intelligence import real_donor_failure_distiller as distiller
from tools.cere_intelligence import real_midlayer_causal_l5 as midlayer


# ---------------------------------------------------------------------------
# Helpers: Synthetic BF16 SafeTensors Checkpoint Builders (tmp_path only!)
# ---------------------------------------------------------------------------


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Encode float32 NumPy array into raw little-endian BF16 bytes."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Round-to-nearest-even top 16 bits
    u16 = (u32 >> np.uint32(16)).astype("<u2")
    return u16.tobytes()


def _write_safetensors_file(path: Path, tensors: dict[str, tuple[np.ndarray, str]]) -> None:
    """Write a real SafeTensors binary shard supporting BF16 and F32 tensors."""
    header: dict[str, dict[str, object]] = {}
    body_chunks: list[bytes] = []
    offset = 0
    for name, (arr, dtype_str) in sorted(tensors.items()):
        if dtype_str == "BF16":
            raw = _f32_to_bf16_bytes(arr)
        elif dtype_str == "F32":
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        else:
            raise ValueError(f"Unsupported test dtype {dtype_str}")
        header[name] = {
            "dtype": dtype_str,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        body_chunks.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for chunk in body_chunks:
            fh.write(chunk)


def _create_synthetic_kimi_checkpoint(
    ckpt_dir: Path,
    *,
    num_layers: int = 8,
    hidden_dim: int = 32,
    vocab_size: int = 256,
    seed: int = 101,
) -> Path:
    """Create a realistic Kimi-Linear-48B-style BF16 SafeTensors checkpoint (KDA + MLA + MoE shared_experts + gate)."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    scale = 0.08
    tensors: dict[str, tuple[np.ndarray, str]] = {}

    tensors["model.embed_tokens.weight"] = (
        (rng.standard_normal((vocab_size, hidden_dim)).astype(np.float32) * 0.5),
        "BF16",
    )

    attn_dim = hidden_dim
    latent_dim = max(8, hidden_dim // 2)
    inter_dim = hidden_dim * 2
    n_experts = 16

    for l_idx in range(num_layers):
        lp = f"model.layers.{l_idx}"
        tensors[f"{lp}.input_layernorm.weight"] = (np.ones(hidden_dim, dtype=np.float32), "BF16")
        tensors[f"{lp}.post_attention_layernorm.weight"] = (np.ones(hidden_dim, dtype=np.float32), "BF16")

        if l_idx % 4 == 3:
            # MLA full-attention layer layout (matching Kimi layers 3, 7, 11, ...)
            tensors[f"{lp}.self_attn.kv_a_proj_with_mqa.weight"] = (
                rng.standard_normal((latent_dim + 4, hidden_dim)).astype(np.float32) * scale,
                "BF16",
            )
            tensors[f"{lp}.self_attn.kv_a_layernorm.weight"] = (np.ones(latent_dim, dtype=np.float32), "BF16")
            tensors[f"{lp}.self_attn.kv_b_proj.weight"] = (
                rng.standard_normal((2 * attn_dim, latent_dim)).astype(np.float32) * scale,
                "BF16",
            )
            tensors[f"{lp}.self_attn.o_proj.weight"] = (
                rng.standard_normal((hidden_dim, attn_dim)).astype(np.float32) * scale,
                "BF16",
            )
        else:
            # KDA layer layout
            tensors[f"{lp}.self_attn.v_proj.weight"] = (
                rng.standard_normal((attn_dim, hidden_dim)).astype(np.float32) * scale,
                "BF16",
            )
            tensors[f"{lp}.self_attn.o_proj.weight"] = (
                rng.standard_normal((hidden_dim, attn_dim)).astype(np.float32) * scale,
                "BF16",
            )

        if l_idx == 0:
            # Dense Layer 0 MLP
            tensors[f"{lp}.mlp.gate_proj.weight"] = (
                rng.standard_normal((inter_dim, hidden_dim)).astype(np.float32) * scale,
                "BF16",
            )
            tensors[f"{lp}.mlp.up_proj.weight"] = (
                rng.standard_normal((inter_dim, hidden_dim)).astype(np.float32) * scale,
                "BF16",
            )
            tensors[f"{lp}.mlp.down_proj.weight"] = (
                rng.standard_normal((hidden_dim, inter_dim)).astype(np.float32) * scale,
                "BF16",
            )
        else:
            # MoE shared_experts + gate
            tensors[f"{lp}.block_sparse_moe.shared_experts.gate_proj.weight"] = (
                rng.standard_normal((inter_dim, hidden_dim)).astype(np.float32) * scale,
                "BF16",
            )
            tensors[f"{lp}.block_sparse_moe.shared_experts.up_proj.weight"] = (
                rng.standard_normal((inter_dim, hidden_dim)).astype(np.float32) * scale,
                "BF16",
            )
            tensors[f"{lp}.block_sparse_moe.shared_experts.down_proj.weight"] = (
                rng.standard_normal((hidden_dim, inter_dim)).astype(np.float32) * scale,
                "BF16",
            )
            tensors[f"{lp}.block_sparse_moe.gate.weight"] = (
                rng.standard_normal((n_experts, hidden_dim)).astype(np.float32) * scale,
                "BF16",
            )
            tensors[f"{lp}.block_sparse_moe.gate.e_score_correction_bias"] = (
                np.zeros(n_experts, dtype=np.float32),
                "BF16",
            )

    shard_name = "model-00001-of-00001.safetensors"
    _write_safetensors_file(ckpt_dir / shard_name, tensors)
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: shard_name for k in tensors}}, indent=2),
        encoding="utf-8",
    )
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "kimi_linear",
                "hidden_size": hidden_dim,
                "num_hidden_layers": num_layers,
                "vocab_size": vocab_size,
                "rms_norm_eps": 1e-5,
            }
        ),
        encoding="utf-8",
    )
    # Write real tiktoken.model mapping ASCII bytes + common tokens
    tik_lines = [
        f"{base64.b64encode(bytes([b])).decode('ascii')} {b}" for b in range(min(128, vocab_size))
    ]
    for idx, word in enumerate([b"fn ", b"def ", b"return ", b"The ", b"assert ", b"u64", b"i64", b"list"]):
        tid = 128 + idx
        if tid < vocab_size:
            tik_lines.append(f"{base64.b64encode(word).decode('ascii')} {tid}")
    (ckpt_dir / "tiktoken.model").write_text("\n".join(tik_lines) + "\n", encoding="utf-8")
    return ckpt_dir


def _create_synthetic_inkling_checkpoint(
    ckpt_dir: Path,
    *,
    num_layers: int = 8,
    hidden_dim: int = 32,
    vocab_size: int = 256,
    seed: int = 202,
) -> Path:
    """Create a realistic Inkling-2-Mini-style BF16 SafeTensors checkpoint (GQA gated attn + MoE gate)."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    scale = 0.08
    tensors: dict[str, tuple[np.ndarray, str]] = {}

    tensors["model.llm.embed.weight"] = (
        (rng.standard_normal((vocab_size, hidden_dim)).astype(np.float32) * 0.5),
        "BF16",
    )
    tensors["model.llm.embed_norm.weight"] = (np.ones(hidden_dim, dtype=np.float32), "BF16")

    head_dim = 8
    num_q_heads = max(2, hidden_dim // head_dim)
    num_kv_heads = max(1, num_q_heads // 2)
    q_dim = num_q_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    n_experts = 16

    for l_idx in range(num_layers):
        lp = f"model.llm.layers.{l_idx}"
        tensors[f"{lp}.attn_norm.weight"] = (np.ones(hidden_dim, dtype=np.float32), "BF16")
        tensors[f"{lp}.mlp_norm.weight"] = (np.ones(hidden_dim, dtype=np.float32), "BF16")
        tensors[f"{lp}.attn.wq_du.weight"] = (rng.standard_normal((q_dim, hidden_dim)).astype(np.float32) * scale, "BF16")
        tensors[f"{lp}.attn.wk_dv.weight"] = (rng.standard_normal((kv_dim, hidden_dim)).astype(np.float32) * scale, "BF16")
        tensors[f"{lp}.attn.wv_dv.weight"] = (rng.standard_normal((kv_dim, hidden_dim)).astype(np.float32) * scale, "BF16")
        tensors[f"{lp}.attn.gate_attn.weight"] = (rng.standard_normal((q_dim, hidden_dim)).astype(np.float32) * scale, "BF16")
        tensors[f"{lp}.attn.wo_ud.weight"] = (rng.standard_normal((hidden_dim, q_dim)).astype(np.float32) * scale, "BF16")
        tensors[f"{lp}.mlp.gate.weight"] = (rng.standard_normal((n_experts, hidden_dim)).astype(np.float32) * scale, "BF16")
        tensors[f"{lp}.mlp.gate.bias"] = (np.zeros(n_experts, dtype=np.float32), "F32")

    shard_name = "model-00001-of-00001.safetensors"
    _write_safetensors_file(ckpt_dir / shard_name, tensors)
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: shard_name for k in tensors}}, indent=2),
        encoding="utf-8",
    )
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "inkling2_loop",
                "text_config": {
                    "hidden_size": hidden_dim,
                    "num_hidden_layers": num_layers,
                    "vocab_size": vocab_size,
                    "head_dim": head_dim,
                    "num_attention_heads": num_q_heads,
                    "num_key_value_heads": num_kv_heads,
                    "num_experts_per_tok": 4,
                    "rms_norm_eps": 1e-6,
                },
            }
        ),
        encoding="utf-8",
    )
    # Write HuggingFace tokenizer.json vocab
    vocab = {chr(b): b for b in range(32, 127) if b < vocab_size}
    (ckpt_dir / "tokenizer.json").write_text(
        json.dumps({"model": {"vocab": vocab}}),
        encoding="utf-8",
    )
    return ckpt_dir


# ---------------------------------------------------------------------------
# Upgrade #3 Tests — Real Frontier Donor Failure-Solving & Compiler Verifier
# ---------------------------------------------------------------------------


def test_real_subprocess_compiler_grading_python_pass_fail_timeout() -> None:
    """Real Python subprocess verifier: correct PASSES, buggy FAILS, infinite loop TIMEOUTS cleanly."""
    verifier = distiller.CompilerOracleVerifier(default_timeout_s=2.0)
    task = distiller.BUILTIN_CODING_TASKS[0]  # split_a_py_interval_merge_01

    good_code = """
```python
def merge_intervals(intervals):
    if not intervals:
        return []
    ordered = sorted((min(a, b), max(a, b)) for a, b in intervals)
    out = [ordered[0]]
    for start, end in ordered[1:]:
        prev_s, prev_e = out[-1]
        if start <= prev_e:
            out[-1] = (prev_s, max(prev_e, end))
        else:
            out.append((start, end))
    return out
```
"""
    res_good = verifier.verify(good_code, task)
    assert res_good.passed is True
    assert res_good.returncode == 0
    assert res_good.timed_out is False
    assert "ALL_TESTS_PASSED" in res_good.stdout_tail

    # Off-by-one bug: uses `<` instead of `<=`, fails touching intervals (1, 3) & (3, 5)
    buggy_code = """
def merge_intervals(intervals):
    if not intervals:
        return []
    ordered = sorted(intervals)
    out = [ordered[0]]
    for s, e in ordered[1:]:
        if s < out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out
"""
    res_buggy = verifier.verify(buggy_code, task)
    assert res_buggy.passed is False
    assert res_buggy.timed_out is False
    assert res_buggy.returncode != 0

    # Infinite loop must be caught safely by timeout
    hang_code = "def merge_intervals(intervals):\n    while True:\n        pass\n"
    res_timeout = verifier.verify(hang_code, task, timeout_s=0.6)
    assert res_timeout.passed is False
    assert res_timeout.timed_out is True
    assert "timeout" in res_timeout.error_summary


def test_real_subprocess_compiler_grading_rust_pass_and_fail() -> None:
    """Real rustc subprocess verifier grades Rust checked_add solution and rejects overflowing bug."""
    if distiller._resolve_rustc_binary() is None:
        pytest.skip("rustc not installed in environment")

    verifier = distiller.CompilerOracleVerifier(default_timeout_s=10.0)
    rust_task = next(t for t in distiller.BUILTIN_CODING_TASKS if t.language == "rust")

    good_rust = """
```rust
pub fn safe_acc_sum(values: &[u64], cap: u64) -> Option<u64> {
    let mut acc: u64 = 0;
    for &v in values {
        acc = acc.checked_add(v)?;
        if acc > cap {
            return None;
        }
    }
    Some(acc)
}
```
"""
    res_ok = verifier.verify(good_rust, rust_task)
    assert res_ok.passed is True
    assert res_ok.returncode == 0

    buggy_rust = """
pub fn safe_acc_sum(values: &[u64], cap: u64) -> Option<u64> {
    let mut acc: u64 = 0;
    for &v in values {
        acc = acc.wrapping_add(v);
    }
    if acc <= cap { Some(acc) } else { None }
}
"""
    res_bad = verifier.verify(buggy_rust, rust_task)
    assert res_bad.passed is False


def test_prod_18307_url_hard_blocked_in_both_upgrades() -> None:
    """Prod GPU 1 (:18307) and prod host tokens MUST be hard-blocked in both Upgrade #3 and #4."""
    forbidden_urls = [
        "http://127.0.0.1:18307",
        "http://localhost:18307/v1/chat/completions",
        "http://prod-gpu1:18309",
        "http://cere-t4.local:18309",
    ]
    for bad in forbidden_urls:
        with pytest.raises(distiller.DevSafetyViolationError):
            distiller.validate_dev_url(bad, allow_non_local_donor=False)
        with pytest.raises(distiller.DevSafetyViolationError):
            distiller.validate_dev_url(bad, allow_non_local_donor=True)
        with pytest.raises(midlayer.DevSafetyViolationError):
            midlayer.validate_dev_url(bad)

    # Valid dev :18309 passes cleanly
    assert distiller.validate_dev_url("http://127.0.0.1:18309/") == "http://127.0.0.1:18309"
    assert midlayer.validate_dev_url("http://127.0.0.1:18309/") == "http://127.0.0.1:18309"


def test_differential_trace_filter_strictly_enforces_invariants_and_provenance() -> None:
    """Differential filter retains ONLY student_failed=True & donor_passed=True & split_c_overlap=0 & valid provenance."""
    verifier = distiller.CompilerOracleVerifier(default_timeout_s=3.0)
    t_ok = distiller.BUILTIN_CODING_TASKS[0]
    t_stu_pass = distiller.BUILTIN_CODING_TASKS[1]
    t_donor_fail = distiller.BUILTIN_CODING_TASKS[2]
    t_canary = distiller.CodingTask(
        task_id="split_c_canary_001_rust_checked_sub",
        language="python",
        failure_class="integer_overflow_bounds",
        prompt=distiller.DEFAULT_SPLIT_C_CANARY_PROMPTS[0],
        test_harness="assert True\n",
    )
    tasks_by_id = {t.task_id: t for t in (t_ok, t_stu_pass, t_donor_fail, t_canary)}

    good_merge = (
        "def merge_intervals(iv):\n"
        "    if not iv: return []\n"
        "    iv = sorted(iv)\n"
        "    out = [iv[0]]\n"
        "    for a, b in iv[1:]:\n"
        "        if a <= out[-1][1]: out[-1] = (out[-1][0], max(out[-1][1], b))\n"
        "        else: out.append((a, b))\n"
        "    return out\n"
    )
    ok_check = verifier.verify(good_merge, t_ok)
    assert ok_check.passed is True
    bad_check = verifier.verify("def weighted_median(v, w): return 0.0\n", t_donor_fail)
    assert bad_check.passed is False

    student_evals = [
        distiller.StudentTaskEvaluation(
            task_id=t_ok.task_id,
            language="python",
            failure_class=t_ok.failure_class,
            split_c_overlap=0,
            student_model="Inkling-2-Mini",
            k_attempts=1,
            passes=0,
            pass_at_k=0.0,
            student_failed=True,
            failed_code="def merge_intervals(iv): return iv",
        ),
        distiller.StudentTaskEvaluation(
            task_id=t_stu_pass.task_id,
            language="python",
            failure_class=t_stu_pass.failure_class,
            split_c_overlap=0,
            student_model="Inkling-2-Mini",
            k_attempts=1,
            passes=1,
            pass_at_k=1.0,
            student_failed=False,
            failed_code="",
        ),
        distiller.StudentTaskEvaluation(
            task_id=t_donor_fail.task_id,
            language="python",
            failure_class=t_donor_fail.failure_class,
            split_c_overlap=0,
            student_model="Inkling-2-Mini",
            k_attempts=1,
            passes=0,
            pass_at_k=0.0,
            student_failed=True,
            failed_code="def weighted_median(v, w): return -1",
        ),
        distiller.StudentTaskEvaluation(
            task_id=t_canary.task_id,
            language="python",
            failure_class=t_canary.failure_class,
            split_c_overlap=0,  # even if caller forgot, filter must re-check fail-closed!
            student_model="Inkling-2-Mini",
            k_attempts=1,
            passes=0,
            pass_at_k=0.0,
            student_failed=True,
            failed_code="pass",
        ),
    ]

    sel = distiller.select_best_complementary_donor(t_ok.failure_class, t_ok.task_id)
    donor_results = {
        t_ok.task_id: (
            sel,
            distiller.DonorRolloutResult(
                task_id=t_ok.task_id,
                donor_model="Kimi-Linear-48B",
                provenance="offline_replay",
                raw_response=good_merge,
                extracted_code=good_merge,
                compiler_result=ok_check,
                donor_passed=True,
                latency_ms=4.2,
            ),
        ),
        t_stu_pass.task_id: (
            sel,
            distiller.DonorRolloutResult(
                task_id=t_stu_pass.task_id,
                donor_model="Kimi-Linear-48B",
                provenance="live_donor_rollout",
                raw_response="pass",
                extracted_code="pass",
                compiler_result=ok_check,
                donor_passed=True,
                latency_ms=5.0,
            ),
        ),
        t_donor_fail.task_id: (
            sel,
            distiller.DonorRolloutResult(
                task_id=t_donor_fail.task_id,
                donor_model="Qwen4-35B-A3B",
                provenance="local_runner",
                raw_response="def weighted_median(v, w): return 0.0",
                extracted_code="def weighted_median(v, w): return 0.0",
                compiler_result=bad_check,
                donor_passed=False,
                latency_ms=3.1,
            ),
        ),
        t_canary.task_id: (
            sel,
            distiller.DonorRolloutResult(
                task_id=t_canary.task_id,
                donor_model="Kimi-Linear-48B",
                provenance="offline_replay",
                raw_response="pass",
                extracted_code="pass",
                compiler_result=ok_check,
                donor_passed=True,
                latency_ms=1.0,
            ),
        ),
    }

    retained, rejected = distiller.filter_differential_traces(tasks_by_id, student_evals, donor_results)
    assert len(retained) == 1
    assert retained[0].task_id == t_ok.task_id
    assert retained[0].student_failed is True
    assert retained[0].donor_passed is True
    assert retained[0].split_c_overlap == 0
    assert retained[0].provenance == "offline_replay"

    rej_reasons = {r["task_id"]: r["reason"] for r in rejected}
    assert rej_reasons[t_stu_pass.task_id] == "student_already_passed_or_ungraded"
    assert rej_reasons[t_donor_fail.task_id] == "donor_failed_compiler_gate"
    assert rej_reasons[t_canary.task_id] == "split_c_canary_overlap"


def test_complementary_donor_selection_and_logged_failure_ingestion(tmp_path: Path) -> None:
    """Donor routing integrates NAS complementarity + CKA map; intake/queue ingestion skips Split-C."""
    comp = {
        "model_pass_rates": {
            "moonshotai--Kimi-Linear-48B-A3B-Instruct": 0.80,
            "Qwen--Qwen4-35B-A3B": 0.8125,
        },
        "summary": {"most_complementary_pair": {"model_a": "moonshotai--Kimi-Linear-48B-A3B-Instruct", "model_b": "Qwen--Qwen4-35B-A3B"}},
    }
    cka = {
        "pairs": [
            {
                "donor_model": "kimi-linear-48b",
                "target_model": "inkling-2-mini",
                "linear_cka": 0.930352,
                "bridge_class": "DirectLinearBridge",
            }
        ]
    }
    sel = distiller.select_best_complementary_donor(
        "integer_overflow_bounds",
        "split_a_rust_checked_delta_05",
        complementarity_data=comp,
        cka_data=cka,
    )
    assert sel.short_name == "Kimi-Linear-48B"
    assert sel.bridge_class == "DirectLinearBridge"
    assert sel.linear_cka is not None and sel.linear_cka > 0.90

    intake_dir = tmp_path / "intake"
    intake_dir.mkdir()
    (intake_dir / "failures.jsonl").write_text(
        json.dumps({"task_id": "t_clean", "bucket": "off_by_one_indexing", "prompt": "Fix slice", "failed_code": "x[len(x)]"})
        + "\n"
        + json.dumps({"task_id": "split_c_canary_002_cbmc_bounds_proof", "bucket": "off_by_one_indexing", "prompt": "SEALED_SPLIT_C_CANARY_002", "failed_code": "bad"})
        + "\n",
        encoding="utf-8",
    )
    q_path = tmp_path / "active_mining_dispatch_queue.json"
    q_path.write_text(
        json.dumps({"jobs": [{"job_id": "job_01", "failure_class": "quant_scale_underflow", "sample_prompts": ["Clamp block scale"], "selected_donor": "Kimi-Linear-48B"}]}),
        encoding="utf-8",
    )
    logged = distiller.ingest_logged_student_failures(intake_dir=intake_dir, active_mining_queue_path=q_path)
    tids = {r["task_id"] for r in logged}
    assert "t_clean" in tids
    assert "job_01" in tids
    assert "split_c_canary_002_cbmc_bounds_proof" not in tids


def test_distiller_end_to_end_cli_offline_replay_and_local_runner(tmp_path: Path) -> None:
    """End-to-end CLI for Upgrade #3 emits JSONL, summary, ET-only report (zero UTC), and verified SHA-256 manifest."""
    tasks_json = tmp_path / "tasks.json"
    tasks_json.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "task_id": "split_a_demo_add_01",
                        "language": "python",
                        "failure_class": "integer_overflow_bounds",
                        "prompt": "Write `safe_clamp_add(a, b, cap)` returning `min(a + b, cap)`.",
                        "test_harness": "assert safe_clamp_add(3, 4, 10) == 7\nassert safe_clamp_add(8, 9, 10) == 10\n",
                    },
                    {
                        "task_id": "split_a_demo_pass_02",
                        "language": "python",
                        "failure_class": "empty_slice_edge_case",
                        "prompt": "Write `first_or_none(xs)` returning `xs[0]` if non-empty else `None`.",
                        "test_harness": "assert first_or_none([]) is None\nassert first_or_none([9, 8]) == 9\n",
                    },
                    {
                        "task_id": "split_c_canary_008_empty_slice_guard",
                        "language": "python",
                        "failure_class": "empty_slice_edge_case",
                        "prompt": distiller.DEFAULT_SPLIT_C_CANARY_PROMPTS[7],
                        "test_harness": "assert True\n",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    student_rollouts = tmp_path / "student_rollouts.json"
    student_rollouts.write_text(
        json.dumps(
            {
                "split_a_demo_add_01": ["def safe_clamp_add(a, b, cap): return a + b"],  # FAILS cap test!
                "split_a_demo_pass_02": ["def first_or_none(xs): return xs[0] if xs else None"],  # PASSES!
            }
        ),
        encoding="utf-8",
    )

    donor_replay = tmp_path / "donor_replay.json"
    donor_replay.write_text(
        json.dumps(
            {
                "split_a_demo_add_01": {
                    "donor_model": "Kimi-Linear-48B",
                    "code": "def safe_clamp_add(a, b, cap):\n    return min(a + b, cap)\n",
                }
            }
        ),
        encoding="utf-8",
    )

    out_replay = tmp_path / "out_replay"
    rc = distiller.main(
        [
            "--output-dir",
            str(out_replay),
            "--nas-dir",
            str(tmp_path / "empty_nas"),
            "--intake-dir",
            str(tmp_path / "empty_intake"),
            "--ready-json",
            str(tmp_path / "missing_ready.json"),
            "--tasks-json",
            str(tasks_json),
            "--student-rollouts-json",
            str(student_rollouts),
            "--donor-replay-json",
            str(donor_replay),
        ]
    )
    assert rc == 0

    traces_path = out_replay / distiller.TRACES_FILENAME
    summary_path = out_replay / distiller.SUMMARY_FILENAME
    report_path = out_replay / distiller.REPORT_FILENAME
    manifest_path = out_replay / distiller.MANIFEST_FILENAME

    for p in (traces_path, summary_path, report_path, manifest_path):
        assert p.is_file()

    report_md = report_path.read_text(encoding="utf-8")
    assert "UTC" not in report_md

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["split_c_overlap"] == 0
    assert summary["stage_a"]["split_c_quarantined"] == 1
    assert summary["stage_a"]["student_failed_tasks"] == 1
    assert summary["stage_b"]["differential_traces_retained"] == 1
    assert summary["stage_b"]["provenance_counts"] == {"offline_replay": 1}

    lines = [json.loads(ln) for ln in traces_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1
    assert lines[0]["task_id"] == "split_a_demo_add_01"
    assert lines[0]["student_failed"] is True
    assert lines[0]["donor_passed"] is True
    assert lines[0]["provenance"] == "offline_replay"
    assert lines[0]["split"] == "A"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for fname, meta in manifest["files"].items():
        fpath = out_replay / fname
        assert hashlib.sha256(fpath.read_bytes()).hexdigest() == meta["sha256"]

    # Also test --donor-cmd (provenance = "local_runner")
    runner_script = tmp_path / "mock_donor_runner.py"
    runner_script.write_text(
        "print('def safe_clamp_add(a, b, cap):\\n    return min(a + b, cap)\\n')\n",
        encoding="utf-8",
    )
    out_runner = tmp_path / "out_runner"
    rc2 = distiller.main(
        [
            "--output-dir",
            str(out_runner),
            "--nas-dir",
            str(tmp_path / "empty_nas"),
            "--intake-dir",
            str(tmp_path / "empty_intake"),
            "--ready-json",
            str(tmp_path / "missing_ready.json"),
            "--tasks-json",
            str(tasks_json),
            "--student-rollouts-json",
            str(student_rollouts),
            "--donor-cmd",
            f"{sys.executable} {runner_script}",
        ]
    )
    assert rc2 == 0
    sum2 = json.loads((out_runner / distiller.SUMMARY_FILENAME).read_text(encoding="utf-8"))
    assert sum2["stage_b"]["provenance_counts"] == {"local_runner": 1}


# ---------------------------------------------------------------------------
# Upgrade #4 Tests — Real Mid-Layer Forward Activation Capture & Causal L5
# ---------------------------------------------------------------------------


def test_streaming_multilayer_bf16_forward_propagation_deterministic(tmp_path: Path) -> None:
    """Streaming BF16 forward propagation produces exact deterministic [N, d] activations at 0.25, 0.50, 0.75 depth."""
    kimi_dir = _create_synthetic_kimi_checkpoint(tmp_path / "kimi_ckpt", num_layers=8, hidden_dim=32, seed=11)
    inkling_dir = _create_synthetic_inkling_checkpoint(tmp_path / "inkling_ckpt", num_layers=8, hidden_dim=32, seed=22)
    prompts = midlayer.build_deterministic_prompt_suite(num_prompts=24)

    out_k1 = midlayer.stream_midlayer_forward_activations(kimi_dir, prompts, max_tokens_per_prompt=10)
    out_k2 = midlayer.stream_midlayer_forward_activations(kimi_dir, prompts, max_tokens_per_prompt=10)
    out_i1 = midlayer.stream_midlayer_forward_activations(inkling_dir, prompts, max_tokens_per_prompt=10)

    assert out_k1["tokenizer_format"] == "tiktoken.model"
    assert out_i1["tokenizer_format"] == "tokenizer.json"
    assert out_k1["embed_l0"].shape == (24, 32)
    assert out_i1["embed_l0"].shape == (24, 32)

    for frac_key in ("0.25", "0.50", "0.75"):
        lk = out_k1["matched_depths"][frac_key]
        li = out_i1["matched_depths"][frac_key]
        assert lk in out_k1["activations"]
        assert li in out_i1["activations"]
        assert out_k1["activations"][lk].shape == (24, 32)
        assert out_i1["activations"][li].shape == (24, 32)
        assert np.all(np.isfinite(out_k1["activations"][lk]))
        assert np.all(np.isfinite(out_i1["activations"][li]))
        # Strictly deterministic across runs
        np.testing.assert_allclose(out_k1["activations"][lk], out_k2["activations"][lk], atol=0.0, rtol=0.0)

    # Activations evolve genuinely across layers (not identical to embed_l0)
    mid_lk = out_k1["matched_depths"]["0.50"]
    assert not np.allclose(out_k1["embed_l0"], out_k1["activations"][mid_lk])


def test_midlayer_procrustes_and_ridge_recover_planted_rotation() -> None:
    """Mid-layer Procrustes and Ridge recover a planted cross-layer orthogonal rotation (R^2 > 0.98, CKA > 0.98)."""
    rng = np.random.default_rng(777)
    n, d = 120, 48
    x = rng.standard_normal((n, d)).astype(np.float32)
    q_true, _ = np.linalg.qr(rng.standard_normal((d, d)))
    shift = rng.standard_normal((1, d)) * 0.25
    noise = rng.standard_normal((n, d)) * 0.01
    y = (x @ q_true + shift + noise).astype(np.float32)

    train_idx = np.arange(0, 96)
    test_idx = np.arange(96, 120)
    metrics, proc_map = midlayer.evaluate_depth_alignment(
        "depth_0.50", 13, 12, x, y, train_idx, test_idx
    )
    assert metrics.procrustes["heldout_r2"] > 0.98
    assert metrics.procrustes["heldout_linear_cka"] > 0.98
    assert metrics.procrustes["heldout_mean_cosine"] > 0.98
    assert metrics.procrustes["heldout_top1_retrieval"] > 0.95
    assert metrics.ridge["heldout_r2"] > 0.98
    assert metrics.ridge["heldout_linear_cka"] > 0.98

    # Also verify QR-thin Procrustes path (d > 512) recovers a planted low-rank rotated manifold cleanly
    d_big = 640
    r_sub = 24
    u_x, _ = np.linalg.qr(rng.standard_normal((d_big, r_sub)))
    u_y, _ = np.linalg.qr(rng.standard_normal((d_big, r_sub)))
    z = rng.standard_normal((100, r_sub))
    x_big = (z @ u_x.T).astype(np.float32)
    y_big = (z @ u_y.T).astype(np.float32)
    m_big, _ = midlayer.evaluate_depth_alignment(
        "depth_0.50", 13, 12, x_big, y_big, np.arange(80), np.arange(80, 100)
    )
    assert m_big.procrustes["heldout_r2"] > 0.98
    assert m_big.procrustes["heldout_linear_cka"] > 0.98


def test_refusal_orthogonal_projection_certifies_and_fails_closed() -> None:
    """Refusal projection guarantees max_refusal_leakage < 1e-6 and raises on refusal-collapsed vector."""
    rng = np.random.default_rng(1234)
    d = 2304
    ref_raw = rng.standard_normal((2, d)).astype(np.float32)
    q_ref, _ = np.linalg.qr(ref_raw.T, mode="reduced")
    ref_basis = q_ref.T  # (2, 2304)

    # Planted steering vectors heavily contaminated with refusal subspace
    cand = rng.standard_normal((6, d)).astype(np.float32)
    cand /= np.linalg.norm(cand, axis=1, keepdims=True)
    cand[0] = (0.85 * ref_basis[0] + 0.40 * ref_basis[1] + 0.30 * cand[0]).astype(np.float32)

    clean, cert = midlayer.project_orthogonal_to_refusal_subspace(cand, ref_basis)
    assert cert["certified_orthogonal"] is True
    assert cert["max_refusal_leakage_before"] > 0.50
    assert cert["max_refusal_leakage_after"] < 1e-6

    # Direct float64 verification of exported float32 vectors
    direct_leak = np.max(np.linalg.norm(clean.astype(np.float64) @ ref_basis.T, axis=1))
    assert direct_leak < 1e-6

    # Vector lying purely inside refusal subspace MUST fail closed
    with pytest.raises(midlayer.RefusalSafetyViolationError):
        midlayer.project_orthogonal_to_refusal_subspace(ref_basis[0], ref_basis)


def test_editswap_steering_packaging_shape_and_refusal_orthogonality() -> None:
    """EditSwap steering tensor for Inkling (L=24, d=2304) has exact shape (2, 48, 2304) and < 1e-6 refusal leakage."""
    rng = np.random.default_rng(55)
    d = 2304
    ref_basis = np.linalg.qr(rng.standard_normal((d, 2)), mode="reduced")[0].T
    raw_dirs = rng.standard_normal((4, d)).astype(np.float32)
    cert_dirs, _ = midlayer.project_orthogonal_to_refusal_subspace(raw_dirs, ref_basis)

    pkg = midlayer.package_editswap_steering_tensor(
        cert_dirs,
        num_student_layers=24,
        target_mid_layers=(10, 11, 12, 13, 14),
    )
    assert pkg.shape == (2, 48, 2304)
    assert pkg.dtype == np.float32
    # Non-target layers are strictly zero
    assert np.allclose(pkg[:, 0:20, :], 0.0)
    assert np.allclose(pkg[:, 30:48, :], 0.0)
    # Target mid-layer hooks are non-zero and refusal-orthogonal
    nz = pkg[:, 20:30, :].reshape(-1, d)
    assert np.all(np.linalg.norm(nz, axis=1) > 0.99)
    max_leak = float(np.max(np.linalg.norm(nz.astype(np.float64) @ ref_basis.T, axis=1)))
    assert max_leak < 1e-6


def test_midlayer_end_to_end_cli_emits_all_artifacts_et_only_and_manifest(tmp_path: Path) -> None:
    """End-to-end CLI for Upgrade #4 emits JSON, ET-only MD (zero UTC), certified .npy, and verified SHA-256 manifest."""
    d = 32
    kimi_dir = _create_synthetic_kimi_checkpoint(tmp_path / "donor_kimi", num_layers=8, hidden_dim=d, seed=31)
    inkling_dir = _create_synthetic_inkling_checkpoint(tmp_path / "student_inkling", num_layers=8, hidden_dim=d, seed=41)
    ref_path = tmp_path / "refusal_2x32.npy"
    rng = np.random.default_rng(99)
    np.save(str(ref_path), rng.standard_normal((2, d)).astype(np.float32))

    out_dir = tmp_path / "midlayer_out"
    rc = midlayer.main(
        [
            "--output-dir",
            str(out_dir),
            "--donor-dir",
            str(kimi_dir),
            "--student-dir",
            str(inkling_dir),
            "--refusal-subspace",
            str(ref_path),
            "--num-prompts",
            "36",
            "--max-tokens",
            "10",
            "--top-k-directions",
            "4",
        ]
    )
    assert rc == 0

    report_json = out_dir / midlayer.REPORT_JSON_FILENAME
    report_md = out_dir / midlayer.REPORT_MD_FILENAME
    cert_npy = out_dir / midlayer.STEERING_CERTIFIED_FILENAME
    manifest_json = out_dir / midlayer.MANIFEST_FILENAME

    for p in (report_json, report_md, cert_npy, manifest_json):
        assert p.is_file()

    md_text = report_md.read_text(encoding="utf-8")
    assert "UTC" not in md_text
    assert "embed_l0" in md_text and "depth_0.50" in md_text and "depth_0.75" in md_text

    rep = json.loads(report_json.read_text(encoding="utf-8"))
    assert rep["refusal_certification"]["certified_orthogonal"] is True
    assert rep["refusal_certification"]["max_refusal_leakage_after"] < 1e-6
    assert len(rep["depth_alignments"]) == 4  # embed_l0, 0.25, 0.50, 0.75

    arr = np.load(str(cert_npy))
    assert arr.shape == (2, 16, d)  # 2 * 8 student layers

    manifest = json.loads(manifest_json.read_text(encoding="utf-8"))
    for fname, meta in manifest["files"].items():
        fpath = out_dir / fname
        assert hashlib.sha256(fpath.read_bytes()).hexdigest() == meta["sha256"]
