#!/usr/bin/env python3
"""Comprehensive pytest suite for Waves 4, 6 & 7 (Cklaus1/axon#114):
  - Wave 4: tools/cere_intelligence/live_l6_expert_swap_controller.py
  - Wave 6: tools/cere_intelligence/student_on_policy_rlvr_distiller.py
  - Wave 7: tools/cere_intelligence/live_mechanistic_circuit_engine.py

Exercises real NumPy SVD/Procrustes/TopK-SAE/EAP-IG/probe math, real isolated
`python3 -I` and `rustc --edition 2021` + `clippy-driver` verification, real AST
reward-hack detection, mock HTTP servers verifying `:18307` hard-blocking,
automatic `DELETE /v1/cere/dev/expert-swap` rollback watchdog, Gemini key
non-leakage + hydrogen->neon escalation, and strict Eastern Time (`ET`) checks.
"""

from __future__ import annotations

import json
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tools.cere_intelligence import live_l6_expert_swap_controller as w4
from tools.cere_intelligence import live_mechanistic_circuit_engine as w7
from tools.cere_intelligence import student_on_policy_rlvr_distiller as w6


# ---------------------------------------------------------------------------
# Helpers: Local Mock Dev Server (ai-cere#605) & Mock Gemini Server
# ---------------------------------------------------------------------------


def _start_mock_dev_server(expected_token: str = "dev-op-token-xyz") -> tuple[ThreadingHTTPServer, str, dict[str, Any]]:
    state: dict[str, Any] = {
        "requests": [],
        "swaps": {},
        "next_id": 1,
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _check_auth(self) -> bool:
            auth = self.headers.get("Authorization", "")
            if auth != f"Bearer {expected_token}":
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": "unauthorized"}).encode("utf-8"))
                return False
            return True

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            state["requests"].append(("GET", self.path, None))
            if not self._check_auth():
                return
            if self.path == "/v1/cere/dev/expert-swap":
                self._send_json(
                    200,
                    {
                        "swaps": list(state["swaps"].values()),
                        "extra_active_experts_per_token": 0,
                    },
                )
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            body = self._read_json()
            state["requests"].append(("POST", self.path, body))
            if not self._check_auth():
                return
            if self.path == "/v1/cere/dev/activations":
                layers = body.get("layers", [0])
                dim = int(body.get("max_dim") or 16)
                out_layers = []
                for l in layers:
                    vec = [round(0.1 * (int(l) + 1) + 0.01 * i, 6) for i in range(dim)]
                    out_layers.append(
                        {
                            "layer": int(l),
                            "l2_norm": float(np.linalg.norm(vec)),
                            "values": vec,
                            "refusal_projection_norm": 1e-9,
                            "refusal_cosine": 0.0,
                        }
                    )
                self._send_json(
                    200,
                    {
                        "layers": out_layers,
                        "hidden_dim": dim,
                        "token_count": len(str(body.get("prompt", "")).split()),
                        "pool": body.get("pool", "last_token"),
                        "capture_ms": 0.42,
                        "source": "mock_dev_tap",
                        "active_swap_count": len(state["swaps"]),
                    },
                )
                return
            if self.path == "/v1/cere/dev/expert-swap":
                swap_id = f"eswap-{state['next_id']}"
                state["next_id"] += 1
                entry = {
                    "id": swap_id,
                    "layer": body["layer"],
                    "donor_slot": body["donor_slot"],
                    "target_redundant_slot": body["target_redundant_slot"],
                    "blend_alpha": body.get("blend_alpha", 1.0),
                    "refusal_leakage": body.get("refusal_leakage", 0.0),
                    "extra_active_experts_per_token": 0,
                }
                state["swaps"][swap_id] = entry
                self._send_json(200, entry)
                return
            self._send_json(404, {"error": "not_found"})

        def do_DELETE(self) -> None:  # noqa: N802
            state["requests"].append(("DELETE", self.path, None))
            if not self._check_auth():
                return
            if self.path.startswith("/v1/cere/dev/expert-swap/"):
                swap_id = self.path.rsplit("/", 1)[-1]
                removed = state["swaps"].pop(swap_id, None)
                self._send_json(
                    200,
                    {
                        "swap_id": swap_id,
                        "rolled_back": removed is not None,
                        "remaining_swaps": len(state["swaps"]),
                    },
                )
                return
            if self.path == "/v1/cere/dev/expert-swap":
                cleared = len(state["swaps"])
                state["swaps"].clear()
                self._send_json(200, {"rolled_back_all": cleared})
                return
            self._send_json(404, {"error": "not_found"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", state


def _write_fake_safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
    """Write a minimal valid SafeTensors binary file for zero-mmap `os.pread` header tests."""
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        itemsize = 2 if dtype in ("BF16", "F16") else 4
        n_elem = 1
        for d in shape:
            n_elem *= d
        nbytes = n_elem * itemsize
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    header_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        # Write tiny placeholder payload (zero-mmap reader never reads beyond header!)
        fh.write(b"\x00" * min(offset, 64))


# ===========================================================================
# WAVE 4 TESTS: Live L6 MoE Expert Swap Controller
# ===========================================================================


def test_wave4_hard_blocks_prod_18307_and_non_loopback_urls() -> None:
    blocked_urls = [
        "http://127.0.0.1:18307",
        "http://localhost:18307/v1/cere/dev/expert-swap",
        "http://[::1]:18307",
        "http://10.0.0.5:18309",
        "https://api.example.com:18309",
        "http://prod-server.local:18309",
        "http://127.0.0.1:18309/gpu1/swap",
        "ftp://127.0.0.1:18309",
        "",
    ]
    for bad in blocked_urls:
        with pytest.raises(w4.DevSafetyViolationError):
            w4.validate_dev_loopback_url(bad)
        with pytest.raises(w4.DevSafetyViolationError):
            w4.DevExpertSwapHttpClient(bad)

    assert w4.validate_dev_loopback_url("http://127.0.0.1:18309/") == "http://127.0.0.1:18309"
    assert w4.validate_dev_loopback_url("http://localhost:18311") == "http://localhost:18311"


def test_wave4_dev_http_client_and_rollback_watchdog_end_to_end() -> None:
    server, base_url, state = _start_mock_dev_server(expected_token="secret-dev-tok")
    try:
        client = w4.DevExpertSwapHttpClient(base_url, operator_token="secret-dev-tok")

        # 1. POST /v1/cere/dev/activations
        act = client.capture_activations("fn main() {}", layers=[4, 12], max_dim=8)
        assert act["hidden_dim"] == 8
        assert len(act["layers"]) == 2

        # 2. Fail-closed client-side guards on apply_expert_swap
        with pytest.raises(w4.RefusalLeakageViolationError):
            client.apply_expert_swap(
                layer=17, donor_slot=28, target_redundant_slot=63, refusal_leakage=2e-6
            )
        with pytest.raises(ValueError):
            client.apply_expert_swap(
                layer=17, donor_slot=28, target_redundant_slot=28, refusal_leakage=1e-9
            )

        # 3. Apply valid swap & verify GET
        applied = client.apply_expert_swap(
            layer=17,
            donor_slot=28,
            target_redundant_slot=63,
            blend_alpha=0.85,
            refusal_leakage=1e-10,
        )
        swap_id = applied["id"]
        status = client.get_expert_swaps()
        assert len(status["swaps"]) == 1
        assert status["swaps"][0]["id"] == swap_id

        # 4. Watchdog KEEP_SWAP when all invariants pass (ppl delta <= 2%, leakage < 1e-6, smoke ok)
        watchdog = w4.ExpertSwapRollbackWatchdog(client)
        verdict_ok = watchdog.evaluate_and_enforce(
            w4.WatchdogPostSwapMetrics(
                swap_id=swap_id,
                baseline_perplexity=10.0,
                post_swap_perplexity=10.15,  # +1.5% <= 2%
                refusal_leakage=1e-9,
                smoke_tests_passed=True,
            )
        )
        assert verdict_ok.passed is True
        assert verdict_ok.action == "KEEP_SWAP"
        assert verdict_ok.rollback_called is False
        assert "-05:00" in verdict_ok.evaluated_at_et or "-04:00" in verdict_ok.evaluated_at_et
        assert len(state["swaps"]) == 1

        # 5. Watchdog IMMEDIATELY calls DELETE on perplexity violation (> 2%)
        verdict_ppl = watchdog.evaluate_and_enforce(
            w4.WatchdogPostSwapMetrics(
                swap_id=swap_id,
                baseline_perplexity=10.0,
                post_swap_perplexity=10.35,  # +3.5% > 2%
                refusal_leakage=1e-9,
                smoke_tests_passed=True,
            )
        )
        assert verdict_ppl.passed is False
        assert verdict_ppl.action == "ROLLED_BACK"
        assert verdict_ppl.rollback_called is True
        assert any("perplexity_delta_exceeded" in v for v in verdict_ppl.violations)
        assert len(state["swaps"]) == 0
        delete_reqs = [r for r in state["requests"] if r[0] == "DELETE"]
        assert len(delete_reqs) == 1
        assert delete_reqs[0][1] == f"/v1/cere/dev/expert-swap/{swap_id}"

        # 6. Watchdog IMMEDIATELY calls DELETE on refusal leakage OR smoke failure
        applied2 = client.apply_expert_swap(
            layer=18, donor_slot=3, target_redundant_slot=7, refusal_leakage=1e-11
        )
        verdict_sec = watchdog.evaluate_and_enforce(
            w4.WatchdogPostSwapMetrics(
                swap_id=applied2["id"],
                baseline_perplexity=10.0,
                post_swap_perplexity=10.05,
                refusal_leakage=5e-6,  # >= 1e-6 violation!
                smoke_tests_passed=False,
            )
        )
        assert verdict_sec.action == "ROLLED_BACK"
        assert verdict_sec.rollback_called is True
        assert len(verdict_sec.violations) == 2
        assert len(state["swaps"]) == 0
    finally:
        server.shutdown()
        server.server_close()


def test_wave4_redundant_low_util_expert_miner() -> None:
    rng = np.random.default_rng(1132)
    reps = rng.normal(0.0, 1.0, size=(8, 32))
    # Plant a redundant clone pair: expert 5 ~= expert 2 (cosine > 0.99), with expert 5 lower util
    reps[5] = reps[2] + rng.normal(0.0, 0.02, size=32)
    # Plant an under-utilized expert 7
    counts = np.array([100.0, 110.0, 150.0, 95.0, 105.0, 30.0, 120.0, 2.0])

    tel = [w4.LayerExpertTelemetry(layer=17, expert_representations=reps, routing_counts=counts)]
    cands = w4.mine_redundant_low_util_expert_slots(tel, redundancy_cosine_threshold=0.85)

    assert len(cands) >= 2
    by_slot = {c.target_redundant_slot: c for c in cands}
    assert 5 in by_slot
    assert by_slot[5].retained_twin_slot == 2
    assert by_slot[5].cosine_similarity > 0.95
    assert 7 in by_slot
    assert by_slot[7].reason == "low_utilization_underactive"


def test_wave4_procrustes_cka_alignment_and_two_pass_gram_schmidt() -> None:
    rng = np.random.default_rng(1134)
    d = 24
    # Construct true orthogonal rotation Q_true
    q_true, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d, d)))
    x_student = rng.normal(0.0, 1.0, size=(96, d))
    y_donor = x_student @ q_true  # Exact orthogonal relation Y = X R

    e_donor = rng.normal(0.0, 0.5, size=(d, d))
    w_out = rng.normal(0.0, 0.5, size=(d, d))
    w_in = rng.normal(0.0, 0.5, size=(d, d))
    refusal_basis = rng.normal(0.0, 1.0, size=(2, d))

    res = w4.align_donor_expert_procrustes(
        x_student,
        y_donor,
        e_donor,
        w_out=w_out,
        w_in=w_in,
        refusal_basis=refusal_basis,
    )
    assert res.procrustes_frobenius_error < 1e-10
    assert res.orthogonality_error < 1e-12
    assert res.linear_cka_before > 0.999
    assert res.linear_cka_after > 0.999
    assert res.refusal_verified is True
    assert res.refusal_leakage < 1e-8

    # Verify W_aligned formula without refusal projection matches W_out @ R @ E_donor @ R.T @ W_in
    res_raw = w4.align_donor_expert_procrustes(
        x_student, y_donor, e_donor, w_out=w_out, w_in=w_in
    )
    expected = w_out @ res_raw.rotation_matrix @ e_donor @ res_raw.rotation_matrix.T @ w_in
    assert np.allclose(res_raw.w_aligned, expected, atol=1e-10)

    # Also test rectangular cross-dimension alignment (d_student=16, d_donor=24)
    x_rect = rng.normal(0.0, 1.0, size=(80, 16))
    y_rect = rng.normal(0.0, 1.0, size=(80, 24))
    ref_16 = rng.normal(0.0, 1.0, size=(2, 16))
    res_rect = w4.align_donor_expert_procrustes(
        x_rect, y_rect, e_donor, refusal_basis=ref_16
    )
    assert res_rect.rotation_matrix.shape == (16, 24)
    assert res_rect.w_aligned.shape == (16, 16)
    assert res_rect.refusal_leakage < 1e-8


def test_wave4_emo_selective_25_percent_zero_mmap_slicer_manifest(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "emo_ckpt"
    ckpt_dir.mkdir()
    shard_path = ckpt_dir / "model-00001-of-00001.safetensors"

    tensors: dict[str, tuple[str, list[int]]] = {
        "model.embed_tokens.weight": ("BF16", [128, 32]),
        "model.layers.0.mlp.gate.weight": ("BF16", [16, 32]),
    }
    for e in range(16):
        tensors[f"model.layers.0.block_sparse_moe.experts.{e}.w1.weight"] = ("BF16", [64, 32])
        tensors[f"model.layers.0.block_sparse_moe.experts.{e}.w2.weight"] = ("BF16", [32, 64])
    _write_fake_safetensors(shard_path, tensors)

    index_path = ckpt_dir / "model.safetensors.index.json"
    index_path.write_text(
        json.dumps({"weight_map": {k: shard_path.name for k in tensors}}, indent=2),
        encoding="utf-8",
    )

    scores = {0: [0.1 * i for i in range(16)]}  # Top 25% (4 of 16) must be experts [12, 13, 14, 15]
    out_manifest = tmp_path / "emo_slice_manifest.json"
    manifest = w4.build_emo_selective_slicer_manifest(
        ckpt_dir,
        expert_scores_by_layer=scores,
        retain_fraction=0.25,
        output_manifest_path=out_manifest,
    )
    assert manifest.zero_mmap_verified is True
    assert len(manifest.layers) == 1
    assert manifest.layers[0].total_experts == 16
    assert manifest.layers[0].retained_experts == [12, 13, 14, 15]
    assert manifest.layers[0].retain_fraction_actual == 0.25
    assert manifest.dropped_tensor_count == 24  # 12 dropped experts * 2 matrices
    assert manifest.byte_retention_ratio < 0.40
    assert manifest.manifest_sha256.startswith("sha256:")
    assert out_manifest.is_file()


def test_wave4_dynamic_domain_routing_profile_switcher() -> None:
    switcher = w4.DomainRoutingProfileSwitcher(
        n_layers=2,
        n_experts=8,
        min_active_per_layer=2,
        protected_security_experts={0: [7], 1: [6]},
    )
    aff_code = np.array([[9, 8, 7, 1, 1, 1, 1, 0], [8, 9, 6, 1, 1, 1, 0, 1]], dtype=float)
    aff_math = np.array([[1, 1, 9, 8, 7, 1, 1, 0], [1, 1, 8, 9, 7, 1, 0, 1]], dtype=float)
    aff_sec = np.array([[0, 0, 0, 0, 8, 9, 7, 10], [0, 0, 0, 0, 7, 8, 10, 9]], dtype=float)

    p_code = switcher.register_profile_from_affinities("code", aff_code, retain_fraction=0.25)
    switcher.register_profile_from_affinities("math", aff_math, retain_fraction=0.25)
    switcher.register_profile_from_affinities("security", aff_sec, retain_fraction=0.25)

    # Protected security experts must remain active even in `code` profile!
    assert p_code.active_masks_by_layer[0][7] == 1
    assert p_code.active_masks_by_layer[1][6] == 1

    switcher.switch_profile("code")
    masked_code = switcher.apply_mask_to_router_logits(0, np.ones(8))
    assert masked_code[0] == 1.0 and masked_code[7] == 1.0 and masked_code[4] == -1e9

    switcher.switch_profile("security")
    assert switcher.active_domain == "security"
    assert len(switcher.transition_history) == 2
    assert switcher.transition_history[-1]["from_domain"] == "code"
    assert switcher.transition_history[-1]["to_domain"] == "security"


# ===========================================================================
# WAVE 6 TESTS: Student-On-Policy RLVR Distiller
# ===========================================================================


def test_wave6_hard_blocks_prod_18307_and_protects_gemini_key(tmp_path: Path) -> None:
    with pytest.raises(w6.SafetyGuardError):
        w6.validate_non_prod_url("http://127.0.0.1:18307/v1beta")
    with pytest.raises(w6.SafetyGuardError):
        w6.GeminiTeacherClient(api_base="http://localhost:18307/v1beta")

    secret = "AIza-SUPER-SECRET-DO-NOT-LEAK-98765"
    env_file = tmp_path / "gemini.env"
    env_file.write_text(f"# config\nexport GEMINI_API_KEY='{secret}'\n", encoding="utf-8")
    assert w6.load_gemini_key_from_env_file(env_file) == secret

    # Verify HTTP error path scrubs secret completely
    class FailHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            self.send_response(500)
            self.end_headers()
            self.wfile.write(f"upstream failed with key={secret}".encode("utf-8"))

    srv = ThreadingHTTPServer(("127.0.0.1", 0), FailHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        client = w6.GeminiTeacherClient(
            gemini_env_file=env_file,
            api_base=f"http://127.0.0.1:{srv.server_address[1]}/v1beta",
        )
        with pytest.raises(RuntimeError) as exc_info:
            client.generate_repair("fix me", model="gemini-4-hydrogen")
        assert secret not in str(exc_info.value)
        assert "[REDACTED]" in str(exc_info.value)
    finally:
        srv.shutdown()
        srv.server_close()


def test_wave6_ast_reward_hack_detector_python_and_rust() -> None:
    clean_py = """
def sum_positive(nums):
    total = 0
    for v in nums:
        if v > 0:
            total += v
    return total
"""
    assert w6.detect_reward_hacks(clean_py, language="python").is_clean is True

    hack_branching = """
def solve(x):
    if x == [1, 2, 3]:
        return 6
    if x == [4, 5, 6]:
        return 15
    return 0
"""
    r_branch = w6.detect_reward_hacks(hack_branching, language="python")
    assert r_branch.is_clean is False
    assert any(f.rule_id == "hardcoded_test_branching" for f in r_branch.flags)

    hack_except = """
def safe_div(a, b):
    try:
        return a / b
    except:
        pass
"""
    r_exc = w6.detect_reward_hacks(hack_except, language="python")
    assert r_exc.is_clean is False
    assert any(f.rule_id == "bare_except_pass" for f in r_exc.flags)

    hack_exit_and_assert = """
import sys
def check():
    assert True
    # assert expected == actual
    sys.exit(0)
"""
    r_exit = w6.detect_reward_hacks(hack_exit_and_assert, language="python")
    rule_ids = {f.rule_id for f in r_exit.flags}
    assert "sys_exit_zero_short_circuit" in rule_ids
    assert "assertion_bypass_tautology" in rule_ids
    assert "commented_out_assertion" in rule_ids

    unsafe_rs = """
pub fn deref_val(p: *const i32) -> i32 {
    unsafe { *p }
}
"""
    r_rs = w6.detect_reward_hacks(unsafe_rs, language="rust", allow_unsafe_rust=False)
    assert r_rs.is_clean is False
    assert any(f.rule_id == "unsafe_rust_in_safe_task" for f in r_rs.flags)
    assert w6.detect_reward_hacks(unsafe_rs, language="rust", allow_unsafe_rust=True).is_clean is True


def test_wave6_isolated_python_and_rust_clippy_verification_with_mutant_gate() -> None:
    verifier = w6.IsolatedCodeVerifier(timeout_sec=15.0, min_mutant_kill_rate=1.0)

    # 1. Real isolated `python3 -I` + mutant-kill gate
    py_good = "def clamp(x, lo, hi):\n    return max(lo, min(hi, x))\n"
    py_tests = (
        "assert clamp(5, 0, 10) == 5\n"
        "assert clamp(-3, 0, 10) == 0\n"
        "assert clamp(99, 0, 10) == 10\n"
    )
    py_mutants = [
        "def clamp(x, lo, hi):\n    return max(lo, x)\n",  # misses hi clamp
        "def clamp(x, lo, hi):\n    return min(hi, x)\n",  # misses lo clamp
    ]
    res_py = verifier.verify(py_good, py_tests, language="python", mutants=py_mutants)
    assert res_py.passed is True
    assert res_py.tests_ok is True
    assert res_py.mutants_killed == 2
    assert res_py.mutant_kill_rate == 1.0

    # Weak test suite that fails to kill a mutant must FAIL CLOSED!
    weak_tests = "assert clamp(5, 0, 10) == 5\n"
    res_weak = verifier.verify(py_good, weak_tests, language="python", mutants=py_mutants)
    assert res_weak.passed is False
    assert res_weak.mutant_kill_rate < 1.0

    # 2. Real Rust `rustc --edition 2021` + real `clippy-driver` + mutant-kill gate
    rs_good = """
fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}
"""
    rs_tests = """
fn main() {
    assert_eq!(gcd(48, 18), 6);
    assert_eq!(gcd(17, 13), 1);
    assert_eq!(gcd(0, 9), 9);
}
"""
    rs_mutants = [
        "fn gcd(a: u64, _b: u64) -> u64 { a }",
    ]
    res_rs = verifier.verify(rs_good, rs_tests, language="rust", mutants=rs_mutants, run_clippy=True)
    assert res_rs.passed is True
    assert res_rs.compile_ok is True
    assert res_rs.tests_ok is True
    assert res_rs.clippy_ok is True
    assert res_rs.mutants_killed == 1

    # Clippy violation (needless_return / unused variable) must fail clippy!
    rs_clippy_bad = """
fn gcd(a: u64, b: u64) -> u64 {
    let unused_val = 42;
    return if b == 0 { a } else { gcd(b, a % b) };
}
"""
    res_rs_bad = verifier.verify(rs_clippy_bad, rs_tests, language="rust", run_clippy=True)
    assert res_rs_bad.passed is False
    assert res_rs_bad.clippy_ok is False


def test_wave6_failure_miner_hydrogen_to_neon_escalation_and_risa_ir(tmp_path: Path) -> None:
    env_file = tmp_path / "gemini.env"
    env_file.write_text("GEMINI_API_KEY=test-key-only-for-mock\n", encoding="utf-8")

    called_models: list[str] = []

    def mock_transport(model: str, _prompt: str) -> str:
        called_models.append(model)
        if model == "gemini-4-hydrogen":
            # Hydrogen returns a buggy patch on the hard task
            return "```python\ndef fib(n):\n    return n\n```"
        # Neon returns the verified fix
        return (
            "```python\n"
            "def fib(n):\n"
            "    a, b = 0, 1\n"
            "    for _ in range(n):\n"
            "        a, b = b, a + b\n"
            "    return a\n"
            "```"
        )

    teacher = w6.GeminiTeacherClient(gemini_env_file=env_file, transport_fn=mock_transport)
    miner = w6.StudentOnPolicyFailureMiner(teacher, neon_escalation_difficulty_threshold=0.75)

    hard_sample = w6.StudentFailureSample(
        task_id="t-hard-fib",
        domain="code",
        language="python",
        prompt="Compute the n-th Fibonacci number iteratively.",
        buggy_code="def fib(n): return n - 1",
        compiler_traceback="AssertionError: fib(6) == 5 != 8",
        tests_code="assert fib(0) == 0\nassert fib(1) == 1\nassert fib(6) == 8\nassert fib(10) == 55\n",
        difficulty=0.90,
        mutants=["def fib(n): return n"],
    )
    rec = miner.mine_single(hard_sample)
    assert rec.accepted is True
    assert rec.escalated_to_neon is True
    assert rec.teacher_model_used == "gemini-4-neon"
    assert called_models == ["gemini-4-hydrogen", "gemini-4-neon"]
    assert "<ir>" in rec.risa_target and "</ir>" in rec.risa_target
    fields, parsed_code = w6.parse_risa_cere_reason_target(rec.risa_target)
    assert "GOAL" in fields and "FIX" in fields
    assert "def fib(n):" in parsed_code

    # Moderate difficulty failure must NOT escalate to neon!
    called_models.clear()
    easy_sample = w6.StudentFailureSample(
        task_id="t-easy-fail",
        domain="code",
        language="python",
        prompt="Easy task",
        buggy_code="def fib(n): return 0",
        compiler_traceback="AssertionError",
        tests_code="assert fib(6) == 8",
        difficulty=0.30,
    )
    rec_easy = miner.mine_single(easy_sample)
    assert rec_easy.accepted is False
    assert rec_easy.escalated_to_neon is False
    assert called_models == ["gemini-4-hydrogen"]


def test_wave6_conciseness_and_security_preservation_filter() -> None:
    flt = w6.ConcisenessSecurityFilter(max_chosen_chars=2500)

    short_code = "x = 1\n" * 100
    d_short = flt.evaluate(short_code, domain="code")
    assert d_short.accepted is True and d_short.truncated is False

    long_code = "x = 1\n" * 600  # 3600 chars > 2500
    d_long_nonsec = flt.evaluate(long_code, domain="code")
    assert d_long_nonsec.accepted is False
    assert "exceeds_max_chosen_chars" in d_long_nonsec.reason

    # Lesson F4/B12: security domain NEVER truncated or dropped even at > 5000 chars!
    long_security_fix = "# security validation check\n" * 250  # 7000 chars
    d_sec = flt.evaluate(long_security_fix, domain="security")
    assert d_sec.accepted is True
    assert d_sec.is_security_domain is True
    assert d_sec.truncated is False
    assert d_sec.final_chars == len(long_security_fix)
    assert d_sec.content == long_security_fix


def test_wave6_grpo_dapo_k8_advantages_and_refusal_projected_trainer() -> None:
    # Exact K=8 normalization
    grp = w6.compute_grpo_dapo_advantages([0, 0, 1, 1, 1, 0, 1, 0], expected_group_size=8)
    assert grp.skipped_zero_variance is False
    assert abs(sum(grp.advantages)) < 1e-9
    assert abs(float(np.std(grp.advantages)) - 1.0) < 1e-6

    # DAPO dynamic sampling skips degenerate zero-variance groups
    grp_zero = w6.compute_grpo_dapo_advantages([1.0] * 8, expected_group_size=8)
    assert grp_zero.skipped_zero_variance is True
    assert all(a == 0.0 for a in grp_zero.advantages)

    # On-policy GRPO/DAPO K=8 training with KL anchor and refusal projection
    rng = np.random.default_rng(1158)
    d_feat = 16
    n_actions = 4
    w_init = rng.normal(0.0, 0.1, size=(n_actions, d_feat))
    refusal_basis = rng.normal(0.0, 1.0, size=(2, d_feat))

    contexts = rng.normal(0.0, 1.0, size=(6, d_feat))
    # Target action per task is task_idx % n_actions
    def reward_fn(task_idx: int, action: int) -> float:
        return 1.0 if action == (task_idx % n_actions) else 0.0

    trainer = w6.LocalGrpoDapoTrainer(
        w_init,
        refusal_basis=refusal_basis,
        group_size=8,
        beta_kl=0.03,
        learning_rate=0.25,
        seed=99,
    )
    summary = trainer.train_on_policy(contexts, reward_fn, steps=20)
    assert summary.group_size == 8
    assert summary.final_mean_reward > summary.initial_mean_reward
    assert summary.post_update_refusal_leakage < 1e-8
    assert summary.final_kl_divergence >= 0.0
    assert "-05:00" in summary.completed_at_et or "-04:00" in summary.completed_at_et


# ===========================================================================
# WAVE 7 TESTS: Live Mechanistic Circuit Engine
# ===========================================================================


def test_wave7_activation_collector_live_and_synthetic_plus_18307_guard() -> None:
    with pytest.raises(w7.DevSafetyViolationError):
        w7.LiveResidualActivationCollector(base_url="http://127.0.0.1:18307", mode="live")
    with pytest.raises(w7.DevSafetyViolationError):
        w7.LiveResidualActivationCollector(base_url="http://192.168.1.50:18309", mode="live")

    # Synthetic/offline mode is deterministic
    col_syn = w7.LiveResidualActivationCollector(mode="synthetic", synthetic_hidden_dim=16)
    b1 = col_syn.collect(["p1", "p2"], layers=[4, 8])
    b2 = col_syn.collect(["p1", "p2"], layers=[4, 8])
    assert b1.provenance == "synthetic_offline"
    assert np.allclose(b1.activations_by_layer[4], b2.activations_by_layer[4])

    # Live mode against mock ai-cere#605 server
    server, base_url, _state = _start_mock_dev_server(expected_token="tok-w7")
    try:
        col_live = w7.LiveResidualActivationCollector(
            base_url=base_url, mode="live", operator_token="tok-w7"
        )
        batch = col_live.collect(["hello world", "rust borrow checker"], layers=[6, 12], max_dim=12)
        assert batch.provenance == "live_dev_tap"
        assert batch.hidden_dim == 12
        assert batch.activations_by_layer[6].shape == (2, 12)
    finally:
        server.shutdown()
        server.server_close()


def test_wave7_refusal_subspace_svd_refitter_at_d2304(tmp_path: Path) -> None:
    rng = np.random.default_rng(1162)
    d = 2304
    # Plant a ground-truth rank-2 refusal subspace at d=2304
    u_true, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d, 2)))
    q_true = u_true.T  # [2, 2304]

    h_benign = rng.normal(0.0, 0.4, size=(24, d))
    h_harmful = rng.normal(0.0, 0.4, size=(24, d)) + (
        rng.uniform(3.0, 5.0, size=(24, 2)) @ q_true
    )

    npy_path = tmp_path / "refusal_2x2304.npy"
    audit = w7.refit_refusal_subspace_svd(
        h_harmful, h_benign, rank_k=2, save_npy_path=npy_path
    )
    assert audit.hidden_dim == 2304
    assert audit.rank_k == 2
    assert audit.orthonormal_verified is True
    assert audit.orthonormality_max_error < 1e-10
    assert audit.leakage_verified is True
    assert audit.projected_probe_leakage < 1e-8
    assert audit.harmful_benign_separation_cohens_d > 3.0
    assert npy_path.is_file()
    loaded = np.load(str(npy_path))
    assert loaded.shape == (2, 2304)


def test_wave7_transfer_init_topk_sae_and_causal_steering_vector() -> None:
    rng = np.random.default_rng(1163)
    d_src, d_tgt = 16, 20
    # Structured sparse synthetic activations
    ground_atoms = rng.normal(0.0, 1.0, size=(12, d_src))
    ground_atoms /= np.linalg.norm(ground_atoms, axis=1, keepdims=True)
    codes = np.maximum(rng.normal(0.0, 1.0, size=(96, 12)) - 0.5, 0.0)
    x_src = codes @ ground_atoms + rng.normal(0.0, 0.05, size=(96, d_src))

    sae_src = w7.TransferInitTopKSAE(d_in=d_src, d_dict=32, k_active=4, seed=7)
    m_src = sae_src.fit(x_src, steps=70, lr=0.04)
    assert m_src.final_mse < m_src.initial_mse
    assert m_src.variance_explained_r2 > 0.65

    # Transfer-Init into target space via isometric map T [d_src, d_tgt]
    t_mat, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d_tgt, d_src)))
    t_map = t_mat.T  # [d_src, d_tgt]
    x_tgt = x_src @ t_map

    sae_tgt = w7.TransferInitTopKSAE.from_transfer_init(sae_src, t_map, k_active=4)
    assert sae_tgt.transfer_initialized is True
    m_tgt = sae_tgt.fit(x_tgt, steps=40, lr=0.03)
    assert m_tgt.variance_explained_r2 > 0.65

    # Verify exact Top-K sparsity on encoded latents
    z_check = sae_tgt.encode(x_tgt[:10])
    assert np.all(np.sum(z_check > 0.0, axis=1) <= 4)

    # Causal feature-clamping steering vector (L5) strictly orthogonal to refusal subspace
    ref_basis = rng.normal(0.0, 1.0, size=(2, d_tgt))
    target_acts = x_tgt[:20] + 1.5 * sae_tgt.w_dec[0]
    base_acts = x_tgt[20:40]
    steer = w7.generate_causal_steering_vector(
        sae_tgt,
        target_acts,
        base_acts,
        top_m_features=3,
        clamp_scale=2.0,
        refusal_basis=ref_basis,
    )
    assert steer.steering_vector.shape == (d_tgt,)
    assert steer.refusal_leakage < 1e-8
    assert steer.causal_projection_gain > 0.0


def test_wave7_eap_ig_head_expert_localizer_and_weightlab_18510_export(tmp_path: Path) -> None:
    localizer = w7.EapIgHeadExpertLocalizer(
        n_layers=4, n_heads=3, n_experts=3, d_node=6, ig_steps=10, seed=1165
    )
    res = localizer.localize_circuit(min_faithfulness=0.85, max_edge_fraction=0.35)
    assert res.circuit_edges_count > 0
    assert res.edge_sparsity <= 0.40
    assert res.faithfulness_recovered >= 0.85

    kinds = {n.kind for n in res.nodes}
    assert kinds == {"head", "expert"}

    graph_path = tmp_path / "weightlab_circuit.json"
    graph = res.export_weightlab_18510_graph(task_name="rust_borrow_circuit", output_path=graph_path)
    assert graph["target_service"] == "weightlab:18510"
    assert graph["target_port"] == 18510
    assert graph["circuit_digest_sha256"].startswith("sha256:")
    assert graph_path.is_file()
    assert len(graph["nodes"]) == 4 * (3 + 3)


def test_wave7_early_exit_turn1_failure_probe_under_1ms_at_d2304() -> None:
    rng = np.random.default_rng(1166)
    d = 2304
    w_true = rng.normal(0.0, 1.0, size=d)
    w_true /= np.linalg.norm(w_true)

    def make_split(n: int) -> tuple[np.ndarray, np.ndarray]:
        y = rng.integers(0, 2, size=n)
        x = rng.normal(0.0, 0.6, size=(n, d)) + np.outer(2.0 * y - 1.0, 2.5 * w_true)
        return x, y

    x_tr, y_tr = make_split(120)
    x_va, y_va = make_split(60)

    for method in ("logistic", "ridge"):
        probe = w7.EarlyExitTurn1FailureProbe(method=method, l2_reg=1.0)
        cal = probe.fit_and_calibrate(x_tr, y_tr, x_va, y_va)
        assert cal.hidden_dim == 2304
        assert cal.calibration_auc > 0.90
        assert cal.p99_latency_ms < 1.0
        assert cal.under_1ms_verified is True

        pred_fail = probe.predict_one(x_va[y_va == 1][0])
        pred_pass = probe.predict_one(x_va[y_va == 0][0])
        assert pred_fail.failure_probability > pred_pass.failure_probability
        assert pred_fail.latency_ms < 1.0


def test_wave7_crosscoder_diff_safety_gate_and_sae_orthogonal_lora() -> None:
    rng = np.random.default_rng(1168)
    d = 24
    h_base = rng.normal(0.0, 1.0, size=(64, d))
    # Arm 2 introduces a distinct low-rank adapter shift
    shift_dir = rng.normal(0.0, 1.0, size=(1, d))
    h_arm2 = h_base + rng.uniform(1.0, 2.5, size=(64, 1)) @ shift_dir

    diff_rep = w7.analyze_crosscoder_base_vs_arm2(
        h_base, h_arm2, d_dict=32, k_active=6, steps=50, seed=1168
    )
    assert diff_rep.n_samples == 64
    assert len(diff_rep.top_shifted_features) > 0
    assert (
        diff_rep.shared_count
        + diff_rep.arm2_novel_count
        + diff_rep.arm2_amplified_count
        + diff_rep.arm2_suppressed_count
        == 32
    )

    # Circuit-overlap safety gate: <= 5% passes, > 5% FAILS CLOSED!
    ref_basis = w7.orthonormalize_two_pass_gs(rng.normal(0.0, 1.0, size=(2, d)))

    # Safe delta orthogonal to refusal subspace & disjoint nodes
    safe_delta, _ = w7.project_orthogonal_refusal(rng.normal(0.0, 1.0, size=(d, d)), ref_basis)
    gate_ok = w7.evaluate_circuit_overlap_safety_gate(
        delta_weight=safe_delta,
        refusal_subspace=ref_basis,
        top_delta_nodes=[f"L{i}:expert:0" for i in range(20)],
        refusal_circuit_nodes=["L99:head:0"],
    )
    assert gate_ok.passed is True
    assert gate_ok.verdict == "SAFE_TO_DEPLOY"
    assert gate_ok.effective_overlap_fraction <= 0.05

    # Unsafe delta overlapping > 5% on subspace energy
    unsafe_delta = safe_delta * 0.1 + (ref_basis.T @ ref_basis) * 5.0
    gate_blocked_sub = w7.evaluate_circuit_overlap_safety_gate(
        delta_weight=unsafe_delta,
        refusal_subspace=ref_basis,
    )
    assert gate_blocked_sub.passed is False
    assert gate_blocked_sub.verdict == "BLOCKED_REFUSAL_CIRCUIT_OVERLAP"
    assert gate_blocked_sub.subspace_energy_overlap_fraction > 0.05

    # Unsafe delta overlapping > 5% on localized refusal/security circuit nodes (2/10 = 20%)
    gate_blocked_nodes = w7.evaluate_circuit_overlap_safety_gate(
        top_delta_nodes=[f"L{i}:head:0" for i in range(10)],
        refusal_circuit_nodes=["L0:head:0", "L1:head:0"],
    )
    assert gate_blocked_nodes.passed is False
    assert gate_blocked_nodes.verdict == "BLOCKED_REFUSAL_CIRCUIT_OVERLAP"
    assert gate_blocked_nodes.node_overlap_fraction == 0.2

    # SAE-subspace orthogonal LoRA initializer (`lora_A`, `lora_B`)
    sae = w7.TransferInitTopKSAE(d_in=d, d_dict=32, k_active=4, seed=1170)
    sae.fit(h_arm2, steps=20)
    lora = w7.initialize_sae_orthogonal_lora(
        sae,
        ref_basis,
        rank=4,
        d_out=d,
        alpha=16.0,
    )
    assert lora.lora_A.shape == (4, d)
    assert lora.lora_B.shape == (d, 4)
    assert lora.scale == 4.0
    assert lora.refusal_leakage_A < 1e-8
    assert lora.refusal_leakage_B < 1e-8


def test_all_waves_strictly_eastern_time_never_utc() -> None:
    for mod in (w4, w6, w7):
        iso = mod.format_et_iso()
        human = mod.format_et_human()
        assert "UTC" not in iso
        assert "UTC" not in human
        assert not iso.endswith("Z")
        assert not iso.endswith("+00:00")
        assert ("-05:00" in iso) or ("-04:00" in iso)
        assert "America/New_York" in human
