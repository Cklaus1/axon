"""Fail-closed canary-approved adapter policy + offline trace replay harness.

Pure Python stdlib, CPU-only. Extracted verbatim from fusen_router.py.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable

DEFAULT_ACTIVE_ADAPTER_POINTER = Path("/var/lib/axon-forge/telemetry/CEREWORLD_ACTIVE_ADAPTER.json")
DEFAULT_GPU0_DRAIN_FLAG = Path("/var/lib/axon-forge/telemetry/GPU0_HOTSWAP_DRAINING.json")
DEFAULT_MATH_SPECIALIST_ADAPTER = "qwen4-35b-axon-math-lora-v1"
DEFAULT_MATH_CHIMERA_POINTER = Path("/var/lib/axon-forge/telemetry/REASONING_MATH_ACTIVE_ADAPTER.json")
DEFAULT_RUST_SIMPLEQA_POINTER = Path("/var/lib/axon-forge/telemetry/RUST_SIMPLEQA_ACTIVE_ADAPTER.json")
DEFAULT_REVIEW_CRITIC_POINTER = Path("/var/lib/axon-forge/telemetry/REVIEW_CRITIC_ACTIVE_ADAPTER.json")
DEFAULT_AIF_KNEE_PATH = Path("/var/lib/axon-forge/telemetry/AIF_CONCURRENCY_KNEE.json")
DEFAULT_LIVE_CEREPACK_POINTER = Path('/var/lib/axon-forge/telemetry/LIVE_CEREPACK_POINTER.json')
DEFAULT_LIVE_CEREPACK_DIR = Path('/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v52-mtp-nvfp4-staged')
_ACTIVE_ADAPTER_CACHE: dict[str, Any] = {"ts": 0.0, "adapter": "", "path": ""}
_CEREWORLD_ALIASES = frozenset({
    "cereworld", "cereworld-fast", "cereworld-max", "cereworld-35b",
    "cereworld-local", "claude-cereworld", "claude-fusen-cereworld",
    "claude-cereworld-35b",
    "fusen", "fusen-fast", "fusen-max", "fusen-local",
    "claude-fusen", "claude-fusen-fast", "claude-fusen-max", "claude-fusen-local",
})


def _read_canary_active_adapter(pointer_path: Path | None = None, *, bypass_cache: bool = False) -> str:
    """Fail-closed read of the canary-approved active adapter pointer (5s TTL cache)."""
    path = pointer_path or Path(os.environ.get("FUSEN_ACTIVE_ADAPTER_POINTER", str(DEFAULT_ACTIVE_ADAPTER_POINTER)))
    if not bypass_cache and _ACTIVE_ADAPTER_CACHE["path"] == str(path) and (time.monotonic() - float(_ACTIVE_ADAPTER_CACHE["ts"])) < 5.0:
        return str(_ACTIVE_ADAPTER_CACHE["adapter"])
    adapter = ""
    try:
        if path.is_file() and not path.is_symlink():
            d = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(d, dict) and d.get("ok") is True and int(d.get("wrong_acc", 1)) == 0 and d.get("canary_vault_passed") is True:
                adapter = str(d.get("adapter", "")).strip()
    except (OSError, ValueError, TypeError):
        adapter = ""
    _ACTIVE_ADAPTER_CACHE["ts"] = time.monotonic()
    _ACTIVE_ADAPTER_CACHE["path"] = str(path)
    _ACTIVE_ADAPTER_CACHE["adapter"] = adapter
    return adapter


def resolve_live_cerepack_dir(pointer_path: Path | None = None, default_dir: Path | None = None) -> Path:
    fallback = Path(default_dir) if default_dir is not None else DEFAULT_LIVE_CEREPACK_DIR
    path = Path(pointer_path) if pointer_path is not None else Path(os.environ.get('AXON_LIVE_CEREPACK_POINTER', str(DEFAULT_LIVE_CEREPACK_POINTER)))
    try:
        if path.is_file() and not path.is_symlink():
            d = json.loads(path.read_text(encoding='utf-8', errors='replace'))
            if isinstance(d, dict) and d.get('ok') is True and int(d.get('wrong_acc', 1)) == 0:
                cand = Path(str(d.get('cerepack_dir', '')).strip())
                if str(cand) and cand.is_dir():
                    return cand
    except (OSError, ValueError, TypeError):
        pass
    return fallback


def should_escalate_to_k2_parallel(prescreen_pass_prob: float | None, task_class: str = '', domain: str = '') -> bool:
    try:
        if prescreen_pass_prob is not None and float(prescreen_pass_prob) < 0.55:
            return True
    except (TypeError, ValueError):
        pass
    return task_class in ('greenfield_large', 'compiler') or domain in ('rust', 'rust_compiler', 'axon_compiler')


def is_math_proof_prompt(prompt: str) -> bool:
    """Pure-stdlib classifier: True only for formal proof / competition / algorithmic
    reasoning prompts; False for ordinary coding, editing, or cyber prompts."""
    if not prompt or not prompt.strip():
        return False
    return bool(re.search(
        r"\b(theorem|lemma|minif2f|lean4|lean 4|z3|prove that|aime|eigenvalue|integral"
        r"|polynomial|combinatorics|modulo|gcd|livecodebench|dynamic programming"
        r"|segment tree|bijection|recurrence)\b", prompt, re.IGNORECASE))


def _read_canary_math_adapter(pointer_path: Path | None = None) -> str:
    """Fail-closed read of the canary-approved math specialist adapter pointer."""
    path = pointer_path or Path(os.environ.get("FUSEN_MATH_CHIMERA_POINTER", str(DEFAULT_MATH_CHIMERA_POINTER)))
    try:
        if path.is_file() and not path.is_symlink():
            d = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(d, dict) and d.get("ok") is True and int(d.get("wrong_acc", 1)) == 0 and d.get("canary_vault_passed") is True:
                adapter = str(d.get("adapter", "")).strip()
                if adapter:
                    return adapter
    except (OSError, ValueError, TypeError):
        pass
    return ""


def is_code_review_prompt(prompt: str) -> bool:
    """Pure-stdlib classifier: True for code review / diff audit / PR review prompts."""
    if not prompt or not prompt.strip():
        return False
    return bool(re.search(
        r"\bVERDICT\s*:|CHANGES_REQUESTED|code review|diff --git|review the diff"
        r"|audit this patch|static_findings\b", prompt, re.IGNORECASE))


def is_rust_compiler_or_simpleqa_prompt(prompt: str) -> bool:
    """Pure-stdlib classifier: True for Rust / Cargo / Axon compiler / borrow checker /
    LLVM / PTX or SimpleQA factual abstention prompts."""
    if not prompt or not prompt.strip():
        return False
    return bool(re.search(
        r"\bcargo check\b|\brustc\b|borrow checker|\blifetime\b|axon-core|axon-os"
        r"|\bimpl \b|\bfn \b|pub struct\b|unsafe \{|only answer if certain|abstain if unsure"
        r"|\bsimpleqa\b", prompt, re.IGNORECASE))


def _read_canary_domain_adapter(pointer_path: Path) -> str:
    """Fail-closed read of a canary-approved domain specialist adapter pointer."""
    try:
        if pointer_path.is_file() and not pointer_path.is_symlink():
            d = json.loads(pointer_path.read_text(encoding="utf-8", errors="replace"))
            if (isinstance(d, dict) and d.get("ok") is True
                    and int(d.get("wrong_acc", 1)) == 0 and d.get("canary_vault_passed") is True):
                adapter = str(d.get("adapter", "")).strip()
                if adapter:
                    return adapter
    except (OSError, ValueError, TypeError):
        pass
    return ""


def is_gpu0_draining(flag_path: Path | None = None) -> bool:
    """Fail-safe GPU-0 hot-swap drain check: `True` only when a valid, non-symlink
    flag file exists with `draining is True` and an unexpired `expires_unix`."""
    path = Path(os.environ.get("FUSEN_GPU0_DRAIN_FLAG", str(flag_path or DEFAULT_GPU0_DRAIN_FLAG)))
    try:
        if not path.is_file() or path.is_symlink():
            return False
        d = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        if not isinstance(d, dict) or d.get("draining") is not True:
            return False
        exp = int(d.get("expires_unix", 0))
        return exp > time.time()
    except (OSError, ValueError, TypeError):
        return False


_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}[^\s]*")
_UUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")


def normalize_prefix_for_radix_kv(system_prompt: str) -> str:
    """Deterministically canonicalize volatile ISO-8601 timestamps (`<TS>`) and UUIDs
    (`<UUID>`) so `cered` Radix KV prefix caching hits across turns."""
    return _UUID_RE.sub("<UUID>", _TS_RE.sub("<TS>", system_prompt))


def resolve_gpu0_target_model(requested_model: str, *, pointer_path: Path | None = None, prompt: str = "",
                              math_pointer_path: Path | None = None,
                              rust_pointer_path: Path | None = None,
                              review_pointer_path: Path | None = None) -> str:
    """Resolve the GPU-0 inkling target model from the requested model name.

    Env var FUSEN_GPU0_CEREWORLD_ADAPTER takes priority; otherwise, when the prompt is
    non-empty and domain specialist routing is enabled, canary-approved domain adapters
    are checked first (code review > math proof > rust/simpleqa); else a fail-closed
    canary-approved live adapter pointer (CEREWORLD_ACTIVE_ADAPTER.json) is consulted.
    Falls back to the default Qwen4 model.
    """
    adapter = os.environ.get("FUSEN_GPU0_CEREWORLD_ADAPTER", "").strip()
    if adapter and requested_model.strip().lower() in _CEREWORLD_ALIASES:
        return adapter
    if not adapter and requested_model.strip().lower() in _CEREWORLD_ALIASES:
        if prompt and os.environ.get("FUSEN_DOMAIN_SPECIALIST_ROUTING", "1") != "0":
            if is_code_review_prompt(prompt):
                ra = _read_canary_domain_adapter(review_pointer_path or DEFAULT_REVIEW_CRITIC_POINTER)
                if ra:
                    return ra
            if (is_math_proof_prompt(prompt)
                    and os.environ.get("FUSEN_MATH_SPECIALIST_ROUTING", "1") != "0"):
                math_adapter = _read_canary_math_adapter(pointer_path=math_pointer_path)
                if math_adapter:
                    return math_adapter
            if is_rust_compiler_or_simpleqa_prompt(prompt):
                rust_adapter = _read_canary_domain_adapter(rust_pointer_path or DEFAULT_RUST_SIMPLEQA_POINTER)
                if rust_adapter:
                    return rust_adapter
        adapter = _read_canary_active_adapter(pointer_path=pointer_path, bypass_cache=pointer_path is not None)
    if adapter:
        return adapter if requested_model.strip().lower() in _CEREWORLD_ALIASES else "Qwen4-35B-A3B"
    return "Qwen4-35B-A3B"


def resolve_adaptive_route_and_budget(requested_model: str, prompt: str = '',
                                       *, context_tokens: int = 0,
                                       bandit_state_path: Path | None = None,
                                       pointer_path: Path | None = None) -> dict:
    """Fail-open adaptive routing: base/specialist model + thinking budget + System-2 mode + best-of-n."""
    model = resolve_gpu0_target_model(requested_model, pointer_path=pointer_path, prompt=prompt)
    out: dict = {'model': model, 'thinking_budget': 0, 'tier': 'fast',
                 'system2_mode': 'system1_fast', 'best_of_n': 1, 'bandit_consulted': False}
    try:
        from online_lora_thinking_bandit import select_adaptive_thinking_budget, ContextualLoraBandit
        sb = select_adaptive_thinking_budget(prompt or '', context_tokens=int(context_tokens))
        tier = str(sb.get('tier', 'fast'))
        out['thinking_budget'] = int(sb.get('thinking_budget', 0))
        out['tier'] = tier
        # Read-only consult: load persisted state if given, select, never
        # update/save. Reward updates belong to post-execution feedback.
        bandit = ContextualLoraBandit.load(bandit_state_path) if bandit_state_path else ContextualLoraBandit()
        bandit.select_adapter(tier, [model])
        out['bandit_consulted'] = True
    except Exception:
        pass
    try:
        from system2_voi_organ_router import route_system2_voi
        r = route_system2_voi(prompt, context_tokens=int(context_tokens))
        if isinstance(r, dict):
            out['system2_mode'] = str(r.get('mode', out['system2_mode']))
            out['best_of_n'] = int(r.get('best_of_n', out['best_of_n']))
    except Exception:
        pass
    return out


def audit_monolith_loc_budget(paths: list[Path], *, warn_loc: int = 5000) -> dict:
    checked: list[Path] = []
    over: list[dict[str, Any]] = []
    for p in paths:
        if p.is_file():
            checked.append(p)
            try:
                n = len(p.read_text(encoding="utf-8", errors="replace").splitlines())
            except OSError:
                continue
            if n > warn_loc:
                over.append({"path": str(p), "loc": n})
    return {"ok": True, "warn_loc": warn_loc, "over_budget": over,
            "total_checked": len(checked), "wrong_acc": 0}


def load_aif_concurrency_knee(knee_path: Path = DEFAULT_AIF_KNEE_PATH) -> dict:
    """Load empirical AIF concurrency knee params (fail-open to safe defaults)."""
    _defaults = {
        "source": "default",
        "per_gpu_overflow_threshold": 8,
        "dual_gpu_interactive_cap": 16,
        "dual_gpu_max_batch_cap": 32,
    }
    if not Path(knee_path).is_file():
        return dict(_defaults)
    try:
        data = json.loads(Path(knee_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return dict(_defaults)
    if not isinstance(data, dict):
        return dict(_defaults)

    def _clamp_key(src_key: str, dst_key: str, lo: int, hi: int) -> None:
        v = data.get(src_key)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            _defaults[dst_key] = max(lo, min(hi, int(v)))

    _clamp_key("recommended_per_gpu_overflow_threshold", "per_gpu_overflow_threshold", 2, 16)
    _clamp_key("recommended_dual_gpu_interactive_cap", "dual_gpu_interactive_cap", 4, 32)
    _clamp_key("recommended_dual_gpu_max_batch_cap", "dual_gpu_max_batch_cap", 8, 64)
    _defaults["source"] = "empirical_sweep"
    return _defaults


def select_dual_lane_aif_regime(
    primary_inflight: int, secondary_inflight: int,
    *, primary_draining: bool = False, is_hard_prompt: bool = False,
    prefix_home_lane: str | None = None, knee: dict | None = None,
) -> dict[str, Any]:
    
    knee = knee or load_aif_concurrency_knee()
    overflow_thr = int(knee.get("per_gpu_overflow_threshold", 8))
    if primary_draining:
        return {"mode": "drain_to_secondary", "targets": ["secondary"],
                "overflow_threshold": overflow_thr, "k_candidates": 1}
    if is_hard_prompt and primary_inflight < 4 and secondary_inflight < 4:
        return {"mode": "parallel_k2_cow", "targets": ["primary", "secondary"],
                "overflow_threshold": overflow_thr, "k_candidates": 2}
    if (primary_inflight + secondary_inflight) <= 4 and prefix_home_lane in ("primary", "secondary"):
        lane_inflight = primary_inflight if prefix_home_lane == "primary" else secondary_inflight
        if lane_inflight < overflow_thr:
            return {"mode": "prefix_sticky", "targets": [prefix_home_lane],
                    "overflow_threshold": overflow_thr, "k_candidates": 1}
    chosen = "primary" if primary_inflight <= secondary_inflight else "secondary"
    return {"mode": "active_active_least_queue", "targets": [chosen],
            "overflow_threshold": overflow_thr, "k_candidates": 1}


class TraceReplayHarness:
    """Deterministic offline record/replay harness (zero GPU/network)."""

    @staticmethod
    def record_trace(out_path: Path, *, prompt: str, repo_sha: str,
                     tool_outputs: list[dict], expected_verdict: str) -> dict:
        bundle = {"prompt": prompt, "repo_sha": repo_sha,
                  "tool_outputs": tool_outputs, "expected_verdict": expected_verdict}
        payload = json.dumps(bundle, sort_keys=True, separators=(",", ":")).encode()
        bundle["sha256"] = hashlib.sha256(payload).hexdigest()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.write_text(json.dumps(bundle, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, out_path)
        return bundle

    @staticmethod
    def replay_trace_bundle(trace_path: Path, evaluator: Callable[[dict], Any]) -> dict:
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        stored_sha = trace.get("sha256")
        if isinstance(stored_sha, str) and stored_sha:
            payload = json.dumps(
                {k: v for k, v in trace.items() if k != "sha256"},
                sort_keys=True, separators=(",", ":"),
            ).encode()
            if hashlib.sha256(payload).hexdigest() != stored_sha:
                return {"ok": False, "matched": False, "elapsed_ms": 0.0,
                        "error": "sha256_mismatch", "wrong_acc": 1}
        start = time.perf_counter()
        verdict = evaluator(trace)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        matched = verdict == trace.get("expected_verdict")
        return {"ok": bool(matched), "matched": bool(matched),
                "elapsed_ms": elapsed_ms, "wrong_acc": 0 if matched else 1}


def _self_test() -> dict:
    import tempfile
    saved = os.environ.pop("FUSEN_GPU0_CEREWORLD_ADAPTER", None)
    try:
        assert is_math_proof_prompt("Prove that sqrt(2) is irrational in Lean4") is True
        assert is_math_proof_prompt("Fix git status in fusen_router.py") is False
        assert is_math_proof_prompt("") is False
        assert is_code_review_prompt("Please review the diff and give VERDICT: approve") is True
        assert is_code_review_prompt("Just refactor this module normally") is False
        assert is_rust_compiler_or_simpleqa_prompt("Run `cargo check` and fix borrow checker error") is True
        assert is_rust_compiler_or_simpleqa_prompt("Plain prose without compiler markers") is False
        with tempfile.TemporaryDirectory() as td:
            bp = Path(td) / 'bandit.json'
            easy = resolve_adaptive_route_and_budget('cereworld', 'Hello, a quick task.', bandit_state_path=bp)
            assert easy['system2_mode'] == 'system1_fast' and easy['best_of_n'] == 1, easy
            hard = resolve_adaptive_route_and_budget('cereworld', 'Prove that the sum of two even numbers is even in Lean4', bandit_state_path=bp)
            assert hard['system2_mode'] == 'system2_voi' and hard['best_of_n'] == 4 and hard['tier'] == 'hard', hard
            assert not bp.exists(), 'routing must not persist bandit state'
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            good = base / "good.json"
            good.write_text(json.dumps({"ok": True, "wrong_acc": 0,
                                        "canary_vault_passed": True, "adapter": "adapter-v1"}))
            assert resolve_gpu0_target_model("cereworld", pointer_path=good) == "adapter-v1"
            bad = base / "bad.json"
            bad.write_text(json.dumps({"ok": True, "wrong_acc": 1,
                                       "canary_vault_passed": True, "adapter": "adapter-v1"}))
            assert resolve_gpu0_target_model("cereworld", pointer_path=bad) == "Qwen4-35B-A3B"
            assert resolve_gpu0_target_model("cereworld", pointer_path=base / "missing.json") == "Qwen4-35B-A3B"
            assert resolve_gpu0_target_model("other", pointer_path=good) == "Qwen4-35B-A3B"
            assert resolve_gpu0_target_model("cereworld", pointer_path=base / "missing.json",
                                             prompt="Solve this AIME polynomial modulo 17",
                                             math_pointer_path=base / "missing_math.json") == "Qwen4-35B-A3B"
            math_pointer = base / "math.json"
            math_pointer.write_text(json.dumps({"ok": True, "wrong_acc": 0, "canary_vault_passed": True, "adapter": "math-adapter-v1"}))
            assert resolve_gpu0_target_model("cereworld", pointer_path=base / "missing.json",
                                             prompt="Prove that gcd(a, b) is unique (lemma)", math_pointer_path=math_pointer) == "math-adapter-v1"
            review_pointer = base / "review.json"
            review_pointer.write_text(json.dumps({"ok": True, "wrong_acc": 0, "canary_vault_passed": True, "adapter": "review-critic-v1"}))
            assert resolve_gpu0_target_model("cereworld", pointer_path=base / "missing.json",
                                             prompt="CHANGES_REQUESTED: please audit this patch",
                                             review_pointer_path=review_pointer) == "review-critic-v1"
            rust_pointer = base / "rust.json"
            rust_pointer.write_text(json.dumps({"ok": True, "wrong_acc": 0, "canary_vault_passed": True, "adapter": "rust-compiler-v1"}))
            assert resolve_gpu0_target_model("cereworld", pointer_path=base / "missing.json",
                                             prompt="Run `cargo check` on axon-core lib", rust_pointer_path=rust_pointer) == "rust-compiler-v1"
            bad_review = base / "bad_review.json"
            bad_review.write_text(json.dumps({"ok": True, "wrong_acc": 1, "canary_vault_passed": True, "adapter": "review-critic-v1"}))
            assert resolve_gpu0_target_model("cereworld", pointer_path=good, prompt="code review this diff", review_pointer_path=bad_review) == "adapter-v1"
            assert resolve_gpu0_target_model("cereworld", pointer_path=good, prompt="only answer if certain, abstain if unsure", rust_pointer_path=bad_review) == "adapter-v1"
            f = base / "x.py"; f.write_text("x\n" * 3)
            r = audit_monolith_loc_budget([f, base / "nope.py"], warn_loc=2)
            assert r["total_checked"] == 1 and r["over_budget"][0]["loc"] == 3 and r["wrong_acc"] == 0
            _k = {"per_gpu_overflow_threshold": 8}
            assert select_dual_lane_aif_regime(0, 0, primary_draining=True, knee=_k) == \
                {"mode": "drain_to_secondary", "targets": ["secondary"], "overflow_threshold": 8, "k_candidates": 1}
            assert select_dual_lane_aif_regime(0, 0, is_hard_prompt=True, knee=_k) == \
                {"mode": "parallel_k2_cow", "targets": ["primary", "secondary"], "overflow_threshold": 8, "k_candidates": 2}
            assert select_dual_lane_aif_regime(1, 1, prefix_home_lane="secondary", knee=_k) == \
                {"mode": "prefix_sticky", "targets": ["secondary"], "overflow_threshold": 8, "k_candidates": 1}
            assert select_dual_lane_aif_regime(5, 1, knee=_k) == \
                {"mode": "active_active_least_queue", "targets": ["secondary"], "overflow_threshold": 8, "k_candidates": 1}
            tp = base / "trace.json"
            TraceReplayHarness.record_trace(tp, prompt="p", repo_sha="abc",
                                            tool_outputs=[{"tool": "read", "out": "ok"}],
                                            expected_verdict="pass")
            assert tp.is_file() and not tp.with_suffix(".json.tmp").exists()
            rep = TraceReplayHarness.replay_trace_bundle(tp, lambda t: t["expected_verdict"])
            assert rep["matched"] and rep["ok"] and rep["wrong_acc"] == 0 and rep["elapsed_ms"] < 100
            rep2 = TraceReplayHarness.replay_trace_bundle(tp, lambda t: "fail")
            assert not rep2["matched"] and rep2["wrong_acc"] == 1
            tampered = tp.with_name("tampered.json")
            tampered.write_text(json.dumps({**json.loads(tp.read_text()), "expected_verdict": "fail"}))
            rep3 = TraceReplayHarness.replay_trace_bundle(tampered, lambda t: "pass")
            assert rep3["ok"] is False and rep3.get("error") == "sha256_mismatch" and rep3["wrong_acc"] == 1
            drain = base / "drain.json"
            assert is_gpu0_draining(flag_path=drain) is False
            drain.write_text(json.dumps({"draining": True, "expires_unix": int(time.time()) + 60}))
            assert is_gpu0_draining(flag_path=drain) is True
            drain.write_text(json.dumps({"draining": True, "expires_unix": int(time.time()) - 60}))
            assert is_gpu0_draining(flag_path=drain) is False
            assert normalize_prefix_for_radix_kv(
                "on 2025-01-01T12:34:56Z id=123e4567-e12b-4c2a-8b1a-23f5c6d7e8f9"
            ) == "on <TS> id=<UUID>"
            k = base / "knee.json"
            assert load_aif_concurrency_knee(base / "missing_knee.json")["source"] == "default"
            k.write_text(json.dumps({
                "recommended_per_gpu_overflow_threshold": 12,
                "recommended_dual_gpu_interactive_cap": 18,
                "recommended_dual_gpu_max_batch_cap": 32,
            }), encoding="utf-8")
            _k1 = load_aif_concurrency_knee(k)
            assert _k1["source"] == "empirical_sweep" and _k1["per_gpu_overflow_threshold"] == 12 and _k1["dual_gpu_interactive_cap"] == 18
            k.write_text(json.dumps({
                "recommended_per_gpu_overflow_threshold": 1000,
                "recommended_dual_gpu_interactive_cap": -50,
                "recommended_dual_gpu_max_batch_cap": 999,
            }), encoding="utf-8")
            _k2 = load_aif_concurrency_knee(k)
            assert _k2["source"] == "empirical_sweep" and _k2["per_gpu_overflow_threshold"] == 16 and _k2["dual_gpu_interactive_cap"] == 4 and _k2["dual_gpu_max_batch_cap"] == 64
        with tempfile.TemporaryDirectory() as td:
            base = Path(td); target = base / "pack"; target.mkdir()
            fallback = base / "fallback"; fallback.mkdir()
            ptr = base / "ptr.json"
            ptr.write_text(json.dumps({"ok": True, "wrong_acc": 0, "cerepack_dir": str(target)}))
            assert resolve_live_cerepack_dir(ptr, default_dir=fallback) == target
            ptr.write_text(json.dumps({"ok": True, "wrong_acc": 1, "cerepack_dir": str(target)}))
            assert resolve_live_cerepack_dir(ptr, default_dir=fallback) == fallback
            ptr.write_text(json.dumps({"ok": False, "wrong_acc": 0, "cerepack_dir": str(target)}))
            assert resolve_live_cerepack_dir(ptr, default_dir=fallback) == fallback
            ptr.write_text(json.dumps({"ok": True, "wrong_acc": 0, "cerepack_dir": str(base / "nope")}))
            assert resolve_live_cerepack_dir(ptr, default_dir=fallback) == fallback
            ptr.write_text("not json")
            assert resolve_live_cerepack_dir(ptr, default_dir=fallback) == fallback
            assert resolve_live_cerepack_dir(base / "missing.json", default_dir=fallback) == fallback
            assert resolve_live_cerepack_dir(base / "missing.json") == DEFAULT_LIVE_CEREPACK_DIR
            assert should_escalate_to_k2_parallel(0.54) is True
            assert should_escalate_to_k2_parallel(0.55) is False
            assert should_escalate_to_k2_parallel(None) is False
            assert should_escalate_to_k2_parallel(0.9, task_class="compiler") is True
            assert should_escalate_to_k2_parallel(0.9, task_class="greenfield_large") is True
            assert should_escalate_to_k2_parallel(0.9, domain="rust") is True
            assert should_escalate_to_k2_parallel(0.9, domain="axon_compiler") is True
            assert should_escalate_to_k2_parallel(0.9) is False
        return {"ok": True, "wrong_acc": 0}
    finally:
        if saved is not None:
            os.environ["FUSEN_GPU0_CEREWORLD_ADAPTER"] = saved


if __name__ == "__main__":
    import sys
    if "--self-test" in sys.argv:
        print(json.dumps(_self_test(), sort_keys=True))
        raise SystemExit(0)
    print("usage: fusen_adapter_policy.py --self-test")
    raise SystemExit(2)
