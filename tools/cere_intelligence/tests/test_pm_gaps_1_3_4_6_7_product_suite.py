#!/usr/bin/env python3
"""Real-execution product suite for PM Gaps #1, #3, #4, #6 and #7.

Real grading (python3 -I / rustc), real unified-diff application, real fcntl.flock
contention, real rustc hot-tool pinning. Everything lives in ``tmp_path``; the prod
endpoint :18307 is never contacted; /var/lib/axon-forge is only ever read.
"""
import dataclasses
import difflib
import hashlib
import html
import json
import os
import re
import stat
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from tools.cere_intelligence import cere_repo_50_benchmark as repo
from tools.cere_intelligence import gpu0_lease_and_fast_cycle as gpu
from tools.cere_intelligence import north_star_rsi_cockpit as cockpit_mod
from tools.cere_intelligence import pm_weight_internalization_engine as wie
from tools.cere_intelligence import surgical_diff_repair_and_wasm as sdr

ET = ZoneInfo("America/New_York")
ET_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} (EST|EDT)$")
PROD_ENDPOINTS = ["http://127.0.0.1:18307", "localhost:18307/v1", "[::1]:18307",
                  "0.0.0.0:18307", "http://[::1]:18307/v1"]


def assert_et(ts):
    assert isinstance(ts, str) and ET_RE.match(ts), ts
    assert "UTC" not in ts and "+00:00" not in ts and not ts.endswith("Z")


def at_et(h, m=0):
    return datetime(2025, 1, 15, h, m, tzinfo=ET)


# =============================================================== PM #1
def receipt(turn1, multi=71, total=100):
    return {"arms": {
        "arm0_base_inkling": {"pass_count": 61, "total": total, "editswap_audit": {"turn1_pass_count": turn1}},
        "arm6_arm5_plus_synthesized_tools": {"pass_count": multi, "total": total, "editswap_audit": None}}}


def test_internalization_ratio_math_and_boundaries():
    m = wie.compute_internalization_ratio(61, 71, 100)
    assert m.internalization_ratio == pytest.approx(0.859155, abs=1e-6)
    assert (m.turn1_pass_rate, m.multiturn_pass_rate, m.scaffold_gap) == (0.61, 0.71, 0.1)
    assert m.needs_distillation is False
    assert_et(m.computed_at_et)
    zero = wie.compute_internalization_ratio(0, 0, 0)
    assert zero.internalization_ratio == 1.0 and zero.needs_distillation is False
    assert wie.compute_internalization_ratio(0, 0, 10).internalization_ratio == 1.0
    assert wie.compute_internalization_ratio(17, 20, 20).needs_distillation is False  # exactly 0.85
    assert wie.compute_internalization_ratio(16, 20, 20).needs_distillation is True
    for bad in [(-1, 5, 10), (5, -1, 10), (5, 5, -1), (3, 0, 10), (11, 5, 10), (5, 11, 10),
                (1.5, 5, 10), (True, 5, 10), ("5", 5, 10)]:
        with pytest.raises(ValueError):
            wie.compute_internalization_ratio(*bad)


def test_internalization_from_real_schema_ablation_receipt():
    ok = wie.compute_internalization_from_ablation_receipt(receipt(61))
    assert ok.internalization_ratio == pytest.approx(0.859155, abs=1e-6)
    assert (ok.turn1_passes, ok.multiturn_passes, ok.total_tasks) == (61, 71, 100)
    assert ok.needs_distillation is False
    low = wie.compute_internalization_from_ablation_receipt(receipt(50))
    assert low.internalization_ratio == pytest.approx(0.704225, abs=1e-6)
    assert low.needs_distillation is True
    for broken in ({}, {"arms": []}, {"arms": {"arm0_base_inkling": {"pass_count": 1}}}):
        with pytest.raises(ValueError):
            wie.compute_internalization_from_ablation_receipt(broken)


def test_distillation_trigger_filters_unverified_and_turn1():
    low = wie.compute_internalization_from_ablation_receipt(receipt(50))
    good = [{"task_id": "a", "turn": 2, "verified": True, "passed": True},
            {"task_id": "b", "turn": 3, "verified": True, "passed": True}]
    junk = [{"task_id": "c", "turn": 1, "verified": True, "passed": True},
            {"task_id": "d", "turn": 2, "verified": False, "passed": True},
            {"task_id": "e", "turn": 2, "verified": True, "passed": False},
            {"task_id": "f", "turn": True, "verified": True, "passed": True},
            {"task_id": "g", "verified": True, "passed": True}]
    dec = wie.evaluate_distillation_trigger(low, good + junk, "adp-x", "/tmp/ds.jsonl")
    assert dec.triggered and dec.ready_to_train
    assert [t["task_id"] for t in dec.verified_trajectories] == ["a", "b"]
    assert dec.rejected_trajectory_count == len(junk)
    assert dec.lora_config.rank == 32 and len(dec.decision_sha256) == 64
    assert_et(dec.decided_at_et)
    only_junk = wie.evaluate_distillation_trigger(low, junk, "adp-x", "/tmp/ds.jsonl")
    assert only_junk.triggered and not only_junk.ready_to_train and only_junk.verified_trajectories == ()
    high = wie.compute_internalization_from_ablation_receipt(receipt(61))
    calm = wie.evaluate_distillation_trigger(high, good, "adp-x", "/tmp/ds.jsonl")
    assert not calm.triggered and not calm.ready_to_train and calm.lora_config is None


def test_lora_config_r32_qkvo_mlp_and_deterministic_hash():
    a = wie.generate_lora_distillation_config("adp", "/tmp/d.jsonl")
    b = wie.generate_lora_distillation_config("adp", "/tmp/d.jsonl")
    assert a.rank == 32 and a.alpha == 64
    assert set(a.target_modules) == {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    assert a.config_sha256 == b.config_sha256 and len(a.config_sha256) == 64
    body = {k: v for k, v in dataclasses.asdict(a).items() if k not in ("config_sha256", "created_at_et")}
    blob = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    assert a.config_sha256 == hashlib.sha256(blob.encode()).hexdigest()
    assert wie.generate_lora_distillation_config("adp", "/tmp/d.jsonl", rank=64).config_sha256 != a.config_sha256
    assert_et(a.created_at_et)
    with pytest.raises(ValueError):
        wie.generate_lora_distillation_config("adp", "/tmp/d.jsonl", target_modules=("q_proj", "k_proj", "v_proj", "o_proj"))
    for bad_rank in (0, 3, True, "32", 32.0):
        with pytest.raises(ValueError):
            wie.generate_lora_distillation_config("adp", "/tmp/d.jsonl", rank=bad_rank)
    with pytest.raises(ValueError):
        wie.generate_lora_distillation_config("", "/tmp/d.jsonl")


class Dev:
    def __init__(self):
        self.posts = []

    def post(self, url, payload):
        self.posts.append(url)
        return {"stack": []}

    def get(self, url):
        return {"stack": []}


def ab_eval(control, cand):
    return lambda task, active: {"passed": task["id"] in (cand if active else control),
                                 "latency_ms": 12.0 if active else 10.0}


TASKS10 = [{"id": i} for i in range(10)]


def test_editswap_shadow_ab_promote_reject_hold_on_dev_only():
    dev = Dev()
    ctl = wie.EditSwapShadowABController(http_post=dev.post, http_get=dev.get)
    res = ctl.run_shadow_ab(TASKS10, "adapter-x", "/tmp/a.safetensors", ab_eval(set(range(5)), set(range(8))))
    assert res.verdict == wie.VERDICT_PROMOTE == "PROMOTE_TO_DEV_DEFAULT"
    assert (res.n10_regressions, res.n01_improvements) == (0, 3)
    assert res.internalization_uplift == pytest.approx(0.3)
    assert (res.control_mean_latency_ms, res.candidate_mean_latency_ms) == (10.0, 12.0)
    assert res.editswap_reset_clean and res.adapter_name == "adapter-x"
    assert_et(res.completed_at_et)
    assert dev.posts[0].endswith("/v1/cere/edits/reset") and "/adapter-x/on" in dev.posts[1]
    assert dev.posts[-1].endswith("/v1/cere/edits/reset")
    assert all(":18309" in u and ":18307" not in u for u in dev.posts)
    rej = ctl.run_shadow_ab(TASKS10, "adapter-x", "/tmp/a", ab_eval(set(range(5)), {1, 2, 3, 4}))
    assert rej.verdict == "REJECT_REGRESSION" and rej.n10_regressions == 1
    hold = ctl.run_shadow_ab(TASKS10, "adapter-x", "/tmp/a", ab_eval(set(range(5)), {1, 2, 3, 4, 5}))
    assert hold.verdict == wie.VERDICT_HOLD and hold.internalization_uplift == 0
    with pytest.raises(ValueError):
        ctl.run_shadow_ab([], "adapter-x", "/tmp/a", ab_eval(set(), set()))
    with pytest.raises(ValueError):
        ctl.hot_mount_adapter("adapter-x", "/tmp/a", scale=0)


@pytest.mark.parametrize("fail_when_active", [True, False])
def test_editswap_reset_in_finally_even_when_eval_raises(fail_when_active):
    dev = Dev()
    ctl = wie.EditSwapShadowABController(http_post=dev.post, http_get=dev.get)

    def boom(task, active):
        if active or not fail_when_active:
            raise RuntimeError("eval exploded")
        return {"passed": True, "latency_ms": 1.0}

    with pytest.raises(RuntimeError, match="eval exploded"):
        ctl.run_shadow_ab(TASKS10, "adapter-x", "/tmp/a", boom)
    resets = [u for u in dev.posts if u.endswith("/v1/cere/edits/reset")]
    assert len(resets) >= 2 and dev.posts[-1].endswith("/v1/cere/edits/reset")


@pytest.mark.parametrize("endpoint", PROD_ENDPOINTS)
def test_prod_18307_hard_blocked_everywhere(endpoint):
    for guard, exc in ((wie.assert_dev_endpoint_only, wie.ProdEndpointBlockedError),
                       (gpu.assert_dev_endpoint_only, gpu.ProdEndpointBlockedError),
                       (repo.assert_dev_endpoint_only, repo.ProdEndpointBlockedError)):
        with pytest.raises(exc):
            guard(endpoint)
    with pytest.raises(wie.ProdEndpointBlockedError):
        wie.EditSwapShadowABController(dev_base_url=endpoint)
    with pytest.raises(repo.ProdEndpointBlockedError):
        repo.replay_anonymized_shadow_traffic([{"a": 1}], dev_endpoint=endpoint)
    with pytest.raises(gpu.ProdEndpointBlockedError):
        gpu.probe_dev_and_micode_health(dev_endpoint=endpoint)


def test_prod_port_int_blocked_and_dev_allowed():
    with pytest.raises(wie.ProdEndpointBlockedError):
        wie.assert_dev_endpoint_only(18307)
    wie.assert_dev_endpoint_only(18309)
    wie.assert_dev_endpoint_only("http://127.0.0.1:18309")
    with pytest.raises(TypeError):
        wie.assert_dev_endpoint_only(True)
    with pytest.raises(cockpit_mod.ProdEndpointBlockedError):
        cockpit_mod.assert_non_prod_port(18307)


def test_pm1_timestamps_are_et_only():
    assert_et(wie.now_et_str())
    assert wie.ET_FORMAT == "%Y-%m-%d %H:%M:%S %Z"


# =============================================================== PM #3
@pytest.fixture(scope="module")
def tasks50():
    return repo.build_cere_repo_50()


def first_of_track(tasks, lang, track):
    return next(t for t in tasks if t.language == lang and t.track == track)


def test_repo50_shape_ids_and_seal(tasks50):
    assert len(tasks50) == 50
    assert [t.task_id for t in tasks50] == [f"CERE-REPO-{i:03d}" for i in range(1, 51)]
    assert not any(re.search(r"O\d", t.task_id) for t in tasks50)
    assert sum(t.language == "python" for t in tasks50) == 30
    assert sum(t.language == "rust" for t in tasks50) == 20
    assert len({t.prompt for t in tasks50}) == 50 and len({t.title for t in tasks50}) == 50
    assert all(len(t.files) >= 2 and t.reference_files for t in tasks50)
    seal = repo.compute_repo_50_seal(tasks50)
    assert re.fullmatch(r"[0-9a-f]{64}", seal)
    assert seal == repo.compute_repo_50_seal(repo.build_cere_repo_50())
    assert seal == repo.compute_repo_50_seal(list(reversed(tasks50)))
    tweaked = [dataclasses.replace(tasks50[0], title="tweaked")] + list(tasks50[1:])
    assert repo.compute_repo_50_seal(tweaked) != seal


def test_zero_overlap_vs_real_splits_and_synthetic_collisions(tasks50):
    audit = repo.check_zero_overlap_vs_splits(tasks50)
    assert audit.ok and audit.repo_task_count == 50
    assert audit.split_b_count > 0 and audit.split_c_count > 0
    assert not (audit.id_collisions or audit.prompt_collisions or audit.shingle_overlaps)
    assert audit.suite_seal_sha256 == repo.compute_repo_50_seal(tasks50)
    assert_et(audit.checked_at_et)
    words = tasks50[3].prompt.split()
    for other in (SimpleNamespace(task_id="CERE-REPO-007", prompt="entirely unrelated words"),
                  SimpleNamespace(task_id="ZZ-1", prompt=tasks50[0].prompt),
                  SimpleNamespace(task_id="ZZ-2", prompt=" ".join(words[:12]))):
        with pytest.raises(repo.RepoBenchmarkOverlapError):
            repo.check_zero_overlap_vs_splits(tasks50, split_b_tasks=[other], split_c_tasks=[])
        with pytest.raises(repo.RepoBenchmarkOverlapError):
            repo.check_zero_overlap_vs_splits(tasks50, split_b_tasks=[], split_c_tasks=[other])


@pytest.mark.parametrize("track", ["config_and_routing", "parser_and_ast", "crypto_and_integrity"])
def test_real_python_multifile_grading(tasks50, track):
    task = first_of_track(tasks50, "python", track)
    assert len(task.files) >= 2
    starter = repo.grade_repo_task(task)
    assert not starter.passed and not starter.skipped and starter.exit_code not in (0, None)
    ref = repo.grade_repo_task(task, task.reference_files)
    assert ref.passed and ref.exit_code == 0, ref.stderr
    bad_path = next(iter(task.reference_files))
    broken = repo.grade_repo_task(task, {bad_path: "raise RuntimeError('nope')\n"})
    assert not broken.passed
    assert_et(ref.graded_at_et)


@pytest.mark.parametrize("track", ["ledger_and_accounting", "crypto_and_integrity"])
def test_real_rustc_multifile_grading(tasks50, track):
    assert repo.find_rustc_binary() is not None
    task = first_of_track(tasks50, "rust", track)
    assert len(task.files) >= 2
    starter = repo.grade_repo_task(task)
    assert not starter.passed and not starter.skipped
    assert "compile failed" not in starter.stderr  # fails on behaviour, not on syntax
    ref = repo.grade_repo_task(task, task.reference_files)
    assert ref.passed and ref.exit_code == 0, ref.stderr


def test_path_traversal_rejected(tasks50):
    for bad in ("../escape.py", "/etc/passwd", "a/../../b.py", "C:\\evil.py", ""):
        with pytest.raises(ValueError):
            repo._validate_relative_path(bad)
        with pytest.raises(ValueError):
            dataclasses.replace(tasks50[0], files={**tasks50[0].files, bad: "x = 1\n"})
    with pytest.raises(ValueError):
        repo.grade_repo_task(tasks50[0], {"../escape.py": "x = 1\n"})
    with pytest.raises(ValueError):
        repo.grade_repo_task(tasks50[0], {"/etc/passwd": "x = 1\n"})
    assert repo._validate_relative_path("pkg/mod.py") == "pkg/mod.py"


RAW = {"email": "alice.smith@example.com", "ip": "192.168.10.25", "bearer": "eyJhbGciOiJIUzI1NiJ9.payload.sig123",
       "sk": "sk-ABCDEFGHIJKLMNOP1234567890", "aiza": "AIzaSyA1234567890abcdefghijKLMN",
       "ghp": "ghp_a1B2c3D4e5F6g7H8i9J0k1L2", "home": "/home/alice/projects", "user": "alice-123", "sess": "sess-9f8e"}


def make_prod_log(path):
    rec = {"user_id": RAW["user"], "session_id": RAW["sess"],
           "messages": [{"role": "user", "content": f"mail {RAW['email']} from {RAW['ip']} "
                         f"Authorization: Bearer {RAW['bearer']} cwd {RAW['home']}/x.py"},
                        {"role": "tool", "content": f"keys {RAW['sk']} {RAW['aiza']} {RAW['ghp']}"}]}
    path.write_text(json.dumps(rec) + "\n" + "{not json\n" + json.dumps({**rec, "user_id": "bob-7"}) + "\n")


def test_shadow_replay_scrubs_pii_is_read_only_and_dev_only(tmp_path):
    log = tmp_path / "prod.jsonl"
    make_prod_log(log)
    before = (log.read_bytes(), log.stat().st_mtime_ns)
    seen = []
    rep = repo.replay_anonymized_shadow_traffic(log, runner=lambda rec, ep: seen.append((rec, ep)) or {"ok": 1})
    assert (log.read_bytes(), log.stat().st_mtime_ns) == before  # source never modified
    assert rep.records_seen == 2 and rep.records_replayed == 2 and rep.skipped_malformed == 1
    assert rep.residual_pii_count == 0 and rep.runner_errors == 0
    assert rep.dev_endpoint.endswith(":18309") and len(rep.seal_sha256) == 64
    for key in ("email", "ipv4", "bearer_token", "home_path", "user_id", "session_id"):
        assert rep.redaction_counts[key] >= 1, key
    assert rep.redaction_counts["api_key"] >= 6
    dump = json.dumps(seen)
    for raw in RAW.values():
        assert raw not in dump
    assert all(ep.endswith(":18309") for _, ep in seen)
    assert seen[0][0]["user_id"].startswith("u_") and seen[0][0]["session_id"].startswith("s_")
    assert seen[0][0]["user_id"] != seen[1][0]["user_id"] and seen[0][0]["session_id"] == seen[1][0]["session_id"]
    assert repo.count_residual_pii(seen[0][0]) == 0
    assert repo.count_residual_pii({"x": RAW["email"]}) == 1
    assert_et(rep.created_at_et)
    with pytest.raises(repo.ProdEndpointBlockedError):
        repo.replay_anonymized_shadow_traffic(log, dev_endpoint="http://127.0.0.1:18307")
    assert log.read_bytes() == before[0]


# =============================================================== PM #4
PY_SRC = '''import os

CONST = 3


def helper_alpha_marker(values):
    total = 0
    for v in values:
        total += v * CONST
    return total


@functools_marker
def decorated_target(a, b):
    return a - b


async def async_target(x):
    return await x


def helper_omega_marker(path):
    return os.path.basename(path).upper()


def compute_total(items, tax):
    subtotal = sum(items)
    return subtotal - subtotal * tax
'''

RS_SRC = '''use std::fmt;

fn helper_before_marker() -> i32 { 7 }

/// Doc comment with a stray } brace
#[inline]
fn tricky(x: i32) -> i32 {
    let s = "}}} {";
    // } stray { in a comment
    let c = '}';
    let raw = r#"}"#;
    if x > 0 { x + 1 } else { 0 }
}

fn helper_after_marker() -> i32 { 42 }
'''


def test_extract_failing_function_python_and_rust():
    dec = sdr.extract_failing_function(PY_SRC, "decorated_target")
    assert dec.code.splitlines()[0] == "@functools_marker" and dec.code.endswith("return a - b")
    assert PY_SRC.split("\n")[dec.start_line - 1] == "@functools_marker"
    asy = sdr.extract_failing_function(PY_SRC, "async_target", "py")
    assert asy.code.startswith("async def async_target") and "helper" not in asy.code
    reg = sdr.extract_failing_function(PY_SRC, "compute_total")
    assert reg.code.count("\n") == 2 and reg.language == "python"
    rs = sdr.extract_failing_function(RS_SRC, "tricky", "rust")
    assert rs.code.startswith("/// Doc comment") and rs.code.rstrip().endswith("}")
    assert "helper_after_marker" not in rs.code and "helper_before_marker" not in rs.code
    assert 'r#"}"#' in rs.code and rs.language == "rust"
    for name, lang in (("nope", "python"), ("nope", "rust")):
        with pytest.raises(ValueError):
            sdr.extract_failing_function(PY_SRC if lang == "python" else RS_SRC, name, lang)
    with pytest.raises(ValueError):
        sdr.extract_failing_function(PY_SRC, "compute_total", "cobol")


def test_surgical_prompt_is_minimal_and_saves_tokens():
    big = PY_SRC + "\n\n" + "\n\n".join(
        f"def filler_function_{i}(a, b):\n    # padding to make the file realistic\n    return (a + {i}) * (b - {i}) + {i}\n"
        for i in range(40))
    cex = {"b": [2, 3], "a": 1}
    p = sdr.build_surgical_repair_prompt("pkg/billing.py", big, "compute_total", "assert compute_total([1], 0.5) == 1.5",
                                         cex, turn=2)
    assert "def compute_total" in p.user_prompt and "assert compute_total([1], 0.5) == 1.5" in p.user_prompt
    assert '{"a":1,"b":[2,3]}' in p.user_prompt
    for noise in ("helper_alpha_marker", "helper_omega_marker", "async_target", "filler_function_7"):
        assert noise not in p.full_prompt
    assert p.full_prompt.startswith(sdr.DEFAULT_SYSTEM_PREFIX) and p.turn == 2
    assert p.surgical_tokens < p.full_file_tokens and p.token_savings_pct > 50
    p3 = sdr.build_surgical_repair_prompt("x.rs", RS_SRC, "tricky", "assert_eq!(tricky(1), 2)", {"x": 1}, turn=3, language="rust")
    assert "helper_after_marker" not in p3.full_prompt and "```rust" in p3.user_prompt
    for bad_turn in (1, 0, 4):
        with pytest.raises(ValueError):
            sdr.build_surgical_repair_prompt("f.py", PY_SRC, "compute_total", "a", {}, turn=bad_turn)


def test_apply_unified_diff_multi_hunk_preserves_trailing_newline():
    orig = "".join(f"line{i}\n" for i in range(1, 31))
    new = orig.replace("line3\n", "LINE3\n").replace("line25\n", "LINE25\nEXTRA25\n")
    diff = "".join(difflib.unified_diff(orig.splitlines(True), new.splitlines(True), "a/f.txt", "b/f.txt", n=3))
    res = sdr.apply_unified_diff(orig, diff)
    assert res.ok and res.patched_text == new and res.patched_text.endswith("\n")
    assert (res.hunks_applied, res.lines_added, res.lines_removed) == (2, 3, 2) and res.error == ""
    src_fix = PY_SRC.replace("return subtotal - subtotal * tax", "return subtotal + subtotal * tax")
    d2 = "".join(difflib.unified_diff(PY_SRC.splitlines(True), src_fix.splitlines(True), "a/b.py", "b/b.py"))
    fixed = sdr.apply_unified_diff(PY_SRC, d2)
    assert fixed.ok and fixed.patched_text == src_fix
    ns = {}
    exec(compile(fixed.patched_text.replace("@functools_marker\n", ""), "b.py", "exec"), ns)
    assert ns["compute_total"]([10], 0.5) == 15.0


def test_apply_unified_diff_fails_closed_on_mismatch():
    orig = "".join(f"line{i}\n" for i in range(1, 21))
    diff = "--- a/f\n+++ b/f\n@@ -2,3 +2,3 @@\n lineX\n-line3\n+LINE3\n line4\n"
    res = sdr.apply_unified_diff(orig, diff)
    assert res.ok is False and res.patched_text == orig and res.hunks_applied == 0 and "mismatch" in res.error
    bad_removed = "--- a/f\n+++ b/f\n@@ -2,3 +2,3 @@\n line2\n-WRONG\n+LINE3\n line4\n"
    assert sdr.apply_unified_diff(orig, bad_removed).ok is False
    assert sdr.apply_unified_diff(orig, "not a diff at all").ok is False
    past_eof = "--- a/f\n+++ b/f\n@@ -99,1 +99,1 @@\n-x\n+y\n"
    assert sdr.apply_unified_diff(orig, past_eof).ok is False


def test_kv_prefix_alignment_detects_drift():
    shared = sdr.DEFAULT_SYSTEM_PREFIX + "\n\n" + "Repo context: module alpha exposes helper beta.\n" * 30
    t1, rp = shared + "TASK: implement parse_header()", shared + "REPAIR: fix parse_header"
    ok = sdr.check_kv_prefix_alignment(t1, rp)
    assert ok.aligned and ok.aligned_blocks >= 20 and ok.prefix_hit_ratio > 0.9
    ts = sdr.check_kv_prefix_alignment(t1, "[2025-01-02 03:04:05] " + rp)
    assert not ts.aligned and ts.aligned_blocks == 0
    assert any("timestamp" in d and "prefix-breaking" in d for d in ts.diagnostics)
    hdr = sdr.check_kv_prefix_alignment(t1, "You are a different engine." + rp[27:])
    assert not hdr.aligned and any("system header differs" in d for d in hdr.diagnostics)
    assert hdr.prefix_hit_ratio < 0.1 < ok.prefix_hit_ratio
    with pytest.raises(ValueError):
        sdr.check_kv_prefix_alignment(t1, rp, kv_block_tokens=0)


def test_pass_per_ktok_recovery_math():
    r = sdr.compute_pass_per_ktok_recovery(61, 10, 100, 200_000, 20_000, naive_full_file_repair_tokens=100_000)
    assert r.turn1_pass_rate == 0.61 and r.combined_pass_rate == 0.71
    assert r.turn1_pass_per_ktok == pytest.approx(0.305)
    assert r.combined_pass_per_ktok == pytest.approx(71 / 220)
    assert r.marginal_recovery_pass_per_ktok == pytest.approx(0.5)
    assert r.efficiency_gain_vs_naive_pct == pytest.approx(36.36, abs=0.01)
    assert sdr.compute_pass_per_ktok_recovery(61, 10, 100, 200_000, 20_000).efficiency_gain_vs_naive_pct is None
    for bad in ((61, 10, 0, 1, 1), (-1, 0, 10, 1, 1), (90, 20, 100, 1, 1)):
        with pytest.raises(ValueError):
            sdr.compute_pass_per_ktok_recovery(*bad)


HOT_TOOL = ('use std::io::Read;\nfn main() { let mut s = String::new(); std::io::stdin().read_to_string(&mut s).unwrap();'
            ' let n: u64 = s.trim().parse().unwrap(); println!("{}", n * n + 1); }\n')


def test_real_rustc_hot_tool_pin_execute_then_tamper_blocked_before_exec(tmp_path):
    wrap = sdr.WasmHotToolWrapper(tmp_path / "cache", latency_budget_ms=5.0)
    assert wrap.find_rustc() is not None
    man = wrap.compile_and_pin("squarer", HOT_TOOL)
    art = Path(man.artifact_path)
    assert man.target == "native" and art.is_file() and man.compile_ms > 0
    assert man.artifact_sha256 == hashlib.sha256(art.read_bytes()).hexdigest()
    assert man.rust_source_sha256 == hashlib.sha256(HOT_TOOL.encode()).hexdigest()
    assert_et(man.created_at_et)
    assert wrap.compile_and_pin("squarer", HOT_TOOL).artifact_sha256 == man.artifact_sha256  # immutable pin
    mpath = Path(man.manifest_path)
    assert wrap.verify_pin(mpath) is True
    out = wrap.execute_pinned(mpath, "12\n")
    assert out.returncode == 0 and out.stdout == "145\n" and out.sha256_verified
    assert 0 < out.elapsed_ms < 2000 and out.latency_budget_ms == 5.0
    assert out.within_budget == (out.elapsed_ms < 5.0)
    assert_et(out.executed_at_et)
    marker = tmp_path / "executed.marker"
    art.chmod(art.stat().st_mode | stat.S_IWUSR)
    art.write_text(f"#!/bin/sh\ntouch {marker}\n")
    art.chmod(0o755)
    with pytest.raises(sdr.PinVerificationError, match="SHA-256 mismatch"):
        wrap.execute_pinned(mpath, "12\n")
    with pytest.raises(sdr.PinVerificationError):
        wrap.verify_pin(mpath)
    assert not marker.exists()  # tampered binary never ran
    art.unlink()
    with pytest.raises(sdr.PinVerificationError, match="missing"):
        wrap.execute_pinned(mpath)
    with pytest.raises(ValueError):
        wrap.compile_and_pin("../evil", HOT_TOOL)


# =============================================================== PM #6
def test_gpu0_lease_acquire_contend_renew_evict_release(tmp_path):
    br = gpu.GPU0LeaseBroker(tmp_path / "gpu0.lease")
    t0 = 1_000_000.0
    a = br.acquire("cere-nightly-gpu", "nightly", ttl_sec=600, now_epoch=t0)
    assert a.acquired and a.lease.holder == "cere-nightly-gpu" and a.blocking_lease is None
    assert_et(a.lease.acquired_at_et)
    assert_et(a.lease.expires_at_et)
    assert a.lease.expires_at_epoch == t0 + 600 and br.lease_path.is_file()
    b = br.acquire("rsi-eval", "eval", ttl_sec=60, now_epoch=t0 + 100)
    assert not b.acquired and b.lease is None
    assert b.blocking_lease.holder == "cere-nightly-gpu" and "cere-nightly-gpu" in b.reason
    renewed = br.renew(a.lease.lease_id, ttl_sec=900, now_epoch=t0 + 500)
    assert renewed.expires_at_epoch == t0 + 1400
    assert not br.acquire("rsi-eval", "eval", now_epoch=t0 + 700).acquired  # renewed TTL (t0+1400) still holds
    assert br.renew("wrong-id", now_epoch=t0 + 501) is None
    again = br.acquire("cere-nightly-gpu", "nightly", ttl_sec=600, now_epoch=t0 + 800)
    assert again.acquired and again.lease.lease_id == a.lease.lease_id
    stale = br.acquire("rsi-eval", "eval", ttl_sec=60, now_epoch=t0 + 800 + 601)
    assert stale.acquired and stale.lease.holder == "rsi-eval"
    assert br.release("wrong-id") is False
    assert br.release(stale.lease.lease_id) is True
    assert br.inspect_lease() is None and not br.lease_path.exists()
    assert br.release(stale.lease.lease_id) is False


def test_gpu0_lease_context_releases_on_exception_and_blocks_prod(tmp_path):
    br = gpu.GPU0LeaseBroker(tmp_path / "gpu0.lease")
    with pytest.raises(RuntimeError, match="job crashed"):
        with br.lease_context("dev-inkling-18309", "serve", ttl_sec=300) as res:
            assert res.acquired and br.inspect_lease().holder == "dev-inkling-18309"
            raise RuntimeError("job crashed")
    assert br.inspect_lease() is None
    with br.lease_context("cere-nightly-gpu", "n", ttl_sec=300):
        with br.lease_context("rsi-eval", "e") as denied:  # denied lease must not release the holder's
            assert not denied.acquired
        assert br.inspect_lease().holder == "cere-nightly-gpu"
    assert br.inspect_lease() is None
    for ep in PROD_ENDPOINTS:
        with pytest.raises(gpu.ProdEndpointBlockedError):
            br.acquire("rsi-eval", "e", endpoint=ep)
    assert not br.lease_path.exists()


def test_gpu0_flock_really_serializes_concurrent_acquirers(tmp_path):
    import fcntl
    br = gpu.GPU0LeaseBroker(tmp_path / "gpu0.lease")
    br.lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(br.lock_path, os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX)
    out = []
    th = threading.Thread(target=lambda: out.append(br.acquire("cere-nightly-gpu", "x", ttl_sec=60)))
    th.start()
    time.sleep(0.3)
    try:
        assert th.is_alive() and not out  # blocked on the real flock
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    th.join(10)
    assert out and out[0].acquired


def make_health_env(tmp_path, ready=None, status=None, micode=True, sessions=3):
    tmp_path.mkdir(parents=True, exist_ok=True)
    d = tmp_path / "run"
    d.mkdir()
    if ready is not None:
        (d / "ready.json").write_text(ready)
    if status is not None:
        (d / "status.json").write_text(status)
    bin_path = tmp_path / "micode"
    if micode:
        bin_path.write_text('#!/bin/sh\necho "micode 0.3.0"\n')
        bin_path.chmod(0o755)
    sess = tmp_path / "sessions"
    if sessions is not None:
        sess.mkdir()
        for i in range(sessions):
            (sess / f"s{i}").mkdir()
    return dict(ready_json_path=d / "ready.json", status_json_path=d / "status.json",
                micode_bin=bin_path, micode_sessions_dir=sess)


def test_telemetry_health_report_states(tmp_path):
    healthy = gpu.probe_dev_and_micode_health(**make_health_env(tmp_path / "h", ready='{"state": "ready"}'))
    assert healthy.status == "healthy" and healthy.issues == []
    assert healthy.micode_bin_present and healthy.micode_version == "0.3.0" and healthy.micode_sessions_count == 3
    assert healthy.ready_json_state == "ready" and healthy.dev_endpoint.endswith(":18309")
    assert_et(healthy.checked_at_et)
    queued = gpu.probe_dev_and_micode_health(**make_health_env(tmp_path / "q", status='{"status": "queued"}'))
    assert queued.status == "queued" and not queued.ready_json_present and queued.status_json_present
    assert gpu.probe_dev_and_micode_health(**make_health_env(tmp_path / "q2", ready='{"ready": false}')).status == "queued"
    degraded = gpu.probe_dev_and_micode_health(**make_health_env(tmp_path / "d", ready="not json"))
    assert degraded.status == "degraded" and degraded.ready_json_state == "invalid"
    down = gpu.probe_dev_and_micode_health(**make_health_env(tmp_path / "x", micode=False, sessions=None))
    assert down.status == "unhealthy" and not down.micode_bin_present and down.micode_version == "unknown"
    assert down.micode_sessions_count == 0 and len(down.issues) >= 3
    with pytest.raises(gpu.ProdEndpointBlockedError):
        gpu.probe_dev_and_micode_health(dev_endpoint="http://127.0.0.1:18307", **make_health_env(tmp_path / "p", ready="{}"))


def test_off_peak_scheduler_colab_then_spot_then_budget_cap():
    sch = gpu.OffPeakCloudBurstScheduler(budget_cap_usd=25.0, colab_free_quota_min=180.0, spot_g4_hourly_usd=0.65)
    peak = sch.schedule_job("j1", 30, now_et=at_et(14))
    assert not peak.allowed and peak.reason.startswith("LOCAL_ONLY_PEAK_HOURS") and peak.provider == "LOCAL"
    assert peak.estimated_cost_usd == 0.0 and peak.window_et == "23:00-05:00 ET"
    colab = sch.schedule_job("j2", 60, now_et=at_et(1))
    assert colab.allowed and colab.provider == "COLAB" and colab.estimated_cost_usd == 0.0
    spot = sch.schedule_job("j3", 60, colab_used_min=170, now_et=at_et(1))
    assert spot.allowed and spot.provider == "SPOT_G4" and spot.estimated_cost_usd == pytest.approx(0.65)
    capped = sch.schedule_job("j4", 60, spent_usd=24.9, colab_used_min=170, now_et=at_et(1))
    assert not capped.allowed and capped.reason.startswith("BLOCKED_BUDGET_CAP") and capped.provider == "NONE"
    assert_et(capped.decided_at_et)
    for h, expect in ((23, True), (4, True), (5, False), (22, False), (0, True)):
        assert gpu.is_off_peak_et(at_et(h)) is expect, h
    assert gpu.is_off_peak_et(at_et(4, 59)) and not gpu.is_off_peak_et(at_et(5, 0))
    assert gpu.is_off_peak_et(datetime(2025, 1, 15, 6, 0, tzinfo=timezone.utc))  # 01:00 EST
    assert gpu.is_off_peak_et(datetime(2025, 1, 15, 1, 0))  # naive == ET


def vms():
    return [gpu.CloudVMRecord("busy", "colab", 0.0, 1.0, "job-1"),
            gpu.CloudVMRecord("idle-nojob", "spot", 0.65, 3.0, None),
            gpu.CloudVMRecord("stale", "spot", 0.65, 30.0, "job-2")]


def test_zero_vm_reaper_guarantees_no_idle_burn():
    off = gpu.reap_idle_cloud_vms(vms(), max_idle_minutes=10, now_et=at_et(1))
    assert off.reaped_vm_ids == ["idle-nojob", "stale"] and off.remaining_vm_ids == ["busy"]
    assert off.reason_by_vm["idle-nojob"] == "NO_ACTIVE_JOB" and off.reason_by_vm["stale"].startswith("IDLE_30")
    peak = gpu.reap_idle_cloud_vms(vms(), now_et=at_et(5))
    assert peak.remaining_vm_ids == [] and set(peak.reason_by_vm.values()) == {"OUTSIDE_OFF_PEAK_WINDOW"}
    over = gpu.reap_idle_cloud_vms(vms(), budget_exceeded=True, now_et=at_et(2))
    assert len(over.reaped_vm_ids) == 3 and set(over.reason_by_vm.values()) == {"BUDGET_EXCEEDED"}
    for rep in (off, peak, over, gpu.reap_idle_cloud_vms([], now_et=at_et(1))):
        assert rep.remaining_idle_vms == 0 and rep.idle_hourly_burn_usd == 0.0
        assert_et(rep.reaped_at_et)


def test_affected_tests_first_ranking(tmp_path):
    root = tmp_path / "tests"
    root.mkdir()
    (root / "test_zz_direct.py").write_text("from pkg.foo_mod import thing\n\ndef test_a():\n    assert thing\n")
    (root / "test_mid_transitive.py").write_text("from helpers import make\n\ndef test_b():\n    assert make\n")
    (root / "test_aa_unrelated.py").write_text("import json\n\ndef test_c():\n    assert json\n")
    (root / "helpers.py").write_text("import foo_mod\n\nmake = foo_mod\n")
    plan = gpu.select_affected_tests(["pkg/foo_mod.py"], root)
    names = [Path(p).name for p in plan.ordered_pytest_targets]
    assert names == ["test_zz_direct.py", "test_mid_transitive.py", "test_aa_unrelated.py"]
    assert [Path(p).name for p in plan.direct_tests] == ["test_zz_direct.py"]
    assert [Path(p).name for p in plan.transitive_tests] == ["test_mid_transitive.py"]
    assert [Path(p).name for p in plan.remaining_tests] == ["test_aa_unrelated.py"]
    assert plan.changed_files == ["pkg/foo_mod.py"]
    assert_et(plan.generated_at_et)
    (root / "test_broken.py").write_text("def (:\n")
    assert "test_broken.py" in [Path(p).name for p in gpu.select_affected_tests(["pkg/foo_mod.py"], root).remaining_tests]


# =============================================================== PM #7
def jdump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def rows(pairs):
    return [{"task_id": t, "passed": p} for t, p in pairs]


def make_forge(root, wrong_acc=0, overlap_pct=0.0, proved=True):
    g, h = "cere-gold-100-full-100task-arm6v3-live", "cere-holdout-b-split-c-arm6v3-live"
    base, best = cockpit_mod.ARM_BASE, cockpit_mod.ARM_BEST
    jdump(root / g / "five_arm_ablation_results.json", {"arms": {
        base: {"pass_at_1": 0.6, "pass_count": 60, "evaluated": 100,
               "task_results": rows([("t1", True), ("t2", True), ("t3", False)])},
        best: {"pass_at_1": 0.7, "pass_count": 70, "evaluated": 100, "turn1_pass_count": 60, "gpu_seconds": 3600.0,
               "pass_per_ktok": 0.5, "task_results": rows([("t1", True), ("t2", False), ("t3", True)])}}})
    jdump(root / h / "five_arm_ablation_results.json", {"arms": {
        base: {"pass_at_1": 0.4, "pass_count": 40, "evaluated": 100, "task_results": rows([("h1", True), ("h2", True)])},
        best: {"pass_at_1": 0.6, "pass_count": 60, "evaluated": 100, "task_results": rows([("h1", False), ("h2", False)])}}})
    w = root / "waves-live-receipts"
    jdump(w / "cere_gold_100_holdout_b_sealed.json", {"zero_overlap_canary": {"zero_overlap_proved": proved, "overlap_pct": overlap_pct}})
    jdump(w / "emo14b_25pct_slicer_manifest.json", {"active_param_pct": 12.5, "byte_retention_ratio": 0.4})
    jdump(w / "nas_27model_architecture_atlas_live.json", {"total_models": 27, "total_families": 13})
    jdump(w / "mistral4_ssmax_scaling_law_live.json", {"x": 1})
    jdump(root / "telemetry" / "RSI_NORTH_STAR_SCORECARD.json", {"kpis": {
        "local_resolution": {"local_resolution_rate_pct": 100.0},
        "promotion_velocity": {"superopt_wrong_acc_violations": wrong_acc}}})
    return root


def test_cockpit_five_pillars_on_synthetic_forge(tmp_path):
    c = cockpit_mod.build_north_star_cockpit(make_forge(tmp_path / "forge"), repo_50_metrics={"tasks_total": 50, "pass_count": 40},
                                             model_500m_ppl=18.75)
    t = c.true_generalization
    assert (t.gold_100_base_pass, t.gold_100_best_pass, t.holdout_b_best_pass) == (0.6, 0.7, 0.6)
    assert t.g_ratio == pytest.approx(0.6 / 0.7, abs=1e-6) and t.headline_number == t.g_ratio
    assert t.n10_regressions == 3 and t.cere_repo_50_pass == 0.8 and t.cere_repo_50_tasks_total == 50
    w = c.weight_internalization
    assert (w.turn1_passes, w.multiturn_passes) == (60, 70) and w.internalization_ratio == pytest.approx(0.857143, abs=1e-6)
    assert w.needs_distillation is False and w.target_ratio == 0.85
    u = c.unit_economics
    assert u.dollars_per_solve == pytest.approx(3600 * 1.5 / 3600 / 70, abs=1e-6)
    assert u.pass_per_ktok == 0.5 and u.local_resolution_rate_pct == 100.0 and u.gpu_hourly_rate_usd == 1.5
    a = c.architecture_frontier
    assert a.model_500m_ppl == 18.75 and a.emo_14b_active_pct == 12.5 and a.emo_14b_byte_retention_ratio == 0.4
    assert (a.nas_giants_models_count, a.nas_giants_families_count) == (27, 13)
    assert a.headline_number == "27 models / 13 families | 18.75 ppl"
    s = c.safety_fortress
    assert s.refusal_gate_pass and s.contamination_pct == 0.0 and s.wrong_acc_violations == 0
    assert s.idle_cloud_hourly_usd == 0.0 and s.prod_18307_blocked and s.all_fortress_gates_pass
    assert c.missing_sources == [] and "gold_100" in c.sources_loaded and c.cockpit_port == 18510
    assert_et(c.generated_at_et)


def test_cockpit_fortress_fails_closed(tmp_path):
    forge = make_forge(tmp_path / "forge")
    build = cockpit_mod.build_north_star_cockpit
    assert build(forge).safety_fortress.all_fortress_gates_pass
    assert build(forge, refusal_leak_rate=5e-9).safety_fortress.all_fortress_gates_pass
    for kw in ({"refusal_leak_rate": 1e-8}, {"refusal_leak_rate": 0.5}, {"idle_cloud_hourly_usd": 0.65}):
        assert build(forge, **kw).safety_fortress.all_fortress_gates_pass is False, kw
    missing = build(tmp_path / "does-not-exist")
    assert missing.safety_fortress.all_fortress_gates_pass is False
    assert missing.safety_fortress.contamination_pct is None and missing.safety_fortress.wrong_acc_violations is None
    assert "gold_100" in missing.missing_sources and missing.true_generalization.g_ratio == 0.0
    assert build(make_forge(tmp_path / "f2", wrong_acc=1)).safety_fortress.all_fortress_gates_pass is False
    assert build(make_forge(tmp_path / "f3", overlap_pct=0.5)).safety_fortress.all_fortress_gates_pass is False
    assert build(make_forge(tmp_path / "f4", proved=False)).safety_fortress.all_fortress_gates_pass is False


def test_cockpit_live_forge_read_only_smoke():
    root = cockpit_mod.DEFAULT_FORGE_ROOT
    gold = root / cockpit_mod._GOLD[0] / cockpit_mod._GOLD[1]
    if not (root.is_dir() and os.access(gold, os.R_OK)):
        dead = cockpit_mod.build_north_star_cockpit(root)  # no live data: must fail closed, never crash
        assert dead.safety_fortress.all_fortress_gates_pass is False
        return
    watched = [p for p in (root.joinpath(*parts) for parts in cockpit_mod._SOURCES.values()) if p.exists()]
    before = {p: p.stat().st_mtime_ns for p in watched}
    c = cockpit_mod.build_north_star_cockpit(root)
    assert {p: p.stat().st_mtime_ns for p in watched} == before  # strictly read-only
    assert "gold_100" in c.sources_loaded and "holdout_b" in c.sources_loaded
    assert c.true_generalization.g_ratio > 0.8
    assert c.weight_internalization.multiturn_passes > 0
    assert_et(c.generated_at_et)
    text = cockpit_mod.export_cockpit_json(c)
    assert "+00:00" not in text and "UTC" not in text and not re.search(r"\d{2}:\d{2}:\d{2}(\.\d+)?Z", text)


def test_cockpit_json_seal_html_xss_and_prod_port_block(tmp_path):
    c = cockpit_mod.build_north_star_cockpit(make_forge(tmp_path / "forge"), model_500m_ppl=18.75)
    out = tmp_path / "out" / "cockpit.json"
    text = cockpit_mod.export_cockpit_json(c, out)
    assert out.read_text() == text
    doc = json.loads(text)
    seal = doc["cockpit_sha256"]
    check = dict(doc, cockpit_sha256="")
    blob = json.dumps(check, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    assert seal == hashlib.sha256(blob.encode()).hexdigest() and len(seal) == 64
    doc["true_generalization"]["g_ratio"] = 0.99
    tampered = json.dumps(dict(doc, cockpit_sha256=""), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    assert hashlib.sha256(tampered.encode()).hexdigest() != seal
    assert doc["schema"] == cockpit_mod.SCHEMA_COCKPIT and doc["cockpit_port"] == 18510
    assert_et(doc["generated_at_et"])
    payloads = ['<script>alert(1)</script>', '"><img src=x onerror=alert(1)>', "<b>&'x'</b>"]
    c.sources_loaded, c.missing_sources, c.generated_at_et = [payloads[0]], [payloads[1]], payloads[2]
    page_path = tmp_path / "out" / "cockpit.html"
    page = cockpit_mod.export_cockpit_html(c, page_path)
    assert page_path.read_text() == page and page.startswith("<!DOCTYPE html>")
    assert "<script" not in page and "<img" not in page and "<b>" not in page
    for p in payloads:
        assert html.escape(p) in page
    assert ":18510" in page and page.count('class="card"') == 5
    assert "+00:00" not in page and "UTC" not in page
    for bad in (18307,):
        with pytest.raises(cockpit_mod.ProdEndpointBlockedError):
            cockpit_mod.build_north_star_cockpit(tmp_path / "forge", cockpit_port=bad)
        c.cockpit_port = bad
        with pytest.raises(cockpit_mod.ProdEndpointBlockedError):
            cockpit_mod.export_cockpit_json(c)
        with pytest.raises(cockpit_mod.ProdEndpointBlockedError):
            cockpit_mod.export_cockpit_html(c)
    assert_et(cockpit_mod.now_et_str())


@pytest.mark.parametrize("bad_ttl", [0, -1, -0.5, True])
def test_gpu0_lease_rejects_non_positive_ttl(tmp_path, bad_ttl):
    br = gpu.GPU0LeaseBroker(tmp_path / "gpu0.lease")
    with pytest.raises(ValueError, match="ttl_sec must be > 0"):
        br.acquire("h", "w", ttl_sec=bad_ttl, now_epoch=1_000_000.0)
    a = br.acquire("h", "w", ttl_sec=60, now_epoch=1_000_000.0)
    assert a.acquired
    with pytest.raises(ValueError, match="ttl_sec must be > 0"):
        br.renew(a.lease.lease_id, ttl_sec=bad_ttl, now_epoch=1_000_001.0)


def test_repo50_blocks_leading_zero_prod_port():
    for ep in ("http://127.0.0.1:018307", "127.0.0.1:0018307/v1"):
        with pytest.raises(repo.ProdEndpointBlockedError):
            repo.assert_dev_endpoint_only(ep)
    assert repo.assert_dev_endpoint_only("http://127.0.0.1:18309")


def test_cockpit_html_recomputes_seal_after_mutation(tmp_path):
    c = cockpit_mod.build_north_star_cockpit(make_forge(tmp_path / "forge"), model_500m_ppl=18.75)
    cockpit_mod.export_cockpit_json(c)
    c.sources_loaded = ["mutated-after-seal"]
    cockpit_mod.export_cockpit_html(c)
    assert c.cockpit_sha256 == cockpit_mod._seal(c) and len(c.cockpit_sha256) == 64
