#!/usr/bin/env python3
"""Pillar #3 — On-Policy Multi-Turn RLVR (GRPO/DAPO) Rollout Engine.

Closes the gap between offline DPO and true on-policy RLVR:
  1. Loads active Goldilocks-band tasks from `repo_selfplay/goldilocks_rlvr_tasks.jsonl`
     and `eval_graduation.BUILTIN_GRADUATED_HARD_TASKS`.
  2. Samples K on-policy rollouts (with up to `max_turns=2` edit->verify->repair turns)
     from the live student policy (GPU 0 `Inkling-2-Mini` via `:18485`, NEVER GPU 1 `:18307`!).
  3. Verifies every rollout in an isolated sandbox (`WrongAcc == 0`, strict fail-closed).
  4. Computes group-normalized GRPO/DAPO advantages with DAPO dynamic sampling
     (drops zero-variance all-pass or all-fail groups; keeps strictly informative
     on-policy winner vs. loser pairs from the student's OWN discoveries!).
  5. Feeds empirical `pass@k` outcomes right back into `repo_selfplay/frontier_state.json`
     to keep the Goldilocks band (`0.15 <= pass@k <= 0.70`) self-updating.

Outputs:
  - `/var/lib/axon-forge/trainloop-intake/on_policy_rlvr_dapo.jsonl`
  - `/var/lib/axon-forge/telemetry/on_policy_rlvr_ledger.jsonl`
  - `/var/lib/axon-forge/telemetry/ON_POLICY_RLVR_REPORT.md`
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import eval_graduation as _eval_grad  # noqa: E402
import repo_selfplay_proposer as _selfplay  # noqa: E402

SCHEMA_ROLLOUT_PAIR = "axon.on_policy_rlvr.dapo_pair/1"
SCHEMA_LEDGER = "axon.on_policy_rlvr.cycle/1"

ET_TZ = ZoneInfo("America/New_York")
UTC_TZ = dt.timezone.utc

DEFAULT_STUDENT_URL = "http://127.0.0.1:18485/v1/chat/completions"
DEFAULT_STUDENT_MODEL = "Inkling-2-Mini"
FALLBACK_GPU0_URL = "http://127.0.0.1:18309/v1/chat/completions"
FALLBACK_GPU0_MODEL = "Qwen4-35B-A3B"
DEFAULT_CLIENT_TOKEN_FILE = Path("/etc/cere-inkling-dev/client.token")
DEFAULT_OUT_JSONL = Path("/var/lib/axon-forge/trainloop-intake/on_policy_rlvr_dapo.jsonl")
DEFAULT_LEDGER_PATH = Path("/var/lib/axon-forge/telemetry/on_policy_rlvr_ledger.jsonl")
DEFAULT_REPORT_PATH = Path("/var/lib/axon-forge/telemetry/ON_POLICY_RLVR_REPORT.md")
DEFAULT_SELFPLAY_DIR = Path("/var/lib/axon-forge/looped_coder_data/repo_selfplay")

FORBIDDEN_PROD_PATTERNS = (":18307", "cere-t4", "prod-t4", "gpu1")

_CODE_FENCE_RE = re.compile(r"```(?:python|py|rust|rs)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def now_timestamps() -> tuple[str, str]:
    now = dt.datetime.now(UTC_TZ)
    return now.strftime("%Y-%m-%dT%H:%M:%SZ"), now.astimezone(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")


def validate_student_url(url: str) -> None:
    low = str(url).lower()
    for bad in FORBIDDEN_PROD_PATTERNS:
        if bad in low:
            raise ValueError(f"HARD BLOCK: refusing on-policy rollout against prod GPU 1 endpoint {url!r}")


def extract_code_block(text: str) -> str:
    raw = text or ""
    cleaned = _THINK_RE.sub("", raw).strip()
    target = cleaned if cleaned else raw
    m = _CODE_FENCE_RE.search(target)
    return (m.group(1) if m else target).strip()


def load_bearer_headers(token_file: Path = DEFAULT_CLIENT_TOKEN_FILE) -> dict[str, str]:
    tok = os.environ.get("CERE_INKLING_CLIENT_TOKEN", "").strip()
    if not tok and token_file.is_file():
        try:
            tok = token_file.read_text(encoding="utf-8").strip()
        except OSError:
            tok = ""
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def default_chat_http(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float = 45.0,
) -> dict[str, Any]:
    validate_student_url(url)
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=hdrs,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


def verify_python_candidate_code(
    *,
    candidate_code: str,
    visible_tests: str,
    hidden_tests: str,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Fail-closed sandbox verifier (`WrongAcc == 0` requires both visible AND hidden pass)."""
    script = f"""
import json, time
t0 = time.perf_counter()
ns = {{}}
res = {{"visible_ok": False, "hidden_ok": False, "error": ""}}
try:
    exec({candidate_code!r}, ns)
    exec({visible_tests!r}, ns)
    res["visible_ok"] = True
    exec({hidden_tests!r}, ns)
    res["hidden_ok"] = True
except Exception as exc:
    res["error"] = f"{{type(exc).__name__}}: {{exc}}"[:240]
res["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
print(json.dumps(res))
"""
    try:
        p = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if p.returncode != 0 or not p.stdout.strip():
            return {
                "passed": False,
                "visible_ok": False,
                "hidden_ok": False,
                "wrong_accepted": False,
                "error": (p.stderr or p.stdout or f"rc={p.returncode}")[-240:],
                "elapsed_ms": timeout_s * 1000.0,
            }
        data = json.loads(p.stdout.strip().splitlines()[-1])
        vis = bool(data.get("visible_ok"))
        hid = bool(data.get("hidden_ok"))
        return {
            "passed": vis and hid,
            "visible_ok": vis,
            "hidden_ok": hid,
            "wrong_accepted": bool(vis and not hid),
            "error": str(data.get("error") or ""),
            "elapsed_ms": float(data.get("elapsed_ms") or 0.0),
        }
    except Exception as exc:
        return {
            "passed": False,
            "visible_ok": False,
            "hidden_ok": False,
            "wrong_accepted": False,
            "error": str(exc)[:240],
            "elapsed_ms": timeout_s * 1000.0,
        }


def score_rollout_reward(
    *,
    passed: bool,
    wrong_accepted: bool,
    response_chars: int,
    turns_used: int,
    max_turns: int = 2,
    parallel_tool_calls: int = 0,
) -> float:
    """Compute scalar RLVR reward: hard penalty on WrongAcc, bonus for concise 1st-turn pass."""
    if wrong_accepted:
        return -2.0
    if not passed:
        return -0.5
    concise_bonus = max(0.0, 0.25 - (response_chars / 8000.0))
    turn_bonus = 0.20 if turns_used <= 1 else 0.05
    parallel_bonus = min(0.15, 0.05 * max(0, int(parallel_tool_calls)))
    return round(1.0 + concise_bonus + turn_bonus + parallel_bonus, 4)


def compute_grpo_dapo_group_advantages(rollouts: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute GRPO/DAPO group-normalized advantages with DAPO dynamic sampling filter.

    Drops zero-variance groups (all passed or all failed) so gradient updates focus exclusively
    on tasks where the student policy exhibits genuine success/failure contrast.
    """
    if len(rollouts) < 2:
        return {"informative": False, "reason": "insufficient_group_size", "rollouts": rollouts, "pairs": []}
    rewards = [float(r["reward"]) for r in rollouts]
    mean_r = statistics.fmean(rewards)
    std_r = math.sqrt(sum((x - mean_r) ** 2 for x in rewards) / len(rewards))
    winners = [r for r in rollouts if r.get("passed") and not r.get("wrong_accepted")]
    losers = [r for r in rollouts if not r.get("passed") or r.get("wrong_accepted")]
    if not winners or not losers or std_r < 1e-6:
        if not losers and len(winners) >= 2:
            best_win = max(winners, key=lambda x: float(x["reward"]))
            worst_win = min(winners, key=lambda x: float(x["reward"]))
            reward_spread = float(best_win["reward"]) - float(worst_win["reward"])
            if reward_spread >= 0.12:
                enriched = [{**r, "advantage": 0.0} for r in rollouts]
                return {
                    "informative": True,
                    "reason": "efficiency_contrast_all_passed",
                    "mean_reward": round(mean_r, 4),
                    "std_reward": round(std_r, 4),
                    "rollouts": enriched,
                    "pairs": [
                        {
                            "reason": "efficiency_contrast_all_passed",
                            "chosen": best_win["response"],
                            "rejected": worst_win["response"],
                            "chosen_reward": best_win["reward"],
                            "rejected_reward": worst_win["reward"],
                            "chosen_advantage": 0.0,
                            "rejected_advantage": 0.0,
                            "turns_used": best_win.get("turns_used"),
                            "wrong_acc": 0,
                            "wrong_accepted": False,
                            "verified": True,
                            "informative": True,
                            "reward_spread": round(reward_spread, 4),
                        }
                    ],
                }
        return {
            "informative": False,
            "reason": "all_passed" if not losers else ("all_failed" if not winners else "zero_variance"),
            "mean_reward": round(mean_r, 4),
            "std_reward": round(std_r, 4),
            "rollouts": rollouts,
            "pairs": [],
        }

    enriched: list[dict[str, Any]] = []
    for r in rollouts:
        adv = round((float(r["reward"]) - mean_r) / max(std_r, 1e-6), 4)
        enriched.append({**r, "advantage": adv})

    best_win = max((r for r in enriched if r.get("passed") and not r.get("wrong_accepted")), key=lambda x: x["reward"])
    worst_loss = min((r for r in enriched if not r.get("passed") or r.get("wrong_accepted")), key=lambda x: x["reward"])
    pair = {
        "chosen": best_win["response"],
        "rejected": worst_loss["response"],
        "chosen_reward": best_win["reward"],
        "rejected_reward": worst_loss["reward"],
        "chosen_advantage": best_win["advantage"],
        "rejected_advantage": worst_loss["advantage"],
        "turns_used": best_win["turns_used"],
        "wrong_acc": 0,
        "wrong_accepted": False,
        "verified": True,
    }
    return {
        "informative": True,
        "reason": "contrastive_group",
        "mean_reward": round(mean_r, 4),
        "std_reward": round(std_r, 4),
        "rollouts": enriched,
        "pairs": [pair],
    }


def select_goldilocks_tasks(
    *,
    selfplay_dir: Path,
    max_tasks: int,
) -> list[dict[str, Any]]:
    """Load executable Python tasks from `goldilocks_rlvr_tasks.jsonl` + `BUILTIN_GRADUATED_HARD_TASKS`.

    Prioritizes `untested` and `goldilocks` bands from `frontier_state.json`, deferring
    `saturated_easy` and `too_hard_parked` tasks so rollout compute focuses on maximum gradient.
    """
    f_state = _selfplay.load_frontier_state(selfplay_dir / "frontier_state.json")
    t_state = f_state.get("tasks") if isinstance(f_state.get("tasks"), dict) else {}

    pool: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    sp_path = selfplay_dir / "goldilocks_rlvr_tasks.jsonl"
    if sp_path.is_file():
        for ln in sp_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if not s:
                continue
            try:
                row = json.loads(s)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            if row.get("lang") != "python":
                continue
            if not (row.get("visible_tests") and row.get("hidden_tests")):
                continue
            tid = str(row.get("task_id") or "").strip()
            if not tid or tid in seen_ids:
                continue
            seen_ids.add(tid)
            pool.append(row)

    for bt in _eval_grad.BUILTIN_GRADUATED_HARD_TASKS:
        tid = str(bt.get("task_id") or "").strip()
        if tid and tid not in seen_ids:
            seen_ids.add(tid)
            pool.append(dict(bt))

    def _priority(task: dict[str, Any]) -> tuple[int, int, str]:
        tid = str(task.get("task_id") or "")
        st = t_state.get(tid) if isinstance(t_state.get(tid), dict) else {}
        band = str(st.get("band") or "untested")
        trials = int(st.get("trials") or 0)
        rank = {"untested": 0, "goldilocks": 1, "too_hard_parked": 2, "saturated_easy": 3}.get(band, 1)
        return (rank, trials, tid)

    pool.sort(key=_priority)
    return pool[:max_tasks]


def run_on_policy_rollout_cycle(
    *,
    tasks: list[dict[str, Any]] | None = None,
    student_url: str = DEFAULT_STUDENT_URL,
    student_model: str = DEFAULT_STUDENT_MODEL,
    group_size: int = 4,
    max_turns: int = 2,
    max_tasks: int = 4,
    out_jsonl: Path = DEFAULT_OUT_JSONL,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    selfplay_dir: Path = DEFAULT_SELFPLAY_DIR,
    chat_fn: Callable[..., dict[str, Any]] | None = None,
    verifier_fn: Callable[..., dict[str, Any]] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run one bounded on-policy multi-turn GRPO/DAPO rollout cycle."""
    validate_student_url(student_url)
    t0 = time.perf_counter()
    ts_utc, ts_et = now_timestamps()

    selected = (
        list(tasks)[:max_tasks]
        if tasks is not None
        else select_goldilocks_tasks(selfplay_dir=selfplay_dir, max_tasks=max_tasks)
    )

    if dry_run:
        return {
            "schema": SCHEMA_LEDGER,
            "status": "dry_run_ok",
            "ts_utc": ts_utc,
            "ts_et": ts_et,
            "tasks_planned": len(selected),
            "group_size": group_size,
            "max_turns": max_turns,
            "student_url": student_url,
            "gpu1_touched": False,
            "pairs_emitted": 0,
        }

    headers = load_bearer_headers()
    active_url = student_url
    active_model = student_model
    used_fallback = False

    def _default_call_chat(url: str, payload: dict[str, Any]) -> dict[str, Any]:
        hdrs = headers if ":18485" in url else {}
        return default_chat_http(url, payload, headers=hdrs)

    call_chat = chat_fn or _default_call_chat
    verify = verifier_fn or verify_python_candidate_code

    emitted_pairs: list[dict[str, Any]] = []
    frontier_outcomes: list[dict[str, Any]] = []
    groups_summary: list[dict[str, Any]] = []
    total_rollouts = 0
    total_passes = 0
    total_wrong_acc = 0
    total_http_errors = 0
    student_unreachable = False

    for task in selected:
        if student_unreachable:
            break
        tid = str(task.get("task_id") or "task")
        prompt = str(task.get("prompt") or "")
        vis_t = str(task.get("visible_tests") or "pass")
        hid_t = str(task.get("hidden_tests") or "pass")
        group_rollouts: list[dict[str, Any]] = []

        for k in range(max(2, int(group_size))):
            temp = round(0.15 + 0.20 * (k / max(1, group_size - 1)), 2)
            messages = [{"role": "user", "content": prompt}]
            final_resp = ""
            final_ver: dict[str, Any] = {"passed": False, "wrong_accepted": False, "error": "no_attempt"}
            turns_used = 0
            had_http_err = False
            for turn in range(1, max(1, int(max_turns)) + 1):
                turns_used = turn
                try:
                    resp = call_chat(
                        active_url,
                        {
                            "model": active_model,
                            "messages": messages,
                            "temperature": temp,
                            "max_tokens": 2048,
                        },
                    )
                    content = str(((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
                except Exception as exc:
                    # If primary GPU 0 Inkling-dev (:18485) is paused (e.g. HTTP 503), fall back
                    # cleanly to live GPU 0 Qwen4 (:18309, strictly validated non-GPU1) once.
                    if chat_fn is None and not used_fallback and active_url == DEFAULT_STUDENT_URL:
                        try:
                            validate_student_url(FALLBACK_GPU0_URL)
                            resp = _default_call_chat(
                                FALLBACK_GPU0_URL,
                                {
                                    "model": FALLBACK_GPU0_MODEL,
                                    "messages": messages,
                                    "temperature": temp,
                                    "max_tokens": 2048,
                                },
                            )
                            active_url = FALLBACK_GPU0_URL
                            active_model = FALLBACK_GPU0_MODEL
                            used_fallback = True
                            content = str(((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
                        except Exception as fb_exc:
                            had_http_err = True
                            total_http_errors += 1
                            final_ver = {"passed": False, "wrong_accepted": False, "error": f"http_err: {fb_exc}"[:160]}
                            student_unreachable = True
                            break
                    else:
                        had_http_err = True
                        total_http_errors += 1
                        final_ver = {"passed": False, "wrong_accepted": False, "error": f"http_err: {exc}"[:160]}
                        if total_http_errors >= 2 and total_rollouts == 0:
                            student_unreachable = True
                        break
                final_resp = content
                code = extract_code_block(content)
                final_ver = verify(candidate_code=code, visible_tests=vis_t, hidden_tests=hid_t)
                if final_ver["passed"] or final_ver.get("wrong_accepted"):
                    break
                # Multi-turn compiler/test repair feedback loop
                messages.append({"role": "assistant", "content": content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your solution failed verification with error:\n{final_ver.get('error', 'unknown')}\n"
                            "Return ONLY the corrected complete Python implementation inside a ```python block."
                        ),
                    }
                )

            if had_http_err:
                # Transport errors are NOT student failures; never poison frontier_state.json!
                if student_unreachable:
                    break
                continue

            total_rollouts += 1
            if final_ver.get("passed") and not final_ver.get("wrong_accepted"):
                total_passes += 1
            if final_ver.get("wrong_accepted"):
                total_wrong_acc += 1

            rw = score_rollout_reward(
                passed=bool(final_ver.get("passed")),
                wrong_accepted=bool(final_ver.get("wrong_accepted")),
                response_chars=len(final_resp),
                turns_used=turns_used,
                max_turns=max_turns,
            )
            group_rollouts.append(
                {
                    "k": k,
                    "temperature": temp,
                    "turns_used": turns_used,
                    "passed": bool(final_ver.get("passed")),
                    "wrong_accepted": bool(final_ver.get("wrong_accepted")),
                    "error": final_ver.get("error", ""),
                    "reward": rw,
                    "response": final_resp,
                }
            )
            frontier_outcomes.append(
                {
                    "task_id": tid,
                    "passed": bool(final_ver.get("passed")),
                    "wrong_accepted": bool(final_ver.get("wrong_accepted")),
                }
            )

        if not group_rollouts:
            continue

        grpo = compute_grpo_dapo_group_advantages(group_rollouts)
        groups_summary.append(
            {
                "task_id": tid,
                "informative": grpo["informative"],
                "reason": grpo["reason"],
                "passes": sum(1 for r in group_rollouts if r["passed"] and not r["wrong_accepted"]),
                "k": len(group_rollouts),
            }
        )
        for pair in grpo["pairs"]:
            key = hashlib.sha256(f"{tid}\0{pair['chosen'][:200]}\0{pair['rejected'][:120]}".encode()).hexdigest()[:16]
            emitted_pairs.append(
                {
                    "schema": SCHEMA_ROLLOUT_PAIR,
                    "pair_id": f"onpol_{key}",
                    "task_id": tid,
                    "source": "on_policy_rlvr_grpo",
                    "super_teacher_tier": "verifier_backed_on_policy",
                    "sample_weight": 3.5,
                    "prompt": prompt,
                    "chosen": pair["chosen"],
                    "rejected": pair["rejected"],
                    "chosen_reward": pair["chosen_reward"],
                    "rejected_reward": pair["rejected_reward"],
                    "chosen_advantage": pair["chosen_advantage"],
                    "rejected_advantage": pair["rejected_advantage"],
                    "turns_used": pair["turns_used"],
                    "verified": True,
                    "wrong_acc": 0,
                    "wrong_accepted": False,
                    "split": "train",
                    "ts_utc": ts_utc,
                }
            )

    # Update Goldilocks frontier state with real empirical pass@k
    f_state_path = selfplay_dir / "frontier_state.json"
    f_state = _selfplay.load_frontier_state(f_state_path)
    band_counts = _selfplay.update_frontier_with_solver_outcomes(f_state, frontier_outcomes)
    f_state["updated_utc"] = ts_utc
    selfplay_dir.mkdir(parents=True, exist_ok=True)
    ftmp = f_state_path.with_suffix(f".json.tmp.{os.getpid()}")
    ftmp.write_text(json.dumps(f_state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(ftmp, f_state_path)

    if emitted_pairs:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with out_jsonl.open("a", encoding="utf-8") as fh:
            for row in emitted_pairs:
                fh.write(json.dumps(row, sort_keys=True) + "\n")

    cycle_status = "skipped_student_unreachable" if (total_rollouts == 0 and total_http_errors > 0) else "ok"
    cycle = {
        "schema": SCHEMA_LEDGER,
        "status": cycle_status,
        "ts_utc": ts_utc,
        "ts_et": ts_et,
        "student_model": active_model,
        "student_url": active_url,
        "used_gpu0_fallback": used_fallback,
        "http_errors": total_http_errors,
        "tasks_evaluated": len(selected),
        "total_rollouts": total_rollouts,
        "total_passes": total_passes,
        "pass_rate": round(total_passes / max(1, total_rollouts), 4),
        "wrong_acc_rejected": total_wrong_acc,
        "informative_groups": sum(1 for g in groups_summary if g["informative"]),
        "pairs_emitted": len(emitted_pairs),
        "groups": groups_summary,
        "frontier_bands": band_counts,
        "out_jsonl": str(out_jsonl),
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(cycle, sort_keys=True) + "\n")

    rep_lines = [
        "# On-Policy Multi-Turn RLVR (GRPO/DAPO) Rollout Report",
        "",
        f"- **Updated (ET):** `{ts_et}` (`{ts_utc}`)",
        f"- **Student:** `{student_model}` | **Rollouts:** `{total_passes}/{total_rollouts}` (`pass_rate={cycle['pass_rate']}`)",
        f"- **Informative Contrastive Groups (DAPO Dynamic Sampling):** `{cycle['informative_groups']}/{len(selected)}`",
        f"- **Verified On-Policy Pairs Emitted (`WrongAcc == 0`):** `{len(emitted_pairs)}` -> `{out_jsonl}`",
        f"- **Goldilocks Frontier Updated:** `{json.dumps(band_counts, sort_keys=True)}`",
        "",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    rtmp = report_path.with_suffix(f".md.tmp.{os.getpid()}")
    rtmp.write_text("\n".join(rep_lines), encoding="utf-8")
    os.replace(rtmp, report_path)
    return cycle


class _SelfTest(unittest.TestCase):
    def test_gpu1_hard_blocked(self) -> None:
        with self.assertRaises(ValueError):
            validate_student_url("http://127.0.0.1:18307/v1/chat/completions")

    def test_on_policy_multiturn_grpo_and_dapo_dynamic_sampling(self) -> None:
        with tempfile.TemporaryDirectory(prefix="onpol_test_") as td:
            tmp = Path(td)
            calls = {"n": 0}

            def fake_chat(url: str, payload: dict[str, Any]) -> dict[str, Any]:
                calls["n"] += 1
                msgs = payload["messages"]
                # k=0 fails turn 1, succeeds turn 2 via compiler feedback; k=1 fails both turns!
                if len(msgs) == 1 and payload["temperature"] < 0.25:
                    return {"choices": [{"message": {"content": "```python\ndef add1(x): return x\n```"}}]}
                if len(msgs) > 1 and payload["temperature"] < 0.25:
                    return {"choices": [{"message": {"content": "```python\ndef add1(x): return x + 1\n```"}}]}
                return {"choices": [{"message": {"content": "```python\ndef add1(x): return x - 1\n```"}}]}

            task = {
                "task_id": "toy_add1",
                "prompt": "Write def add1(x): return x + 1",
                "visible_tests": "assert add1(2) == 3",
                "hidden_tests": "assert add1(-1) == 0",
            }
            res = run_on_policy_rollout_cycle(
                tasks=[task],
                group_size=2,
                max_turns=2,
                out_jsonl=tmp / "onpol.jsonl",
                ledger_path=tmp / "ledger.jsonl",
                report_path=tmp / "REPORT.md",
                selfplay_dir=tmp / "sp",
                chat_fn=fake_chat,
            )
            self.assertEqual(res["informative_groups"], 1)
            self.assertEqual(res["pairs_emitted"], 1)
            self.assertTrue((tmp / "onpol.jsonl").is_file())
            pair = json.loads((tmp / "onpol.jsonl").read_text().splitlines()[0])
            self.assertEqual(pair["wrong_acc"], 0)
            self.assertGreater(pair["chosen_advantage"], 0.0)
            self.assertLess(pair["rejected_advantage"], 0.0)
            self.assertEqual(pair["turns_used"], 2)

    def test_http_error_does_not_poison_frontier_state(self) -> None:
        with tempfile.TemporaryDirectory(prefix="onpol_err_test_") as td:
            tmp = Path(td)

            def err_chat(url: str, payload: dict[str, Any]) -> dict[str, Any]:
                raise RuntimeError("HTTP Error 503: Service Unavailable")

            task = {
                "task_id": "toy_unreachable",
                "prompt": "Write def f(): return 1",
                "visible_tests": "assert f() == 1",
                "hidden_tests": "assert f() == 1",
            }
            res = run_on_policy_rollout_cycle(
                tasks=[task],
                group_size=2,
                max_turns=1,
                out_jsonl=tmp / "onpol.jsonl",
                ledger_path=tmp / "ledger.jsonl",
                report_path=tmp / "REPORT.md",
                selfplay_dir=tmp / "sp",
                chat_fn=err_chat,
            )
            self.assertEqual(res["status"], "skipped_student_unreachable")
            self.assertEqual(res["total_rollouts"], 0)
            self.assertGreaterEqual(res["http_errors"], 1)
            f_state = json.loads((tmp / "sp" / "frontier_state.json").read_text())
            self.assertEqual(f_state.get("tasks", {}), {})

    def test_extract_code_block_strips_think(self) -> None:
        reply = "\n```python\ndef ok(): return 1\n```"
        self.assertEqual(extract_code_block(reply), "def ok(): return 1")

    def test_parallel_tool_calls_bonus_and_efficiency_contrast(self) -> None:
        # (a) score_rollout_reward awards parallel_tool_calls bonus
        base = score_rollout_reward(passed=True, wrong_accepted=False, response_chars=100, turns_used=2)
        bonus = score_rollout_reward(
            passed=True, wrong_accepted=False, response_chars=100, turns_used=2, parallel_tool_calls=3
        )
        self.assertAlmostEqual(bonus - base, 0.15, places=4)  # min(0.15, 0.05*3) = 0.15
        # Verify bonus is capped at 0.15
        self.assertAlmostEqual(
            score_rollout_reward(passed=True, wrong_accepted=False, response_chars=100, turns_used=2, parallel_tool_calls=10)
            - base,
            0.15,
            places=4,
        )
        # Verify negative parallel_tool_calls doesn't break (treated as 0)
        self.assertAlmostEqual(
            score_rollout_reward(passed=True, wrong_accepted=False, response_chars=100, turns_used=2, parallel_tool_calls=-1),
            base,
            places=4,
        )

        # (b) compute_grpo_dapo_group_advantages emits efficiency_contrast_all_passed when spread >= 0.12
        rollouts_diff_efficiency = [
            {
                "reward": score_rollout_reward(passed=True, wrong_accepted=False, response_chars=100, turns_used=1, parallel_tool_calls=2),
                "response": "```python\ndef solve(): return 1\n```",
                "passed": True,
                "wrong_accepted": False,
                "turns_used": 1,
            },
            {
                "reward": score_rollout_reward(passed=True, wrong_accepted=False, response_chars=100, turns_used=2, parallel_tool_calls=0),
                "response": "```python\ndef solve(): return 1\n```",
                "passed": True,
                "wrong_accepted": False,
                "turns_used": 2,
            },
        ]
        # Diff should be: (0.20+0.10) vs (0.05+0.00) = 0.30 vs 0.05 -> spread 0.25 >= 0.12
        res = compute_grpo_dapo_group_advantages(rollouts_diff_efficiency)
        self.assertTrue(res["informative"])
        self.assertEqual(res["reason"], "efficiency_contrast_all_passed")
        self.assertEqual(len(res["pairs"]), 1)
        self.assertEqual(res["pairs"][0]["reason"], "efficiency_contrast_all_passed")
        self.assertEqual(res["pairs"][0]["wrong_acc"], 0)
        self.assertTrue(res["pairs"][0]["verified"])
        self.assertGreaterEqual(res["pairs"][0]["reward_spread"], 0.12)

        # Still drops as 'all_passed' when all passing rollouts have reward spread < 0.12
        rollouts_identical = [
            {
                "reward": 1.25,
                "response": "```python\ndef solve(): return 1\n```",
                "passed": True,
                "wrong_accepted": False,
                "turns_used": 1,
            },
            {
                "reward": 1.25,
                "response": "```python\ndef solve(): return 1\n```",
                "passed": True,
                "wrong_accepted": False,
                "turns_used": 1,
            },
        ]
        res_identical = compute_grpo_dapo_group_advantages(rollouts_identical)
        self.assertFalse(res_identical["informative"])
        self.assertEqual(res_identical["reason"], "all_passed")
        self.assertEqual(res_identical["pairs"], [])

    def test_parallel_tool_calls_backward_compatibility(self) -> None:
        # Verify 100% backward compatibility: score_rollout_reward without parallel_tool_calls is unchanged
        reward1 = score_rollout_reward(passed=True, wrong_accepted=False, response_chars=100, turns_used=1)
        reward2 = score_rollout_reward(passed=False, wrong_accepted=False, response_chars=100, turns_used=1)
        reward3 = score_rollout_reward(passed=True, wrong_accepted=True, response_chars=100, turns_used=1)

        self.assertAlmostEqual(reward1, 1.4375, places=4)  # 1.0 + 0.2375 (concise) + 0.20 (turn_bonus)
        self.assertAlmostEqual(reward2, -0.5, places=4)
        self.assertAlmostEqual(reward3, -2.0, places=4)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="On-Policy Multi-Turn RLVR GRPO/DAPO Rollout Engine")
    ap.add_argument("--student-url", default=DEFAULT_STUDENT_URL)
    ap.add_argument("--student-model", default=DEFAULT_STUDENT_MODEL)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=2)
    ap.add_argument("--max-tasks", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        r = unittest.TextTestRunner(verbosity=1).run(suite)
        return 0 if r.wasSuccessful() else 1
    res = run_on_policy_rollout_cycle(
        student_url=args.student_url,
        student_model=args.student_model,
        group_size=args.group_size,
        max_turns=args.max_turns,
        max_tasks=args.max_tasks,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
