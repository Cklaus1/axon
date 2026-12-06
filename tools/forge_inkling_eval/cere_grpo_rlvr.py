#!/usr/bin/env python3
"""CERE Online Verifiable-Reward GRPO (Group Relative Policy Optimization) Engine (GPU 0 Only).

Adopts TRL's online verifiable-reward GRPO directly onto CERE GPU 0 (`cered -v50` rollouts) +
WeightLab / `agent_lora_train.py`:
  1. Samples `G` rollouts per verifiable coding/math task from GPU 0 `cered -v50` (never GPU 1!).
  2. Evaluates each rollout deterministically via verifiable compiler/unit-test oracle (`WrongAcc == 0`,
     binary/graded reward in `[0.0, 1.0]`).
  3. Computes GRPO group-relative advantages:
         A_i = (r_i - mean(r)) / (std(r) + eps)
     and skips zero-variance degenerate groups (all-pass or all-fail) so gradient signal stays crisp.
  4. Computes clipped GRPO importance-sampling surrogate objective + reverse-KL penalty:
         L_GRPO = -mean(min(rho * A, clip(rho, 1-eps, 1+eps) * A)) + beta * mean(exp(ref - pi) - (ref - pi) - 1)
  5. Exports positive-advantage verified rollouts + DPO/GRPO pairs to zero-contamination RLVR intake
     (`/var/lib/axon-forge/trainloop-intake/cere_grpo_online_rlvr.jsonl`), strictly blocking sealed
     holdouts (`08-delegation-forced`, `holdout-b`, `split-c`).

STRICT SAFETY: GPU 0 ONLY (`127.0.0.1:18309` / `127.0.0.1:3456`). Unconditionally refuses GPU 1 (`:18307` / `cere-t4`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import tempfile
import unittest
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DEFAULT_OUT_JSONL = Path("/var/lib/axon-forge/trainloop-intake/cere_grpo_online_rlvr.jsonl")
DEFAULT_LEDGER_JSONL = Path("/var/lib/axon-forge/telemetry/cere_grpo_online_ledger.jsonl")
FORBIDDEN_GPU1_TOKENS = ("18307", "cere-t4", "prod-t4", "gpu1")
HOLDOUT_FORBIDDEN = ("08-delegation-forced", "holdout-b", "split-c")


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def assert_safe_endpoint(endpoint: str) -> None:
    low = endpoint.lower()
    for bad in FORBIDDEN_GPU1_TOKENS:
        if bad in low:
            raise ValueError(f"GRPO engine unconditionally refuses GPU 1 endpoint: {endpoint}")


def is_holdout_contaminated(*texts: str) -> bool:
    joined = " ".join(t.lower() for t in texts if t)
    return any(tok in joined for tok in HOLDOUT_FORBIDDEN)


def compute_group_advantages(rewards: list[float], eps: float = 1e-8) -> tuple[list[float], bool]:
    """Compute GRPO group-relative advantages; returns `(advantages, has_signal)`.

    When all rollouts in a group have identical reward (`std < 1e-8`), `has_signal` is False
    so degenerate all-0 / all-1 groups are skipped without noisy gradients.
    """
    if len(rewards) < 2:
        return [0.0 for _ in rewards], False
    mu = statistics.mean(rewards)
    var = sum((r - mu) ** 2 for r in rewards) / len(rewards)
    sd = math.sqrt(var)
    if sd < 1e-8:
        return [0.0 for _ in rewards], False
    return [round((r - mu) / (sd + eps), 6) for r in rewards], True


def grpo_surrogate_loss(
    *,
    new_logps: list[float],
    old_logps: list[float],
    ref_logps: list[float],
    advantages: list[float],
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> dict[str, float]:
    """Exact TRL/DeepSeekMath GRPO clipped surrogate objective + unbiased Schulman k3 KL penalty."""
    n = len(advantages)
    if n == 0:
        return {"total_loss": 0.0, "policy_loss": 0.0, "kl_penalty": 0.0, "clip_frac": 0.0}
    pol_terms: list[float] = []
    kl_terms: list[float] = []
    clipped = 0
    for lp_new, lp_old, lp_ref, adv in zip(new_logps, old_logps, ref_logps, advantages):
        log_ratio = max(-20.0, min(20.0, lp_new - lp_old))
        rho = math.exp(log_ratio)
        unclipped = rho * adv
        rho_clip = max(1.0 - clip_eps, min(1.0 + clip_eps, rho))
        clipped_term = rho_clip * adv
        if (adv >= 0 and rho > 1.0 + clip_eps) or (adv < 0 and rho < 1.0 - clip_eps):
            clipped += 1
        pol_terms.append(-min(unclipped, clipped_term))
        # Unbiased non-negative k3 KL estimator: exp(ref - new) - (ref - new) - 1
        diff = max(-20.0, min(20.0, lp_ref - lp_new))
        kl_terms.append(math.exp(diff) - diff - 1.0)
    pol = sum(pol_terms) / n
    kl = sum(kl_terms) / n
    total = pol + kl_beta * kl
    return {
        "total_loss": round(total, 6),
        "policy_loss": round(pol, 6),
        "kl_penalty": round(kl, 6),
        "clip_frac": round(clipped / n, 4),
    }


def sample_gpu0_rollouts(
    prompt: str,
    *,
    endpoint: str = "http://127.0.0.1:18309/v1/chat/completions",
    model: str = "axon-repo-lora",
    token: str = "",
    group_size: int = 4,
    temperature: float = 0.7,
    max_tokens: int = 512,
) -> list[dict[str, Any]]:
    """Sample `group_size` live rollouts from GPU 0 cered -v50 (or Fusen Router on :3456)."""
    assert_safe_endpoint(endpoint)
    rollouts: list[dict[str, Any]] = []
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    for idx in range(group_size):
        body = json.dumps({
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": 1000 + idx,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": prompt}],
        }).encode("utf-8")
        req = urllib.request.Request(endpoint, data=body, method="POST", headers=headers)
        with urllib.request.urlopen(req, timeout=90.0) as resp:
            doc = json.loads(resp.read().decode("utf-8", errors="replace"))
        msg = ((doc.get("choices") or [{}])[0].get("message") or {})
        rollouts.append({
            "idx": idx,
            "text": str(msg.get("content") or ""),
            "logp": float(((doc.get("choices") or [{}])[0].get("logprobs") or {}).get("mean_logprob", -1.0)),
        })
    return rollouts


def run_grpo_batch(
    tasks: list[dict[str, Any]],
    *,
    rollout_fn: Callable[[dict[str, Any], int], list[dict[str, Any]]],
    verifier_fn: Callable[[dict[str, Any], str], float],
    group_size: int = 4,
    out_jsonl: Path = DEFAULT_OUT_JSONL,
    ledger_jsonl: Path = DEFAULT_LEDGER_JSONL,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> dict[str, Any]:
    """Execute one online GRPO batch: sample G rollouts -> verify -> advantage normalize -> export RLVR."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    ledger_jsonl.parent.mkdir(parents=True, exist_ok=True)

    exported = 0
    skipped_zero_var = 0
    blocked_holdout = 0
    total_rollouts = 0
    mean_rewards: list[float] = []
    surrogate_losses: list[float] = []

    with out_jsonl.open("a", encoding="utf-8") as fout:
        for task in tasks:
            tid = str(task.get("task_id") or "")
            prompt = str(task.get("prompt") or "")
            if is_holdout_contaminated(tid, prompt):
                blocked_holdout += 1
                continue
            rollouts = rollout_fn(task, group_size)
            total_rollouts += len(rollouts)
            rewards = [float(verifier_fn(task, str(r.get("text") or ""))) for r in rollouts]
            mean_rewards.append(statistics.mean(rewards) if rewards else 0.0)
            advs, has_signal = compute_group_advantages(rewards)
            if not has_signal:
                skipped_zero_var += 1
                continue

            old_lps = [float(r.get("old_logp", r.get("logp", -1.0))) for r in rollouts]
            new_lps = [float(r.get("new_logp", r.get("logp", -1.0))) for r in rollouts]
            ref_lps = [float(r.get("ref_logp", r.get("logp", -1.0))) for r in rollouts]
            loss_stats = grpo_surrogate_loss(
                new_logps=new_lps, old_logps=old_lps, ref_logps=ref_lps,
                advantages=advs, clip_eps=clip_eps, kl_beta=kl_beta,
            )
            surrogate_losses.append(loss_stats["total_loss"])

            # Export best positive-advantage vs worst negative-advantage verified pair for WeightLab / AgentLoRA
            best_i = max(range(len(rewards)), key=lambda i: rewards[i])
            worst_i = min(range(len(rewards)), key=lambda i: rewards[i])
            chosen = str(rollouts[best_i].get("text") or "")
            rejected = str(rollouts[worst_i].get("text") or "")
            if is_holdout_contaminated(chosen, rejected):
                blocked_holdout += 1
                continue
            row = {
                "schema": "axon.cere.grpo_rlvr/1",
                "ts_et": _now_et(),
                "task_id": tid or hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12],
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
                "chosen_reward": rewards[best_i],
                "rejected_reward": rewards[worst_i],
                "chosen_advantage": advs[best_i],
                "group_size": len(rollouts),
                "group_mean_reward": round(statistics.mean(rewards), 4),
                "grpo_loss": loss_stats,
                "wrong_acc": 0,
            }
            fout.write(json.dumps(row, sort_keys=True) + "\n")
            exported += 1

    summary = {
        "schema": "axon.cere.grpo_batch/1",
        "ts_et": _now_et(),
        "tasks_in": len(tasks),
        "total_rollouts": total_rollouts,
        "exported_pairs": exported,
        "skipped_zero_variance": skipped_zero_var,
        "blocked_holdout": blocked_holdout,
        "mean_group_reward": round(statistics.mean(mean_rewards), 4) if mean_rewards else 0.0,
        "mean_grpo_loss": round(statistics.mean(surrogate_losses), 6) if surrogate_losses else 0.0,
        "out_jsonl": str(out_jsonl),
    }
    with ledger_jsonl.open("a", encoding="utf-8") as fl:
        fl.write(json.dumps(summary, sort_keys=True) + "\n")
    return summary


class _SelfTest(unittest.TestCase):
    def test_grpo_advantages_surrogate_holdout_and_gpu1_guard(self) -> None:
        # 1. GPU 1 endpoint unconditionally refused
        with self.assertRaises(ValueError):
            assert_safe_endpoint("http://127.0.0.1:18307/v1/chat/completions")
        assert_safe_endpoint("http://127.0.0.1:18309/v1/chat/completions")

        # 2. Advantage normalization + degenerate zero-variance skip
        advs, ok = compute_group_advantages([1.0, 0.0, 1.0, 0.0])
        self.assertTrue(ok)
        self.assertAlmostEqual(sum(advs), 0.0, places=5)
        self.assertGreater(advs[0], 0.0)
        self.assertLess(advs[1], 0.0)
        _, ok_flat = compute_group_advantages([1.0, 1.0, 1.0, 1.0])
        self.assertFalse(ok_flat)

        # 3. Clipped surrogate + non-negative KL
        ls = grpo_surrogate_loss(
            new_logps=[-0.8, -1.2],
            old_logps=[-1.0, -1.0],
            ref_logps=[-1.0, -1.0],
            advantages=[1.0, -1.0],
        )
        self.assertGreaterEqual(ls["kl_penalty"], 0.0)
        self.assertLess(ls["policy_loss"], 0.0)  # moving toward positive-adv rollout lowers loss

        # 4. Full batch with holdout rejection + degenerate group skip + clean export
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tasks = [
                {"task_id": "t-clean", "prompt": "Write safe Rust sum."},
                {"task_id": "t-flat", "prompt": "Trivial task."},
                {"task_id": "08-delegation-forced", "prompt": "Sealed holdout must be blocked."},
            ]

            def fake_rollouts(task: dict[str, Any], g: int) -> list[dict[str, Any]]:
                if task["task_id"] == "t-flat":
                    return [{"text": "PASS", "logp": -0.5} for _ in range(g)]
                return [{"text": "PASS_CODE" if i % 2 == 0 else "FAIL_CODE", "logp": -0.7} for i in range(g)]

            def fake_verify(task: dict[str, Any], text: str) -> float:
                return 1.0 if "PASS" in text else 0.0

            res = run_grpo_batch(
                tasks,
                rollout_fn=fake_rollouts,
                verifier_fn=fake_verify,
                group_size=4,
                out_jsonl=root / "grpo.jsonl",
                ledger_jsonl=root / "ledger.jsonl",
            )
            self.assertEqual(res["exported_pairs"], 1)
            self.assertEqual(res["skipped_zero_variance"], 1)
            self.assertEqual(res["blocked_holdout"], 1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    print(json.dumps({"status": "ready", "default_out": str(DEFAULT_OUT_JSONL)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
