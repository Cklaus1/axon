#!/usr/bin/env python3
"""
weightlab_v4_rsi.py — Wave 4 Pillar 6: Two-Speed WeightLab v4 Continuous
Self-Improvement, items #351-#360 (pure stdlib; torch optional, zero GPU
required for tests).

Companion to `loopgate_rsi_runner.py` / `fusen_tier0_v4.py`. Every class is
opt-in and side-effect free unless handed a path / callable, so the existing
WeightLab (:18495, GPU 0 ONLY) behaviour is untouched.

  #351 MultiLoraHotSwapRegistry        per-repo rank-4 EditSwap adapters, <2ms swap
                                       routing, LRU residency, atomic rollback
  #352 ExecutionVerifiedRLVRRewarder   GRPO/RLVR reward from real compile/test exit
                                       codes, pass ratio, latency bonus, WrongAcc==0 veto
  #353 ForgettingCanaryPromotionGate   200+ probe canary + Brier/ECE/WrongAcc==0 hard
                                       gate with atomic symlink rollback plan
  #354 HardNegativeCurriculumSampler   multi-file error->recovery chains & Sonnet-
                                       rescued shadow failures upweighted 3x
  #355 RecoveryToContrastiveConverter  tool_error_to_success -> SFT clean-recovery +
                                       DPO chosen/rejected batches, secret redaction
  #356 QatLoraToNvfp4MergePlanner      QAT-LoRA merge validation, <0.2% quant budget,
                                       versioned checkpoint manifest
  #357 VramBudgetedTrainConfig         8-bit AdamW + grad checkpointing + GaLore rank
                                       selector, GPU-0 training VRAM <18 GB beside CERE KV
  #358 FlywheelHyperparamBandit        UCB/Thompson over rank {4,8,16}, lr, DPO beta
                                       from rolling rsi_cycle_ledger velocity
  #359 FrontierTeacherDistillSelector highest-value Sonnet/Opus shadow-pair
                                       trajectories for weekly distillation
  #360 CompoundingVelocityTracker      Δpass@1/week, Δlocal_tier0_%/week, Δbrier/week,
                                       Δ$/task/week from rsi_cycle_ledger.jsonl

CLI:  python3 weightlab_v4_rsi.py --summary | --self-test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import tempfile
import time
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any, Callable, Iterable

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

WEIGHTLAB_PORT = 18495                 # WeightLab daemon, GPU 0 ONLY
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_ADAPTERS_DIR = Path("/var/lib/axon-forge/adapters")
LEDGER_NAME = "rsi_cycle_ledger.jsonl"

SWAP_BUDGET_MS = 2.0                   # #351
MIN_CANARY_PROBES = 200                # #353
HARD_NEG_WEIGHT = 3.0                  # #354
TRIVIAL_WEIGHT = 1.0                   # #354
QUANT_DEGRADATION_BUDGET = 0.002       # #356 (0.2%)
TRAIN_VRAM_BUDGET_GB = 18.0            # #357
CERE_KV_RESERVE_GB = 6.0               # #357 live CERE KV cache on GPU 0
GPU0_TOTAL_GB = 96.0                   # RTX PRO 6000
BANDIT_ARMS_RANK = (4, 8, 16)          # #358
BANDIT_ARMS_LR = (1e-5, 5e-5, 1e-4)    # #358
BANDIT_ARMS_DPO_BETA = (0.05, 0.1, 0.3)  # #358
TEACHERS = ("claude-opus-4-6", "claude-sonnet-4-6")  # #359
DISTILL_TARGETS = ("inkling-2-mini", "qwen3.5-4b")   # #359

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("aws_key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("anthropic_key", re.compile(r"sk-ant-[A-Za-z0-9_\-]{10,}")),
    ("openai_key", re.compile(r"sk-[A-Za-z0-9]{20,}")),
    ("github_token", re.compile(r"ghp_[A-Za-z0-9]{20,}")),
    ("slack_token", re.compile(r"xox[baprs]-[A-Za-z0-9\-]{10,}")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("bearer_jwt", re.compile(r"eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{5,}")),
    ("password_assign", re.compile(r"(?i)\b(password|passwd|secret|api_key|token)\s*[=:]\s*\S{6,}")),
)

ITEMS = {
    "351": "MultiLoraHotSwapRegistry", "352": "ExecutionVerifiedRLVRRewarder",
    "353": "ForgettingCanaryPromotionGate", "354": "HardNegativeCurriculumSampler",
    "355": "RecoveryToContrastiveConverter", "356": "QatLoraToNvfp4MergePlanner",
    "357": "VramBudgetedTrainConfig", "358": "FlywheelHyperparamBandit",
    "359": "FrontierTeacherDistillSelector", "360": "CompoundingVelocityTracker",
}


def _stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _mean(values: Iterable[float]) -> float:
    data = [float(v) for v in values]
    return sum(data) / len(data) if data else 0.0


def _median(values: Iterable[float]) -> float:
    data = sorted(float(v) for v in values)
    if not data:
        return 0.0
    mid = len(data) // 2
    return data[mid] if len(data) % 2 else (data[mid - 1] + data[mid]) / 2.0


def _redact_secrets(text: str) -> tuple[str, int]:
    """Replace secret-looking substrings; return (redacted_text, n_replacements)."""
    n = 0
    for label, pat in SECRET_PATTERNS:
        text, hits = pat.subn(f"[REDACTED:{label}]", text)
        n += hits
    return text, n


def _find_secrets(text: str) -> list[str]:
    return [label for label, pat in SECRET_PATTERNS if pat.search(text)]


def _read_jsonl(path: Path, max_rows: int = 5000) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not Path(path).exists():
        return rows
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
                if len(rows) >= max_rows:
                    break
    return rows


def _parse_ts(ts: str) -> float | None:
    """Parse ISO-8601 (…Z or offset) to epoch seconds; None on failure."""
    if not isinstance(ts, str) or not ts:
        return None
    import datetime as _dt
    try:
        return _dt.datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


# ===========================================================================
# #351 — MultiLoraHotSwapRegistry
# ===========================================================================

class MultiLoraHotSwapRegistry:
    """#351: per-repo rank-4 EditSwap adapter registry with <2ms swap routing.

    Adapters are registered per repo (`rank` must be 4 for the hot-swap fast
    path), residency is LRU-bounded (`max_resident`), and `route(repo)` returns
    the active adapter plus measured swap time. Every swap is recorded so
    `swap_p99_ms` can be gated against `SWAP_BUDGET_MS`; `rollback(repo)`
    atomically restores the previous adapter (or none).
    """

    def __init__(self, max_resident: int = 8, swap_budget_ms: float = SWAP_BUDGET_MS,
                 clock: Callable[[], float] = time.perf_counter) -> None:
        if max_resident < 1:
            raise ValueError("max_resident must be >= 1")
        self.max_resident = max_resident
        self.swap_budget_ms = swap_budget_ms
        self._clock = clock
        self._adapters: dict[str, dict[str, Any]] = {}       # adapter_id -> meta
        self._active: dict[str, str | None] = {}             # repo -> adapter_id
        self._history: dict[str, list[str | None]] = {}      # repo -> prior active ids
        self._resident: OrderedDict[str, float] = OrderedDict()  # adapter_id -> last_use
        self._swap_times: dict[str, deque[float]] = {}       # repo -> swap ms history

    def register(self, *, adapter_id: str, repo: str, rank: int = 4,
                 sha256: str | None = None, path: str | None = None) -> dict[str, Any]:
        if rank != 4:
            raise ValueError(f"hot-swap adapters must be rank 4, got {rank}")
        self._adapters[adapter_id] = {
            "adapter_id": adapter_id, "repo": repo, "rank": rank,
            "sha256": sha256 or _stable_hash(adapter_id)[:16], "path": path,
        }
        return self._adapters[adapter_id]

    def _evict(self) -> list[str]:
        evicted = []
        active_ids = {v for v in self._active.values() if v}
        while len(self._resident) > self.max_resident:
            victim = next((aid for aid in self._resident if aid not in active_ids), None)
            if victim is None:
                break
            del self._resident[victim]
            evicted.append(victim)
        return evicted

    def swap(self, repo: str, adapter_id: str | None) -> dict[str, Any]:
        """Route `repo` to `adapter_id` (None = base model); measures swap time."""
        if adapter_id is not None and adapter_id not in self._adapters:
            raise KeyError(f"unknown adapter: {adapter_id}")
        if adapter_id is not None and self._adapters[adapter_id]["repo"] != repo:
            raise ValueError(f"adapter {adapter_id} belongs to another repo")
        t0 = self._clock()
        prev = self._active.get(repo)
        self._history.setdefault(repo, []).append(prev)
        self._active[repo] = adapter_id
        if adapter_id is not None:
            self._resident.pop(adapter_id, None)
            self._resident[adapter_id] = self._clock()
        evicted = self._evict()
        swap_ms = (self._clock() - t0) * 1000.0
        self._swap_times.setdefault(repo, deque(maxlen=256)).append(swap_ms)
        return {"repo": repo, "adapter_id": adapter_id, "previous": prev,
                "swap_ms": swap_ms, "within_budget": swap_ms <= self.swap_budget_ms,
                "evicted": evicted}

    def route(self, repo: str) -> dict[str, Any]:
        """Hot path: resolve the active adapter for a repo (counts as a swap)."""
        return self.swap(repo, self._active.get(repo))

    def rollback(self, repo: str) -> dict[str, Any]:
        """Atomically restore the previous active adapter for `repo`."""
        hist = self._history.get(repo) or []
        prev = hist.pop() if hist else None
        cur = self._active.get(repo)
        self._active[repo] = prev
        if prev is not None:
            self._resident.pop(prev, None)
            self._resident[prev] = self._clock()
        return {"repo": repo, "rolled_back_from": cur, "active": prev,
                "rolled_back": prev != cur}

    def active(self, repo: str) -> str | None:
        return self._active.get(repo)

    def resident(self) -> list[str]:
        return list(self._resident.keys())

    def swap_p99_ms(self, repo: str | None = None) -> float:
        vals: list[float] = []
        for r, dq in self._swap_times.items():
            if repo is None or r == repo:
                vals.extend(dq)
        if not vals:
            return 0.0
        vals.sort()
        return vals[max(0, math.ceil(0.99 * len(vals)) - 1)]

    def stats(self) -> dict[str, Any]:
        return {"repos": len(self._active), "adapters": len(self._adapters),
                "resident": len(self._resident), "swap_p99_ms": self.swap_p99_ms(),
                "within_budget": self.swap_p99_ms() <= self.swap_budget_ms}


# ===========================================================================
# #352 — ExecutionVerifiedRLVRRewarder
# ===========================================================================

class ExecutionVerifiedRLVRRewarder:
    """#352: GRPO/RLVR reward from *real* execution, never self-report.

    Reward = compile gate (hard) + test pass ratio + capped latency bonus,
    with a hard veto: any `wrong_accepted` sample in the rollout group zeroes
    every reward in the group (WrongAcc == 0 invariant) and flags the group.
    Group-relative advantages (GRPO) are computed over verified rewards.
    """

    def __init__(self, latency_target_ms: float = 2000.0,
                 latency_bonus_max: float = 0.1) -> None:
        self.latency_target_ms = latency_target_ms
        self.latency_bonus_max = latency_bonus_max

    def score_sample(self, sample: dict[str, Any]) -> dict[str, Any]:
        compile_rc = int(sample.get("compile_rc", 1))
        test_rc = int(sample.get("test_rc", 1))
        passed = int(sample.get("tests_passed", 0))
        total = int(sample.get("tests_total", 0))
        wrong = bool(sample.get("wrong_accepted", False))
        latency_ms = float(sample.get("latency_ms", 0.0))
        if compile_rc != 0:
            return {"reward": 0.0, "compile_ok": False, "test_ok": False,
                    "pass_ratio": 0.0, "latency_bonus": 0.0,
                    "wrong_accepted": wrong, "vetoed": wrong}
        pass_ratio = (passed / total) if total > 0 else (1.0 if test_rc == 0 else 0.0)
        test_ok = test_rc == 0 and pass_ratio >= 1.0
        bonus = 0.0
        if test_ok and latency_ms > 0:
            bonus = self.latency_bonus_max * _clamp(
                1.0 - latency_ms / self.latency_target_ms, 0.0, 1.0)
        reward = 0.3 + 0.6 * pass_ratio + bonus if test_ok else 0.3 * pass_ratio
        return {"reward": round(reward, 6), "compile_ok": True, "test_ok": test_ok,
                "pass_ratio": round(pass_ratio, 6), "latency_bonus": round(bonus, 6),
                "wrong_accepted": wrong, "vetoed": wrong}

    def score_group(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        if not samples:
            return {"rewards": [], "advantages": [], "mean_reward": 0.0,
                    "wrong_acc": 0, "vetoed": False, "group_size": 0}
        scored = [self.score_sample(s) for s in samples]
        wrong_acc = sum(1 for s in scored if s["wrong_accepted"])
        vetoed = wrong_acc > 0
        rewards = [0.0 if vetoed else s["reward"] for s in scored]
        mean = _mean(rewards)
        var = _mean((r - mean) ** 2 for r in rewards)
        std = math.sqrt(var)
        adv = [0.0 if vetoed or std < 1e-9 else (r - mean) / std for r in rewards]
        return {"rewards": rewards, "advantages": [round(a, 6) for a in adv],
                "mean_reward": round(mean, 6), "wrong_acc": wrong_acc,
                "vetoed": vetoed, "group_size": len(samples)}


# ===========================================================================
# #353 — ForgettingCanaryPromotionGate
# ===========================================================================

class ForgettingCanaryPromotionGate:
    """#353: 200+ probe forgetting canary + Brier/ECE/WrongAcc==0 hard gate.

    All checks are hard: too few probes, any canary regression beyond
    `max_canary_drop`, Brier not improving, ECE regressing, or any wrong
    acceptance blocks promotion. On block, `plan["rollback"]` is an atomic
    symlink swap (`ln -sfn previous && mv -Tf`) back to the prior adapter.
    """

    def __init__(self, min_probes: int = MIN_CANARY_PROBES,
                 max_canary_drop: float = 0.02) -> None:
        self.min_probes = min_probes
        self.max_canary_drop = max_canary_drop

    @staticmethod
    def brier(probes: list[dict[str, Any]]) -> float:
        if not probes:
            return 1.0
        return _mean((float(p["conf"]) - (1.0 if p["correct"] else 0.0)) ** 2
                     for p in probes)

    @staticmethod
    def ece(probes: list[dict[str, Any]], bins: int = 10) -> float:
        if not probes:
            return 1.0
        total = len(probes)
        acc = 0.0
        for i in range(bins):
            lo, hi = i / bins, (i + 1) / bins
            bucket = [p for p in probes if (lo <= float(p["conf"]) < hi)
                      or (hi == 1.0 and float(p["conf"]) == 1.0)]
            if not bucket:
                continue
            n = len(bucket)
            conf = _mean(float(p["conf"]) for p in bucket)
            acc += (n / total) * abs(conf - _mean(1.0 if p["correct"] else 0.0
                                                  for p in bucket))
        return acc

    def evaluate(self, *, adapter_id: str, symlink: str,
                 previous_adapter: str | None,
                 probes_before: list[dict[str, Any]],
                 probes_after: list[dict[str, Any]],
                 wrong_acc: int) -> dict[str, Any]:
        reasons: list[str] = []
        n_before, n_after = len(probes_before), len(probes_after)
        if n_before < self.min_probes or n_after < self.min_probes:
            reasons.append(f"insufficient_probes (before={n_before}, after={n_after}, "
                           f"min={self.min_probes})")
        acc_before = _mean(1.0 if p["correct"] else 0.0 for p in probes_before)
        acc_after = _mean(1.0 if p["correct"] else 0.0 for p in probes_after)
        canary_drop = acc_before - acc_after
        brier_before, brier_after = self.brier(probes_before), self.brier(probes_after)
        ece_before, ece_after = self.ece(probes_before), self.ece(probes_after)
        if canary_drop > self.max_canary_drop:
            reasons.append(f"canary_regression ({acc_before:.4f} -> {acc_after:.4f})")
        if brier_after >= brier_before:
            reasons.append(f"brier_not_improved ({brier_before:.4f} -> {brier_after:.4f})")
        if ece_after > ece_before:
            reasons.append(f"ece_regressed ({ece_before:.4f} -> {ece_after:.4f})")
        if int(wrong_acc) != 0:
            reasons.append(f"wrong_acc={wrong_acc} > 0")
        passed = not reasons
        link_dir = os.path.dirname(symlink) or "."
        rollback = {
            "target": previous_adapter,
            "steps": [
                f"ln -sfn {previous_adapter} {symlink}.new",
                f"mv -Tf {symlink}.new {symlink}",
            ],
            "link_dir": link_dir,
            "atomic": True,
        } if previous_adapter is not None else {"target": None, "steps": [],
                                                 "link_dir": link_dir, "atomic": False}
        return {
            "adapter_id": adapter_id, "passed": passed, "reasons": reasons,
            "probes_before": n_before, "probes_after": n_after,
            "canary_acc_before": round(acc_before, 6),
            "canary_acc_after": round(acc_after, 6),
            "canary_drop": round(canary_drop, 6),
            "brier_before": round(brier_before, 6), "brier_after": round(brier_after, 6),
            "ece_before": round(ece_before, 6), "ece_after": round(ece_after, 6),
            "wrong_acc": int(wrong_acc),
            "plan": {"promote": (f"ln -sfn {adapter_id} {symlink}.new",
                                 f"mv -Tf {symlink}.new {symlink}") if passed else (),
                     "rollback": rollback},
        }


# ===========================================================================
# #354 — HardNegativeCurriculumSampler
# ===========================================================================

class HardNegativeCurriculumSampler:
    """#354: upweight hard negatives 3x over trivial single-line successes.

    Hard = multi-file error->recovery chains (`files_touched >= 2` and
    `error_to_recovery`), and Sonnet-rescued shadow failures. Trivial =
    single-line successes with no error chain.
    """

    def __init__(self, hard_weight: float = HARD_NEG_WEIGHT,
                 trivial_weight: float = TRIVIAL_WEIGHT) -> None:
        self.hard_weight = hard_weight
        self.trivial_weight = trivial_weight

    @staticmethod
    def classify(example: dict[str, Any]) -> str:
        if example.get("shadow_rescued_by_sonnet"):
            return "hard_negative"
        if example.get("error_to_recovery") and int(example.get("files_touched", 1)) >= 2:
            return "hard_negative"
        if (example.get("error_to_recovery") or int(example.get("files_touched", 1)) >= 2
                or example.get("shadow_rescued_by_sonnet")):
            return "medium"
        return "trivial"

    def weight(self, example: dict[str, Any]) -> float:
        return {"hard_negative": self.hard_weight, "medium": (
            (self.hard_weight + self.trivial_weight) / 2.0),
            "trivial": self.trivial_weight}[self.classify(example)]

    def sample(self, examples: list[dict[str, Any]], k: int,
               rng: random.Random | None = None) -> list[dict[str, Any]]:
        if k <= 0 or not examples:
            return []
        rng = rng or random.Random(1337)
        weights = [self.weight(e) for e in examples]
        picked: list[dict[str, Any]] = []
        pool = list(range(len(examples)))
        wpool = list(weights)
        for _ in range(min(k, len(examples))):
            total = sum(wpool)
            if total <= 0:
                break
            r = rng.random() * total
            acc, idx = 0.0, 0
            for i, w in enumerate(wpool):
                acc += w
                if r <= acc:
                    idx = i
                    break
            picked.append(examples[pool[idx]])
            pool.pop(idx)
            wpool.pop(idx)
        return picked

    def stats(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        counts = {"hard_negative": 0, "medium": 0, "trivial": 0}
        for e in examples:
            counts[self.classify(e)] += 1
        return {"total": len(examples), **counts,
                "hard_share": round(counts["hard_negative"] / len(examples), 6)
                if examples else 0.0}


# ===========================================================================
# #355 — RecoveryToContrastiveConverter
# ===========================================================================

class RecoveryToContrastiveConverter:
    """#355: tool_error_to_success trajectories -> SFT + DPO batches.

    Each trajectory with an error->success chain yields one SFT example
    (clean recovery: the successful steps only, secrets redacted) and one DPO
    pair (chosen = recovery path, rejected = the failing pre-error path).
    Any trajectory whose output still matches a secret pattern after redaction
    is quarantined, never emitted.
    """

    def __init__(self, min_error_steps: int = 1) -> None:
        self.min_error_steps = min_error_steps

    @staticmethod
    def _is_error(step: dict[str, Any]) -> bool:
        return bool(step.get("is_error")) or int(step.get("exit_code", 0)) != 0

    def _clean(self, steps: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        out, n = [], 0
        for s in steps:
            text = str(s.get("content", ""))
            red, hits = _redact_secrets(text)
            n += hits
            out.append({**s, "content": red})
        return out, n

    def convert(self, trajectories: list[dict[str, Any]]) -> dict[str, Any]:
        sft: list[dict[str, Any]] = []
        dpo: list[dict[str, Any]] = []
        quarantined: list[str] = []
        redactions = 0
        for traj in trajectories:
            steps = traj.get("steps") or []
            if not steps or not self._is_error(steps[0]):
                continue
            split = next((i for i, s in enumerate(steps) if not self._is_error(s)), None)
            if split is None or split < self.min_error_steps:
                continue
            failing, recovery = steps[:split], steps[split:]
            if self._is_error(recovery[-1]):
                continue  # trajectory never reached success
            clean_recovery, n_red = self._clean(recovery)
            redactions += n_red
            tid = str(traj.get("trajectory_id") or _stable_hash(json.dumps(traj))[:16])
            joined = "\n".join(str(s.get("content", "")) for s in clean_recovery)
            if _find_secrets(joined):
                quarantined.append(tid)
                continue
            sft.append({"trajectory_id": tid, "kind": "clean_recovery",
                        "messages": clean_recovery})
            clean_failing, n_red2 = self._clean(failing)
            redactions += n_red2
            dpo.append({"trajectory_id": tid,
                        "prompt": str(traj.get("prompt", "")),
                        "chosen": clean_recovery, "rejected": clean_failing})
        return {"sft_batch": sft, "dpo_batch": dpo,
                "quarantined": quarantined, "redactions": redactions,
                "converted": len(sft)}


# ===========================================================================
# #356 — QatLoraToNvfp4MergePlanner
# ===========================================================================

class QatLoraToNvfp4MergePlanner:
    """#356: validate QAT-LoRA merges, enforce <0.2% quant degradation budget.

    `degradation_pct` is measured accuracy loss of the NVFP4-merged checkpoint
    versus the FP16 merge; anything at or above the budget is refused. A
    passing plan emits a versioned manifest (schema `weightlab.nvfp4.checkpoint/1`)
    with content hash.
    """

    def __init__(self, budget: float = QUANT_DEGRADATION_BUDGET,
                 expected_rank: int = 4) -> None:
        self.budget = budget
        self.expected_rank = expected_rank

    def validate(self, merge: dict[str, Any]) -> list[str]:
        problems: list[str] = []
        if int(merge.get("rank", -1)) != self.expected_rank:
            problems.append(f"rank {merge.get('rank')} != {self.expected_rank}")
        if not merge.get("qat"):
            problems.append("not QAT-trained")
        if not merge.get("lora_a_sha256") or not merge.get("lora_b_sha256"):
            problems.append("missing LoRA weight hashes")
        scale = merge.get("quant_scale")
        if scale is None or float(scale) <= 0:
            problems.append("missing/non-positive quant_scale")
        if merge.get("base_model") is None:
            problems.append("missing base_model")
        return problems

    def plan(self, merge: dict[str, Any]) -> dict[str, Any]:
        problems = self.validate(merge)
        acc_fp16 = float(merge.get("acc_fp16", 0.0))
        acc_nvfp4 = float(merge.get("acc_nvfp4", 0.0))
        degradation = (acc_fp16 - acc_nvfp4) / acc_fp16 if acc_fp16 > 0 else 1.0
        within_budget = degradation < self.budget
        ok = not problems and within_budget
        out: dict[str, Any] = {
            "ok": ok, "problems": problems,
            "degradation": round(degradation, 8),
            "degradation_pct": round(100.0 * degradation, 6),
            "budget_pct": round(100.0 * self.budget, 6),
            "within_budget": within_budget,
        }
        if ok:
            version = int(merge.get("version", 1))
            manifest = {
                "schema": "weightlab.nvfp4.checkpoint/1",
                "name": merge.get("name", "inkling-nvfp4"),
                "version": f"v{version}",
                "base_model": merge["base_model"],
                "format": "nvfp4",
                "lora_a_sha256": merge["lora_a_sha256"],
                "lora_b_sha256": merge["lora_b_sha256"],
                "quant_scale": float(merge["quant_scale"]),
                "degradation_pct": out["degradation_pct"],
            }
            manifest["content_sha256"] = _stable_hash(
                json.dumps(manifest, sort_keys=True))[:32]
            out["manifest"] = manifest
        else:
            out["manifest"] = None
        return out


# ===========================================================================
# #357 — VramBudgetedTrainConfig
# ===========================================================================

class VramBudgetedTrainConfig:
    """#357: keep GPU-0 training VRAM strictly < 18 GB beside the live CERE KV cache.

    Models the training footprint (weights + optimizer + activations) with
    8-bit AdamW, gradient checkpointing and GaLore projection, and selects the
    largest GaLore rank that fits the budget. `build()` refuses any config that
    would breach the budget or the CERE KV reserve.
    """

    BYTES_PER_PARAM_FP16 = 2
    OPT_BYTES_8BIT = 3          # 8-bit AdamW: exp_avg + exp_avg_sq + master (fp8/8/8-bit scale)
    OPT_BYTES_32BIT = 12        # fp32 AdamW: exp_avg + exp_avg_sq + master
    GALORE_OVERHEAD = 1.25      # projected grad buffers

    def __init__(self, vram_budget_gb: float = TRAIN_VRAM_BUDGET_GB,
                 cere_kv_reserve_gb: float = CERE_KV_RESERVE_GB,
                 gpu_total_gb: float = GPU0_TOTAL_GB) -> None:
        self.vram_budget_gb = vram_budget_gb
        self.cere_kv_reserve_gb = cere_kv_reserve_gb
        self.gpu_total_gb = gpu_total_gb

    @staticmethod
    def _gb(nbytes: float) -> float:
        return nbytes / (1024 ** 3)

    def estimate(self, *, params: int, galore_rank: int = 0,
                 grad_checkpointing: bool = True, use_8bit_adamw: bool = True,
                 batch_seq_tokens: int = 4096, hidden: int = 3072,
                 layers: int = 32, trainable_params: int | None = None) -> dict[str, float]:
        # `trainable_params` < `params` models LoRA/adapter training (grads and
        # optimizer state only for the trainable subset); default = full fine-tune.
        trainable = params if trainable_params is None else trainable_params
        weight_gb = self._gb(params * self.BYTES_PER_PARAM_FP16)
        grad_gb = self._gb(trainable * self.BYTES_PER_PARAM_FP16)  # fp16 grads
        opt_gb = self._gb(trainable * (self.OPT_BYTES_8BIT if use_8bit_adamw
                                       else self.OPT_BYTES_32BIT))
        act_per_layer = batch_seq_tokens * hidden * 2  # fp16 activations
        # ~12 activation tensors/layer without checkpointing; with checkpointing only
        # the per-layer boundary is kept plus one layer's full set during recompute.
        act_tensors = (layers + 12) if grad_checkpointing else (layers * 12)
        act_gb = self._gb(act_per_layer * act_tensors)
        galore_gb = 0.0
        if galore_rank > 0:
            # GaLore keeps optimizer state in a rank-r gradient subspace (state shrinks
            # ~ rank/hidden) at the cost of per-layer projection matrices (7 per layer).
            opt_gb *= min(1.0, galore_rank / float(hidden))
            galore_gb = self._gb(layers * 7 * hidden * galore_rank * 2 * self.GALORE_OVERHEAD)
        total = weight_gb + grad_gb + opt_gb + act_gb + galore_gb
        return {"weight_gb": round(weight_gb, 4), "grad_gb": round(grad_gb, 4),
                "optimizer_gb": round(opt_gb, 4), "activation_gb": round(act_gb, 4),
                "galore_gb": round(galore_gb, 4), "total_gb": round(total, 4)}

    def select_galore_rank(self, *, params: int,
                           candidates: Iterable[int] = (0, 8, 16, 32, 64, 128, 256),
                           **kw: Any) -> int:
        """Largest candidate rank whose footprint is strictly under budget.

        Returns 0 (GaLore off) when no candidate fits; `build()` then reports the breach.
        """
        best = 0
        for rank in sorted(candidates):
            est = self.estimate(params=params, galore_rank=rank, **kw)
            if est["total_gb"] < self.vram_budget_gb:
                best = rank
        return best

    def build(self, *, params: int, galore_rank: int | None = None,
              grad_checkpointing: bool = True, use_8bit_adamw: bool = True,
              **kw: Any) -> dict[str, Any]:
        problems: list[str] = []
        if not use_8bit_adamw:
            problems.append("8-bit AdamW required for the 18GB budget")
        if not grad_checkpointing:
            problems.append("gradient checkpointing required for the 18GB budget")
        if galore_rank is None:
            galore_rank = self.select_galore_rank(
                params=params, grad_checkpointing=grad_checkpointing,
                use_8bit_adamw=use_8bit_adamw, **kw)
        est = self.estimate(params=params, galore_rank=galore_rank,
                            grad_checkpointing=grad_checkpointing,
                            use_8bit_adamw=use_8bit_adamw, **kw)
        if est["total_gb"] >= self.vram_budget_gb:
            problems.append(f"training VRAM {est['total_gb']}GB >= budget "
                            f"{self.vram_budget_gb}GB")
        free_after = self.gpu_total_gb - self.cere_kv_reserve_gb - est["total_gb"]
        if free_after <= 0:
            problems.append(f"no headroom beside CERE KV cache ({free_after}GB)")
        return {"ok": not problems, "problems": problems,
                "galore_rank": galore_rank, "estimate": est,
                "vram_budget_gb": self.vram_budget_gb,
                "cere_kv_reserve_gb": self.cere_kv_reserve_gb,
                "headroom_gb": round(free_after, 4),
                "config": {"optimizer": "adamw_8bit" if use_8bit_adamw else "adamw",
                           "grad_checkpointing": grad_checkpointing,
                           "galore_rank": galore_rank,
                           "gpu": "cuda:0 (WeightLab only, never GPU 1)"}}


# ===========================================================================
# #358 — FlywheelHyperparamBandit
# ===========================================================================

class FlywheelHyperparamBandit:
    """#358: UCB (or Thompson) bandit over rank {4,8,16}, lr and DPO beta.

    Each arm dimension is its own bandit; a cycle's reward is the normalized
    velocity signal (Brier improvement + loss velocity) read from the rolling
    `rsi_cycle_ledger.jsonl` rows. `suggest()` composes one arm per dimension;
    `update()` credits the arms actually used.
    """

    DIMENSIONS = {"rank": BANDIT_ARMS_RANK, "lr": BANDIT_ARMS_LR,
                  "dpo_beta": BANDIT_ARMS_DPO_BETA}

    def __init__(self, mode: str = "ucb", c: float = 1.41,
                 seed: int = 7) -> None:
        if mode not in ("ucb", "thompson"):
            raise ValueError(f"unsupported bandit mode: {mode}")
        self.mode = mode
        self.c = c
        self.rng = random.Random(seed)
        self._pulls: dict[str, dict[Any, int]] = {
            d: {a: 0 for a in arms} for d, arms in self.DIMENSIONS.items()}
        self._sums: dict[str, dict[Any, float]] = {
            d: {a: 0.0 for a in arms} for d, arms in self.DIMENSIONS.items()}
        self._history: deque[dict[str, Any]] = deque(maxlen=512)

    def _value(self, dim: str, arm: Any) -> float:
        n = self._pulls[dim][arm]
        if n == 0:
            return math.inf if self.mode == "ucb" else 0.5
        mean = self._sums[dim][arm] / n
        if self.mode == "ucb":
            total = sum(self._pulls[dim].values())  # per-dimension pull count
            return mean + self.c * math.sqrt(math.log(max(2, total)) / n)
        # Thompson: sample from Beta(mean, 1-mean) posterior approximation
        a = max(1e-3, mean * n + 0.5)
        b = max(1e-3, (1.0 - mean) * n + 0.5)
        return self.rng.gauss(a / (a + b), 0.05)

    def suggest(self) -> dict[str, Any]:
        return {dim: max(arms, key=lambda a: self._value(dim, a))
                for dim, arms in self.DIMENSIONS.items()}

    def update(self, arms: dict[str, Any], reward: float) -> None:
        reward = _clamp(float(reward), 0.0, 1.0)
        for dim, valid in self.DIMENSIONS.items():
            arm = arms.get(dim)
            if arm not in valid:
                raise ValueError(f"arm {arm!r} not valid for dimension {dim}")
            self._pulls[dim][arm] += 1
            self._sums[dim][arm] += reward
        self._history.append({"arms": dict(arms), "reward": reward})

    @staticmethod
    def reward_from_ledger_rows(rows: list[dict[str, Any]]) -> float:
        """Normalize rolling Brier improvement + loss velocity into [0, 1]."""
        if not rows:
            return 0.0
        brier_deltas, loss_vel = [], []
        for r in rows:
            learn = r.get("learning") or {}
            db = learn.get("brier_delta")
            if db is not None:
                brier_deltas.append(-float(db))  # improvement is positive
            lb, la = learn.get("loss_before"), learn.get("loss_after")
            if lb is not None and la is not None and float(lb) > 0:
                loss_vel.append((float(lb) - float(la)) / float(lb))
        if not brier_deltas and not loss_vel:
            return 0.0
        brier_term = _clamp(_mean(brier_deltas) / 0.05, 0.0, 1.0) if brier_deltas else 0.0
        loss_term = _clamp(_mean(loss_vel) / 0.10, 0.0, 1.0) if loss_vel else 0.0
        return round(0.5 * brier_term + 0.5 * loss_term, 6)

    def update_from_ledger(self, ledger_path: Path, window: int = 20) -> dict[str, Any]:
        rows = _read_jsonl(Path(ledger_path), max_rows=window)[-window:]
        reward = self.reward_from_ledger_rows(rows)
        if rows and rows[-1].get("hyperparams"):
            self.update(rows[-1]["hyperparams"], reward)
        return {"reward": reward, "rows": len(rows)}

    def stats(self) -> dict[str, Any]:
        return {"mode": self.mode,
                "arms": {dim: {str(a): {"pulls": self._pulls[dim][a],
                                        "mean": round(self._sums[dim][a] / self._pulls[dim][a], 6)
                                        if self._pulls[dim][a] else None}
                               for a in arms}
                         for dim, arms in self.DIMENSIONS.items()}}


# ===========================================================================
# #359 — FrontierTeacherDistillSelector
# ===========================================================================

class FrontierTeacherDistillSelector:
    """#359: pick the highest-value Sonnet/Opus shadow-pair trajectories.

    Value = verified outcome + difficulty + tool-chain depth + teacher-student
    gap (the bigger the frontier teacher beat the local student, the more the
    pair teaches), capped by a weekly budget per distillation target.
    """

    def __init__(self, weekly_budget: int = 500, min_value: float = 1.0,
                 teachers: tuple[str, ...] = TEACHERS) -> None:
        self.weekly_budget = weekly_budget
        self.min_value = min_value
        self.teachers = teachers

    def score(self, pair: dict[str, Any]) -> float:
        teacher = pair.get("teacher_model")
        if teacher not in self.teachers:
            return 0.0
        if not pair.get("teacher_verified", False):
            return 0.0
        value = 0.0
        value += 2.0 if pair.get("student_failed") else 0.0
        value += float(pair.get("difficulty", 0.0))
        value += min(4, int(pair.get("tool_chain_depth", 0))) * 0.25
        gap = float(pair.get("teacher_score", 0.0)) - float(pair.get("student_score", 0.0))
        value += _clamp(gap, 0.0, 1.0) * 2.0
        if pair.get("multi_file"):
            value += 0.5
        return round(value, 6)

    def select(self, pairs: list[dict[str, Any]],
               targets: tuple[str, ...] = DISTILL_TARGETS) -> dict[str, Any]:
        scored = [(self.score(p), p) for p in pairs]
        eligible = sorted(((v, p) for v, p in scored if v >= self.min_value),
                          key=lambda vp: (-vp[0], str(vp[1].get("trajectory_id", ""))))
        chosen = eligible[:self.weekly_budget]
        return {"selected": [{"trajectory_id": p.get("trajectory_id"),
                              "teacher_model": p.get("teacher_model"),
                              "value": v} for v, p in chosen],
                "targets": list(targets),
                "candidates": len(pairs), "eligible": len(eligible),
                "selected_count": len(chosen),
                "mean_value": round(_mean(v for v, _ in chosen), 6) if chosen else 0.0,
                "teacher_mix": {t: sum(1 for _, p in chosen
                                       if p.get("teacher_model") == t)
                                for t in self.teachers}}


# ===========================================================================
# #360 — CompoundingVelocityTracker
# ===========================================================================

class CompoundingVelocityTracker:
    """#360: Δpass@1/week, Δlocal_tier0_%/week, Δbrier/week, Δ$/task/week.

    Reads `rsi_cycle_ledger.jsonl`, buckets cycles into ISO weeks by `ts`,
    takes the median metric per week (robust to fast/nightly mix), and reports
    the slope between the last two populated weeks (or least-squares over all
    weeks when more are present).
    """

    METRICS = ("pass_at_1", "local_tier0_pct", "brier", "usd_per_task")

    def __init__(self, ledger_path: Path | None = None) -> None:
        self.ledger_path = ledger_path

    @staticmethod
    def _metric(row: dict[str, Any], name: str) -> float | None:
        learn = row.get("learning") or {}
        funnel = row.get("data_funnel") or {}
        res = row.get("resources") or {}
        if name == "pass_at_1":
            for src in (row, learn):
                if src.get("pass_at_1") is not None:
                    return float(src["pass_at_1"])
            return None
        if name == "local_tier0_pct":
            for src in (row, funnel):
                if src.get("local_tier0_pct") is not None:
                    return float(src["local_tier0_pct"])
            return None
        if name == "brier":
            if learn.get("brier_after") is not None:
                return float(learn["brier_after"])
            return float(learn["brier_before"]) if learn.get("brier_before") is not None else None
        if name == "usd_per_task":
            for src in (row, res):
                if src.get("usd_per_task") is not None:
                    return float(src["usd_per_task"])
            return None
        return None

    @staticmethod
    def _week(ts: str) -> str | None:
        import datetime as _dt
        epoch = _parse_ts(ts)
        if epoch is None:
            return None
        d = _dt.datetime.fromtimestamp(epoch, _dt.timezone.utc).date()
        iso = d.isocalendar()
        return f"{iso[0]}-W{iso[1]:02d}"

    def weekly_series(self, rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
        buckets: dict[str, dict[str, list[float]]] = {}
        for row in rows:
            week = self._week(str(row.get("ts", "")))
            if week is None:
                continue
            for m in self.METRICS:
                v = self._metric(row, m)
                if v is not None:
                    buckets.setdefault(week, {}).setdefault(m, []).append(v)
        return {w: {m: round(_median(vs), 6) for m, vs in metrics.items()}
                for w, metrics in sorted(buckets.items())}

    @staticmethod
    def _slope(weeks: list[str], values: list[float]) -> float | None:
        if len(values) < 2:
            return None
        x = list(range(len(values)))
        if len(values) == 2:
            return round(values[-1] - values[0], 6)
        n = len(x)
        mx, my = _mean(x), _mean(values)
        denom = sum((xi - mx) ** 2 for xi in x)
        if denom == 0:
            return None
        return round(sum((xi - mx) * (yi - my) for xi, yi in zip(x, values)) / denom, 6)

    def report(self, ledger_path: Path | None = None) -> dict[str, Any]:
        path = Path(ledger_path or self.ledger_path)
        rows = _read_jsonl(path)
        series = self.weekly_series(rows)
        weeks = sorted(series.keys())
        velocity: dict[str, float | None] = {}
        for m in self.METRICS:
            vals = [series[w][m] for w in weeks if m in series[w]]
            velocity[f"delta_{m}_per_week"] = self._slope(weeks, vals)
        return {"schema": "weightlab.rsi.velocity/1",
                "ledger_path": str(path), "cycles": len(rows),
                "weeks": len(weeks), "weekly_series": series,
                "velocity": velocity,
                "compounding_ok": (velocity.get("delta_pass_at_1_per_week") is not None
                                   and velocity["delta_pass_at_1_per_week"] > 0
                                   and velocity.get("delta_brier_per_week") is not None
                                   and velocity["delta_brier_per_week"] < 0)}


# ===========================================================================
# Self-test / summary / CLI
# ===========================================================================

def run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}

    # #351
    reg = MultiLoraHotSwapRegistry(max_resident=2)
    for i in range(4):
        reg.register(adapter_id=f"a{i}", repo="repo-x", rank=4)
    reg.swap("repo-x", "a0")
    reg.swap("repo-x", "a1")
    rb = reg.rollback("repo-x")
    checks["351"] = (rb["rolled_back"] and rb["active"] == "a0"
                     and reg.swap_p99_ms() <= SWAP_BUDGET_MS)

    # #352
    rw = ExecutionVerifiedRLVRRewarder()
    good = {"compile_rc": 0, "test_rc": 0, "tests_passed": 4, "tests_total": 4,
            "latency_ms": 1000.0}
    bad = dict(good, wrong_accepted=True)
    g = rw.score_group([good, good, bad])
    checks["352"] = (g["vetoed"] and g["wrong_acc"] == 1
                     and all(r == 0.0 for r in g["rewards"])
                     and rw.score_sample(good)["reward"] > 0.9)

    # #353
    gate = ForgettingCanaryPromotionGate(min_probes=200)
    before = [{"conf": 0.8, "correct": True}] * 160 + [{"conf": 0.4, "correct": False}] * 40
    after = [{"conf": 0.9, "correct": True}] * 170 + [{"conf": 0.3, "correct": False}] * 30
    ok = gate.evaluate(adapter_id="a1", symlink="/adapters/active",
                       previous_adapter="a0", probes_before=before,
                       probes_after=after, wrong_acc=0)
    veto = gate.evaluate(adapter_id="a1", symlink="/adapters/active",
                         previous_adapter="a0", probes_before=before,
                         probes_after=after, wrong_acc=1)
    checks["353"] = (ok["passed"] and not veto["passed"]
                     and veto["plan"]["rollback"]["atomic"]
                     and len(veto["plan"]["rollback"]["steps"]) == 2)

    # #354
    cs = HardNegativeCurriculumSampler()
    hard = {"error_to_recovery": True, "files_touched": 3}
    shadow = {"shadow_rescued_by_sonnet": True}
    trivial = {"error_to_recovery": False, "files_touched": 1}
    checks["354"] = (cs.weight(hard) == 3.0 and cs.weight(shadow) == 3.0
                     and cs.weight(trivial) == 1.0)

    # #355
    conv = RecoveryToContrastiveConverter()
    traj = {"trajectory_id": "t1", "prompt": "fix it", "steps": [
        {"role": "tool", "content": "Traceback: boom", "is_error": True},
        {"role": "assistant", "content": "fixed, key sk-ant-abcdefghijklmnop"},
        {"role": "tool", "content": "all tests pass", "exit_code": 0},
    ]}
    out = conv.convert([traj, {"trajectory_id": "t2", "steps": [
        {"role": "assistant", "content": "ok"}]}])
    checks["355"] = (out["converted"] == 1 and len(out["dpo_batch"]) == 1
                     and out["redactions"] >= 1
                     and "sk-ant" not in json.dumps(out["sft_batch"]))

    # #356
    planner = QatLoraToNvfp4MergePlanner()
    merge = {"rank": 4, "qat": True, "lora_a_sha256": "a" * 16,
             "lora_b_sha256": "b" * 16, "quant_scale": 0.5,
             "base_model": "inkling-2-mini", "acc_fp16": 0.90, "acc_nvfp4": 0.899}
    p_ok = planner.plan(merge)
    p_bad = planner.plan(dict(merge, acc_nvfp4=0.895))
    checks["356"] = (p_ok["ok"] and p_ok["manifest"]["schema"] == "weightlab.nvfp4.checkpoint/1"
                     and not p_bad["ok"] and not p_bad["within_budget"])

    # #357
    vb = VramBudgetedTrainConfig()
    built = vb.build(params=1_000_000_000)
    fat = vb.build(params=8_000_000_000)
    checks["357"] = (built["ok"] and built["estimate"]["total_gb"] < TRAIN_VRAM_BUDGET_GB
                     and not fat["ok"] and built["config"]["optimizer"] == "adamw_8bit")

    # #358
    bandit = FlywheelHyperparamBandit(mode="ucb", seed=1)
    s = bandit.suggest()
    bandit.update(s, 0.9)
    for _ in range(5):
        bandit.update({"rank": 4, "lr": 1e-5, "dpo_beta": 0.05}, 0.05)
    r = bandit.reward_from_ledger_rows(
        [{"learning": {"brier_delta": -0.04, "loss_before": 2.0, "loss_after": 1.8}}])
    checks["358"] = (s["rank"] in BANDIT_ARMS_RANK and bandit._pulls["rank"][4] == 6
                     and 0.0 < r <= 1.0)

    # #359
    sel = FrontierTeacherDistillSelector(weekly_budget=2)
    pairs = [
        {"trajectory_id": "p1", "teacher_model": "claude-opus-4-6", "teacher_verified": True,
         "student_failed": True, "difficulty": 0.8, "tool_chain_depth": 6,
         "teacher_score": 0.95, "student_score": 0.2, "multi_file": True},
        {"trajectory_id": "p2", "teacher_model": "claude-sonnet-4-6", "teacher_verified": True,
         "student_failed": False, "difficulty": 0.1, "tool_chain_depth": 1,
         "teacher_score": 0.6, "student_score": 0.55},
        {"trajectory_id": "p3", "teacher_model": "gpt-5", "teacher_verified": True,
         "student_failed": True, "teacher_score": 1.0, "student_score": 0.0},
    ]
    picked = sel.select(pairs)
    checks["359"] = (picked["selected_count"] == 1
                     and picked["selected"][0]["trajectory_id"] == "p1")

    # #360
    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / LEDGER_NAME
        rows = []
        for wk, day, pa, br in ((1, 1, 0.40, 0.20), (1, 3, 0.42, 0.19),
                                (2, 1, 0.50, 0.15), (2, 3, 0.52, 0.14)):
            rows.append({"ts": f"2026-01-{day + (wk - 1) * 7:02d}T00:00:00Z",
                         "pass_at_1": pa, "local_tier0_pct": 60.0 + 10 * wk,
                         "learning": {"brier_after": br}, "usd_per_task": 0.10 - 0.02 * wk})
        with open(lp, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        rep = CompoundingVelocityTracker(lp).report()
        checks["360"] = (rep["weeks"] == 2 and rep["velocity"]["delta_pass_at_1_per_week"] > 0
                         and rep["velocity"]["delta_brier_per_week"] < 0
                         and rep["compounding_ok"])

    return {"ok": all(checks.values()), "checks": checks,
            "items": {k: ITEMS[k] for k in sorted(ITEMS)}}


def build_summary() -> dict[str, Any]:
    st = run_self_test()
    return {
        "wave": 4, "pillar": 6, "items": "351-360",
        "title": "Two-Speed WeightLab v4 Continuous Self-Improvement",
        "targets": {
            "swap_budget_ms": SWAP_BUDGET_MS, "min_canary_probes": MIN_CANARY_PROBES,
            "hard_negative_weight": HARD_NEG_WEIGHT,
            "quant_degradation_budget_pct": 100.0 * QUANT_DEGRADATION_BUDGET,
            "train_vram_budget_gb": TRAIN_VRAM_BUDGET_GB,
            "cere_kv_reserve_gb": CERE_KV_RESERVE_GB,
            "bandit_ranks": list(BANDIT_ARMS_RANK),
            "distill_targets": list(DISTILL_TARGETS),
        },
        "ports": {"weightlab": WEIGHTLAB_PORT},
        "gpu_policy": "GPU 0 only (WeightLab :18495); never GPU 1 (prod-cere-t4)",
        "self_test_ok": st["ok"],
        "components": st["items"],
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="WeightLab v4 RSI (#351-#360)")
    ap.add_argument("--summary", action="store_true", help="print wave/pillar summary as JSON")
    ap.add_argument("--self-test", action="store_true", help="run offline self-test; JSON; rc 1 on failure")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=1, sort_keys=True))
        return 0 if res["ok"] else 1
    if args.summary:
        print(json.dumps(build_summary(), indent=1, sort_keys=True))
        return 0
    build_parser().print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
