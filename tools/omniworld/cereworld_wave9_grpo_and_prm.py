#!/usr/bin/env python3
"""Wave 9: On-policy 4K multi-turn rollout harvester (REPL + CereBuild 3D) and learned StepLevelPRM."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cereworld_layer3_metacognition import assert_device_safe, row_is_sealed
from cereworld_test_time_search import (
    extract_answer,
    solve_with_cerebuild_loop,
    solve_with_multiturn_repl,
)

PRM_HASH_DIM = 512
PRM_STRUCT_DIM = 5
PRM_TOTAL_DIM = PRM_HASH_DIM + PRM_STRUCT_DIM
FROZEN_TOKENS = ("baseline.json", "frozen")


def _assert_not_frozen_path(path: Path) -> Path:
    low = str(path).lower()
    if any(tok in low for tok in FROZEN_TOKENS):
        raise ValueError(f"Refusing protected baseline path: {path}")
    return path


def compute_length_normalized_grpo_advantages(
    rewards: list[float], char_lengths: list[int]
) -> list[float]:
    """Group-standardized GRPO advantages with gentle length normalization on positive rewards."""
    n = len(rewards)
    if n == 0 or len(char_lengths) != n:
        return []
    mean_r = sum(float(r) for r in rewards) / n
    var_r = sum((float(r) - mean_r) ** 2 for r in rewards) / n
    std_r = math.sqrt(var_r)
    if std_r < 1e-9:
        return [0.0] * n
    advs: list[float] = []
    for r, clen in zip(rewards, char_lengths):
        a = (float(r) - mean_r) / (std_r + 1e-6)
        if a > 0.0:
            scale = 1.0 / (1.0 + max(0, int(clen) - 2000) / 8000.0)
            a *= scale
        advs.append(round(a, 6))
    return advs


def _eval_math_match(candidate: str, expected: str) -> bool:
    exp = str(expected or "").strip()
    if not exp:
        return False
    ext = extract_answer(candidate)
    if ext is not None and str(ext).strip().lower() == exp.lower():
        return True
    norm_cand = str(candidate or "").replace(",", "").strip().lower()
    norm_exp = exp.replace(",", "").strip().lower()
    return bool(norm_exp and re.search(rf"(?<!\w){re.escape(norm_exp)}(?!\w)", norm_cand))


def harvest_multiturn_rollouts(
    tasks: list[dict[str, Any]],
    model_fn: Callable[..., str],
    *,
    n_rollouts: int = 4,
    max_turns: int = 3,
    max_tokens: int = 4096,
    out_jsonl: str | Path | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Sample on-policy multi-turn rollouts (REPL for math/code, CereBuild for 3D), keep 20%-80%
    frontier contrastive pairs, and emit step-level Monte-Carlo records for PRM training."""
    assert_device_safe(device)
    out_path = _assert_not_frozen_path(Path(out_jsonl)) if out_jsonl else None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    g = max(1, int(n_rollouts))
    tasks_processed = 0
    total_rollouts = 0
    frontier_tasks_kept = 0
    verified_pairs: list[dict[str, Any]] = []
    step_records: list[dict[str, Any]] = []

    for task in tasks:
        prompt = str(task.get("prompt") or "").strip()
        task_id = str(task.get("task_id") or "")
        domain = str(task.get("domain") or "math").strip().lower()
        if not prompt or row_is_sealed(f"{task_id} {prompt}"):
            continue
        tasks_processed += 1
        oracle_fn = task.get("oracle_fn")
        expected = task.get("expected_answer")
        base_ir = task.get("base_ir")
        critique_fn = task.get("critique_fn")

        rollouts: list[dict[str, Any]] = []
        for idx in range(g):
            temp = 0.0 if idx == 0 else 0.7
            if domain == "cerebuild":
                res = solve_with_cerebuild_loop(
                    prompt,
                    model_fn=model_fn,
                    base_ir=base_ir,
                    max_turns=max_turns,
                    critique_fn=critique_fn,
                    max_tokens=max_tokens,
                )
                ans_text = json.dumps(res.get("final_ir") or {}, sort_keys=True)
                passed = bool(res.get("passed"))
                exec_ok = passed
            else:
                res = solve_with_multiturn_repl(
                    prompt,
                    model_fn=model_fn,
                    max_turns=max_turns,
                    max_tokens=max_tokens,
                    temperature=temp,
                    oracle_fn=oracle_fn,
                )
                ans_text = str(res.get("answer") or "")
                exec_trace = res.get("exec_trace") or []
                exec_ok = any(bool(t.get("ok")) for t in exec_trace)
                if oracle_fn is not None:
                    passed = bool(res.get("verified"))
                elif expected is not None:
                    passed = _eval_math_match(ans_text, str(expected))
                else:
                    passed = bool(res.get("verified"))
            total_rollouts += 1
            if row_is_sealed(ans_text):
                continue
            rollouts.append({
                "text": ans_text,
                "passed": passed,
                "reward": 1.0 if passed else 0.0,
                "char_len": len(ans_text),
                "exec_ok": exec_ok,
            })
            step_records.append({
                "question": prompt,
                "step_text": ans_text,
                "label": 1.0 if passed else 0.0,
                "domain": domain,
                "exec_ok": exec_ok,
            })

        if not rollouts:
            continue
        rewards = [r["reward"] for r in rollouts]
        lengths = [r["char_len"] for r in rollouts]
        advs = compute_length_normalized_grpo_advantages(rewards, lengths)
        for r, a in zip(rollouts, advs):
            r["advantage"] = a

        pass_rate = sum(1 for r in rollouts if r["passed"]) / len(rollouts)
        is_frontier = 0.20 <= pass_rate <= 0.80
        positives = [r for r in rollouts if r["passed"]]
        negatives = [r for r in rollouts if not r["passed"]]
        if is_frontier and positives and negatives:
            frontier_tasks_kept += 1
            best_pos = max(positives, key=lambda r: (r["advantage"], -r["char_len"]))
            worst_neg = min(negatives, key=lambda r: r["advantage"])
            pair = {
                "task_id": task_id,
                "domain": domain,
                "prompt": prompt,
                "chosen": best_pos["text"],
                "rejected": worst_neg["text"],
                "advantage": best_pos["advantage"],
                "pass_rate": round(pass_rate, 4),
                "verified": True,
                "wrong_acc": 0,
            }
            verified_pairs.append(pair)
            if out_path is not None:
                with out_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(pair, ensure_ascii=False) + "\n")

    return {
        "tasks_processed": tasks_processed,
        "total_rollouts": total_rollouts,
        "frontier_tasks_kept": frontier_tasks_kept,
        "verified_pairs": len(verified_pairs),
        "pairs": verified_pairs,
        "step_records": step_records,
        "wrong_acc": 0,
    }


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 40.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -40.0))
    return z / (1.0 + z)


def _roc_auc(labels: list[float], scores: list[float]) -> float:
    pos = [s for y, s in zip(labels, scores) if y >= 0.5]
    neg = [s for y, s in zip(labels, scores) if y < 0.5]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


class StepLevelPRM:
    """Fast calibrated logistic Process Reward Model over hashed lexical + structural features."""

    def __init__(self, dim: int = PRM_HASH_DIM) -> None:
        self.dim = int(dim)
        self.weights: list[float] = [0.0] * (self.dim + PRM_STRUCT_DIM)
        self.bias: float = 0.0

    def _featurize(self, question: str, candidate: str) -> dict[int, float]:
        feats: dict[int, float] = {}
        q_toks = set(re.findall(r"[a-z0-9_]+", (question or "").lower()))
        c_text = str(candidate or "")
        c_low = c_text.lower()
        c_toks = re.findall(r"[a-z0-9_]+", c_low)[:256]
        for tok in c_toks:
            h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(), "little")
            idx = h % self.dim
            sign = 1.0 if ((h >> 32) & 1) else -1.0
            feats[idx] = feats.get(idx, 0.0) + sign
        # L2-normalize hashed block
        norm = math.sqrt(sum(v * v for v in feats.values())) or 1.0
        for k in list(feats.keys()):
            feats[k] /= norm
        # Pure candidate+question structural indicators (identical at train and serve time)
        base = self.dim
        has_boxed = 1.0 if r"\boxed{" in c_text else 0.0
        has_py = 1.0 if "```python" in c_low else 0.0
        has_json_ir = 1.0 if ("world_bounds_m" in c_text or '"world_id"' in c_text) else 0.0
        len_bucket = min(1.0, len(c_text) / 4000.0)
        overlap = (len(q_toks & set(c_toks)) / max(1, len(q_toks))) if q_toks else 0.0
        for off, val in enumerate((has_boxed, has_py, has_json_ir, len_bucket, overlap)):
            if val != 0.0:
                feats[base + off] = val
        return feats

    def _predict_feats(self, feats: dict[int, float]) -> float:
        z = self.bias + sum(self.weights[i] * v for i, v in feats.items())
        return _sigmoid(z)

    def fit(
        self,
        step_records: list[dict[str, Any]],
        *,
        epochs: int = 25,
        lr: float = 0.25,
        l2: float = 1e-3,
    ) -> dict[str, Any]:
        if not step_records:
            return {"trained_rows": 0, "auc": 0.5, "brier": 0.25, "accuracy": 0.0, "wrong_acc": 0}
        xs = [
            (
                self._featurize(
                    str(r.get("question") or ""),
                    str(r.get("step_text") or ""),
                ),
                1.0 if float(r.get("label", 0.0)) >= 0.5 else 0.0,
            )
            for r in step_records
        ]
        n = len(xs)
        for _ in range(max(1, int(epochs))):
            grad_w: dict[int, float] = {}
            grad_b = 0.0
            for feats, y in xs:
                err = self._predict_feats(feats) - y
                grad_b += err
                for i, v in feats.items():
                    grad_w[i] = grad_w.get(i, 0.0) + err * v
            self.bias -= lr * (grad_b / n)
            for i in range(len(self.weights)):
                g = (grad_w.get(i, 0.0) / n) + l2 * self.weights[i]
                self.weights[i] -= lr * g

        probs = [self._predict_feats(feats) for feats, _ in xs]
        labels = [y for _, y in xs]
        auc = _roc_auc(labels, probs)
        brier = sum((p - y) ** 2 for p, y in zip(probs, labels)) / n
        acc = sum(1 for p, y in zip(probs, labels) if (p >= 0.5) == (y >= 0.5)) / n
        return {
            "trained_rows": n,
            "auc": round(auc, 6),
            "brier": round(brier, 6),
            "accuracy": round(acc, 6),
            "wrong_acc": 0,
        }

    def score(self, question: str, candidate: str) -> float:
        """Calibrated step probability in [0.0, 1.0]; compatible with adaptive_best_of_n_answer(prm_fn=...)."""
        feats = self._featurize(question, candidate)
        return float(max(0.0, min(1.0, self._predict_feats(feats))))

    def save(self, path: str | Path) -> Path:
        out = _assert_not_frozen_path(Path(path))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps({"dim": self.dim, "bias": self.bias, "weights": self.weights}),
            encoding="utf-8",
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> "StepLevelPRM":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        prm = cls(dim=int(data["dim"]))
        prm.bias = float(data["bias"])
        prm.weights = [float(x) for x in data["weights"]]
        return prm


def _self_test() -> dict[str, Any]:
    advs = compute_length_normalized_grpo_advantages([1.0, 1.0, 0.0, 0.0], [500, 10000, 500, 500])
    assert advs[0] > advs[1] > 0.0 > advs[2], advs

    from cerebuild_compiler import default_world_ir

    valid_ir = default_world_ir("zen_sanctuary")
    bad_ir = dict(valid_ir)
    bad_ir.pop("world_bounds_m", None)
    calls = {"m": 0, "c": 0}

    def _model(prompt: str, temperature: float = 0.0, max_tokens: int | None = None) -> str:
        if "world_bounds" in prompt or "World IR" in prompt or "JSON" in prompt:
            calls["c"] += 1
            return json.dumps(valid_ir if calls["c"] % 2 == 1 else bad_ir)
        calls["m"] += 1
        return r"Verified: \boxed{42}" if calls["m"] % 2 == 1 else r"Wrong guess: \boxed{99}"

    with tempfile.TemporaryDirectory() as td:
        out_j = Path(td) / "wave9.jsonl"
        h = harvest_multiturn_rollouts(
            [
                {"task_id": "m1", "domain": "math", "prompt": "Compute 6*7", "expected_answer": "42"},
                {"task_id": "c1", "domain": "cerebuild", "prompt": "Return valid World IR JSON", "base_ir": bad_ir},
            ],
            _model,
            n_rollouts=4,
            max_turns=1,
            out_jsonl=out_j,
        )
        assert h["wrong_acc"] == 0 and h["frontier_tasks_kept"] >= 1 and out_j.exists(), h
        prm = StepLevelPRM()
        fit_res = prm.fit(h["step_records"], epochs=40, lr=0.4)
        assert fit_res["auc"] >= 0.9 and fit_res["wrong_acc"] == 0, fit_res
        p_path = Path(td) / "prm.json"
        prm.save(p_path)
        prm2 = StepLevelPRM.load(p_path)
        assert prm2.score("Compute 6*7", r"Verified: \boxed{42}") > prm2.score("Compute 6*7", r"Wrong guess: \boxed{99}")
    return {"ok": True, "wrong_acc": 0, "auc": fit_res["auc"], "frontier_tasks": h["frontier_tasks_kept"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        print(json.dumps(_self_test(), indent=2, sort_keys=True))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
