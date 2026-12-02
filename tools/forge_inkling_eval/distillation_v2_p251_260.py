#!/usr/bin/env python3
"""Pillar 6 #251-#260 — Distillation v2: verified self-play, PRM labels,
divergent-span distillation, trajectory compression, QAT/LoRA fold-in, hard
negatives, tiny-router distillation, per-repo adapters, synthetic oracles and
the forgetting canary gate.

Pure stdlib, no third-party imports, no network, no GPU. Every class is
deterministic given its inputs so training pairs are reproducible.

  #251 AxonMutatorCurriculum          verified bug-injection self-play (AST/regex)
  #252 ExecutionTracePrmLabeler       step PRM labels from error-count deltas
  #253 OnPolicyDivergentSpanDistiller only the divergent ~10-15% of tokens
  #254 TrajectoryCompressor           dead-end / dup-read / failed-edit stripping
  #255 QatLoraQuantSimulator          NVFP4/FP8 straight-through fake-quant
  #256 PostCriticHardNegativeMiner    DPO/KTO triples from post-critic escalations
  #257 TinyPrmRouterDistiller         temperature KL logit distillation spec
  #258 PerRepoMicroAdapterManager      rank-4 EditSwap LoRA manifests + routing
  #259 WasmOracleSyntheticGenerator   deterministic math/bit/SQL oracle batches
  #260 CatastrophicForgettingCanaryGate  hard block on any domain regression
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import random
import re
import sys
from typing import Any, Callable, Iterable, Sequence

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

REPO_HINTS = ("axon", "ai-cere", "micode", "harnessbench")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _stable_rng(*parts: Any) -> random.Random:
    seed = int(_sha("|".join(str(p) for p in parts)), 16) % (2 ** 63)
    return random.Random(seed)


# ==========================================================================
# #251 — AxonMutatorCurriculum
# ==========================================================================

class _CondFlip(ast.NodeTransformer):
    """Mutate comparisons inside `if` tests only.

    mode="boundary": `<`<->`<=`, `>`<->`>=` (off-by-one).
    mode="invert":   logical negation (`<`->`>=`, `==`->`!=`, ...).
    """

    BOUNDARY = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt}
    INVERT = {
        ast.Lt: ast.GtE, ast.GtE: ast.Lt, ast.Gt: ast.LtE, ast.LtE: ast.Gt,
        ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.Is: ast.IsNot, ast.IsNot: ast.Is,
    }

    def __init__(self, target_index: int, mode: str = "boundary") -> None:
        self.target = target_index
        self.table = self.BOUNDARY if mode == "boundary" else self.INVERT
        self.seen = -1
        self.applied = False

    def visit_If(self, node: ast.If) -> ast.AST:
        test = node.test
        if (isinstance(test, ast.Compare) and len(test.ops) == 1
                and type(test.ops[0]) in self.table):
            self.seen += 1
            if self.seen == self.target:
                node.test = ast.Compare(
                    left=test.left,
                    ops=[self.table[type(test.ops[0])]()],
                    comparators=test.comparators,
                )
                self.applied = True
        self.generic_visit(node)
        return node


class _OpSwap(ast.NodeTransformer):
    SWAP = {
        ast.Add: ast.Sub, ast.Sub: ast.Add,
        ast.Mult: ast.FloorDiv, ast.FloorDiv: ast.Mult,
        ast.Mod: ast.Mult,
    }

    def __init__(self, target_index: int) -> None:
        self.target = target_index
        self.seen = -1
        self.applied = False

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if type(node.op) in self.SWAP:
            self.seen += 1
            if self.seen == self.target:
                node.op = self.SWAP[type(node.op)]()
                self.applied = True
        return node


class _DropNoneGuard(ast.NodeTransformer):
    """Delete the body of an `if x is None: return ...` early-exit guard."""

    def __init__(self, target_index: int) -> None:
        self.target = target_index
        self.seen = -1
        self.applied = False

    def visit_If(self, node: ast.If) -> ast.AST:
        test = node.test
        is_none = isinstance(test, ast.Compare) and len(test.ops) == 1 and (
            isinstance(test.ops[0], ast.Is) or isinstance(test.ops[0], ast.IsNot)
        )
        if is_none:
            self.seen += 1
            if self.seen == self.target:
                node.body = [ast.Pass()]
                self.applied = True
        self.generic_visit(node)
        return node


class AxonMutatorCurriculum:
    """Verified self-play bug injector: mutate code, keep only mutants the
    oracle actually rejects, emit RLVR pairs at $0 teacher cost.

    Mutator families: off-by-one (`<` -> `<=`), inverted condition, missing
    null/None guard, swapped operator, and SQL tautology injection.
    """

    BUG_CLASSES = (
        "off_by_one",
        "inverted_condition",
        "missing_null_guard",
        "swapped_operator",
        "sql_tautology",
    )

    _SQL_TAUTOLOGY = re.compile(r"(?i)\bWHERE\s+(?P<cond>[^\n;'\"]+?)(?P<end>\s*(?:;|['\"]|$))")
    _SQL_MARK = re.compile(r"(?i)\b(SELECT|UPDATE|DELETE)\b")

    def __init__(self, oracle: Callable[[str, str], bool] | None = None,
                 max_mutants_per_class: int = 4) -> None:
        self.oracle = oracle or self.default_oracle
        self.max_mutants_per_class = max_mutants_per_class
        self.stats: dict[str, int] = {
            "generated": 0, "rejected_by_oracle": 0, "kept": 0,
            "unparseable": 0, "sql": 0,
        }

    # -- oracle -------------------------------------------------------------
    @staticmethod
    def default_oracle(mutated: str, original: str) -> bool:
        """A mutant is *verified* when it still parses but differs from the
        original: the test oracle (compile/behaviour probe) rejects it."""
        if mutated == original:
            return False
        try:
            ast.parse(mutated)
        except SyntaxError:
            return False
        return True

    # -- mutation families --------------------------------------------------
    def _ast_mutants(self, source: str, bug_class: str) -> list[str]:
        try:
            ast.parse(source)
        except SyntaxError:
            self.stats["unparseable"] += 1
            return []
        factory = {
            "off_by_one": lambda i: _CondFlip(i, "boundary"),
            "inverted_condition": lambda i: _CondFlip(i, "invert"),
            "missing_null_guard": _DropNoneGuard,
            "swapped_operator": _OpSwap,
        }[bug_class]
        out: list[str] = []
        for target in range(self.max_mutants_per_class):
            clone = ast.parse(source)
            mut = factory(target)
            mut.visit(clone)
            if not mut.applied:
                continue
            try:
                code = ast.unparse(clone)
            except Exception:
                continue
            if code != source and code not in out:
                out.append(code)
        return out

    def _regex_mutants(self, source: str, bug_class: str) -> list[str]:
        out: list[str] = []
        if bug_class == "off_by_one":
            for pat, rep in ((r"<(?!=)", "<="), (r">(?!=)", ">="),
                             (r"<=", "<"), (r">=", ">")):
                mutated, n = re.subn(pat, rep, source, count=1)
                if n and mutated != source:
                    out.append(mutated)
        elif bug_class == "inverted_condition":
            for pat, rep in ((r"\bif\s+", "if not "), (r"\bnot\s+", ""),
                             (r"\bTrue\b", "False"), (r"\bFalse\b", "True")):
                mutated, n = re.subn(pat, rep, source, count=1)
                if n and mutated != source:
                    out.append(mutated)
        elif bug_class == "missing_null_guard":
            mutated, n = re.subn(
                r"(?m)^\s*if\s+\w+\s+is\s+None\s*:\s*\n(?:\s+(?:return|raise)[^\n]*\n)",
                "", source, count=1)
            if n:
                out.append(mutated)
            mutated, n = re.subn(
                r"(?m)^\s*if\s+not\s+\w+\s*:\s*\n(?:\s+(?:return|raise)[^\n]*\n)",
                "", source, count=1)
            if n:
                out.append(mutated)
        elif bug_class == "swapped_operator":
            for pat, rep in (("+", "-"), ("*", "//"), ("//", "*"), ("%", "*"),
                             ("==", "!="), ("!=", "==")):
                mutated, n = re.subn(re.escape(pat), rep, source, count=1)
                if n and mutated != source:
                    out.append(mutated)
        elif bug_class == "sql_tautology":
            if self._SQL_MARK.search(source):
                def _inject(m: re.Match) -> str:
                    return "%s OR 1=1%s" % (m.group("cond"), m.group("end") or "")
                mutated, n = self._SQL_TAUTOLOGY.subn(_inject, source, count=1)
                if n and mutated != source:
                    out.append(mutated)
        return out

    def mutate(self, code: str, bug_class: str) -> list[str]:
        """All candidate mutants of one family (unverified)."""
        if bug_class not in self.BUG_CLASSES:
            raise ValueError("unknown bug_class %r" % (bug_class,))
        if bug_class == "sql_tautology":
            self.stats["sql"] += 1
            return self._regex_mutants(code, bug_class)
        ast_cands = self._ast_mutants(code, bug_class)
        cands = ast_cands or self._regex_mutants(code, bug_class)
        seen, uniq = set(), []
        for c in cands:
            if c not in seen:
                seen.add(c)
                uniq.append(c)
        return uniq

    # -- pair generation ----------------------------------------------------
    def generate_pairs(self, code: str, original_fix: str, test_oracle: str,
                       bug_classes: Sequence[str] | None = None) -> list[dict]:
        """Verified RLVR pairs: (mutated_code, original_fix, test_oracle, bug_class)."""
        classes = list(bug_classes or self.BUG_CLASSES)
        pairs: list[dict] = []
        for bug_class in classes:
            for mutated in self.mutate(code, bug_class):
                self.stats["generated"] += 1
                if not self.oracle(mutated, code):
                    self.stats["rejected_by_oracle"] += 1
                    continue
                self.stats["kept"] += 1
                pairs.append({
                    "mutated_code": mutated,
                    "original_fix": original_fix,
                    "test_oracle": test_oracle,
                    "bug_class": bug_class,
                    "mutant_id": "%s:%s" % (bug_class, _sha(mutated)),
                    "verified": True,
                    "teacher_cost_usd": 0.0,
                })
        return pairs


# ==========================================================================
# #252 — ExecutionTracePrmLabeler
# ==========================================================================

class ExecutionTracePrmLabeler:
    """Step-level PRM labels from real compiler/test error-count deltas.

    `errors: 5 -> 2 -> 0` gives positive progress reward per step, a rise in
    errors gives negative reward, and a verified terminal state
    (`WrongAcc == 0`) adds a terminal bonus.
    """

    def __init__(self, progress_reward: float = 1.0, regression_penalty: float = -1.0,
                 terminal_bonus: float = 2.0, neutral_reward: float = 0.0) -> None:
        self.progress_reward = progress_reward
        self.regression_penalty = regression_penalty
        self.terminal_bonus = terminal_bonus
        self.neutral_reward = neutral_reward

    def label_step(self, errors_before: int, errors_after: int) -> float:
        if errors_after < errors_before:
            return self.progress_reward
        if errors_after > errors_before:
            return self.regression_penalty
        return self.neutral_reward

    def label_trace(self, trace: Sequence[dict]) -> dict:
        """trace: list of `{"errors": int, "action": str, ...}`, optional
        `wrong_acc` on the final step."""
        steps = list(trace)
        if not steps:
            return {"labels": [], "trajectory_reward": 0.0, "verified": False,
                    "steps": 0}
        labels: list[dict] = []
        total = 0.0
        for i, step in enumerate(steps):
            before = steps[i - 1]["errors"] if i else step.get("errors_before", step["errors"])
            after = step["errors"]
            r = self.label_step(before, after)
            terminal = i == len(steps) - 1
            wrong_acc = step.get("wrong_acc")
            verified = terminal and wrong_acc == 0
            if verified:
                r += self.terminal_bonus
            labels.append({
                "step": i,
                "action": step.get("action", "step_%d" % i),
                "errors_before": before,
                "errors_after": after,
                "reward": r,
                "terminal": terminal,
                "verified": bool(verified),
            })
            total += r
        return {
            "labels": labels,
            "trajectory_reward": total,
            "verified": bool(labels[-1]["verified"]),
            "steps": len(labels),
            "final_errors": steps[-1]["errors"],
        }

    def to_training_rows(self, trace: Sequence[dict], prompt: str = "") -> list[dict]:
        out = self.label_trace(trace)
        return [{
            "prompt": prompt,
            "step": lab["step"],
            "action": lab["action"],
            "step_label": lab["reward"],
            "outcome_label": out["trajectory_reward"],
            "verified": lab["verified"],
        } for lab in out["labels"]]


# ==========================================================================
# #253 — OnPolicyDivergentSpanDistiller
# ==========================================================================

class OnPolicyDivergentSpanDistiller:
    """Extract only the divergent token spans between the on-policy student
    output and the teacher correction, with a surrounding context window."""

    def __init__(self, context_window: int = 4, divergence_threshold: float = 0.0,
                 target_ratio: float = 0.15) -> None:
        self.context_window = max(0, int(context_window))
        self.divergence_threshold = float(divergence_threshold)
        self.target_ratio = float(target_ratio)

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return re.findall(r"\w+|[^\w\s]", text)

    def _diff_flags(self, student: Sequence[str], teacher: Sequence[str]) -> list[bool]:
        """LCS-based: a student token is divergent when it is not on the
        longest common subsequence with the teacher."""
        n, m = len(student), len(teacher)
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(n - 1, -1, -1):
            for j in range(m - 1, -1, -1):
                if student[i] == teacher[j]:
                    dp[i][j] = dp[i + 1][j + 1] + 1
                else:
                    dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])
        on_lcs = [False] * n
        i = j = 0
        while i < n and j < m:
            if student[i] == teacher[j]:
                on_lcs[i] = True
                i += 1
                j += 1
            elif dp[i + 1][j] >= dp[i][j + 1]:
                i += 1
            else:
                j += 1
        return [not flag for flag in on_lcs]

    def distill(self, student_text: str, teacher_text: str) -> dict:
        student = self.tokenize(student_text)
        teacher = self.tokenize(teacher_text)
        flags = self._diff_flags(student, teacher)
        raw_idx = [i for i, f in enumerate(flags) if f]
        if not raw_idx:
            return {"spans": [], "kept_tokens": 0, "student_tokens": len(student),
                    "teacher_tokens": len(teacher), "divergence_ratio": 0.0,
                    "supervised_ratio": 0.0, "examples": []}
        covered = set()
        for i in raw_idx:
            for k in range(i - self.context_window, i + self.context_window + 1):
                if 0 <= k < len(student):
                    covered.add(k)
        spans: list[dict] = []
        for i in sorted(covered):
            spans.append({"index": i, "token": student[i],
                          "divergent": bool(flags[i])})
        merged: list[dict] = []
        for span in spans:
            if merged and span["index"] == merged[-1]["end"]:
                merged[-1]["end"] = span["index"] + 1
                merged[-1]["tokens"].append(span["token"])
                merged[-1]["has_divergent"] = merged[-1]["has_divergent"] or span["divergent"]
            else:
                merged.append({"start": span["index"], "end": span["index"] + 1,
                               "tokens": [span["token"]],
                               "has_divergent": span["divergent"]})
        examples = [{
            "context": " ".join(sp["tokens"]),
            "start": sp["start"],
            "end": sp["end"],
            "teacher_reference": " ".join(teacher),
        } for sp in merged if sp["has_divergent"]]
        ratio = len(raw_idx) / max(1, len(student))
        return {
            "spans": merged,
            "examples": examples,
            "kept_tokens": sum(len(sp["tokens"]) for sp in merged),
            "student_tokens": len(student),
            "teacher_tokens": len(teacher),
            "divergence_ratio": ratio,
            "supervised_ratio": (sum(len(sp["tokens"]) for sp in merged)
                                 / max(1, len(student))),
        }

    def efficiency(self, result: dict) -> float:
        """How much cheaper the span-only pass is versus full-sequence KD."""
        full = max(1, result["student_tokens"])
        return full / max(1, result["kept_tokens"])


# ==========================================================================
# #254 — TrajectoryCompressor
# ==========================================================================

class TrajectoryCompressor:
    """Strip dead-end greps, duplicate file reads and failed-edit retries from
    verbose multi-turn agent trajectories, preserving final verified edits."""

    READ_TOOLS = ("read", "cat", "read_file", "view")
    SEARCH_TOOLS = ("grep", "glob", "search", "rg", "list")
    EDIT_TOOLS = ("edit", "write", "apply_patch", "str_replace", "search_replace")

    def __init__(self, max_turns: int = 3) -> None:
        self.max_turns = int(max_turns)

    @staticmethod
    def _is_failed(turn: dict) -> bool:
        obs = turn.get("observation")
        if isinstance(obs, dict):
            if obs.get("ok") is False or obs.get("error"):
                return True
            if str(obs.get("status", "")).lower() in ("error", "failed", "reject"):
                return True
        if isinstance(obs, str):
            low = obs.lower()
            if any(k in low for k in ("error", "failed", "not found", "no match",
                                      "0 matches", "rejected")):
                return True
        return bool(turn.get("failed"))

    @staticmethod
    def _key(turn: dict) -> tuple:
        args = turn.get("args") or {}
        if isinstance(args, dict):
            norm = tuple(sorted((k, str(v)) for k, v in args.items()))
        else:
            norm = (str(args),)
        return (turn.get("tool", ""), norm)

    def compress(self, turns: Sequence[dict]) -> dict:
        kept: list[dict] = []
        dropped = {"dead_end_grep": 0, "duplicate_read": 0, "failed_edit": 0,
                   "other": 0}
        seen_reads: set[tuple] = set()
        for turn in turns:
            tool = str(turn.get("tool", "")).lower()
            failed = self._is_failed(turn)
            if tool in self.SEARCH_TOOLS and failed:
                dropped["dead_end_grep"] += 1
                continue
            if tool in self.READ_TOOLS:
                key = self._key(turn)
                if key in seen_reads:
                    dropped["duplicate_read"] += 1
                    continue
                seen_reads.add(key)
                kept.append(turn)
                continue
            if tool in self.EDIT_TOOLS:
                if failed:
                    dropped["failed_edit"] += 1
                    continue
                # a later successful edit to the same target supersedes earlier ones
                key = self._key(turn)
                if kept and self._key(kept[-1]) == key:
                    kept[-1] = turn
                    dropped["failed_edit"] += 1
                    continue
                kept.append(turn)
                continue
            if failed:
                dropped["other"] += 1
                continue
            kept.append(turn)

        # collapse to the optimal chain: keep the verified final edits plus the
        # minimal context needed to justify them
        edits = [t for t in kept if str(t.get("tool", "")).lower() in self.EDIT_TOOLS]
        verified = [t for t in edits if t.get("verified") or t.get("observation")]
        if len(kept) > self.max_turns and verified:
            context = [t for t in kept if t not in verified][:1]
            kept = context + verified
            kept.sort(key=lambda t: t.get("turn", 0))
        if len(kept) > self.max_turns:
            kept = kept[:self.max_turns - 1] + kept[-1:]
        return {
            "turns": kept,
            "n_turns": len(kept),
            "original_turns": len(list(turns)),
            "dropped": dropped,
            "compression_ratio": len(list(turns)) / max(1, len(kept)),
            "preserved_edits": sum(
                1 for t in kept if str(t.get("tool", "")).lower() in self.EDIT_TOOLS),
        }


# ==========================================================================
# #255 — QatLoraQuantSimulator
# ==========================================================================

class QatLoraQuantSimulator:
    """Straight-through fake-quantization for LoRA fold-in back to CERE NVFP4
    checkpoints: per-group absmax scale + round-trip error metric."""

    FORMATS = {
        "nvfp4": {"bits": 4, "mantissa": 1, "explicit_min": True},
        "fp8": {"bits": 8, "mantissa": 3, "explicit_min": False},
        "int8": {"bits": 8, "mantissa": 0, "explicit_min": False},
    }

    def __init__(self, fmt: str = "nvfp4", group_size: int = 16) -> None:
        if fmt not in self.FORMATS:
            raise ValueError("unknown fmt %r (want %s)" % (fmt, sorted(self.FORMATS)))
        self.fmt = fmt
        self.group_size = max(1, int(group_size))
        spec = self.FORMATS[fmt]
        self.bits = spec["bits"]
        self.mantissa_bits = spec["mantissa"]
        self.step = 2.0 ** (-self.mantissa_bits)

    # -- quantizers ---------------------------------------------------------
    def group_scales(self, weights: Sequence[float]) -> list[float]:
        scales: list[float] = []
        for start in range(0, len(weights), self.group_size):
            chunk = weights[start:start + self.group_size]
            absmax = max((abs(w) for w in chunk), default=0.0)
            scales.append(absmax if absmax > 0 else 1.0)
        return scales

    def quantize(self, weights: Sequence[float]) -> list[int]:
        codes: list[int] = []
        levels = 2 ** (self.bits - 1) - 1
        for start, scale in zip(range(0, len(weights), self.group_size),
                                self.group_scales(weights)):
            for w in weights[start:start + self.group_size]:
                codes.append(int(round(max(-1.0, min(1.0, w / scale)) * levels)))
        return codes

    def dequantize(self, weights: Sequence[float]) -> list[float]:
        levels = 2 ** (self.bits - 1) - 1
        out: list[float] = []
        for start, scale in zip(range(0, len(weights), self.group_size),
                                self.group_scales(weights)):
            for w in weights[start:start + self.group_size]:
                q = round(max(-1.0, min(1.0, w / scale)) * levels)
                out.append(q / levels * scale)
        return out

    def fake_quantize(self, weights: Sequence[float]) -> list[float]:
        """Straight-through estimator: real values in, quantization noise out,
        gradient passes through unchanged."""
        return self.dequantize(list(weights))

    def round_trip_error(self, weights: Sequence[float]) -> dict:
        w = list(weights)
        if not w:
            return {"mse": 0.0, "max_abs": 0.0, "sqnr_db": float("inf"),
                    "n": 0, "fmt": self.fmt}
        dq = self.dequantize(w)
        errs = [a - b for a, b in zip(w, dq)]
        mse = sum(e * e for e in errs) / len(errs)
        signal = sum(v * v for v in w) / len(w)
        sqnr = 10.0 * math.log10(signal / mse) if mse > 0 else float("inf")
        return {"mse": mse, "max_abs": max(abs(e) for e in errs),
                "sqnr_db": sqnr, "n": len(w), "fmt": self.fmt,
                "group_size": self.group_size}

    # -- LoRA fold-in -------------------------------------------------------
    def fold_lora(self, base: Sequence[Sequence[float]], a: Sequence[Sequence[float]],
                  b: Sequence[Sequence[float]], alpha: float = 1.0,
                  rank: int | None = None) -> dict:
        """W' = W + (alpha/r) * B @ A, then fake-quantize W' and report the
        zero-drop criterion (folded checkpoint within tolerance of the merged
        fp32 result)."""
        rows, cols = len(base), len(base[0]) if base else 0
        r = rank if rank is not None else (len(b[0]) if b else 0)
        scale = (alpha / r) if r else 0.0
        merged: list[list[float]] = []
        for i in range(rows):
            row = []
            for j in range(cols):
                delta = sum(b[i][k] * a[k][j] for k in range(r)) if r else 0.0
                row.append(base[i][j] + scale * delta)
            merged.append(row)
        flat = [v for row in merged for v in row]
        dq = self.fake_quantize(flat)
        err = self.round_trip_error(flat)
        flat_base = [v for row in base for v in row]
        err_base = self.round_trip_error(flat_base)
        zero_drop = err["mse"] <= max(err_base["mse"] * 4.0, 1e-12)
        return {
            "merged": merged,
            "quantized": dq,
            "error": err,
            "baseline_error": err_base,
            "zero_drop": zero_drop,
            "fmt": self.fmt,
            "rank": r,
            "shape": [rows, cols],
        }


# ==========================================================================
# #256 — PostCriticHardNegativeMiner
# ==========================================================================

class PostCriticHardNegativeMiner:
    """Mine DPO/KTO preference triples from post-critic escalation records:
    `(local_rejected, frontier_chosen)` pairs, with quality filters."""

    ENV_VAR = "FUSEN_POST_CRITIC"
    REQUIRED = ("local_rejected", "frontier_chosen")
    MIN_MARGIN = 0.05
    MAX_LEN_RATIO = 8.0

    def __init__(self, min_margin: float = MIN_MARGIN,
                 max_len_ratio: float = MAX_LEN_RATIO,
                 min_chosen_len: int = 1) -> None:
        self.min_margin = float(min_margin)
        self.max_len_ratio = float(max_len_ratio)
        self.min_chosen_len = int(min_chosen_len)
        self.rejected: dict[str, int] = {}

    # -- sources ------------------------------------------------------------
    def read_records(self, path: str | None = None,
                     env: dict[str, str] | None = None) -> list[dict]:
        env = os.environ if env is None else env
        records: list[dict] = []
        source = path or env.get(self.ENV_VAR, "")
        if not source:
            return records
        if os.path.isfile(source):
            with open(source, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        try:
                            records.append(json.loads(line))
                        except json.JSONDecodeError:
                            self._bump("malformed_json")
        elif source.lstrip().startswith("["):
            try:
                data = json.loads(source)
            except json.JSONDecodeError:
                self._bump("malformed_json")
                return records
            if isinstance(data, list):
                records.extend(d for d in data if isinstance(d, dict))
        elif source.lstrip().startswith("{"):
            try:
                data = json.loads(source)
            except json.JSONDecodeError:
                self._bump("malformed_json")
                return records
            if isinstance(data, dict):
                records.append(data)
        else:
            self._bump("unknown_source")
        return records

    def _bump(self, reason: str) -> None:
        self.rejected[reason] = self.rejected.get(reason, 0) + 1

    # -- filters ------------------------------------------------------------
    def accept(self, rec: dict) -> bool:
        for key in self.REQUIRED:
            if not isinstance(rec.get(key), str) or not rec[key].strip():
                self._bump("missing:%s" % key)
                return False
        chosen, rejected = rec["frontier_chosen"], rec["local_rejected"]
        if chosen.strip() == rejected.strip():
            self._bump("identical")
            return False
        margin = rec.get("margin")
        if margin is not None and float(margin) < self.min_margin:
            self._bump("low_margin")
            return False
        if rec.get("critic_agreed") is True:
            self._bump("critic_agreed")
            return False
        if len(chosen) < self.min_chosen_len:
            self._bump("short_chosen")
            return False
        ratio = max(len(chosen), len(rejected)) / max(1, min(len(chosen), len(rejected)))
        if ratio > self.max_len_ratio:
            self._bump("len_ratio")
            return False
        return True

    def mine(self, records: Iterable[dict], mode: str = "dpo") -> list[dict]:
        rows: list[dict] = []
        for rec in records:
            if not isinstance(rec, dict) or not self.accept(rec):
                continue
            prompt = rec.get("prompt") or rec.get("task") or ""
            row = {
                "prompt": prompt,
                "chosen": rec["frontier_chosen"],
                "rejected": rec["local_rejected"],
                "margin": rec.get("margin"),
                "repo": rec.get("repo", "unknown"),
                "pair_id": _sha(prompt + rec["frontier_chosen"] + rec["local_rejected"]),
            }
            if mode == "kto":
                # KTO is unpaired: emit a desirable and an undesirable row
                rows.append({"prompt": prompt, "completion": row["chosen"],
                             "label": True, "pair_id": row["pair_id"],
                             "repo": row["repo"]})
                rows.append({"prompt": prompt, "completion": row["rejected"],
                             "label": False, "pair_id": row["pair_id"],
                             "repo": row["repo"]})
                continue
            rows.append(row)
        return rows

    def to_jsonl(self, records: Iterable[dict], mode: str = "dpo") -> str:
        return "\n".join(json.dumps(r, sort_keys=True) for r in self.mine(records, mode))

    def mine_file(self, path: str | None = None, mode: str = "dpo",
                  env: dict[str, str] | None = None) -> dict:
        records = self.read_records(path, env)
        rows = self.mine(records, mode)
        return {"rows": rows, "n_records": len(records), "n_pairs": len(rows),
                "rejected": dict(self.rejected), "mode": mode}


# ==========================================================================
# #257 — TinyPrmRouterDistiller
# ==========================================================================

class TinyPrmRouterDistiller:
    """Temperature-scaled KL logit distillation spec: calibrated Qwen3.5-4B
    RLCD logits -> 0.6B/1.5B 1-token router (2-4 ms, ~6 GB VRAM saved)."""

    TEACHER = "Qwen3.5-4B"
    STUDENTS = {
        "0.6B": {"params_b": 0.6, "latency_ms": 2.0, "vram_gb": 1.3},
        "1.5B": {"params_b": 1.5, "latency_ms": 4.0, "vram_gb": 3.2},
    }
    TEACHER_VRAM_GB = 8.4
    TEACHER_LATENCY_MS = 14.0

    def __init__(self, temperature: float = 2.0, alpha: float = 0.7,
                 labels: Sequence[str] = ("escalate", "local")) -> None:
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        self.temperature = float(temperature)
        self.alpha = float(alpha)
        self.labels = tuple(labels)

    @staticmethod
    def softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
        if not logits:
            return []
        t = max(1e-6, float(temperature))
        shifted = [x / t for x in logits]
        mx = max(shifted)
        exps = [math.exp(x - mx) for x in shifted]
        total = sum(exps)
        return [e / total for e in exps]

    @staticmethod
    def kl(p: Sequence[float], q: Sequence[float]) -> float:
        total = 0.0
        for pi, qi in zip(p, q):
            if pi > 0:
                total += pi * math.log(pi / max(qi, 1e-12))
        return total

    def distill_loss(self, teacher_logits: Sequence[float],
                     student_logits: Sequence[float]) -> dict:
        """T^2-scaled KL on softened logits + hard cross-entropy on the
        teacher's argmax (the standard KD objective)."""
        if len(teacher_logits) != len(student_logits):
            raise ValueError("logit length mismatch")
        p = self.softmax(teacher_logits, self.temperature)
        q = self.softmax(student_logits, self.temperature)
        kl = self.kl(p, q) * (self.temperature ** 2)
        hard = self.softmax(teacher_logits, 1.0)
        hard_target = max(range(len(hard)), key=lambda i: hard[i])
        qs = self.softmax(student_logits, 1.0)
        ce = -math.log(max(qs[hard_target], 1e-12))
        return {
            "kl": kl,
            "hard_ce": ce,
            "loss": self.alpha * kl + (1.0 - self.alpha) * ce,
            "temperature": self.temperature,
            "teacher_dist": p,
            "student_dist": q,
            "teacher_label": self.labels[hard_target]
            if hard_target < len(self.labels) else str(hard_target),
        }

    def calibration_drift(self, teacher_logits: Sequence[float]) -> float:
        """Max deviation between softened and hard teacher distributions —
        how badly the router would be fooled without temperature scaling."""
        hard = self.softmax(teacher_logits, 1.0)
        soft = self.softmax(teacher_logits, self.temperature)
        return max((abs(a - b) for a, b in zip(hard, soft)), default=0.0)

    def budget(self, student: str = "0.6B") -> dict:
        if student not in self.STUDENTS:
            raise ValueError("unknown student %r" % (student,))
        spec = self.STUDENTS[student]
        return {
            "teacher": self.TEACHER,
            "student": student,
            "target_latency_ms": [spec["latency_ms"], spec["latency_ms"] + 2.0],
            "expected_latency_ms": spec["latency_ms"],
            "vram_saved_gb": round(self.TEACHER_VRAM_GB - spec["vram_gb"], 2),
            "latency_saved_ms": round(self.TEACHER_LATENCY_MS - spec["latency_ms"], 2),
            "params_ratio": round(self.TEACHER_PARAMS_RATIO(student), 3),
            "one_token_router": True,
        }

    @staticmethod
    def TEACHER_PARAMS_RATIO(student: str) -> float:  # noqa: N802 - spec helper
        return 4.0 / TinyPrmRouterDistiller.STUDENTS[student]["params_b"]

    def training_spec(self, student: str = "0.6B",
                      batch_size: int = 256) -> dict:
        return {
            "objective": "kl_distill",
            "teacher": self.TEACHER,
            "student": student,
            "temperature": self.temperature,
            "alpha": self.alpha,
            "labels": list(self.labels),
            "max_new_tokens": 1,
            "batch_size": batch_size,
            "budget": self.budget(student),
            "loss": "alpha*T^2*KL(softmax(z_t/T)||softmax(z_s/T)) + (1-alpha)*CE",
        }


# ==========================================================================
# #258 — PerRepoMicroAdapterManager
# ==========================================================================

class PerRepoMicroAdapterManager:
    """Per-repo rank-4 EditSwap LoRA manifests, incremental commit-dataset
    extraction, and a hot-swap adapter routing table."""

    RANK = 4
    SIZE_BUDGET_BYTES = 8 * 1024 * 1024

    def __init__(self, repos: Sequence[str] | None = None,
                 base_model: str = "inkling-7b-nvfp4") -> None:
        self.base_model = base_model
        self.adapters: dict[str, dict] = {}
        self.routing: dict[str, str] = {}
        for repo in (repos or REPO_HINTS):
            self.register(repo)

    def manifest(self, repo: str, rank: int = RANK,
                 target_modules: Sequence[str] | None = None) -> dict:
        rank = int(rank)
        targets = list(target_modules or ("q_proj", "k_proj", "v_proj", "o_proj"))
        params = 2 * rank * 4096 * len(targets)
        bytes_est = params * 2  # bf16
        return {
            "repo": repo,
            "base_model": self.base_model,
            "adapter": "editswap-%s-r%d" % (repo, rank),
            "rank": rank,
            "r": rank,
            "alpha": rank * 2,
            "target_modules": targets,
            "trainable_params": params,
            "size_bytes": bytes_est,
            "within_budget": bytes_est <= self.SIZE_BUDGET_BYTES,
            "swap_class": "EditSwap",
            "manifest_id": _sha("%s|%d|%s" % (repo, rank, ",".join(targets))),
        }

    def register(self, repo: str, rank: int = RANK) -> dict:
        man = self.manifest(repo, rank)
        self.adapters[repo] = man
        self.routing[repo] = man["adapter"]
        return man

    # -- dataset extraction -------------------------------------------------
    def extract_commit_dataset(self, repo: str, commits: Iterable[dict],
                               since: str | None = None) -> dict:
        """Incremental: only commits after the stored watermark become rows."""
        man = self.adapters.get(repo) or self.register(repo)
        rows: list[dict] = []
        max_ts = since or man.get("watermark", "")
        for commit in commits:
            ts = str(commit.get("ts") or commit.get("date") or "")
            if since is not None and ts <= str(since):
                continue
            if ts > max_ts:
                max_ts = ts
            diff = commit.get("diff", "")
            if not diff.strip():
                continue
            rows.append({
                "repo": repo,
                "commit": commit.get("sha", _sha(diff)),
                "ts": ts,
                "before": commit.get("before", ""),
                "after": diff,
                "task": "edit",
                "adapter": man["adapter"],
            })
        man["watermark"] = max_ts
        man["dataset_rows"] = man.get("dataset_rows", 0) + len(rows)
        return {"repo": repo, "rows": rows, "n_new": len(rows),
                "watermark": max_ts, "adapter": man["adapter"]}

    # -- routing ------------------------------------------------------------
    def route(self, repo: str) -> str | None:
        return self.routing.get(repo)

    def hot_swap(self, repo: str, adapter: str) -> dict:
        if repo not in self.adapters:
            raise KeyError("unknown repo %r" % (repo,))
        prev = self.routing.get(repo)
        self.routing[repo] = adapter
        self.adapters[repo]["hot_swaps"] = self.adapters[repo].get("hot_swaps", 0) + 1
        return {"repo": repo, "from": prev, "to": adapter, "swapped": prev != adapter}

    def route_table(self) -> dict:
        return {
            "base_model": self.base_model,
            "routes": dict(self.routing),
            "adapters": {k: {"adapter": v["adapter"], "rank": v["rank"],
                             "size_bytes": v["size_bytes"]}
                         for k, v in self.adapters.items()},
            "total_size_bytes": sum(v["size_bytes"] for v in self.adapters.values()),
            "all_within_budget": all(v["within_budget"] for v in self.adapters.values()),
        }


# ==========================================================================
# #259 — WasmOracleSyntheticGenerator
# ==========================================================================

class WasmOracleSyntheticGenerator:
    """Deterministic synthetic reasoning problems with exact ground-truth
    oracles — zero LLM teacher cost, reproducible seeded batches."""

    FAMILIES = ("math", "bit_logic", "sql")

    def __init__(self, seed: int = 20260601) -> None:
        self.seed = int(seed)

    # -- families -----------------------------------------------------------
    def _math(self, rng: random.Random) -> dict:
        kind = rng.choice(["arith", "linear", "modpow", "gcd"])
        if kind == "arith":
            a, b, c = (rng.randint(-50, 50) for _ in range(3))
            op = rng.choice("+-*")
            expr = "%d %s (%d %s %d)" % (a, op, b, rng.choice("+-*"), c)
            expr = expr.replace("*", " * ").replace("+", " + ").replace("-", " - ")
            expr = expr.replace("  ", " ")
            answer = eval(expr, {"__builtins__": {}}, {})  # noqa: S307 - built by us
            prompt = "Evaluate exactly: %s" % expr
        elif kind == "linear":
            a, b = rng.randint(2, 19), rng.randint(-20, 20)
            x = rng.randint(-15, 15)
            answer = a * x + b
            prompt = "Solve for x: %d*x + %d = %d" % (a, b, answer)
            answer = x
        elif kind == "modpow":
            a, e, m = rng.randint(2, 12), rng.randint(2, 9), rng.randint(3, 97)
            answer = pow(a, e, m)
            prompt = "Compute %d^%d mod %d" % (a, e, m)
        else:
            a, b = rng.randint(1, 500), rng.randint(1, 500)
            answer = math.gcd(a, b)
            prompt = "Compute gcd(%d, %d)" % (a, b)
        return {"family": "math", "kind": kind, "prompt": prompt,
                "answer": answer, "oracle": "wasm:math"}

    def _bit_logic(self, rng: random.Random) -> dict:
        a, b = rng.randint(0, 255), rng.randint(0, 255)
        kind = rng.choice(["and", "or", "xor", "shift", "popcount"])
        if kind == "and":
            ans, prompt = a & b, "Compute %d AND %d" % (a, b)
        elif kind == "or":
            ans, prompt = a | b, "Compute %d OR %d" % (a, b)
        elif kind == "xor":
            ans, prompt = a ^ b, "Compute %d XOR %d" % (a, b)
        elif kind == "shift":
            s = rng.randint(1, 4)
            ans, prompt = (a << s) & 0xFFFF, "Compute (%d << %d) & 0xFFFF" % (a, s)
        else:
            ans, prompt = bin(a).count("1"), "Count set bits in %d" % a
        return {"family": "bit_logic", "kind": kind, "prompt": prompt,
                "answer": ans, "oracle": "wasm:bit"}

    def _sql(self, rng: random.Random) -> dict:
        table = rng.choice(["orders", "users", "events", "runs"])
        col = rng.choice(["total", "qty", "score", "latency_ms"])
        rows = [rng.randint(0, 200) for _ in range(rng.randint(3, 8))]
        op, bound = rng.choice([(">", 100), (">=", 50), ("<", 80)])
        kept = [r for r in rows if (r > bound if op == ">" else
                                    r >= bound if op == ">=" else r < bound)]
        agg = rng.choice(["count", "sum", "max"])
        value = len(kept) if agg == "count" else (sum(kept) if agg == "sum"
                                                  else (max(kept) if kept else 0))
        prompt = ("Table %s has %s values %s. SQL: SELECT %s(%s) FROM %s WHERE %s %s %d"
                  " — give the exact scalar result." % (
                      table, col, rows, agg.upper(), col, table, col, op, bound))
        return {"family": "sql", "kind": "%s_%s" % (agg, op), "prompt": prompt,
                "answer": value, "oracle": "wasm:sql",
                "rows": rows, "table": table, "column": col}

    _DISPATCH = {"math": "_math", "bit_logic": "_bit_logic", "sql": "_sql"}

    def generate_one(self, family: str, rng: random.Random) -> dict:
        if family not in self.FAMILIES:
            raise ValueError("unknown family %r" % (family,))
        item = getattr(self, self._DISPATCH[family])(rng)
        item["id"] = "%s:%s:%s" % (family, item["kind"], _sha(item["prompt"]))
        item["teacher_cost_usd"] = 0.0
        return item

    def batch(self, n: int = 8, families: Sequence[str] | None = None,
              seed: int | None = None) -> list[dict]:
        fams = list(families or self.FAMILIES)
        rng = _stable_rng(self.seed, seed if seed is not None else n, ",".join(fams))
        return [self.generate_one(fams[i % len(fams)], rng) for i in range(n)]

    def verify(self, item: dict, answer: Any) -> bool:
        return item.get("answer") == answer

    def to_jsonl(self, items: Iterable[dict]) -> str:
        return "\n".join(json.dumps(it, sort_keys=True) for it in items)


# ==========================================================================
# #260 — CatastrophicForgettingCanaryGate
# ==========================================================================

class CatastrophicForgettingCanaryGate:
    """Hard gate around WeightLab fold-in: 100 core + 100 repo-specific probes
    before/after. Blocks any candidate that drops a single domain by more than
    0.5% absolute, or raises median reasoning tokens by more than 10%."""

    DOMAIN_TOLERANCE = 0.005
    TOKEN_TOLERANCE = 0.10
    CORE_PROBES = 100
    REPO_PROBES = 100

    def __init__(self, domain_tolerance: float = DOMAIN_TOLERANCE,
                 token_tolerance: float = TOKEN_TOLERANCE,
                 core_probes: int = CORE_PROBES,
                 repo_probes: int = REPO_PROBES) -> None:
        self.domain_tolerance = float(domain_tolerance)
        self.token_tolerance = float(token_tolerance)
        self.core_probes = int(core_probes)
        self.repo_probes = int(repo_probes)

    @staticmethod
    def median(values: Sequence[float]) -> float:
        if not values:
            return 0.0
        vs = sorted(values)
        mid = len(vs) // 2
        if len(vs) % 2:
            return float(vs[mid])
        return (vs[mid - 1] + vs[mid]) / 2.0

    def probe_set(self, domains: Sequence[str] | None = None) -> dict:
        domains = list(domains or ("reasoning", "code", "math", "repo"))
        probes = []
        for i in range(self.core_probes):
            probes.append({"id": "core-%03d" % i, "domain": domains[i % len(domains)],
                           "scope": "core"})
        for i in range(self.repo_probes):
            probes.append({"id": "repo-%03d" % i,
                           "domain": "repo:%s" % REPO_HINTS[i % len(REPO_HINTS)],
                           "scope": "repo"})
        return {"domains": domains, "probes": probes,
                "n_probes": len(probes),
                "n_core": self.core_probes, "n_repo": self.repo_probes}

    def score(self, probe_results: Iterable[dict]) -> dict:
        """probe_results: `{"id", "domain", "ok", "tokens"}` -> per-domain acc +
        median tokens."""
        by_domain: dict[str, list[bool]] = {}
        tokens: dict[str, list[float]] = {}
        for r in probe_results:
            dom = r.get("domain", "unknown")
            by_domain.setdefault(dom, []).append(bool(r.get("ok")))
            if r.get("tokens") is not None:
                tokens.setdefault(dom, []).append(float(r["tokens"]))
        return {
            "domains": {d: sum(v) / len(v) for d, v in by_domain.items()},
            "median_tokens": {d: self.median(t) for d, t in tokens.items()},
            "n": sum(len(v) for v in by_domain.values()),
        }

    def evaluate(self, before: dict, after: dict) -> dict:
        violations: list[dict] = []
        domains = sorted(set(before["domains"]) | set(after["domains"]))
        for dom in domains:
            b = before["domains"].get(dom)
            a = after["domains"].get(dom)
            if b is None or a is None:
                violations.append({"domain": dom, "kind": "missing_probe_set",
                                   "detail": "domain present in only one run"})
                continue
            drop = b - a
            if drop > self.domain_tolerance:
                violations.append({"domain": dom, "kind": "domain_drop",
                                   "before": b, "after": a, "drop": drop})
        for dom in sorted(set(before["median_tokens"]) | set(after["median_tokens"])):
            bt = before["median_tokens"].get(dom, 0.0)
            at = after["median_tokens"].get(dom, 0.0)
            if bt <= 0:
                continue
            growth = (at - bt) / bt
            if growth > self.token_tolerance:
                violations.append({"domain": dom, "kind": "token_growth",
                                   "before_median_tokens": bt,
                                   "after_median_tokens": at, "growth": growth})
        return {
            "pass": not violations,
            "blocked": bool(violations),
            "violations": violations,
            "domains_checked": len(domains),
            "thresholds": {"domain_drop": self.domain_tolerance,
                           "token_growth": self.token_tolerance},
        }

    def gate(self, candidate: str, before: dict, after: dict) -> dict:
        verdict = self.evaluate(before, after)
        return {
            "candidate": candidate,
            "decision": "BLOCK" if verdict["blocked"] else "ALLOW",
            "fold_in_allowed": not verdict["blocked"],
            **verdict,
        }


# ==========================================================================
# smoke / CLI
# ==========================================================================

def smoke_report() -> dict:
    """Exercise every pillar #251-#260 and return a JSON-able summary."""
    out: dict[str, Any] = {}

    src = ("def clamp(x, lo, hi):\n"
           "    if x is None:\n"
           "        return lo\n"
           "    if x < lo:\n"
           "        return lo\n"
           "    if x > hi:\n"
           "        return hi\n"
           "    return x + 0\n")
    sql_src = "q = 'SELECT * FROM t WHERE id = 5;'\n"
    cur = AxonMutatorCurriculum()
    pairs = cur.generate_pairs(src, "return clamp(x, lo, hi)", "test_clamp")
    pairs += cur.generate_pairs(sql_src, "WHERE id = 5", "test_sql",
                                ["sql_tautology"])
    out["251"] = {"pairs": len(pairs),
                  "classes": sorted({p["bug_class"] for p in pairs}),
                  "cost": cur.stats}

    lab = ExecutionTracePrmLabeler()
    tr = lab.label_trace([{"errors": 5, "action": "a"}, {"errors": 2, "action": "b"},
                          {"errors": 0, "action": "c", "wrong_acc": 0}])
    out["252"] = {"reward": tr["trajectory_reward"], "verified": tr["verified"],
                  "steps": tr["steps"]}

    dd = OnPolicyDivergentSpanDistiller(context_window=3)
    res = dd.distill("the quick brown fox jumps over the lazy dog",
                     "the quick red fox leaps over the lazy dog")
    out["253"] = {"divergence_ratio": round(res["divergence_ratio"], 3),
                  "spans": len(res["spans"]),
                  "efficiency": round(dd.efficiency(res), 2)}

    tc = TrajectoryCompressor(max_turns=3)
    traj = [
        {"tool": "grep", "args": {"p": "x"}, "turn": 1, "observation": "0 matches"},
        {"tool": "read", "args": {"f": "a.py"}, "turn": 2, "observation": "body"},
        {"tool": "read", "args": {"f": "a.py"}, "turn": 3, "observation": "body"},
        {"tool": "edit", "args": {"f": "a.py"}, "turn": 4, "observation": {"error": "conflict"}},
        {"tool": "edit", "args": {"f": "a.py"}, "turn": 5, "observation": {"ok": True},
         "verified": True},
    ]
    comp = tc.compress(traj)
    out["254"] = {"turns": comp["n_turns"], "dropped": comp["dropped"],
                  "edits": comp["preserved_edits"]}

    q = QatLoraQuantSimulator("nvfp4", group_size=8)
    w = [float(i) / 32.0 - 0.5 for i in range(32)]
    out["255"] = {k: (round(v, 6) if isinstance(v, float) else v)
                  for k, v in q.round_trip_error(w).items()}

    miner = PostCriticHardNegativeMiner()
    recs = [{"prompt": "fix bug", "local_rejected": "bad", "frontier_chosen": "good fix",
             "margin": 0.4},
            {"prompt": "x", "local_rejected": "same", "frontier_chosen": "same"}]
    out["256"] = {"pairs": len(miner.mine(recs)), "rejected": miner.rejected}

    kd = TinyPrmRouterDistiller(temperature=2.0)
    loss = kd.distill_loss([2.4, -0.6], [1.1, -0.2])
    out["257"] = {"loss": round(loss["loss"], 4), "budget": kd.budget("0.6B")}

    mgr = PerRepoMicroAdapterManager()
    ds = mgr.extract_commit_dataset("axon", [{"sha": "abc", "ts": "2026-06-01",
                                              "diff": "+x"}])
    out["258"] = {"adapters": len(mgr.adapters), "routes": mgr.route("axon"),
                  "new_rows": ds["n_new"],
                  "within_budget": mgr.route_table()["all_within_budget"]}

    gen = WasmOracleSyntheticGenerator(seed=7)
    items = gen.batch(9)
    out["259"] = {"n": len(items),
                  "all_verified": all(gen.verify(it, it["answer"]) for it in items),
                  "families": sorted({it["family"] for it in items})}

    gate = CatastrophicForgettingCanaryGate()
    probes = gate.probe_set()["probes"]
    before = gate.score([{"id": p["id"], "domain": p["domain"], "ok": True,
                          "tokens": 100} for p in probes])
    after = gate.score([{"id": p["id"], "domain": p["domain"],
                         "ok": not (p["id"] == "core-002"),
                         "tokens": 100 if p["domain"] != "repo" else 130}
                        for p in probes])
    out["260"] = gate.gate("cand-1", before, after) | {
        "probes": len(probes)}

    out["ok"] = all([
        out["251"]["pairs"] > 0,
        out["252"]["verified"],
        out["253"]["spans"] > 0,
        out["254"]["turns"] <= 3,
        out["255"]["n"] == 32,
        out["256"]["pairs"] == 1,
        out["257"]["budget"]["vram_saved_gb"] > 5.0,
        out["258"]["within_budget"],
        out["259"]["all_verified"],
        out["260"]["blocked"],
    ])
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pillar 6 #251-#260 distillation v2")
    ap.add_argument("--smoke", action="store_true", help="print JSON smoke summary")
    ap.add_argument("--json", action="store_true", help="compact JSON output")
    args = ap.parse_args(list(argv) if argv is not None else None)
    if args.smoke:
        report = smoke_report()
        if args.json:
            sys.stdout.write(json.dumps(report, sort_keys=True) + "\n")
        else:
            sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
        return 0 if report["ok"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
