#!/usr/bin/env python3
"""Pure-Python RLCD Temperature & K-Class Label-Bias Calibrator for Jev Sliced-`lm_head` Decisions.

Fits scalar temperature `T > 0` and per-class logit bias vector `b in R^K` on held-out
`(logits, label_idx)` pairs via regularized cross-entropy gradient descent in < 50ms on CPU,
returning Expected Calibration Error (ECE) before & after calibration for `jev_decide_sliced`
and `jev_decide_batch`.
"""
from __future__ import annotations

import argparse
import json
import math
import unittest
from pathlib import Path
from typing import Any


def _softmax(vec: list[float]) -> list[float]:
    m = max(vec)
    exps = [math.exp(max(-60.0, min(60.0, v - m))) for v in vec]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def compute_ece(logits_list: list[list[float]], labels: list[int], *, temperature: float = 1.0, bias: list[float] | None = None, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over `n_bins` confidence buckets."""
    if not logits_list:
        return 0.0
    inv_t = 1.0 / max(float(temperature), 1e-4)
    b = bias or [0.0] * len(logits_list[0])
    bins: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
    for row, y in zip(logits_list, labels):
        scaled = [(row[j] + b[j]) * inv_t for j in range(len(row))]
        probs = _softmax(scaled)
        pred = max(range(len(probs)), key=lambda j: probs[j])
        conf = probs[pred]
        acc = 1.0 if pred == y else 0.0
        bi = min(n_bins - 1, int(conf * n_bins))
        bins[bi].append((conf, acc))
    n = len(logits_list)
    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        avg_conf = sum(c for c, _ in bucket) / len(bucket)
        avg_acc = sum(a for _, a in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_conf - avg_acc)
    return round(ece, 5)


def fit_jev_calibration(
    logits_list: list[list[float]],
    labels: list[int],
    *,
    steps: int = 250,
    lr: float = 0.15,
    l2_bias: float = 1e-3,
) -> dict[str, Any]:
    """Fit `(temperature, label_bias)` minimizing NLL + L2 regularization on CPU (zero external deps)."""
    if not logits_list or len(logits_list) != len(labels):
        raise ValueError("logits_list and labels must be non-empty and equal length")
    k = len(logits_list[0])
    if k < 1:
        raise ValueError("Each logits row must have at least 1 class")
    for idx, (row, y) in enumerate(zip(logits_list, labels)):
        if len(row) != k:
            raise ValueError(f"Row {idx} length {len(row)} != expected {k}")
        if not isinstance(y, int) or isinstance(y, bool) or y < 0 or y >= k:
            raise ValueError(f"Label {y!r} at index {idx} out of bounds [0, {k - 1}]")
    n = len(logits_list)
    before_ece = compute_ece(logits_list, labels, temperature=1.0, bias=[0.0] * k)

    log_t = 0.0
    bias = [0.0] * k
    for _ in range(steps):
        t = math.exp(max(-3.0, min(3.0, log_t)))
        inv_t = 1.0 / t
        g_log_t = 0.0
        g_b = [0.0] * k
        for row, y in zip(logits_list, labels):
            shifted = [row[j] + bias[j] for j in range(k)]
            probs = _softmax([v * inv_t for v in shifted])
            for j in range(k):
                diff = probs[j] - (1.0 if j == y else 0.0)
                g_b[j] += diff * inv_t
                g_log_t += diff * (-shifted[j] * inv_t)
        log_t -= lr * (g_log_t / n)
        log_t = max(-2.5, min(2.5, log_t))
        for j in range(k):
            bias[j] -= lr * ((g_b[j] / n) + l2_bias * bias[j])
        # Center bias so sum(bias) == 0 (identifiability)
        mean_b = sum(bias) / k
        bias = [v - mean_b for v in bias]

    temp = round(math.exp(log_t), 5)
    bias_out = [round(v, 5) for v in bias]
    after_ece = compute_ece(logits_list, labels, temperature=temp, bias=bias_out)
    return {
        "schema": "axon.jev_calibration/1",
        "num_samples": n,
        "num_classes": k,
        "temperature": temp,
        "label_bias": bias_out,
        "ece_before": before_ece,
        "ece_after": after_ece,
        "ece_improved": after_ece <= before_ece,
    }


class _SelfTest(unittest.TestCase):
    def test_calibration_reduces_bias_and_ece(self) -> None:
        # Synthetic miscalibrated logits: overconfident temperature + strong class-0 offset
        logits = [[4.0, 0.0] for _ in range(40)] + [[1.0, 0.0] for _ in range(40)]
        labels = [0] * 35 + [1] * 5 + [1] * 35 + [0] * 5
        res = fit_jev_calibration(logits, labels, steps=300, lr=0.2)
        self.assertLess(res["ece_after"], res["ece_before"])
        self.assertLess(res["ece_after"], 0.08)
        self.assertGreater(res["label_bias"][1], res["label_bias"][0])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RLCD Temperature & Bias Calibrator for Jev Decisions")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--input-json", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    if args.input_json and args.input_json.is_file():
        doc = json.loads(args.input_json.read_text(encoding="utf-8"))
        print(json.dumps(fit_jev_calibration(doc["logits"], doc["labels"]), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
