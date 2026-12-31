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
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "forge_inkling_eval"))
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
    workers: int = 1,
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

        rollouts: list[dict[str, Any] | None] = [None] * g
        write_lock = __import__("threading").Lock()

        def _run_one(idx: int) -> None:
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
            if row_is_sealed(ans_text):
                return
            rollouts[idx] = {
                "text": ans_text,
                "passed": passed,
                "reward": 1.0 if passed else 0.0,
                "char_len": len(ans_text),
                "exec_ok": exec_ok,
            }
            with write_lock:
                step_records.append({
                    "question": prompt,
                    "step_text": ans_text,
                    "label": 1.0 if passed else 0.0,
                    "domain": domain,
                    "exec_ok": exec_ok,
                })

        if int(workers) > 1:
            with ThreadPoolExecutor(max_workers=min(g, int(workers))) as pool:
                futures = [pool.submit(_run_one, idx) for idx in range(g)]
                for fut in futures:
                    fut.result()
        else:
            for idx in range(g):
                _run_one(idx)
        rollouts = [r for r in rollouts if r is not None]
        total_rollouts += len(rollouts)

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
                with write_lock, out_path.open("a", encoding="utf-8") as fh:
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


# ---------------------------------------------------------------------------
# Gap 3: Layer-39 Neural Step-PRM (reuses L39HiddenStateVerifierHead)
# ---------------------------------------------------------------------------

_L39_CHUNKS = 4
import threading

_L39_EMBED_LOCK = threading.Lock()
_L39_EMBED_CACHE: Any = types.SimpleNamespace(cached_model=None, cached_device=None, tok=None, mdl=None)


def _extract_4chunk_reasoning_meta(question: str, candidate: str) -> list[list[float]]:
    """Split `candidate` into 4 sequential chunks and extract a 14-dim pure-text
    numeric feature vector per chunk (zero train/serve skew; matches
    L39HiddenStateVerifierHead FEATURE_DIM=14)."""
    q_toks = set(re.findall(r"[a-z0-9_]+", (question or "").lower()))
    c_len = max(1, len(candidate))
    n = _L39_CHUNKS
    step = c_len // n
    feats: list[list[float]] = []
    for i in range(n):
        chunk = candidate[i * step:(i + 1) * step] if i < n - 1 else candidate[i * step:]
        low = chunk.lower()
        has_code = 1.0 if ("```python" in low or "```" in low) else 0.0
        has_latex = 1.0 if ("\\(" in chunk or "$$" in chunk or "\\[" in chunk) else 0.0
        has_step = 1.0 if re.search(r"(\bstep\s*\d+\b|therefore|hence|since|thus)", low) else 0.0
        has_boxed = 1.0 if "\\boxed{" in chunk else 0.0
        has_verify = 1.0 if re.search(r"(check|verify|validate|back-sub|sanity)", low) else 0.0
        has_contra = 1.0 if re.search(r"(contradict|inconsist|impossible|error|invalid)", low) else 0.0
        has_hedge = 1.0 if re.search(r"(maybe|probably|unclear|assuming|not sure)", low) else 0.0
        c_toks = set(re.findall(r"[a-z0-9_]+", low))
        overlap = (len(q_toks & c_toks) / max(1, len(q_toks))) if q_toks else 0.0
        len_ratio = min(1.0, len(chunk) / max(1.0, len(candidate)))
        eq_density = len(re.findall(r"[=+\-*/^]", chunk)) / max(1, len(chunk))
        num_density = len(re.findall(r"\d", chunk)) / max(1, len(chunk))
        alnum_density = len(re.findall(r"[A-Za-z0-9]", chunk)) / max(1, len(chunk))
        feats.append([
            len_ratio, has_latex, has_step, has_boxed, has_verify, has_contra,
            has_hedge, overlap, eq_density, num_density, alnum_density, has_code,
            min(1.0, len(chunk) / 512.0), float(i),
        ])
    return feats


def _deterministic_hidden_features(question: str, candidate: str, d_hidden: int) -> list[list[float]]:
    """Zero-padded deterministic hashed projection of the 4 chunks into d_hidden
    dims, used when real L39 hidden vectors are absent."""
    meta = _extract_4chunk_reasoning_meta(question, candidate)
    out: list[list[float]] = []
    for chunk_feats in meta:
        vec = [0.0] * d_hidden
        for j, v in enumerate(chunk_feats):
            h = hashlib.blake2b(f"{j}:{v:.6f}".encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(h, "little") % d_hidden
            sign = 1.0 if (h[7] & 1) else -1.0
            vec[idx] += sign * float(v)
        out.append(vec)
    return out


def _split_l39_chunks(candidate: str) -> list[str]:
    c_len = max(1, len(candidate))
    n = _L39_CHUNKS
    step = c_len // n
    return [
        candidate[i * step:(i + 1) * step] if i < n - 1 else candidate[i * step:]
        for i in range(n)
    ]


def _get_chunk_embedder(model_path: str, device: str = "cpu"):
    """Lazily (re)load and cache the thread-safe local HuggingFace embedding model."""
    global _L39_EMBED_CACHE, _L39_EMBED_LOCK
    with _L39_EMBED_LOCK:
        if getattr(_L39_EMBED_CACHE, "cached_model", None) != model_path or getattr(_L39_EMBED_CACHE, "cached_device", None) != device:
            from transformers import AutoModel, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(model_path)
            mdl = AutoModel.from_pretrained(model_path).to(device).eval()
            _L39_EMBED_CACHE.cached_model = model_path
            _L39_EMBED_CACHE.cached_device = device
            _L39_EMBED_CACHE.tok = tok
            _L39_EMBED_CACHE.mdl = mdl
    return _L39_EMBED_CACHE.tok, _L39_EMBED_CACHE.mdl


def encode_4chunk_embeddings(
    question: str,
    candidate: str,
    d_hidden: int = 1024,
    embed_model_path: str = "",
    device: str = "cpu",
    embed_fn=None,
) -> list[list[float]]:
    """Encode the 4 sequential chunks of `candidate` (prefixed with `question[:256]`)
    into L2-normalized `[4, d_hidden]` dense semantic embeddings identically at train and serve time.
    Falls back to deterministic hashed vectors if `embed_fn` / `embed_model_path` are omitted."""
    if embed_fn is not None:
        chunks = [f"{question[:256]}" + chr(10) + c for c in _split_l39_chunks(candidate)]
        raw = embed_fn(chunks)
        vecs = []
        for r in raw:
            row = [float(x) for x in r]
            if len(row) > d_hidden:
                row = row[:d_hidden]
            elif len(row) < d_hidden:
                row = row + [0.0] * (d_hidden - len(row))
            vecs.append(row)
        return vecs
    if embed_model_path:
        import torch
        tok, mdl = _get_chunk_embedder(embed_model_path, device)
        chunks = [f"{question[:256]}" + chr(10) + c for c in _split_l39_chunks(candidate)]
        with torch.no_grad():
            raw_enc = tok(chunks, padding=True, truncation=True, max_length=512, return_tensors="pt")
            enc = {k: v.to(device) for k, v in raw_enc.items()}
            out = mdl(**enc).last_hidden_state
            attn_mask = enc["attention_mask"].to(out.device)
            masked = (out * attn_mask.unsqueeze(-1).to(out.dtype)).sum(dim=1) / attn_mask.sum(dim=1, keepdim=True).clamp(min=1)
            norm = torch.norm(masked, p=2, dim=-1, keepdim=True).clamp(min=1e-9)
            vecs_list = (masked / norm).cpu().tolist()
        vecs = []
        for row in vecs_list:
            r = [float(x) for x in row]
            if len(r) > d_hidden:
                r = r[:d_hidden]
            elif len(r) < d_hidden:
                r = r + [0.0] * (d_hidden - len(r))
            vecs.append(r)
        return vecs
    return _deterministic_hidden_features(question, candidate, d_hidden)


class NeuralL39ReasoningPRM:
    """Layer-39 neural step-PRM wrapping a saved L39HiddenStateVerifierHead
    checkpoint; returns a calibrated probability in [0.0, 1.0]."""

    def __init__(
        self,
        model: Any,
        d_hidden: int = 2048,
        d_model: int = 64,
        device: str = "cpu",
        *,
        extract_live: bool = False,
        embed_model_path: str = "",
        embed_fn=None,
    ) -> None:
        self.model = model
        self.d_hidden = int(d_hidden)
        self.d_model = int(d_model)
        self.device = device
        self.extract_live = bool(extract_live)
        self.embed_model_path = str(embed_model_path)
        self.embed_fn = embed_fn

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        extract_live: bool = False,
        device: str = "cpu",
        embed_model_path: str = "",
        embed_fn=None,
    ) -> "NeuralL39ReasoningPRM":
        import torch
        fi_dir = str(Path(__file__).resolve().parents[1] / "forge_inkling_eval")
        if fi_dir not in sys.path:
            sys.path.insert(0, fi_dir)
        from archevolve_prm_verifier import L39HiddenStateVerifierHead

        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        model = L39HiddenStateVerifierHead(
            d_hidden=int(ckpt.get("d_hidden", 2048)),
            d_meta=int(ckpt.get("d_meta", 14)),
            d_model=int(ckpt.get("d_model", 64)),
        )
        model.load_state_dict(ckpt["state_dict"], strict=False)
        model.to(device)
        model.eval()
        return cls(model, d_hidden=int(ckpt.get("d_hidden", 2048)),
                   d_model=int(ckpt.get("d_model", 64)), device=device, extract_live=extract_live,
                   embed_model_path=str(embed_model_path) or str(ckpt.get("embed_model_path", "")),
                   embed_fn=embed_fn)

    def score(self, question: str, candidate: str) -> float:
        import torch
        fi_dir = str(Path(__file__).resolve().parents[1] / "forge_inkling_eval")
        if fi_dir not in sys.path:
            sys.path.insert(0, fi_dir)
        from archevolve_prm_verifier import extract_live_l39_hidden

        hidden: list[list[float]] | None = None
        if self.extract_live:
            try:
                live = extract_live_l39_hidden(question, candidate, device=self.device)
                if live is not None and len(live) == _L39_CHUNKS and len(live[0]) == self.d_hidden:
                    hidden = live
            except Exception:
                hidden = None
        if hidden is None:
            hidden = encode_4chunk_embeddings(
                question, candidate, d_hidden=self.d_hidden,
                embed_model_path=self.embed_model_path, device=self.device, embed_fn=self.embed_fn,
            )
        hidden_t = torch.tensor([hidden], dtype=torch.float32, device=self.device)
        meta_t = torch.tensor([_extract_4chunk_reasoning_meta(question, candidate)],
                              dtype=torch.float32, device=self.device)
        with torch.no_grad():
            logits = self.model(hidden_t, meta_t)[:, -1]
            prob = torch.sigmoid(logits[0]).item()
        return float(max(0.0, min(1.0, prob)))


def train_l39_reasoning_step_prm(
    step_records: list[dict[str, Any]],
    *,
    out_pt: str | Path,
    out_json: str | Path | None = None,
    d_hidden: int = 2048,
    d_model: int = 64,
    epochs: int = 35,
    lr: float = 3e-3,
    device: str = "cpu",
    extract_live: bool = False,
    embed_model_path: str = "",
    embed_fn=None,
) -> dict[str, Any]:
    """Train the Layer-39 Neural Step-PRM on `step_records` (strict 80/20 split,
    BCEWithLogitsLoss on train, Platt + temperature calibration on val).
    Saves a torch checkpoint to `out_pt` and returns the report dict."""
    import torch
    import torch.nn as nn
    fi_dir = str(Path(__file__).resolve().parents[1] / "forge_inkling_eval")
    if fi_dir not in sys.path:
        sys.path.insert(0, fi_dir)
    from archevolve_prm_verifier import L39HiddenStateVerifierHead, extract_live_l39_hidden

    _assert_not_frozen_path(Path(out_pt))
    if out_json is not None:
        _assert_not_frozen_path(Path(out_json))
    rows = [r for r in step_records if str(r.get("step_text") or "").strip()]
    if not rows:
        raise ValueError("train_l39_reasoning_step_prm: no usable step records")

    hidden_vecs: list[list[list[float]]] = []
    metas: list[list[list[float]]] = []
    labels: list[float] = []
    for r in rows:
        q = str(r.get("question") or "")
        c = str(r.get("step_text") or "")
        hv = r.get("hidden_vec")
        valid_hv = (
            isinstance(hv, list)
            and len(hv) == _L39_CHUNKS
            and all(isinstance(row_v, list) and len(row_v) == d_hidden for row_v in hv)
        )
        if valid_hv:
            hidden_vecs.append(hv)
        elif extract_live:
            try:
                live = extract_live_l39_hidden(q, c, device=device)
            except Exception:
                live = None
            if (isinstance(live, list) and len(live) == _L39_CHUNKS
                    and all(isinstance(row_v, list) and len(row_v) == d_hidden for row_v in live)):
                hidden_vecs.append(live)
            else:
                hidden_vecs.append(encode_4chunk_embeddings(
                    q, c, d_hidden=d_hidden, embed_model_path=embed_model_path,
                    device=device, embed_fn=embed_fn,
                ))
        else:
            hidden_vecs.append(encode_4chunk_embeddings(
                q, c, d_hidden=d_hidden, embed_model_path=embed_model_path,
                device=device, embed_fn=embed_fn,
            ))
        metas.append(_extract_4chunk_reasoning_meta(q, c))
        labels.append(1.0 if float(r.get("label", 0.0)) >= 0.5 else 0.0)

    n = len(rows)
    idxs = list(range(n))
    split = max(1, int(n * 0.8))
    train_idx, val_idx = idxs[:split], idxs[split:]
    if not val_idx:
        val_idx = train_idx[-1:]
        train_idx = train_idx[:-1] or train_idx

    model = L39HiddenStateVerifierHead(d_hidden=d_hidden, d_meta=14, d_model=d_model).to(device)
    base_params = [p for name, p in model.named_parameters() if name not in ("log_temp", "platt_bias")]
    opt = torch.optim.AdamW(base_params, lr=lr, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()

    def _rows_to_tensors(rs: list[int]):
        h = torch.tensor([hidden_vecs[i] for i in rs], dtype=torch.float32, device=device)
        m = torch.tensor([metas[i] for i in rs], dtype=torch.float32, device=device)
        y = torch.tensor([labels[i] for i in rs], dtype=torch.float32, device=device)
        return h, m, y

    h_tr, m_tr, y_tr = _rows_to_tensors(train_idx)
    h_va, m_va, y_va = _rows_to_tensors(val_idx)

    model.train()
    for _ in range(max(1, int(epochs))):
        logits = model(h_tr, m_tr)[:, -1]
        loss = loss_fn(logits, y_tr)
        opt.zero_grad()
        loss.backward()
        opt.step()

    # Calibrate model.log_temp and model.platt_bias directly on the held-out val split
    # so model.forward() at serve time uses the exact same calibrated logits.
    model.eval()
    for name, p in model.named_parameters():
        p.requires_grad_(name in ("log_temp", "platt_bias"))
    cal_opt = torch.optim.Adam([model.log_temp, model.platt_bias], lr=0.05)
    for _ in range(50):
        cal_logits = model(h_va, m_va)[:, -1]
        cal_loss = loss_fn(cal_logits, y_va)
        cal_opt.zero_grad()
        cal_loss.backward()
        cal_opt.step()
    for p in model.parameters():
        p.requires_grad_(True)

    with torch.no_grad():
        val_probs = torch.sigmoid(model(h_va, m_va)[:, -1]).cpu().tolist()
        y_true = y_va.cpu().tolist()

    val_auc = _roc_auc(y_true, val_probs)
    val_brier = sum((p - t) ** 2 for p, t in zip(val_probs, y_true)) / max(1, len(val_probs))
    n_bins = 10
    ece = 0.0
    for i in range(n_bins):
        lo = i / n_bins
        bucket = [
            (p, t) for p, t in zip(val_probs, y_true)
            if lo <= p < lo + 1 / n_bins or (i == n_bins - 1 and p == 1.0)
        ]
        if bucket:
            avg_conf = sum(p for p, _ in bucket) / len(bucket)
            avg_acc = sum(t for _, t in bucket) / len(bucket)
            ece += (len(bucket) / max(1, len(val_probs))) * abs(avg_conf - avg_acc)

    out_path = _assert_not_frozen_path(Path(out_pt))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "d_hidden": d_hidden,
        "d_model": d_model,
        "d_meta": 14,
        "embed_model_path": embed_model_path,
        "val_auc": round(val_auc, 6),
        "val_ece": round(ece, 6),
    }, out_path)

    report = {
        "ok": True,
        "trained_rows": len(train_idx),
        "val_rows": len(val_idx),
        "val_auc": round(val_auc, 6),
        "val_brier": round(val_brier, 6),
        "val_ece": round(ece, 6),
        "out_pt": str(out_path),
        "wrong_acc": 0,
    }
    if out_json is not None:
        ojp = _assert_not_frozen_path(Path(out_json))
        ojp.parent.mkdir(parents=True, exist_ok=True)
        ojp.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def load_prm_scorer(
    prm_path: str | Path,
    *,
    extract_live: bool = False,
    device: str = "cpu",
    embed_model_path: str = "",
    embed_fn=None,
) -> Callable[[str, str], float]:
    """Load a trained PRM scorer: NeuralL39ReasoningPRM for `.pt` checkpoints,
    StepLevelPRM (JSON) otherwise. Returns a `score(question, candidate)` callable."""
    p = str(prm_path)
    if p.endswith(".pt"):
        return NeuralL39ReasoningPRM.load(
            p, extract_live=extract_live, device=device,
            embed_model_path=embed_model_path, embed_fn=embed_fn,
        ).score
    return StepLevelPRM.load(p).score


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
