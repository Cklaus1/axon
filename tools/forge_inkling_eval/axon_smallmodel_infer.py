#!/usr/bin/env python3
"""In-Process Small-Model Inference, Shadow Scoring & Candidate Ranking Engine (`axon_smallmodel_infer.py`).

Runtime bridge connecting Axon's served first-class small models (`/var/lib/axon-forge/smallmodel_served/`)
to live Axon/Fusen subsystems:
  - `shadow_prescreen_diff`   : `axon-small-reviewer` shadow risk/novelty scorer for `dual_code_reviewer.py`
  - `shadow_route_hint`       : `axon-small-router` sub-5ms route hint for `fusen_router.py`
  - `rank_superopt_candidates`: `axon-small-superopt` pre-compile pass/candidate ranker for `axon_superopt_worker.py`
  - `draft_tokens`            : `axon-small-drafter` speculative token drafter (byte or BPE tokenizer)

Gracefully degrades (`available=False`) when `torch` is not installed or a model type has no
served checkpoint yet, so pure-Python callers never fail.

STRICT SAFETY: CPU or GPU 0 ONLY. Unconditionally refuses GPU 1 (`cuda:1` / `cere-t4` / `:18307`).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import axon_train_smallmodel as axon_sm  # noqa: E402

DEFAULT_SERVED_DIR = Path("/var/lib/axon-forge/smallmodel_served")
_MODEL_CACHE: dict[tuple[str, str], tuple[str, Any, axon_sm.AxonSmallModelConfig, str]] = {}
_TOKENIZER_CACHE: dict[str, Any] = {}


def _torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def clear_model_cache() -> None:
    _MODEL_CACHE.clear()
    _TOKENIZER_CACHE.clear()


def _resolve_served_model(
    model_type: str,
    *,
    served_dir: Path = DEFAULT_SERVED_DIR,
    device: str = "cpu",
) -> tuple[Any, axon_sm.AxonSmallModelConfig, str] | None:
    """Load & cache a served small model from `served_dir / model_type`, evicting superseded versions."""
    axon_sm.assert_gpu0_only(device)
    if not _torch_available():
        return None
    link = served_dir / model_type
    if not link.is_dir():
        return None
    resolved_path = link.resolve()
    resolved = str(resolved_path)
    cache_key = (str(link), device)
    cached = _MODEL_CACHE.get(cache_key)
    if cached is not None and cached[0] == resolved:
        return cached[1], cached[2], cached[3]
    model, cfg = axon_sm.load_smallmodel_checkpoint(resolved_path, device=device)
    model.eval()
    version = resolved_path.name
    _MODEL_CACHE[cache_key] = (resolved, model, cfg, version)
    return model, cfg, version


def encode_text_tokens(text: str, cfg: axon_sm.AxonSmallModelConfig, max_tokens: int | None = None) -> list[int]:
    """Encode text using cached BPE tokenizer (if present) or deterministic UTF-8 byte stream."""
    limit = min(cfg.max_seq_len, max_tokens) if max_tokens is not None else cfg.max_seq_len
    tok_path = getattr(cfg, "tokenizer_path", None)
    if tok_path and Path(tok_path).is_file():
        try:
            tok = _TOKENIZER_CACHE.get(str(tok_path))
            if tok is None:
                from tokenizers import Tokenizer  # type: ignore

                tok = Tokenizer.from_file(str(tok_path))
                _TOKENIZER_CACHE[str(tok_path)] = tok
            ids = [int(i) % cfg.vocab_size for i in tok.encode(text).ids]
            return ids[:limit]
        except Exception:
            pass
    raw = text.encode("utf-8", errors="replace")[:limit]
    return [b % cfg.vocab_size for b in raw]


def score_text_nll(
    model_type: str,
    text: str,
    *,
    served_dir: Path = DEFAULT_SERVED_DIR,
    device: str = "cpu",
    max_tokens: int = 512,
) -> dict[str, Any]:
    """Compute token mean NLL, perplexity, and latency for `text` under served `model_type`."""
    axon_sm.assert_gpu0_only(device)
    t0 = time.perf_counter()
    loaded = _resolve_served_model(model_type, served_dir=served_dir, device=device)
    if loaded is None:
        return {
            "available": False,
            "model_type": model_type,
            "reason": "torch_unavailable" if not _torch_available() else "model_not_served",
        }
    import torch

    model, cfg, version = loaded
    ids_list = encode_text_tokens(text, cfg, max_tokens=max_tokens)
    if len(ids_list) < 2:
        return {"available": False, "model_type": model_type, "version": version, "reason": "text_too_short"}

    dev = torch.device(device)
    t = torch.tensor(ids_list, dtype=torch.long, device=dev)
    x = t[:-1].unsqueeze(0)
    y = t[1:].unsqueeze(0)
    with torch.no_grad():
        _, loss = model(x, y)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    nll = float(loss.detach())
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "available": True,
        "model_type": model_type,
        "version": version,
        "tokens": len(ids_list) - 1,
        "nll": round(nll, 5),
        "perplexity": round(math.exp(min(nll, 20.0)), 3),
        "familiarity": round(math.exp(-max(nll, 0.0)), 5),
        "latency_ms": latency_ms,
    }


def classify_content_decision(
    model_type: str,
    text: str,
    *,
    served_dir: Path = DEFAULT_SERVED_DIR,
    device: str = "cpu",
    max_tokens: int = 256,
) -> dict[str, Any]:
    """Zero-token JEPA/latent-head classification (skips `lm_head` when `decision_head` is present)."""
    axon_sm.assert_gpu0_only(device)
    t0 = time.perf_counter()
    loaded = _resolve_served_model(model_type, served_dir=served_dir, device=device)
    if loaded is None:
        return {
            "available": False,
            "model_type": model_type,
            "reason": "torch_unavailable" if not _torch_available() else "model_not_served",
        }
    model, cfg, version = loaded
    if getattr(model, "decision_head", None) is None:
        # Graceful fallback to single-pass NLL scoring when served model has no explicit decision_head
        nll_res = score_text_nll(model_type, text, served_dir=served_dir, device=device, max_tokens=max_tokens)
        nll_res["mode"] = "nll_fallback"
        return nll_res

    import torch
    import torch.nn.functional as F

    ids_list = encode_text_tokens(text, cfg, max_tokens=max_tokens) or [10]
    dev = torch.device(device)
    x = torch.tensor([ids_list], dtype=torch.long, device=dev)
    with torch.no_grad():
        logits = model.forward_decision(x)
        probs = F.softmax(logits.float(), dim=-1)[0].tolist()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    best_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
    labels = list(cfg.decision_labels) if cfg.decision_labels else [f"class_{i}" for i in range(len(probs))]
    best_label = labels[best_idx] if best_idx < len(labels) else f"class_{best_idx}"
    return {
        "available": True,
        "mode": "latent_decision_head",
        "model_type": model_type,
        "version": version,
        "decision": best_label,
        "confidence": round(float(probs[best_idx]), 5),
        "probs": {labels[i] if i < len(labels) else f"class_{i}": round(float(p), 5) for i, p in enumerate(probs)},
        "generated_tokens": 0,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def jev_decide_sliced(
    model_type: str,
    prompt: str,
    candidate_labels: list[str],
    *,
    temperature: float = 1.0,
    served_dir: Path = DEFAULT_SERVED_DIR,
    device: str = "cpu",
    max_tokens: int = 256,
) -> dict[str, Any]:
    """Jev-style single-forward-pass 1-token constrained logit decision slicing ONLY candidate rows of `lm_head`."""
    axon_sm.assert_gpu0_only(device)
    if not candidate_labels:
        raise ValueError("candidate_labels must be non-empty")
    t0 = time.perf_counter()
    loaded = _resolve_served_model(model_type, served_dir=served_dir, device=device)
    if loaded is None:
        return {
            "available": False,
            "model_type": model_type,
            "reason": "torch_unavailable" if not _torch_available() else "model_not_served",
        }
    import torch
    import torch.nn.functional as F

    model, cfg, version = loaded
    ids_list = encode_text_tokens(prompt, cfg, max_tokens=max_tokens) or [10]
    cand_tok_ids: list[int] = []
    seen_tok_ids: dict[int, str] = {}
    for lbl in candidate_labels:
        toks = encode_text_tokens(lbl, cfg, max_tokens=2)
        if not toks:
            raise ValueError(f"candidate label {lbl!r} encoded to empty token sequence")
        tid = int(toks[0])
        if tid in seen_tok_ids:
            raise ValueError(
                f"candidate label {lbl!r} collides on first token id {tid} with {seen_tok_ids[tid]!r}; "
                "use labels with distinct leading tokens"
            )
        seen_tok_ids[tid] = lbl
        cand_tok_ids.append(tid)

    dev = torch.device(device)
    x = torch.tensor([ids_list], dtype=torch.long, device=dev)
    idx_t = torch.tensor(cand_tok_ids, dtype=torch.long, device=dev)
    with torch.no_grad():
        h_last = model.forward_hidden(x)[:, -1, :]  # [1, C]
        # Slice lm_head weight (and bias if present) to ONLY the K candidate rows
        w_slice = model.lm_head.weight.index_select(0, idx_t)
        b_slice = model.lm_head.bias.index_select(0, idx_t) if model.lm_head.bias is not None else None
        logits = F.linear(h_last, w_slice, b_slice).float()
        if cfg.logit_softcap is not None and float(cfg.logit_softcap) > 0:
            cap = float(cfg.logit_softcap)
            logits = cap * torch.tanh(logits / cap)
        probs = F.softmax(logits / max(float(temperature), 1e-4), dim=-1)[0].tolist()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    best_i = int(max(range(len(probs)), key=lambda i: probs[i]))
    return {
        "available": True,
        "mode": "jev_sliced_lm_head",
        "model_type": model_type,
        "version": version,
        "decision": candidate_labels[best_i],
        "confidence": round(float(probs[best_i]), 5),
        "probs": {candidate_labels[i]: round(float(probs[i]), 5) for i in range(len(candidate_labels))},
        "sliced_rows": len(candidate_labels),
        "generated_tokens": 0,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def shadow_prescreen_diff(
    diff_text: str,
    summary: str = "",
    *,
    served_dir: Path = DEFAULT_SERVED_DIR,
    device: str = "cpu",
    novelty_threshold_nll: float = 3.2,
) -> dict[str, Any]:
    """Shadow diff pre-screener backed by `axon-small-reviewer` (never blocks or alters verdicts)."""
    sample = f"summary: {summary[:400]}\ndiff:\n{diff_text[:1500]}"
    res = score_text_nll("axon-small-reviewer", sample, served_dir=served_dir, device=device, max_tokens=384)
    if not res.get("available"):
        return res
    nll = float(res["nll"])
    res["shadow_risk_tier"] = "high_novelty_escalate" if nll >= novelty_threshold_nll else "familiar_low_risk"
    return res


def shadow_route_hint(
    prompt_text: str,
    *,
    served_dir: Path = DEFAULT_SERVED_DIR,
    device: str = "cpu",
    complex_threshold_nll: float = 2.8,
) -> dict[str, Any]:
    """Shadow route hint backed by `axon-small-router` (`fast_local` vs `deep_escalation`)."""
    res = score_text_nll("axon-small-router", prompt_text[:1024], served_dir=served_dir, device=device, max_tokens=128)
    if not res.get("available"):
        return res
    nll = float(res["nll"])
    res["shadow_route"] = "deep_escalation" if nll >= complex_threshold_nll else "fast_local"
    return res


def rank_superopt_candidates(
    context: str,
    candidates: list[str],
    *,
    served_dir: Path = DEFAULT_SERVED_DIR,
    device: str = "cpu",
) -> dict[str, Any]:
    """Rank superopt/compiler pass-order candidates by `axon-small-superopt` NLL (lowest NLL first)."""
    axon_sm.assert_gpu0_only(device)
    if not candidates:
        return {"available": True, "ranked": [], "model_type": "axon-small-superopt"}
    loaded = _resolve_served_model("axon-small-superopt", served_dir=served_dir, device=device)
    if loaded is None:
        return {
            "available": False,
            "model_type": "axon-small-superopt",
            "reason": "torch_unavailable" if not _torch_available() else "model_not_served",
            "ranked": [{"index": i, "candidate": c, "nll": None} for i, c in enumerate(candidates)],
        }
    t0 = time.perf_counter()
    scored: list[dict[str, Any]] = []
    for i, cand in enumerate(candidates):
        s = score_text_nll(
            "axon-small-superopt",
            f"{context[:256]}\nCANDIDATE:\n{cand[:256]}",
            served_dir=served_dir,
            device=device,
            max_tokens=128,
        )
        scored.append({"index": i, "candidate": cand, "nll": s.get("nll"), "available": s.get("available", False)})
    scored.sort(key=lambda r: float(r["nll"]) if isinstance(r.get("nll"), (int, float)) else 1e9)
    return {
        "available": True,
        "model_type": "axon-small-superopt",
        "version": loaded[2],
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "ranked": scored,
    }


def draft_tokens(
    prompt_text: str,
    *,
    max_new_tokens: int = 8,
    served_dir: Path = DEFAULT_SERVED_DIR,
    device: str = "cpu",
) -> dict[str, Any]:
    """Greedy speculative token drafting using served `axon-small-drafter`."""
    axon_sm.assert_gpu0_only(device)
    t0 = time.perf_counter()
    loaded = _resolve_served_model("axon-small-drafter", served_dir=served_dir, device=device)
    if loaded is None:
        return {
            "available": False,
            "model_type": "axon-small-drafter",
            "reason": "torch_unavailable" if not _torch_available() else "model_not_served",
        }
    import torch

    model, cfg, version = loaded
    ids = encode_text_tokens(prompt_text, cfg, max_tokens=max(1, cfg.max_seq_len - max_new_tokens))
    if not ids:
        ids = [10]
    dev = torch.device(device)
    seq = torch.tensor([ids], dtype=torch.long, device=dev)
    generated: list[int] = []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            if seq.shape[1] >= cfg.max_seq_len:
                break
            logits, _ = model(seq, return_logits=True)
            nxt = int(torch.argmax(logits[0, -1]).item())
            generated.append(nxt)
            seq = torch.cat([seq, torch.tensor([[nxt]], dtype=torch.long, device=dev)], dim=1)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "available": True,
        "model_type": "axon-small-drafter",
        "version": version,
        "prompt_tokens": len(ids),
        "draft_token_ids": generated,
        "latency_ms": ms,
        "ms_per_tok": round(ms / max(len(generated), 1), 3),
    }


class _SelfTest(unittest.TestCase):
    def test_gpu1_refusal_and_missing_graceful(self) -> None:
        with self.assertRaises(ValueError):
            score_text_nll("axon-small-router", "hello world", device="cuda:1")
        with tempfile.TemporaryDirectory() as td:
            res = shadow_route_hint("def add(a, b): return a + b", served_dir=Path(td))
            self.assertFalse(res["available"])

    def test_live_scoring_ranking_and_drafting_cpu(self) -> None:
        if not _torch_available():
            self.skipTest("torch not installed in this Python interpreter")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            served = root / "served"
            ckpt = root / "run1"
            synthetic = b"def fast_loop(n):\n    return sum(range(n))\n" * 120
            axon_sm.train_axon_smallmodel(
                preset="smoke",
                device="cpu",
                steps=4,
                batch_size=4,
                seq_len=64,
                raw_bytes=synthetic,
                save_dir=ckpt,
                trace_path=root / "trace.jsonl",
                use_compile=False,
            )
            served.mkdir(parents=True, exist_ok=True)
            for name in ("axon-small-drafter", "axon-small-router", "axon-small-reviewer", "axon-small-superopt"):
                (served / name).symlink_to(ckpt)
            clear_model_cache()
            r_rev = shadow_prescreen_diff("+def fast_loop(n): return n", "ok", served_dir=served)
            self.assertTrue(r_rev["available"])
            self.assertIn(r_rev["shadow_risk_tier"], ("high_novelty_escalate", "familiar_low_risk"))

            r_rt = shadow_route_hint("def fast_loop(n): return n", served_dir=served)
            self.assertTrue(r_rt["available"])
            self.assertIn(r_rt["shadow_route"], ("fast_local", "deep_escalation"))

            r_sup = rank_superopt_candidates("hotloop", ["-O3 -funroll-loops", "-O2"], served_dir=served)
            self.assertTrue(r_sup["available"])
            self.assertEqual(len(r_sup["ranked"]), 2)

            r_dr = draft_tokens("def fast_loop(", max_new_tokens=4, served_dir=served)
            self.assertTrue(r_dr["available"])
            self.assertEqual(len(r_dr["draft_token_ids"]), 4)

            r_jev = jev_decide_sliced("axon-small-drafter", "def fast_loop(n): return n", ["Yes", "No"], served_dir=served)
            self.assertTrue(r_jev["available"])
            self.assertEqual(r_jev["mode"], "jev_sliced_lm_head")
            self.assertEqual(r_jev["sliced_rows"], 2)
            self.assertEqual(r_jev["generated_tokens"], 0)
            self.assertIn(r_jev["decision"], ("Yes", "No"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Axon Small-Model Inference & Shadow Scoring Engine")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--score", choices=("axon-small-drafter", "axon-small-router", "axon-small-reviewer", "axon-small-superopt"), default=None)
    ap.add_argument("--text", default="")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    if args.score:
        print(json.dumps(score_text_nll(args.score, args.text or "def f(x): return x", device=args.device), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
