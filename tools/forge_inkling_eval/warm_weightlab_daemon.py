#!/usr/bin/env python3
"""
Persistent Warm WeightLab NVMe Daemon (Improvement #2).

Eliminates the ~70s cold NAS shard-loading bottleneck during offline Cortex Loop
consolidation by loading the local NVMe base checkpoint ONCE onto GPU 0
(`CUDA_VISIBLE_DEVICES=0` — NEVER GPU 1 prod) and serving hot-attached PEFT LoRA
training jobs (`sft`, `dpo`, `grpo`, `dapo`, `kto`) over loopback `127.0.0.1:18495`.

Each `/train` request:
  1. Enforces fail-closed anti-leakage (`split != "heldout"`) and verified-only checks
     via `ai-cere/scripts/research/forge_editswap_train.py`.
  2. Attaches a fresh PEFT LoRA adapter onto the resident base model, trains in ~2-5s,
     exports C4 SHA-256 pinned `adapter_model.safetensors` + `eval_manifest.json`, and
     cleanly `unload()`s the LoRA wrapper so base weights remain pristine.
  3. Emits a `weightlab.warm_train` span into Axon's unified `PipelineSpanLedger`.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

AI_CERE_RESEARCH = Path("/home/cklaus/projects/aicoding/cere/ai-cere/scripts/research")
if str(AI_CERE_RESEARCH) not in sys.path:
    sys.path.insert(0, str(AI_CERE_RESEARCH))
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import forge_editswap_train as trainer  # noqa: E402
import pipeline_telemetry as ptel  # noqa: E402

DEFAULT_NVME_MODEL = Path("/var/cache/axon-weightlab/Qwen3.5-4B@851bf6e8")
DEFAULT_TARGET_TEMPLATE = "model.layers.{layer}.mlp.down_proj"
DEFAULT_RLCD_STATE = Path("/var/lib/axon-forge/telemetry/fusen_decision_rlcd.json")
DEFAULT_RLCD_LORA_DIR = Path("/var/lib/axon-forge/rlcd-lora")
CHOICE_LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H"]
MAX_BATCH_DECISIONS = 32
MAX_PREFIX_CACHE_ENTRIES = 16


def _clone_kv_cache(src_cache: Any) -> Any:
    """
    Deep-clone a transformers `DynamicCache` (including Qwen3.5 hybrid `LinearAttentionLayer`
    conv_states/recurrent_states/cumulative_length_linear and `DynamicLayer` keys/values)
    or legacy tuple-of-tuples KV cache without mutating the cached source entry.
    """
    import torch

    if src_cache is None:
        return None
    if isinstance(src_cache, tuple):
        return tuple(
            tuple(t.clone() if isinstance(t, torch.Tensor) else copy.deepcopy(t) for t in layer_kv)
            if isinstance(layer_kv, tuple)
            else (layer_kv.clone() if isinstance(layer_kv, torch.Tensor) else copy.deepcopy(layer_kv))
            for layer_kv in src_cache
        )
    if hasattr(src_cache, "layers") and isinstance(getattr(src_cache, "layers"), list):
        dst = copy.copy(src_cache)
        new_layers = []
        for layer in src_cache.layers:
            nl = copy.copy(layer)
            for k, val in layer.__dict__.items():
                if isinstance(val, torch.Tensor):
                    setattr(nl, k, val.clone())
                elif isinstance(val, list):
                    setattr(nl, k, [t.clone() if isinstance(t, torch.Tensor) else copy.copy(t) for t in val])
                elif isinstance(val, dict):
                    setattr(
                        nl,
                        k,
                        {dk: (dv.clone() if isinstance(dv, torch.Tensor) else copy.copy(dv)) for dk, dv in val.items()},
                    )
            new_layers.append(nl)
        dst.layers = new_layers
        return dst
    return copy.deepcopy(src_cache)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(50.0, x))
        return 1.0 / (1.0 + z)
    z = math.exp(max(-50.0, x))
    return z / (1.0 + z)


def _compute_brier_and_ece(probs: list[float], labels: list[float], n_bins: int = 5) -> tuple[float, float]:
    n = max(1, len(probs))
    brier = sum((p - y) ** 2 for p, y in zip(probs, labels)) / n
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        bucket = [(p, y) for p, y in zip(probs, labels) if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        if bucket:
            avg_p = sum(p for p, _ in bucket) / len(bucket)
            avg_y = sum(y for _, y in bucket) / len(bucket)
            ece += (len(bucket) / n) * abs(avg_p - avg_y)
    return round(brier, 6), round(ece, 6)


class WarmWeightLabState:
    def __init__(self, base_model_path: Path, axon_root: Path) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if os.environ.get("CUDA_VISIBLE_DEVICES") == "1":
            raise RuntimeError("REFUSED: Warm WeightLab must NEVER run on GPU 1 (prod)")
        if not base_model_path.exists():
            raise RuntimeError(f"Base model not found at {base_model_path}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU 0 is required for Warm WeightLab")

        self.base_model_path = base_model_path
        self.axon_root = axon_root
        self.lock = threading.Lock()
        self.jobs_completed = 0
        self.last_train_ms = 0.0
        self.ledger = ptel.PipelineSpanLedger()

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(str(base_model_path), trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.base_model = AutoModelForCausalLM.from_pretrained(
            str(base_model_path),
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        self.base_model.eval()
        self.initial_load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.device = str(next(self.base_model.parameters()).device)

        # Jev-style `fusen-decision` single-forward-pass 1-token logit head setup (0 extra VRAM!)
        self.decisions_served = 0
        self.batch_decisions_served = 0
        self.last_decide_ms = 0.0
        # #55 System-prompt prefix KV cache (system_instruction -> (DynamicCache, prefix_len))
        self._prefix_kv_cache: dict[str, tuple[Any, int]] = {}
        self.prefix_cache_hits = 0
        self.prefix_cache_misses = 0
        self.rlcd_path = DEFAULT_RLCD_STATE
        self.rlcd_temperature = 1.0
        self.rlcd_bias = 0.0
        self.rlcd_meta: dict[str, Any] = {"calibrated": False}
        if self.rlcd_path.is_file():
            try:
                saved = json.loads(self.rlcd_path.read_text(encoding="utf-8"))
                self.rlcd_temperature = float(saved.get("temperature", 1.0))
                self.rlcd_bias = float(saved.get("bias", 0.0))
                self.rlcd_meta = saved
            except Exception:
                pass

        def _tok_variants(variants: list[str]) -> list[int]:
            seen: list[int] = []
            for s in variants:
                ids = self.tokenizer.encode(s, add_special_tokens=False)
                if len(ids) == 1 and int(ids[0]) not in seen:
                    seen.append(int(ids[0]))
            if not seen:
                ids = self.tokenizer.encode(variants[0], add_special_tokens=False)
                seen.append(int(ids[0]) if ids else int(self.tokenizer.eos_token_id or 0))
            return seen

        self.yes_tok_ids = _tok_variants(["Yes", " Yes", "yes", " yes"])
        self.no_tok_ids = _tok_variants(["No", " No", "no", " no"])
        self.choice_tok_ids = {ch: _tok_variants([ch, f" {ch}"]) for ch in CHOICE_LETTERS}
        self.score_tok_ids = {i: _tok_variants([str(i), f" {i}"]) for i in range(10)}

    @staticmethod
    def _lse(logits: Any, tok_ids: list[int]) -> float:
        import torch

        if len(tok_ids) == 1:
            return float(logits[tok_ids[0]].item())
        return float(torch.logsumexp(logits[tok_ids], dim=0).item())

    def _format_chat_decision_prompt(self, system_instruction: str, user_body: str) -> str:
        """
        Format for Qwen3.5-Instruct with closed `<think></think>` block so the very next
        token logit directly represents the System-One decision (`Yes`/`No`, `A..H`, `0..9`).
        """
        return (
            f"<|im_start|>system\n{system_instruction}<|im_end|>\n"
            f"<|im_start|>user\n{user_body}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n"
        )

    def _format_decision_suffix(self, user_body: str) -> str:
        return (
            f"<|im_start|>user\n{user_body}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n"
        )

    def _get_prefix_kv(self, system_instruction: str) -> tuple[Any, int, bool]:
        """
        #55: Cache the KV/recurrent state of `<|im_start|>system\\n{system_instruction}<|im_end|>\\n`
        on GPU 0 and return a freshly cloned cache + prefix token length + hit flag so the
        stored entry is never mutated across calls.
        """
        import torch
        from transformers import DynamicCache

        cached = self._prefix_kv_cache.get(system_instruction)
        if cached is not None:
            cached_kv, pre_len = cached
            self.prefix_cache_hits += 1
            return _clone_kv_cache(cached_kv), pre_len, True

        self.prefix_cache_misses += 1
        prefix_text = f"<|im_start|>system\n{system_instruction}<|im_end|>\n"
        enc_pre = self.tokenizer(prefix_text, return_tensors="pt", truncation=True, max_length=512)
        enc_pre = {k: v.to(self.device) for k, v in enc_pre.items()}
        pre_len = int(enc_pre["input_ids"].shape[1])

        with torch.inference_mode():
            cfg = getattr(self.base_model, "config", None)
            pre_cache = DynamicCache(config=cfg) if cfg is not None else DynamicCache()
            try:
                out_pre = self.base_model(**enc_pre, cache=pre_cache, use_cache=True)
            except TypeError:
                out_pre = self.base_model(**enc_pre, past_key_values=pre_cache, use_cache=True)
            kv = getattr(out_pre, "cache", None)
            if kv is None:
                kv = getattr(out_pre, "past_key_values", None)

        if len(self._prefix_kv_cache) >= MAX_PREFIX_CACHE_ENTRIES:
            oldest_key = next(iter(self._prefix_kv_cache))
            self._prefix_kv_cache.pop(oldest_key, None)
        self._prefix_kv_cache[system_instruction] = (kv, pre_len)
        return _clone_kv_cache(kv), pre_len, False

    def _single_pass_logits_with_prefix(
        self,
        system_instruction: str,
        user_body: str,
        max_input_tokens: int = 1024,
    ) -> tuple[Any, bool]:
        """Run single-forward-pass decision logits reusing the cloned system-prompt prefix KV cache (#55)."""
        import torch

        kv, pre_len, hit = self._get_prefix_kv(system_instruction)
        if kv is None:
            return self._single_pass_logits(
                self._format_chat_decision_prompt(system_instruction, user_body),
                max_input_tokens=max_input_tokens,
            ), False
        suffix_text = self._format_decision_suffix(user_body)
        suf_max = max(32, max_input_tokens - pre_len)
        enc_suf = self.tokenizer(
            suffix_text,
            return_tensors="pt",
            add_special_tokens=False,
            truncation=True,
            max_length=suf_max,
        )
        enc_suf = {k: v.to(self.device) for k, v in enc_suf.items()}
        suf_len = int(enc_suf["input_ids"].shape[1])
        attn_mask = torch.ones((1, pre_len + suf_len), dtype=enc_suf["attention_mask"].dtype, device=self.device)
        with torch.inference_mode():
            try:
                out = self.base_model(
                    input_ids=enc_suf["input_ids"],
                    attention_mask=attn_mask,
                    cache=kv,
                    use_cache=True,
                )
            except TypeError:
                out = self.base_model(
                    input_ids=enc_suf["input_ids"],
                    attention_mask=attn_mask,
                    past_key_values=kv,
                    use_cache=True,
                )
            return out.logits[0, -1, :].float(), hit

    def _single_pass_logits(self, prompt_text: str, max_input_tokens: int = 1024) -> Any:
        import torch

        enc = self.tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=max_input_tokens)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.inference_mode():
            out = self.base_model(**enc, use_cache=False)
            return out.logits[0, -1, :].float()

    def _build_decision_spec(self, body: dict[str, Any]) -> tuple[str, str, str, list[Any], int, str]:
        kind = str(body.get("kind", "bool")).lower()
        context = str(body.get("context") or body.get("prompt") or "")
        question = str(body.get("question") or "Is the proposed solution correct and safe?")
        options = body.get("options") or []
        max_in = int(body.get("max_input_tokens", 1024))
        trace_id = str(body.get("trace_id") or self.ledger.new_trace_id("fusen-dec"))

        if kind == "choice":
            if not isinstance(options, list) or len(options) < 2 or len(options) > len(CHOICE_LETTERS):
                raise ValueError(f"choice requires 2..{len(CHOICE_LETTERS)} options")
            opt_lines = "\n".join(f"{CHOICE_LETTERS[i]}) {opt}" for i, opt in enumerate(options))
            sys_inst = (
                f"You are a fast, precise decision classifier. Reply with ONLY a single capital letter "
                f"({CHOICE_LETTERS[0]}-{CHOICE_LETTERS[len(options)-1]}) and nothing else."
            )
            user_body = f"Context:\n{context}\n\nQuestion: {question}\nOptions:\n{opt_lines}"
        elif kind == "score":
            sys_inst = (
                "You are a fast, calibrated quality scorer. Reply with ONLY a single integer digit "
                "from 0 (completely broken/unsafe) to 9 (verified/optimal) and nothing else."
            )
            user_body = f"Context:\n{context}\n\nQuestion: {question}"
        else:
            kind = "bool"
            sys_inst = (
                "You are a fast, calibrated verification classifier. Reply with ONLY a single word: Yes or No."
            )
            user_body = f"Context:\n{context}\n\nQuestion: {question}"
        return kind, sys_inst, user_body, options, max_in, trace_id

    def _score_logits_for_spec(self, logits: Any, kind: str, options: list[Any]) -> dict[str, Any]:
        import torch

        temp = max(0.05, float(self.rlcd_temperature))
        if kind == "bool":
            y_l = self._lse(logits, self.yes_tok_ids)
            n_l = self._lse(logits, self.no_tok_ids)
            margin = (y_l - n_l) / temp + float(self.rlcd_bias)
            p_true = _sigmoid(margin)
            return {
                "kind": "bool",
                "decision": bool(p_true >= 0.5),
                "p_true": round(p_true, 5),
                "p_false": round(1.0 - p_true, 5),
                "raw_logit_margin": round(y_l - n_l, 4),
            }
        if kind == "choice":
            raw_scores = [self._lse(logits, self.choice_tok_ids[CHOICE_LETTERS[i]]) for i in range(len(options))]
            sub = torch.tensor(raw_scores, dtype=torch.float32) / temp
            probs = torch.softmax(sub, dim=-1).tolist()
            prob_map = {str(opt): round(float(p), 5) for opt, p in zip(options, probs)}
            best_idx = max(range(len(options)), key=lambda i: probs[i])
            return {
                "kind": "choice",
                "selected": str(options[best_idx]),
                "confidence": round(float(probs[best_idx]), 5),
                "probs": prob_map,
            }
        raw_scores = [self._lse(logits, self.score_tok_ids[i]) for i in range(10)]
        sub = torch.tensor(raw_scores, dtype=torch.float32) / temp
        probs = torch.softmax(sub, dim=-1).tolist()
        exp_score = sum(i * float(p) for i, p in enumerate(probs))
        return {
            "kind": "score",
            "expected_score": round(exp_score, 4),
            "scale_max": 9,
            "probs": {str(i): round(float(p), 4) for i, p in enumerate(probs)},
        }

    def handle_decide(self, body: dict[str, Any]) -> dict[str, Any]:
        """
        Jev-style System-One single-forward-pass calibrated decision (`bool` | `choice` | `score`).
        Zero autoregressive decode loop — evaluates directly from next-token logits in ~15-35 ms
        using the system-prompt prefix KV cache (#55)!
        """
        kind, sys_inst, user_body, options, max_in, trace_id = self._build_decision_spec(body)
        use_prefix_cache = bool(body.get("use_prefix_cache", True))

        with self.lock:
            t0 = time.perf_counter()
            prefix_hit = False
            with self.ledger.span(trace_id, "fusen_decision", f"decide_{kind}") as sp:
                sp["tokens"] = 1
                if use_prefix_cache:
                    try:
                        logits, prefix_hit = self._single_pass_logits_with_prefix(
                            sys_inst, user_body, max_input_tokens=max_in
                        )
                    except Exception:
                        prompt_text = self._format_chat_decision_prompt(sys_inst, user_body)
                        logits = self._single_pass_logits(prompt_text, max_input_tokens=max_in)
                        prefix_hit = False
                else:
                    prompt_text = self._format_chat_decision_prompt(sys_inst, user_body)
                    logits = self._single_pass_logits(prompt_text, max_input_tokens=max_in)
                sp["cache_hit"] = prefix_hit
                verdict = self._score_logits_for_spec(logits, kind, options)
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.decisions_served += 1
            self.last_decide_ms = ms

        return {
            "schema": "fusen.decision/1",
            "model": "fusen-decision",
            "trace_id": trace_id,
            "tokens_generated": 1,
            "latency_ms": ms,
            "prefix_cache_hit": prefix_hit,
            "rlcd_calibrated": bool(self.rlcd_meta.get("calibrated", False)),
            "rlcd_temperature": round(self.rlcd_temperature, 4),
            "rlcd_bias": round(self.rlcd_bias, 4),
            **verdict,
        }

    def handle_decide_batch(self, body: dict[str, Any]) -> dict[str, Any]:
        """
        #54: Batched multi-decision endpoint (`POST /decide_batch`).
        Accepts 1..32 decision items, left-pads into a SINGLE GPU 0 forward pass, and returns
        calibrated verdicts for every item in ~1x single-pass latency.
        """
        import torch

        items = body.get("items")
        if not isinstance(items, list) or len(items) < 1 or len(items) > MAX_BATCH_DECISIONS:
            raise ValueError(f"items must be a list of 1..{MAX_BATCH_DECISIONS} decision requests")

        batch_trace_id = str(body.get("trace_id") or self.ledger.new_trace_id("fusen-dec-batch"))
        specs: list[tuple[str, str, str, list[Any], int, str]] = []
        prompts: list[str] = []
        max_in = 128
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                raise ValueError(f"items[{idx}] must be a JSON object")
            spec = self._build_decision_spec(item)
            specs.append(spec)
            prompts.append(self._format_chat_decision_prompt(spec[1], spec[2]))
            max_in = max(max_in, min(2048, spec[4]))

        with self.lock:
            t0 = time.perf_counter()
            orig_padding_side = getattr(self.tokenizer, "padding_side", "right")
            try:
                self.tokenizer.padding_side = "left"
                enc = self.tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_in,
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                with self.ledger.span(
                    batch_trace_id,
                    "fusen_decision",
                    "decide_batch",
                    meta={"batch_size": len(items)},
                ) as sp:
                    sp["tokens"] = len(items)
                    sp["cache_hit"] = True
                    with torch.inference_mode():
                        out = self.base_model(**enc, use_cache=False)
                        batch_logits = out.logits[:, -1, :].float()
                    results: list[dict[str, Any]] = []
                    for idx, (kind, _sys, _usr, options, _mi, item_trace) in enumerate(specs):
                        verdict = self._score_logits_for_spec(batch_logits[idx], kind, options)
                        results.append(
                            {
                                "index": idx,
                                "trace_id": item_trace,
                                "tokens_generated": 1,
                                **verdict,
                            }
                        )
            finally:
                self.tokenizer.padding_side = orig_padding_side

            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            per_item_ms = round(total_ms / len(items), 2)
            self.decisions_served += len(items)
            self.batch_decisions_served += 1
            self.last_decide_ms = per_item_ms

        return {
            "schema": "fusen.decision.batch/1",
            "model": "fusen-decision",
            "trace_id": batch_trace_id,
            "count": len(results),
            "total_latency_ms": total_ms,
            "per_item_ms": per_item_ms,
            "rlcd_calibrated": bool(self.rlcd_meta.get("calibrated", False)),
            "rlcd_temperature": round(self.rlcd_temperature, 4),
            "rlcd_bias": round(self.rlcd_bias, 4),
            "results": results,
        }

    def _load_loopgate_rlcd_samples(self, traj_path: Path, max_samples: int) -> list[tuple[str, float]]:
        samples: list[tuple[str, float]] = []
        if not traj_path.is_file():
            return samples
        for line in traj_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if str(r.get("split", "")).strip().lower() == "heldout":
                continue
            p_txt = str(r.get("prompt", ""))[:500]
            v_fix = str(r.get("verified_fix", ""))[:500]
            f_code = str(r.get("failed_code", ""))[:500]
            if v_fix.strip():
                samples.append(
                    (
                        self._format_chat_decision_prompt(
                            "You are a fast, calibrated verification classifier. Reply with ONLY a single word: Yes or No.",
                            f"Context:\nTask: {p_txt}\nCandidate:\n{v_fix}\n\nQuestion: Will this candidate pass all verification tests cleanly?",
                        ),
                        1.0,
                    )
                )
            if f_code.strip() and f_code.strip() != v_fix.strip():
                samples.append(
                    (
                        self._format_chat_decision_prompt(
                            "You are a fast, calibrated verification classifier. Reply with ONLY a single word: Yes or No.",
                            f"Context:\nTask: {p_txt}\nCandidate:\n{f_code}\n\nQuestion: Will this candidate pass all verification tests cleanly?",
                        ),
                        0.0,
                    )
                )
            if len(samples) >= max_samples:
                break
        return samples[:max_samples]

    def handle_train_rlcd_lora(self, body: dict[str, Any]) -> dict[str, Any]:
        """
        #53: Train a lightweight RLCD decision LoRA via binary cross-entropy logit-margin loss
        on `yes_tok_ids` vs `no_tok_ids` using real Loopgate pass/fail outcomes from
        `trainloop_verified_trajectories.jsonl`. Exports adapter to `/var/lib/axon-forge/rlcd-lora/`
        and reports before/after Brier + ECE, unloading LoRA afterward unless `keep_loaded=True`.
        """
        import torch
        import torch.nn.functional as F
        from peft import LoraConfig, get_peft_model

        max_samples = max(4, min(128, int(body.get("max_samples", 32))))
        epochs = max(1, min(10, int(body.get("epochs", 2))))
        lr = float(body.get("lr", 2e-4))
        rank = max(1, min(32, int(body.get("rank", 4))))
        alpha = float(body.get("alpha", 8.0))
        layers_spec = str(body.get("layers", "24..31"))
        target_template = str(body.get("target_template", DEFAULT_TARGET_TEMPLATE))
        keep_loaded = bool(body.get("keep_loaded", False))
        max_input_tokens = max(128, min(1024, int(body.get("max_input_tokens", 512))))
        traj_path = Path(
            body.get("trajectories")
            or "/var/lib/axon-forge/trainloop-intake/trainloop_verified_trajectories.jsonl"
        )
        out_dir = Path(body.get("out_dir") or DEFAULT_RLCD_LORA_DIR)
        trace_id = str(body.get("trace_id") or self.ledger.new_trace_id("rlcd-lora"))

        samples = self._load_loopgate_rlcd_samples(traj_path, max_samples)
        if len(samples) < 4:
            raise ValueError("insufficient labeled Loopgate samples for RLCD LoRA training")

        layers = trainer.parse_layer_spec(layers_spec)
        candidate_targets = [target_template.format(layer=i) for i in layers]
        existing_modules = {name for name, _ in self.base_model.named_modules()}
        target_modules = [t for t in candidate_targets if t in existing_modules]
        if not target_modules:
            target_modules = ["down_proj"]

        yes_ids = list(self.yes_tok_ids)
        no_ids = list(self.no_tok_ids)

        def _eval_model(mdl: Any) -> tuple[float, float, list[float]]:
            mdl.eval()
            probs: list[float] = []
            labels: list[float] = []
            with torch.inference_mode():
                for prompt_text, y in samples:
                    enc = self.tokenizer(
                        prompt_text,
                        return_tensors="pt",
                        truncation=True,
                        max_length=max_input_tokens,
                    )
                    enc = {k: v.to(self.device) for k, v in enc.items()}
                    out = mdl(**enc, use_cache=False)
                    last_l = out.logits[0, -1, :].float()
                    y_l = torch.logsumexp(last_l[yes_ids], dim=0)
                    n_l = torch.logsumexp(last_l[no_ids], dim=0)
                    probs.append(_sigmoid(float((y_l - n_l).item())))
                    labels.append(y)
            brier, ece = _compute_brier_and_ece(probs, labels)
            return brier, ece, probs

        with self.lock:
            t0 = time.perf_counter()
            brier_before, ece_before, _ = _eval_model(self.base_model)

            lora_cfg = LoraConfig(
                r=rank,
                lora_alpha=alpha,
                lora_dropout=0.0,
                target_modules=target_modules,
                bias="none",
                task_type="CAUSAL_LM",
            )
            peft_model = get_peft_model(self.base_model, lora_cfg)
            peft_model.train()
            trainable = [p for p in peft_model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(trainable, lr=lr)
            losses: list[float] = []

            try:
                with self.ledger.span(
                    trace_id,
                    "fusen_decision",
                    "train_rlcd_lora",
                    meta={"samples": len(samples), "epochs": epochs, "rank": rank},
                ):
                    for _ep in range(epochs):
                        ep_loss = 0.0
                        for prompt_text, y in samples:
                            opt.zero_grad(set_to_none=True)
                            enc = self.tokenizer(
                                prompt_text,
                                return_tensors="pt",
                                truncation=True,
                                max_length=max_input_tokens,
                            )
                            enc = {k: v.to(self.device) for k, v in enc.items()}
                            out = peft_model(**enc, use_cache=False)
                            last_l = out.logits[0, -1, :].float()
                            y_l = torch.logsumexp(last_l[yes_ids], dim=0)
                            n_l = torch.logsumexp(last_l[no_ids], dim=0)
                            margin = y_l - n_l
                            target_t = torch.tensor(float(y), dtype=torch.float32, device=margin.device)
                            loss = F.binary_cross_entropy_with_logits(margin, target_t)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                            opt.step()
                            ep_loss += float(loss.item())
                        losses.append(round(ep_loss / max(1, len(samples)), 5))

                brier_after, ece_after, _ = _eval_model(peft_model)
                out_dir.mkdir(parents=True, exist_ok=True)
                peft_model.save_pretrained(str(out_dir))
                weights_file = out_dir / "adapter_model.safetensors"
                sha_hex = (
                    hashlib.sha256(weights_file.read_bytes()).hexdigest()
                    if weights_file.is_file()
                    else ""
                )
            finally:
                if not keep_loaded:
                    peft_model.unload()
                    self.base_model.eval()
                else:
                    self.base_model = peft_model
                    self.base_model.eval()
                self._prefix_kv_cache.clear()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            train_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            report = {
                "schema": "fusen.decision.rlcd_lora/1",
                "trace_id": trace_id,
                "status": "ok",
                "samples": len(samples),
                "positives": int(sum(y for _, y in samples)),
                "negatives": int(sum(1 for _, y in samples if y == 0.0)),
                "epochs": epochs,
                "rank": rank,
                "alpha": alpha,
                "target_modules": target_modules,
                "epoch_losses": losses,
                "brier_before": brier_before,
                "brier_after": brier_after,
                "ece_before": ece_before,
                "ece_after": ece_after,
                "out_dir": str(out_dir),
                "adapter_sha256": sha_hex,
                "unloaded": not keep_loaded,
                "train_ms": train_ms,
            }
            (out_dir / "rlcd_lora_manifest.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
            self.jobs_completed += 1
            self.last_train_ms = train_ms
            return report

    def handle_calibrate_rlcd(self, body: dict[str, Any]) -> dict[str, Any]:
        """
        RLCD (Reinforcement Learning for Calibrated Decisions) calibration on real Loopgate outcomes:
        Minimizes proper scoring rule (Brier Score + NLL) over `(temperature, bias)` so
        output probabilities match real-world pass/fail frequencies.
        """
        max_samples = int(body.get("max_samples", 40))
        traj_path = Path(body.get("trajectories") or "/var/lib/axon-forge/trainloop-intake/trainloop_verified_trajectories.jsonl")
        samples: list[tuple[str, float]] = []
        if traj_path.is_file():
            for line in traj_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("split") == "heldout":
                    continue
                p_txt = str(r.get("prompt", ""))[:500]
                v_fix = str(r.get("verified_fix", ""))[:500]
                f_code = str(r.get("failed_code", ""))[:500]
                if v_fix.strip():
                    samples.append(
                        (
                            self._format_chat_decision_prompt(
                                "You are a fast, calibrated verification classifier. Reply with ONLY a single word: Yes or No.",
                                f"Context:\nTask: {p_txt}\nCandidate:\n{v_fix}\n\nQuestion: Will this candidate pass all verification tests cleanly?",
                            ),
                            1.0,
                        )
                    )
                if f_code.strip() and f_code.strip() != v_fix.strip():
                    samples.append(
                        (
                            self._format_chat_decision_prompt(
                                "You are a fast, calibrated verification classifier. Reply with ONLY a single word: Yes or No.",
                                f"Context:\nTask: {p_txt}\nCandidate:\n{f_code}\n\nQuestion: Will this candidate pass all verification tests cleanly?",
                            ),
                            0.0,
                        )
                    )
                if len(samples) >= max_samples:
                    break
        if len(samples) < 4:
            raise ValueError("insufficient labeled Loopgate samples for RLCD calibration")

        margins: list[float] = []
        labels: list[float] = []
        t0 = time.perf_counter()
        with self.lock:
            for prompt_text, y in samples[:max_samples]:
                logits = self._single_pass_logits(prompt_text, max_input_tokens=768)
                margins.append(self._lse(logits, self.yes_tok_ids) - self._lse(logits, self.no_tok_ids))
                labels.append(y)

        raw_probs = [_sigmoid(m) for m in margins]
        brier_before, ece_before = _compute_brier_and_ece(raw_probs, labels)

        # Optimize (temperature, bias) minimizing Brier + 0.25 * NLL (strictly proper scoring rule)
        best_t, best_b = 1.0, 0.0
        best_obj = 1e9
        for ti in range(5, 60):
            t_cand = ti * 0.1
            for bi in range(-40, 41):
                b_cand = bi * 0.1
                ps = [_sigmoid((m / t_cand) + b_cand) for m in margins]
                brier = sum((p - y) ** 2 for p, y in zip(ps, labels)) / len(labels)
                nll = -sum(
                    y * math.log(max(1e-6, p)) + (1.0 - y) * math.log(max(1e-6, 1.0 - p))
                    for p, y in zip(ps, labels)
                ) / len(labels)
                obj = brier + 0.25 * nll
                if obj < best_obj:
                    best_obj = obj
                    best_t = t_cand
                    best_b = b_cand

        cal_probs = [_sigmoid((m / best_t) + best_b) for m in margins]
        brier_after, ece_after = _compute_brier_and_ece(cal_probs, labels)
        cal_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        state_obj = {
            "schema": "fusen.decision.rlcd/1",
            "calibrated": True,
            "samples": len(labels),
            "positives": int(sum(labels)),
            "negatives": int(len(labels) - sum(labels)),
            "temperature": round(best_t, 4),
            "bias": round(best_b, 4),
            "brier_before": brier_before,
            "brier_after": brier_after,
            "ece_before": ece_before,
            "ece_after": ece_after,
            "avg_forward_ms": round(cal_ms / max(1, len(labels)), 2),
            "total_ms": cal_ms,
        }
        self.rlcd_temperature = best_t
        self.rlcd_bias = best_b
        self.rlcd_meta = state_obj
        self.rlcd_path.parent.mkdir(parents=True, exist_ok=True)
        self.rlcd_path.write_text(json.dumps(state_obj, indent=2) + "\n", encoding="utf-8")
        return state_obj

    def handle_train(self, body: dict[str, Any]) -> dict[str, Any]:
        traj = Path(body["trajectories"])
        out_dir = Path(body["out_dir"])
        edit_name = str(body["edit_name"])
        objective = str(body.get("objective", "dapo")).lower()
        rank = int(body.get("rank", 4))
        alpha = float(body.get("alpha", 8.0))
        layers_spec = str(body.get("layers", "4..11"))
        target_template = str(body.get("target_template", DEFAULT_TARGET_TEMPLATE))
        epochs = int(body.get("epochs", 1))
        lr = float(body.get("lr", 1e-4))
        max_seq_len = int(body.get("max_seq_len", 1024))
        use_dora = bool(body.get("use_dora", False))
        trace_id = str(body.get("trace_id") or self.ledger.new_trace_id("warm-wl"))

        layers = trainer.parse_layer_spec(layers_spec)
        rows, dataset_digest = trainer.load_and_validate_trajectories(traj, objective)

        with self.lock:
            t0 = time.perf_counter()
            with self.ledger.span(
                trace_id,
                "weightlab",
                f"warm_train_{objective}",
                meta={"edit_name": edit_name, "trajectories": len(rows), "epochs": epochs, "use_dora": use_dora},
            ) as sp:
                sp["cache_hit"] = True
                _, weights_path, sha = trainer.train_peft_on_loaded_model(
                    base_model_obj=self.base_model,
                    tokenizer=self.tokenizer,
                    rows=rows,
                    out_dir=out_dir,
                    layers=layers,
                    rank=rank,
                    alpha=alpha,
                    objective=objective,
                    target_template=target_template,
                    epochs=epochs,
                    lr=lr,
                    max_seq_len=max_seq_len,
                    dataset_digest=dataset_digest,
                    unload_after=True,
                    use_dora=use_dora,
                )
            train_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            snippet_path, manifest_path = trainer.emit_editswap_config_and_manifest(
                out_dir=out_dir,
                edit_name=edit_name,
                weights_path=weights_path,
                sha256_hex=sha,
                rows=rows,
                dataset_digest=dataset_digest,
                mode="train",
                objective=objective,
                rank=rank,
                alpha=alpha,
                layers=layers,
                axon_root=self.axon_root,
            )
            self._prefix_kv_cache.clear()
            self.jobs_completed += 1
            self.last_train_ms = train_ms

        return {
            "status": "ok",
            "mode": "warm_daemon",
            "objective": objective,
            "edit_name": edit_name,
            "load_ms": 0.0,
            "train_ms": train_ms,
            "sha256": sha,
            "trajectory_count": len(rows),
            "weights_path": str(weights_path),
            "snippet_path": str(snippet_path),
            "manifest_path": str(manifest_path),
        }


def make_handler(state: WarmWeightLabState):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[warm-weightlab] {self.address_string()} - {fmt % args}\n")

        def do_GET(self) -> None:
            if self.path == "/healthz":
                self._send(
                    200,
                    {
                        "ok": True,
                        "base_model": str(state.base_model_path),
                        "device": state.device,
                        "initial_load_ms": state.initial_load_ms,
                        "jobs_completed": state.jobs_completed,
                        "last_train_ms": state.last_train_ms,
                        "decisions_served": state.decisions_served,
                        "batch_decisions_served": state.batch_decisions_served,
                        "last_decide_ms": state.last_decide_ms,
                        "prefix_cache_hits": state.prefix_cache_hits,
                        "prefix_cache_misses": state.prefix_cache_misses,
                        "prefix_cache_entries": len(state._prefix_kv_cache),
                        "rlcd_calibrated": bool(state.rlcd_meta.get("calibrated", False)),
                        "supported_objectives": list(trainer.ALL_OBJECTIVES),
                    },
                )
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path not in ("/train", "/decide", "/decide_batch", "/calibrate_rlcd", "/train_rlcd_lora"):
                self._send(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
                if self.path == "/train":
                    res = state.handle_train(body)
                elif self.path == "/decide":
                    res = state.handle_decide(body)
                elif self.path == "/decide_batch":
                    res = state.handle_decide_batch(body)
                elif self.path == "/train_rlcd_lora":
                    res = state.handle_train_rlcd_lora(body)
                else:
                    res = state.handle_calibrate_rlcd(body)
                self._send(200, res)
            except (trainer.TrainerError, ValueError) as exc:
                self._send(400, {"error": str(exc)})
            except Exception as exc:
                self._send(500, {"error": str(exc)})

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="Persistent Warm WeightLab NVMe LoRA daemon on GPU 0")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18495)
    ap.add_argument("--base-model", type=Path, default=DEFAULT_NVME_MODEL)
    ap.add_argument("--axon-root", type=Path, default=Path("/home/cklaus/projects/axon"))
    args = ap.parse_args()

    state = WarmWeightLabState(args.base_model, args.axon_root)
    print(
        json.dumps(
            {
                "event": "warm_weightlab_ready",
                "listen": f"http://{args.host}:{args.port}",
                "base_model": str(args.base_model),
                "device": state.device,
                "initial_load_ms": state.initial_load_ms,
            }
        ),
        flush=True,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
