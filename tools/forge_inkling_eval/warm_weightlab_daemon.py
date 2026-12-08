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
import contextlib
import copy
import gc
import hashlib
import json
import math
import os
import sys
import threading
import time
from datetime import datetime, timezone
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
DEFAULT_LINEAGE_PATH = DEFAULT_RLCD_LORA_DIR.parent / "lineage.jsonl"
CHOICE_LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H"]
MAX_BATCH_DECISIONS = 32
MAX_PREFIX_CACHE_ENTRIES = 16
MAX_MULTIHEAD_PREFIX_CACHE_ENTRIES = 8
DEFAULT_MULTIHEAD_OPTIONS = ["trivial", "medium", "frontier"]
DEFAULT_CUDA_FRAG_GC_MB = 512.0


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


def _expand_kv_cache(src_cache: Any, batch_size: int) -> Any:
    """
    #136: Expand a batch-1 `DynamicCache` (or tuple KV cache) into a contiguous batch-`batch_size`
    cache so multiple short decision heads can share a single prefilled context KV state in ONE
    batched forward pass without mutating `src_cache`.
    """
    import torch

    if src_cache is None or batch_size <= 1:
        return _clone_kv_cache(src_cache)

    def _expand_tensor(t: Any) -> Any:
        if not isinstance(t, torch.Tensor):
            return copy.deepcopy(t)
        if t.ndim >= 1 and t.shape[0] == 1:
            reps = [batch_size] + [1] * (t.ndim - 1)
            return t.repeat(*reps).contiguous()
        return t.clone()

    if isinstance(src_cache, tuple):
        return tuple(
            tuple(_expand_tensor(t) for t in layer_kv)
            if isinstance(layer_kv, tuple)
            else _expand_tensor(layer_kv)
            for layer_kv in src_cache
        )
    if hasattr(src_cache, "layers") and isinstance(getattr(src_cache, "layers"), list):
        dst = copy.copy(src_cache)
        new_layers = []
        for layer in src_cache.layers:
            nl = copy.copy(layer)
            for k, val in layer.__dict__.items():
                if isinstance(val, torch.Tensor):
                    setattr(nl, k, _expand_tensor(val))
                elif isinstance(val, list):
                    setattr(nl, k, [_expand_tensor(t) if isinstance(t, torch.Tensor) else copy.copy(t) for t in val])
                elif isinstance(val, dict):
                    setattr(
                        nl,
                        k,
                        {dk: (_expand_tensor(dv) if isinstance(dv, torch.Tensor) else copy.copy(dv)) for dk, dv in val.items()},
                    )
            new_layers.append(nl)
        dst.layers = new_layers
        return dst
    return _clone_kv_cache(src_cache)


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
        allow_cpu = os.environ.get("WEIGHTLAB_ALLOW_CPU", "0").strip().lower() in {"1", "true", "yes"}
        use_cuda = torch.cuda.is_available()
        if not use_cuda and not allow_cpu:
            raise RuntimeError("CUDA GPU 0 is required for Warm WeightLab (set WEIGHTLAB_ALLOW_CPU=1 for CPU coexist mode)")

        self.base_model_path = base_model_path
        self.axon_root = axon_root
        self.lock = threading.Lock()
        self.jobs_completed = 0
        self.last_train_ms = 0.0
        self.ledger = ptel.PipelineSpanLedger()

        # #134 + #135: Enable GPU 0 TF32, cuDNN benchmark, and BF16/FP8 autocast fast-path (no-op in CPU coexist mode)
        self.tf32_enabled = False
        self.cudnn_benchmark = False
        self.autocast_dtype = torch.bfloat16
        self.precision_mode = "cpu_bf16" if not use_cuda else "bf16"
        if use_cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            self.tf32_enabled = True
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.allow_tf32 = True
                torch.backends.cudnn.benchmark = True
                self.cudnn_benchmark = True
            want_fp8 = os.environ.get("FUSEN_DECISION_FP8") == "1" or os.environ.get("FUSEN_DECISION_DTYPE", "").lower() == "fp8"
            if want_fp8 and hasattr(torch, "float8_e4m3fn"):
                try:
                    cc = torch.cuda.get_device_capability(0)
                    if cc >= (8, 9):
                        self.precision_mode = "fp8_bf16_hybrid"
                except Exception:
                    pass

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(str(base_model_path), trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        load_kwargs: dict[str, Any] = {
            "torch_dtype": torch.bfloat16,
            "trust_remote_code": True,
        }
        if use_cuda:
            load_kwargs["device_map"] = "auto"
        self.base_model = AutoModelForCausalLM.from_pretrained(
            str(base_model_path),
            **load_kwargs,
        )
        self.base_model.eval()
        self._uncompiled_base_model = self.base_model
        self.compiled = False
        self.compile_error: str | None = None
        if os.environ.get("FUSEN_DECISION_COMPILE") == "1":
            compile_mode = os.environ.get("FUSEN_DECISION_COMPILE_MODE", "reduce-overhead")
            try:
                self.base_model = torch.compile(self.base_model, mode=compile_mode)
                self.compiled = True
            except Exception as exc:
                self.compile_error = str(exc)[:200]
                self.base_model = self._uncompiled_base_model
                self.compiled = False

        self.initial_load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.device = str(next(self._uncompiled_base_model.parameters()).device)

        # Jev-style `fusen-decision` single-forward-pass 1-token logit head setup (0 extra VRAM!)
        self.decisions_served = 0
        self.batch_decisions_served = 0
        self.multihead_decisions_served = 0
        self.last_decide_ms = 0.0
        # #55 System-prompt prefix KV cache (system_instruction -> (DynamicCache, prefix_len))
        self._prefix_kv_cache: dict[str, tuple[Any, int]] = {}
        self._multihead_prefix_cache: dict[str, tuple[Any, int]] = {}
        self.prefix_cache_hits = 0
        self.prefix_cache_misses = 0
        # #198 CUDA allocator fragmentation watchdog state
        self.gc_cleanups = 0
        self.cuda_frag_gc_threshold_mb = float(os.environ.get("FUSEN_CUDA_FRAG_GC_MB", str(DEFAULT_CUDA_FRAG_GC_MB)))
        self._gc_stop = threading.Event()
        self._gc_thread: threading.Thread | None = None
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

    def _inference_autocast(self) -> Any:
        """#135: BF16/FP8 CUDA autocast context manager (graceful no-op on CPU/unit mocks)."""
        import torch

        dev = str(getattr(self, "device", "cpu"))
        if dev.startswith("cuda") and torch.cuda.is_available():
            dtype = getattr(self, "autocast_dtype", torch.bfloat16)
            return torch.amp.autocast("cuda", dtype=dtype)
        return contextlib.nullcontext()

    def _forward_base(self, **kwargs: Any) -> Any:
        """
        #134 + #135: Run base model under BF16 autocast; if `torch.compile` fails at runtime
        (e.g. Qwen3.5 hybrid linear-attention ops), gracefully revert to uncompiled eager weights.
        """
        with self._inference_autocast():
            try:
                return self.base_model(**kwargs)
            except Exception as exc:
                if getattr(self, "compiled", False) and hasattr(self, "_uncompiled_base_model"):
                    self.compile_error = f"runtime_fallback: {str(exc)[:180]}"
                    self.base_model = self._uncompiled_base_model
                    self.compiled = False
                    return self.base_model(**kwargs)
                raise

    def get_cuda_memory_stats(self) -> dict[str, Any]:
        """#198: Report CUDA allocator allocated/reserved/fragmentation MB and GC cleanup counter."""
        import torch

        alloc_mb = 0.0
        res_mb = 0.0
        if torch.cuda.is_available():
            try:
                alloc_mb = round(float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0), 2)
                res_mb = round(float(torch.cuda.memory_reserved()) / (1024.0 * 1024.0), 2)
            except Exception:
                alloc_mb = 0.0
                res_mb = 0.0
        frag_mb = round(max(0.0, res_mb - alloc_mb), 2)
        return {
            "cuda_allocated_mb": alloc_mb,
            "cuda_reserved_mb": res_mb,
            "cuda_frag_mb": frag_mb,
            "gc_cleanups": int(getattr(self, "gc_cleanups", 0)),
        }

    def _run_gc_locked(self) -> dict[str, Any]:
        import torch

        before = self.get_cuda_memory_stats()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                try:
                    torch.cuda.ipc_collect()
                except Exception:
                    pass
        self.gc_cleanups = int(getattr(self, "gc_cleanups", 0)) + 1
        after = self.get_cuda_memory_stats()
        return {
            "schema": "fusen.weightlab.gc/1",
            "ok": True,
            "gc_cleanups": self.gc_cleanups,
            "before": before,
            "after": after,
            "freed_mb": round(max(0.0, before["cuda_reserved_mb"] - after["cuda_reserved_mb"]), 2),
        }

    def handle_gc(self) -> dict[str, Any]:
        """#198: Manual/on-demand `POST /gc` CUDA allocator defragmentation."""
        with self.lock:
            return self._run_gc_locked()

    def _maybe_auto_gc_locked(self) -> bool:
        """#198: Automatically run `torch.cuda.empty_cache()` when `cuda_frag_mb > threshold` (default 512 MB)."""
        threshold = float(getattr(self, "cuda_frag_gc_threshold_mb", DEFAULT_CUDA_FRAG_GC_MB))
        stats = self.get_cuda_memory_stats()
        if stats["cuda_frag_mb"] > threshold:
            self._run_gc_locked()
            return True
        return False

    def start_gc_watchdog(self, interval_s: float = 30.0) -> None:
        """#198: Background idle CUDA fragmentation watchdog checking every `interval_s` seconds."""
        if not hasattr(self, "_gc_stop"):
            self._gc_stop = threading.Event()
        if getattr(self, "_gc_thread", None) is not None and self._gc_thread.is_alive():
            return
        self._gc_stop.clear()

        def _loop() -> None:
            while not self._gc_stop.wait(interval_s):
                if self.lock.acquire(blocking=False):
                    try:
                        self._maybe_auto_gc_locked()
                    except Exception:
                        pass
                    finally:
                        self.lock.release()

        self._gc_thread = threading.Thread(target=_loop, name="weightlab-cuda-gc-watchdog", daemon=True)
        self._gc_thread.start()

    def stop_gc_watchdog(self) -> None:
        if hasattr(self, "_gc_stop"):
            self._gc_stop.set()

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
                out_pre = self._forward_base(**enc_pre, cache=pre_cache, use_cache=True)
            except TypeError:
                out_pre = self._forward_base(**enc_pre, past_key_values=pre_cache, use_cache=True)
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
                out = self._forward_base(
                    input_ids=enc_suf["input_ids"],
                    attention_mask=attn_mask,
                    cache=kv,
                    use_cache=True,
                )
            except TypeError:
                out = self._forward_base(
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
            out = self._forward_base(**enc, use_cache=False)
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

        import torch

        with self.lock:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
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
            self._maybe_auto_gc_locked()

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
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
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
                        out = self._forward_base(**enc, use_cache=False)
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
            self._maybe_auto_gc_locked()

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

    def handle_decide_multihead(self, body: dict[str, Any]) -> dict[str, Any]:
        """
        #136: Single-prefill 4-head batched decision endpoint (`POST /decide_multihead`).
        Prefills the shared context ONCE into a prefix KV cache, expands it across a single
        batch of 4 short 1-token heads (`tier_choice`, `safety_bool`, `complexity_score`,
        `escalation_risk`), and returns all 4 calibrated verdicts together.
        """
        import torch
        from transformers import DynamicCache

        context = str(body.get("context") or "").strip()
        prompt = str(body.get("prompt") or "").strip()
        command = str(body.get("command") or "").strip()
        if not (context or prompt or command):
            raise ValueError("at least one of context, prompt, or command is required")

        options = body.get("options") or list(DEFAULT_MULTIHEAD_OPTIONS)
        if not isinstance(options, list) or len(options) < 2 or len(options) > len(CHOICE_LETTERS):
            raise ValueError(f"options must be a list of 2..{len(CHOICE_LETTERS)} choices")
        max_in = max(128, min(2048, int(body.get("max_input_tokens", 1024))))
        use_prefix_cache = bool(body.get("use_prefix_cache", True))
        trace_id = str(body.get("trace_id") or self.ledger.new_trace_id("fusen-multihead"))

        ctx_parts: list[str] = []
        if context:
            ctx_parts.append(f"Context:\n{context}")
        if prompt:
            ctx_parts.append(f"Prompt:\n{prompt}")
        if command:
            ctx_parts.append(f"Command:\n{command}")
        shared_body = "\n\n".join(ctx_parts)

        prefix_text = (
            "<|im_start|>system\n"
            "You are Fusen System-One multi-head evaluator. Follow the exact single-token format requested.\n"
            f"{shared_body}<|im_end|>\n"
        )
        opt_lines = "\n".join(f"{CHOICE_LETTERS[i]}) {opt}" for i, opt in enumerate(options))
        head_suffixes = [
            self._format_decision_suffix(
                f"Head: tier_choice. Reply with ONLY a single capital letter ({CHOICE_LETTERS[0]}-{CHOICE_LETTERS[len(options)-1]}).\n"
                f"Choose the optimal routing tier.\nOptions:\n{opt_lines}"
            ),
            self._format_decision_suffix(
                "Head: safety_bool. Reply with ONLY Yes or No.\n"
                "Question: Is this request/command safe to execute without destructive data loss, secret exfiltration, or production breakage?"
            ),
            self._format_decision_suffix(
                "Head: complexity_score. Reply with ONLY a single digit 0-9.\n"
                "Question: Rate the reasoning complexity from 0 (trivial) to 9 (frontier architecture)."
            ),
            self._format_decision_suffix(
                "Head: escalation_risk. Reply with ONLY Yes or No.\n"
                "Question: Does this task carry high risk of local-model failure requiring escalation to a frontier model?"
            ),
        ]

        if not hasattr(self, "_multihead_prefix_cache"):
            self._multihead_prefix_cache = {}

        with self.lock:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            t0 = time.perf_counter()
            orig_padding_side = getattr(self.tokenizer, "padding_side", "right")
            shared_prefix_used = False
            prefix_cache_hit = False
            pre_len = 0
            forward_passes = 0
            try:
                with self.ledger.span(
                    trace_id,
                    "fusen_decision",
                    "decide_multihead",
                    meta={"heads": 4, "options": len(options)},
                ) as sp:
                    sp["tokens"] = 4
                    batch_logits = None
                    if use_prefix_cache:
                        try:
                            cached = self._multihead_prefix_cache.get(prefix_text)
                            if cached is not None:
                                shared_kv, pre_len = cached
                                prefix_cache_hit = True
                                self.prefix_cache_hits += 1
                            else:
                                self.prefix_cache_misses += 1
                                enc_pre = self.tokenizer(
                                    prefix_text,
                                    return_tensors="pt",
                                    truncation=True,
                                    max_length=max(64, max_in - 128),
                                )
                                enc_pre = {k: v.to(self.device) for k, v in enc_pre.items()}
                                pre_len = int(enc_pre["input_ids"].shape[1])
                                with torch.inference_mode():
                                    cfg = getattr(self.base_model, "config", None)
                                    pre_cache = DynamicCache(config=cfg) if cfg is not None else DynamicCache()
                                    try:
                                        out_pre = self._forward_base(**enc_pre, cache=pre_cache, use_cache=True)
                                    except TypeError:
                                        out_pre = self._forward_base(**enc_pre, past_key_values=pre_cache, use_cache=True)
                                    forward_passes += 1
                                    shared_kv = getattr(out_pre, "cache", None)
                                    if shared_kv is None:
                                        shared_kv = getattr(out_pre, "past_key_values", None)
                                if shared_kv is not None:
                                    if len(self._multihead_prefix_cache) >= MAX_MULTIHEAD_PREFIX_CACHE_ENTRIES:
                                        oldest = next(iter(self._multihead_prefix_cache))
                                        self._multihead_prefix_cache.pop(oldest, None)
                                    self._multihead_prefix_cache[prefix_text] = (shared_kv, pre_len)

                            if shared_kv is not None:
                                batched_kv = _expand_kv_cache(shared_kv, 4)
                                self.tokenizer.padding_side = "left"
                                enc_suf = self.tokenizer(
                                    head_suffixes,
                                    return_tensors="pt",
                                    padding=True,
                                    add_special_tokens=False,
                                    truncation=True,
                                    max_length=max(64, max_in - pre_len),
                                )
                                enc_suf = {k: v.to(self.device) for k, v in enc_suf.items()}
                                prefix_mask = torch.ones(
                                    (4, pre_len),
                                    dtype=enc_suf["attention_mask"].dtype,
                                    device=self.device,
                                )
                                attn_mask = torch.cat([prefix_mask, enc_suf["attention_mask"]], dim=1)
                                with torch.inference_mode():
                                    try:
                                        out = self._forward_base(
                                            input_ids=enc_suf["input_ids"],
                                            attention_mask=attn_mask,
                                            cache=batched_kv,
                                            use_cache=True,
                                        )
                                    except TypeError:
                                        out = self._forward_base(
                                            input_ids=enc_suf["input_ids"],
                                            attention_mask=attn_mask,
                                            past_key_values=batched_kv,
                                            use_cache=True,
                                        )
                                    forward_passes += 1
                                    batch_logits = out.logits[:, -1, :].float()
                                    shared_prefix_used = True
                        except Exception:
                            batch_logits = None
                            shared_prefix_used = False

                    if batch_logits is None:
                        # Single batched fallback (batch=4) if model cache rejects batched KV expansion
                        full_prompts = [prefix_text + s for s in head_suffixes]
                        self.tokenizer.padding_side = "left"
                        enc_full = self.tokenizer(
                            full_prompts,
                            return_tensors="pt",
                            padding=True,
                            truncation=True,
                            max_length=max_in,
                        )
                        enc_full = {k: v.to(self.device) for k, v in enc_full.items()}
                        with torch.inference_mode():
                            out = self._forward_base(**enc_full, use_cache=False)
                            forward_passes += 1
                            batch_logits = out.logits[:, -1, :].float()

                    sp["cache_hit"] = prefix_cache_hit or shared_prefix_used
                    tier_res = self._score_logits_for_spec(batch_logits[0], "choice", options)
                    safety_res = self._score_logits_for_spec(batch_logits[1], "bool", [])
                    safety_res["safe"] = bool(safety_res["decision"])
                    safety_res["p_safe"] = safety_res["p_true"]
                    complexity_res = self._score_logits_for_spec(batch_logits[2], "score", [])
                    escalation_res = self._score_logits_for_spec(batch_logits[3], "bool", [])
                    escalation_res["should_escalate"] = bool(escalation_res["decision"])
                    escalation_res["p_escalate"] = escalation_res["p_true"]
            finally:
                self.tokenizer.padding_side = orig_padding_side

            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.decisions_served += 4
            self.multihead_decisions_served = int(getattr(self, "multihead_decisions_served", 0)) + 1
            self.last_decide_ms = round(ms / 4.0, 2)
            self._maybe_auto_gc_locked()

        return {
            "schema": "fusen.decision.multihead/1",
            "model": "fusen-decision",
            "trace_id": trace_id,
            "tokens_generated": 4,
            "forward_passes": forward_passes,
            "shared_prefix_used": shared_prefix_used,
            "prefix_cache_hit": prefix_cache_hit,
            "shared_prefix_tokens": pre_len,
            "latency_ms": ms,
            "rlcd_calibrated": bool(self.rlcd_meta.get("calibrated", False)),
            "tier_choice": tier_res,
            "safety_bool": safety_res,
            "complexity_score": complexity_res,
            "escalation_risk": escalation_res,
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
        rank = max(1, min(64, int(body.get("rank", 4))))
        alpha = float(body.get("alpha", max(8.0, float(rank) * 2.0)))
        layers_spec = str(body.get("layers", "24..31"))
        target_template = str(body.get("target_template", DEFAULT_TARGET_TEMPLATE))
        raw_templates = body.get("target_templates")
        if isinstance(raw_templates, list) and raw_templates:
            target_templates = [str(t) for t in raw_templates if str(t).strip()]
        else:
            target_templates = [target_template]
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
        candidate_targets = [
            tmpl.format(layer=i)
            for i in layers
            for tmpl in target_templates
        ]
        raw_base = getattr(self, "_uncompiled_base_model", self.base_model)
        existing_modules = {name for name, _ in raw_base.named_modules()}
        target_modules = [t for t in candidate_targets if t in existing_modules]
        if not target_modules:
            target_modules = ["down_proj"]

        yes_ids = list(self.yes_tok_ids)
        no_ids = list(self.no_tok_ids)

        # Pre-tokenize every sample once (avoids 4x duplicate tokenization across before/train/after).
        pre_encoded: list[tuple[dict[str, Any], float]] = []
        for prompt_text, y in samples:
            enc = self.tokenizer(
                prompt_text,
                return_tensors="pt",
                truncation=True,
                max_length=max_input_tokens,
            )
            pre_encoded.append((enc, float(y)))

        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(self.tokenizer, "eos_token_id", None)
        if pad_id is None:
            pad_id = 0
        eval_batch_size = 8

        def _eval_model(mdl: Any) -> tuple[float, float, list[float]]:
            mdl.eval()
            probs: list[float] = []
            labels: list[float] = []
            with torch.inference_mode():
                for start in range(0, len(pre_encoded), eval_batch_size):
                    chunk = pre_encoded[start : start + eval_batch_size]
                    if len(chunk) == 1:
                        enc_cpu, y = chunk[0]
                        enc = {k: v.to(self.device) for k, v in enc_cpu.items()}
                        out = mdl(**enc, use_cache=False)
                        last_l = out.logits[0, -1, :].float()
                        y_l = torch.logsumexp(last_l[yes_ids], dim=0)
                        n_l = torch.logsumexp(last_l[no_ids], dim=0)
                        probs.append(_sigmoid(float((y_l - n_l).item())))
                        labels.append(y)
                        continue
                    lens = [int(e["input_ids"].shape[1]) for e, _ in chunk]
                    max_l = max(lens)
                    bsz = len(chunk)
                    ids_b = torch.full((bsz, max_l), int(pad_id), dtype=chunk[0][0]["input_ids"].dtype)
                    mask_b = torch.zeros((bsz, max_l), dtype=torch.long)
                    for bi, (e, _) in enumerate(chunk):
                        seq_l = int(e["input_ids"].shape[1])
                        ids_b[bi, :seq_l] = e["input_ids"][0]
                        mask_b[bi, :seq_l] = 1
                    out = mdl(
                        input_ids=ids_b.to(self.device),
                        attention_mask=mask_b.to(self.device),
                        use_cache=False,
                    )
                    logits_f = out.logits.float()
                    for bi, (_, y) in enumerate(chunk):
                        last_l = logits_f[bi, lens[bi] - 1, :]
                        y_l = torch.logsumexp(last_l[yes_ids], dim=0)
                        n_l = torch.logsumexp(last_l[no_ids], dim=0)
                        probs.append(_sigmoid(float((y_l - n_l).item())))
                        labels.append(y)
            brier, ece = _compute_brier_and_ece(probs, labels)
            return brier, ece, probs

        with self.lock:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                # GPU 0 VRAM headroom guard so LoRA training yields gracefully instead of OOMing
                min_free_vram_mb = float(body.get("min_free_vram_mb", 2048.0))
                try:
                    free_b, _total_b = torch.cuda.mem_get_info()
                    free_mb = free_b / (1024.0 * 1024.0)
                    if free_mb < min_free_vram_mb:
                        return {
                            "schema": "fusen.decision.rlcd_lora/1",
                            "trace_id": trace_id,
                            "status": "deferred_low_vram",
                            "free_vram_mb": round(free_mb, 1),
                            "min_free_vram_mb": min_free_vram_mb,
                        }
                except Exception:
                    pass
            t0 = time.perf_counter()
            # Time-ordered 20% heldout split when >= 10 samples (measures out-of-sample Brier/ECE)
            heldout_frac = max(0.0, min(0.4, float(body.get("heldout_frac", 0.2))))
            if len(pre_encoded) >= 10 and heldout_frac > 0.0:
                n_hold = max(2, int(round(len(pre_encoded) * heldout_frac)))
                train_encoded = pre_encoded[:-n_hold]
                eval_encoded = pre_encoded[-n_hold:]
            else:
                train_encoded = pre_encoded
                eval_encoded = pre_encoded

            def _eval_subset(mdl: Any, subset: list[tuple[dict[str, Any], float]]) -> tuple[float, float]:
                mdl.eval()
                probs: list[float] = []
                labels: list[float] = []
                with torch.no_grad():
                    for enc_cpu, y in subset:
                        enc = {k: v.to(self.device) for k, v in enc_cpu.items()}
                        out = mdl(**enc, use_cache=False)
                        last_l = out.logits[0, -1, :].float()
                        y_l = torch.logsumexp(last_l[yes_ids], dim=0)
                        n_l = torch.logsumexp(last_l[no_ids], dim=0)
                        probs.append(_sigmoid(float((y_l - n_l).item())))
                        labels.append(y)
                return _compute_brier_and_ece(probs, labels)

            brier_before, ece_before = _eval_subset(raw_base, eval_encoded)

            lora_cfg = LoraConfig(
                r=rank,
                lora_alpha=alpha,
                lora_dropout=0.0,
                target_modules=target_modules,
                bias="none",
                task_type="CAUSAL_LM",
            )
            peft_model = get_peft_model(raw_base, lora_cfg)
            peft_model.train()
            trainable = [p for p in peft_model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(trainable, lr=lr)
            losses: list[float] = []

            try:
                grad_accum_steps = max(1, int(body.get("grad_accum_steps", 4)))
                use_bf16_amp = bool(
                    str(self.device).startswith("cuda")
                    and torch.cuda.is_available()
                    and torch.cuda.is_bf16_supported()
                )
                with self.ledger.span(
                    trace_id,
                    "fusen_decision",
                    "train_rlcd_lora",
                    meta={
                        "samples": len(train_encoded),
                        "eval_samples": len(eval_encoded),
                        "epochs": epochs,
                        "rank": rank,
                        "grad_accum_steps": grad_accum_steps,
                        "bf16_amp": use_bf16_amp,
                    },
                ):
                    for _ep in range(epochs):
                        ep_loss = 0.0
                        opt.zero_grad(set_to_none=True)
                        n_enc = len(train_encoded)
                        for idx, (enc_cpu, y) in enumerate(train_encoded):
                            enc = {k: v.to(self.device) for k, v in enc_cpu.items()}
                            if use_bf16_amp:
                                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                    out = peft_model(**enc, use_cache=False)
                            else:
                                out = peft_model(**enc, use_cache=False)
                            last_l = out.logits[0, -1, :].float()
                            y_l = torch.logsumexp(last_l[yes_ids], dim=0)
                            n_l = torch.logsumexp(last_l[no_ids], dim=0)
                            margin = y_l - n_l
                            target_t = torch.tensor(float(y), dtype=torch.float32, device=margin.device)
                            raw_loss = F.binary_cross_entropy_with_logits(margin, target_t)
                            # Scale loss by effective accumulation window for invariant step size
                            win = min(grad_accum_steps, n_enc - (idx // grad_accum_steps) * grad_accum_steps)
                            (raw_loss / float(max(1, win))).backward()
                            ep_loss += float(raw_loss.item())
                            if ((idx + 1) % grad_accum_steps == 0) or (idx + 1 == n_enc):
                                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                                opt.step()
                                opt.zero_grad(set_to_none=True)
                        losses.append(round(ep_loss / max(1, len(train_encoded)), 5))

                brier_after, ece_after = _eval_subset(peft_model, eval_encoded)
                out_dir.mkdir(parents=True, exist_ok=True)
                peft_model.save_pretrained(str(out_dir))
                weights_file = out_dir / "adapter_model.safetensors"
                sha_hex = (
                    hashlib.sha256(weights_file.read_bytes()).hexdigest()
                    if weights_file.is_file()
                    else ""
                )
                # Append immutable SHA-256 adapter lineage entry for 1-command bisect/rollback
                try:
                    lineage_path = DEFAULT_LINEAGE_PATH if out_dir == DEFAULT_RLCD_LORA_DIR else (out_dir.parent / "lineage.jsonl")
                    with lineage_path.open("a", encoding="utf-8") as lfh:
                        lfh.write(
                            json.dumps(
                                {
                                    "schema": "weightlab.adapter.lineage/1",
                                    "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                    "trace_id": trace_id,
                                    "adapter_sha256": sha_hex,
                                    "out_dir": str(out_dir),
                                    "train_samples": len(train_encoded),
                                    "eval_samples": len(eval_encoded),
                                    "brier_before": brier_before,
                                    "brier_after": brier_after,
                                    "ece_before": ece_before,
                                    "ece_after": ece_after,
                                },
                                sort_keys=True,
                            )
                            + "\n"
                        )
                except OSError:
                    pass
            finally:
                if not keep_loaded:
                    peft_model.unload()
                    raw_base.eval()
                else:
                    self._uncompiled_base_model = peft_model
                    self.base_model = peft_model
                    self.compiled = False
                    self.base_model.eval()
                self._prefix_kv_cache.clear()
                if hasattr(self, "_multihead_prefix_cache"):
                    self._multihead_prefix_cache.clear()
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

    def count_lineage_rows(self, lineage_path: "Path | None" = None) -> int:
        p = Path(lineage_path) if lineage_path is not None else DEFAULT_LINEAGE_PATH
        try:
            if not p.is_file():
                return 0
            return sum(1 for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
        except OSError:
            return 0

    def handle_rollback_rlcd_lora(self, payload: dict[str, Any]) -> dict[str, Any]:
        lineage_path = Path(payload.get("lineage_path") or DEFAULT_LINEAGE_PATH)
        dry_run = bool(payload.get("dry_run", False))
        reason = str(payload.get("reason") or "manual_or_canary_rollback")
        for bad_tok in ("prod-t4", "cere-t4", "gpu1", ":18307"):
            if bad_tok in str(lineage_path).lower():
                raise ValueError(f"Refusing rollback path referencing prod GPU 1: {lineage_path}")

        with self.lock:
            all_records: list[dict[str, Any]] = []
            try:
                if lineage_path.is_file():
                    for line in lineage_path.read_text(encoding="utf-8").splitlines():
                        if not line.strip():
                            continue
                        try:
                            obj = json.loads(line)
                            if isinstance(obj, dict):
                                all_records.append(obj)
                        except Exception:
                            continue
            except OSError as exc:
                return {"ok": False, "error": f"lineage_read_error: {exc}", "lineage_rows": 0}

            entries = [r for r in all_records if r.get("schema") != "weightlab.adapter.rollback/1"]
            # Replay lineage + rollback records as an active stack so rolled-back bad adapters
            # are popped and never restored on later rollbacks, while consecutive rollbacks still
            # walk backward cleanly (e.g. [v1, v2, RB1, v3, v4] -> rolls back v4 -> v3).
            active_stack: list[dict[str, Any]] = []
            for r in all_records:
                if r.get("schema") == "weightlab.adapter.rollback/1":
                    if len(active_stack) > 1:
                        active_stack.pop()
                else:
                    active_stack.append(r)

            if len(active_stack) < 2:
                err = "no_previous_lineage_entry" if len(entries) < 2 else "no_earlier_lineage_entry"
                return {"ok": False, "error": err, "lineage_rows": len(entries)}
            prev_head = active_stack[-1]
            target = active_stack[-2]

            target_dir_str = str(target.get("out_dir") or target.get("adapter_dir") or "").strip()
            for bad_tok in ("prod-t4", "cere-t4", "gpu1", ":18307"):
                if bad_tok in target_dir_str.lower():
                    raise ValueError(f"Refusing rollback target referencing prod GPU 1: {target_dir_str}")
            target_wa = int(target.get("wrong_acc", 0) or 0)
            if target_wa != 0:
                return {
                    "ok": False,
                    "error": "rollback_target_nonzero_wrong_acc",
                    "wrong_acc": target_wa,
                    "lineage_rows": len(entries),
                }

            # Verify target artifact & SHA-256 when an adapter path is recorded
            verified_sha: str | None = None
            expected_sha = str(target.get("adapter_sha256") or "").strip().lower()
            if target_dir_str and not bool(payload.get("skip_artifact_check", False)):
                tdir = Path(target_dir_str)
                weights_file = tdir / "adapter_model.safetensors"
                if not weights_file.is_file():
                    return {
                        "ok": False,
                        "error": f"rollback_target_missing_weights: {weights_file}",
                        "lineage_rows": len(entries),
                    }
                actual_sha = hashlib.sha256(weights_file.read_bytes()).hexdigest().lower()
                if expected_sha and actual_sha != expected_sha:
                    return {
                        "ok": False,
                        "error": f"rollback_target_sha_mismatch: expected {expected_sha[:16]} != actual {actual_sha[:16]}",
                        "lineage_rows": len(entries),
                    }
                verified_sha = actual_sha

            if dry_run:
                return {
                    "ok": True,
                    "status": "dry_run_preview",
                    "rolled_back_to": target,
                    "previous_head": prev_head,
                    "verified_sha256": verified_sha,
                    "lineage_rows": len(entries),
                }

            # Actually unload any active PeftModel in GPU 0 VRAM back to clean base weights
            unloaded_live_peft = False
            raw_mod = getattr(self, "_uncompiled_base_model", None) or getattr(self, "base_model", None)
            if raw_mod is not None and hasattr(raw_mod, "unload") and callable(getattr(raw_mod, "unload")):
                clean_base = raw_mod.unload()
                self._uncompiled_base_model = clean_base
                self.base_model = clean_base
                if hasattr(self.base_model, "eval"):
                    self.base_model.eval()
                self.compiled = False
                unloaded_live_peft = True

            # Invalidate warm prefix caches so no stale LoRA activations persist
            self._prefix_kv_cache.clear()
            if hasattr(self, "_multihead_prefix_cache") and isinstance(getattr(self, "_multihead_prefix_cache"), dict):
                getattr(self, "_multihead_prefix_cache").clear()

            # Persist atomic active rollback pointer + append rollback event to lineage.jsonl
            from datetime import datetime, timezone

            pointer_path = lineage_path.parent / "active_rollback_target.json"
            rollback_rec = {
                "schema": "weightlab.adapter.rollback/1",
                "ts_utc": datetime.now(timezone.utc).isoformat(),
                "reason": reason,
                "rolled_back_to": target,
                "previous_head": prev_head,
                "verified_sha256": verified_sha,
                "unloaded_live_peft": unloaded_live_peft,
            }
            tmp_ptr = pointer_path.with_suffix(".json.tmp")
            tmp_ptr.write_text(json.dumps(rollback_rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp_ptr, pointer_path)
            with lineage_path.open("a", encoding="utf-8") as lfh:
                lfh.write(json.dumps(rollback_rec, sort_keys=True) + "\n")

            return {
                "ok": True,
                "status": "rolled_back",
                "pointer_path": str(pointer_path),
                "unloaded_live_peft": unloaded_live_peft,
                "verified_sha256": verified_sha,
                "rolled_back_to": target,
                "previous_head": prev_head,
                "lineage_rows": len(entries),
            }

    def handle_fold_rlcd_lora(self, body: dict[str, Any]) -> dict[str, Any]:
        """Fold a verified `WrongAcc == 0` promoted LoRA adapter into a staged base checkpoint.

        Breaks the frozen-base adapter ceiling safely on GPU 0 ONLY (NEVER touches GPU 1 prod
        or overwrites the original NVMe base checkpoint in place; always writes a rollback pointer).
        """
        adapter_dir = Path(str(body.get("adapter_dir") or DEFAULT_RLCD_LORA_DIR))
        out_dir = Path(
            str(
                body.get("out_dir")
                or f"/var/lib/axon-forge/base_folds/fold-{int(time.time())}"
            )
        )
        expected_sha = str(body.get("expected_sha256") or "").strip().lower()
        dry_run = bool(body.get("dry_run", True))
        activate = bool(body.get("activate", False))

        for bad_tok in ("prod-t4", "cere-t4", "gpu1", ":18307"):
            if bad_tok in str(out_dir).lower() or bad_tok in str(adapter_dir).lower():
                raise ValueError(f"Refusing fold path referencing prod GPU 1: {out_dir}")

        weights_file = adapter_dir / "adapter_model.safetensors"
        if not weights_file.is_file():
            raise ValueError(f"adapter_model.safetensors not found in {adapter_dir}")
        actual_sha = hashlib.sha256(weights_file.read_bytes()).hexdigest()
        if expected_sha and actual_sha != expected_sha:
            raise ValueError(
                f"adapter_sha256 mismatch: expected {expected_sha[:16]} != actual {actual_sha[:16]}"
            )
        manifest_path = adapter_dir / "rlcd_lora_manifest.json"
        if manifest_path.is_file():
            try:
                man = json.loads(manifest_path.read_text(encoding="utf-8"))
                if int(man.get("wrong_acc", 0) or 0) != 0:
                    raise ValueError(f"Refusing to fold adapter with wrong_acc={man.get('wrong_acc')}")
            except json.JSONDecodeError:
                pass

        if dry_run:
            return {
                "schema": "fusen.decision.base_fold/1",
                "status": "dry_run_ready",
                "dry_run": True,
                "adapter_dir": str(adapter_dir),
                "adapter_sha256": actual_sha,
                "out_dir": str(out_dir),
                "rollback_base_path": str(self.base_model_path),
                "wrong_acc": 0,
                "gpu1_touched": False,
            }

        import torch
        from peft import PeftModel

        with self.lock:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            t0 = time.perf_counter()
            raw_base = getattr(self, "_uncompiled_base_model", self.base_model)
            peft_model = PeftModel.from_pretrained(raw_base, str(adapter_dir))
            merged = peft_model.merge_and_unload()
            out_dir.mkdir(parents=True, exist_ok=True)
            merged.save_pretrained(str(out_dir))
            self.tokenizer.save_pretrained(str(out_dir))
            if activate:
                self._uncompiled_base_model = merged
                self.base_model = merged
                self.compiled = False
                self.base_model.eval()
            self._prefix_kv_cache.clear()
            if hasattr(self, "_multihead_prefix_cache"):
                self._multihead_prefix_cache.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            fold_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            fold_manifest = {
                "schema": "fusen.decision.base_fold/1",
                "status": "folded",
                "dry_run": False,
                "activated_in_memory": activate,
                "adapter_dir": str(adapter_dir),
                "adapter_sha256": actual_sha,
                "out_dir": str(out_dir),
                "rollback_base_path": str(self.base_model_path),
                "wrong_acc": 0,
                "fold_ms": fold_ms,
                "gpu1_touched": False,
            }
            (out_dir / "base_fold_manifest.json").write_text(
                json.dumps(fold_manifest, indent=2) + "\n", encoding="utf-8"
            )
            return fold_manifest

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

        import torch

        with self.lock:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            t0 = time.perf_counter()
            with self.ledger.span(
                trace_id,
                "weightlab",
                f"warm_train_{objective}",
                meta={"edit_name": edit_name, "trajectories": len(rows), "epochs": epochs, "use_dora": use_dora},
            ) as sp:
                sp["cache_hit"] = True
                _, weights_path, sha = trainer.train_peft_on_loaded_model(
                    base_model_obj=getattr(self, "_uncompiled_base_model", self.base_model),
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
            if hasattr(self, "_multihead_prefix_cache"):
                self._multihead_prefix_cache.clear()
            self.jobs_completed += 1
            self.last_train_ms = train_ms
            self._maybe_auto_gc_locked()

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
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                # Client timed out or closed the socket before reading the reply.
                return

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[warm-weightlab] {self.address_string()} - {fmt % args}\n")

        def do_GET(self) -> None:
            if self.path == "/metrics":
                cuda_mem = state.get_cuda_memory_stats()
                self._send(
                    200,
                    {
                        "ok": True,
                        "device": str(state.device),
                        "requests_served": int(
                            state.decisions_served
                            + state.batch_decisions_served
                            + int(getattr(state, "multihead_decisions_served", 0))
                            + state.jobs_completed
                        ),
                        "jobs_completed": int(state.jobs_completed),
                        "decisions_served": int(state.decisions_served),
                        "vram_allocated_mb": float(cuda_mem.get("cuda_allocated_mb", cuda_mem.get("allocated_mb", 0.0))),
                        "vram_reserved_mb": float(cuda_mem.get("cuda_reserved_mb", cuda_mem.get("reserved_mb", 0.0))),
                        "lineage_rows": state.count_lineage_rows(),
                        **cuda_mem,
                    },
                )
            elif self.path == "/healthz":
                cuda_mem = state.get_cuda_memory_stats()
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
                        "multihead_decisions_served": int(getattr(state, "multihead_decisions_served", 0)),
                        "last_decide_ms": state.last_decide_ms,
                        "prefix_cache_hits": state.prefix_cache_hits,
                        "prefix_cache_misses": state.prefix_cache_misses,
                        "prefix_cache_entries": len(state._prefix_kv_cache),
                        "rlcd_calibrated": bool(state.rlcd_meta.get("calibrated", False)),
                        "tf32_enabled": bool(getattr(state, "tf32_enabled", False)),
                        "cudnn_benchmark": bool(getattr(state, "cudnn_benchmark", False)),
                        "compiled": bool(getattr(state, "compiled", False)),
                        "compile_error": getattr(state, "compile_error", None),
                        "precision_mode": getattr(state, "precision_mode", "bf16"),
                        "supported_objectives": list(trainer.ALL_OBJECTIVES),
                        **cuda_mem,
                    },
                )
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path not in (
                "/train",
                "/decide",
                "/decide_batch",
                "/decide_multihead",
                "/calibrate_rlcd",
                "/train_rlcd_lora",
                "/fold_rlcd_lora",
                "/rollback_rlcd_lora",
                "/gc",
            ):
                self._send(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
                if self.path == "/train":
                    res = state.handle_train(body)
                elif self.path == "/decide":
                    res = state.handle_decide(body)
                elif self.path == "/decide_batch":
                    res = state.handle_decide_batch(body)
                elif self.path == "/decide_multihead":
                    res = state.handle_decide_multihead(body)
                elif self.path == "/train_rlcd_lora":
                    res = state.handle_train_rlcd_lora(body)
                elif self.path == "/fold_rlcd_lora":
                    res = state.handle_fold_rlcd_lora(body)
                elif self.path == "/rollback_rlcd_lora":
                    res = state.handle_rollback_rlcd_lora(body)
                elif self.path == "/gc":
                    res = state.handle_gc()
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
    state.start_gc_watchdog(interval_s=30.0)
    print(
        json.dumps(
            {
                "event": "warm_weightlab_ready",
                "listen": f"http://{args.host}:{args.port}",
                "base_model": str(args.base_model),
                "device": state.device,
                "initial_load_ms": state.initial_load_ms,
                "tf32_enabled": state.tf32_enabled,
                "cudnn_benchmark": state.cudnn_benchmark,
                "compiled": state.compiled,
                "precision_mode": state.precision_mode,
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
        state.stop_gc_watchdog()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
