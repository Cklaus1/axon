#!/usr/bin/env python3
"""GPU 0 Speculative Decoding Parity & KV-Cached Throughput Benchmarker (`axon_spec_decode_bench.py`).

Measures end-to-end lossless greedy speculative decoding using served `axon-small-drafter`
(`/var/lib/axon-forge/smallmodel_served/axon-small-drafter`, vocab=248320) paired with
`Qwen3.5-4B` on GPU 0 ONLY (via `gpu_queue.py`), comparing:
  1. Baseline KV-cached autoregressive decode (`tok/s`)
  2. Speculative `k`-token decoding (`WrongAcc == 0` bit-exact token parity verified on every prompt)
     with exact target forward-pass reduction (`target_forward_reduction_x`) and draft acceptance rate.

STRICT SAFETY: GPU 0 ONLY (`cuda:0` or `cpu`). Unconditionally refuses GPU 1 (`cuda:1`, `cere-t4`, `:18307`).
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import sys
import time
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import axon_train_smallmodel as asm  # noqa: E402
from triton_gdn_fastpath import patch_qwen35_triton_gdn  # noqa: E402

ET = ZoneInfo("America/New_York")
DEFAULT_TEACHER_DIR = Path("/var/cache/axon-weightlab/Qwen3.5-4B@851bf6e8")
DEFAULT_DRAFTER_LINK = Path("/var/lib/axon-forge/smallmodel_served/axon-small-drafter")
DEFAULT_OUT_JSON = Path("/var/lib/axon-forge/telemetry/spec_decode_bench_latest.json")

# 8 strictly unseen multi-language prompts (ZERO overlap with axon_drafter_distill_kd.SEED_CODE_PROMPTS, enforced in _SelfTest)
BENCH_PROMPTS: tuple[tuple[str, str], ...] = (
    ("python", "def reservoir_sample(stream: list[int], k: int, seed: int = 0) -> list[int]:\n"),
    ("python", "def parse_semver_tuple(version: str) -> tuple[int, int, int]:\n"),
    ("rust", "pub fn manhattan_distance(a: &[i64], b: &[i64]) -> i64 {\n"),
    ("rust", "pub fn count_set_bits(xs: &[u64]) -> u32 {\n"),
    ("c", "#include <stdint.h>\n#include <stddef.h>\nint64_t max_subarray_sum(const int64_t *a, size_t n) {\n"),
    ("c", "#include <stdint.h>\nuint32_t rotl32(uint32_t x, unsigned int r) {\n"),
    ("ts", "export function zipArrays<A, B>(xs: A[], ys: B[]): [A, B][] {\n"),
    ("ts", "export function countBy<T>(items: T[], keyFn: (x: T) => string): Record<string, number> {\n"),
)


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def verify_spec_step_exact(
    drafted_ids: list[int],
    teacher_pred_ids: list[int],
    remaining_budget: int,
) -> tuple[list[int], int]:
    """Pure lossless greedy speculative verification step (returns `(emitted_tokens, accepted_count)`)."""
    k = len(drafted_ids)
    if len(teacher_pred_ids) < k + 1:
        raise ValueError("teacher_pred_ids must have length >= len(drafted_ids) + 1")
    accepted = 0
    for j in range(k):
        if teacher_pred_ids[j] == drafted_ids[j]:
            accepted += 1
        else:
            emitted = drafted_ids[:accepted] + [teacher_pred_ids[j]]
            return emitted[:remaining_budget], accepted
    emitted = list(drafted_ids)
    if len(emitted) < remaining_budget:
        emitted.append(teacher_pred_ids[k])
    return emitted[:remaining_budget], accepted


def _teacher_final_norm_layer(teacher: Any) -> Any:
    """Resolve the teacher's FINAL RMSNorm layer (`model.norm`) for the zero-overhead EAGLE hidden hook.

    `output_hidden_states=True` materializes all 32+ intermediate teacher layer tensors on every verify
    step; hooking the final norm instead captures ONLY the last-layer hidden states.
    """
    # `register_forward_hook` fires only for actual `nn.Module` children, so also try the teacher's
    # root final-norm attribute (`teacher.norm`, e.g. LlamaForCausalLM-style models).
    inner = getattr(teacher, "model", None)
    if inner is not None:
        norm = getattr(inner, "norm", None)
    else:
        norm = None
    if norm is None:
        norm = getattr(teacher, "norm", None)
    return norm


@contextlib.contextmanager
def _eagle_final_norm_hook(teacher: Any, _last_h: list[Any]):
    """Zero-overhead final-layer hidden capture: register a 1-line `register_forward_hook` on the teacher's
    final RMSNorm (capturing ONLY its output into `_last_h[0]`) and remove it cleanly in the `finally` block.

    Falls back to `output_hidden_states=True` (the caller must read `out.hidden_states[-1]`) only when the
    teacher exposes no `.model.norm`. Never raises: a missing/odd norm just selects the fallback path.
    """
    import torch

    if not torch.is_tensor(teacher) and _teacher_final_norm_layer(teacher) is not None:
        norm = _teacher_final_norm_layer(teacher)

        def _grab_final_norm(_module: Any, _inputs: Any, output: Any) -> Any:
            _last_h[0] = output.detach()
            return output

        handle = norm.register_forward_hook(_grab_final_norm)
        try:
            yield True
        finally:
            handle.remove()
    else:
        yield False


def _eagle_sync_hidden(
    committed_h: Any,
    d_cached_len: int,
    n_need: int,
    eagle_dim: int,
    dev: Any,
) -> Any:
    """Build `th_sync` `[1, n_need, eagle_dim]` for the static-KV drafter with the EXACT 1-token EAGLE shift.

    For each synced token position `p` in `range(d_cached_len, d_cached_len + n_need)` use
    `committed_h[:, p - 1, :]` when `1 <= p <= committed_h.shape[1]` (zeros only at `p == 0` or when
    `p - 1` is beyond the committed teacher span). For the newly emitted bonus token
    `p = ids.shape[1] - 1`, `p - 1 = ids.shape[1] - 2 < committed_h.shape[1]` is 100% present during
    live speculative decoding: ZERO MISSING BONUS-TOKEN HIDDEN STATES.
    """
    import torch

    th_sync = torch.zeros((1, n_need, eagle_dim), device=dev, dtype=committed_h.dtype)
    c_len = int(committed_h.shape[1])
    for i in range(n_need):
        p = d_cached_len + i
        if 1 <= p <= c_len:
            th_sync[0, i, :] = committed_h[0, p - 1, :]
    return th_sync


def _has_linear_attention_layers(past: Any) -> bool:
    if past is None:
        return False
    return any(hasattr(lyr, "recurrent_states") for lyr in (getattr(past, "layers", None) or ()))


def _clone_state_container(container: Any) -> Any:
    if isinstance(container, dict):
        return {k: (v.clone() if hasattr(v, "clone") else v) for k, v in container.items()}
    if isinstance(container, list):
        return [v.clone() if hasattr(v, "clone") else v for v in container]
    if isinstance(container, tuple):
        return tuple(v.clone() if hasattr(v, "clone") else v for v in container)
    return container.clone() if hasattr(container, "clone") else container


def _restore_state_container(dst: Any, src: Any, *, in_place: bool) -> Any:
    def _can_copy(a: Any, b: Any) -> bool:
        if not (hasattr(a, "copy_") and hasattr(b, "clone")):
            return False
        if hasattr(a, "shape") and hasattr(b, "shape"):
            return tuple(a.shape) == tuple(b.shape)
        return True

    if isinstance(dst, dict) and isinstance(src, dict):
        for k, v in src.items():
            if in_place and k in dst and _can_copy(dst[k], v):
                dst[k].copy_(v)
            else:
                dst[k] = v.clone() if hasattr(v, "clone") else v
        return dst
    if isinstance(dst, list) and isinstance(src, list):
        for idx, v in enumerate(src):
            if in_place and idx < len(dst) and _can_copy(dst[idx], v):
                dst[idx].copy_(v)
            elif idx < len(dst):
                dst[idx] = v.clone() if hasattr(v, "clone") else v
        return dst
    if isinstance(dst, tuple) and isinstance(src, tuple):
        if in_place and len(dst) == len(src) and all(_can_copy(d, s) for d, s in zip(dst, src)):
            for d, s in zip(dst, src):
                d.copy_(s)
            return dst
        return tuple(v.clone() if hasattr(v, "clone") else v for v in src)
    # bools / ints / containers without a tensor payload restore by value.
    if isinstance(src, (bool, int, float, str)) or src is None:
        return src
    if in_place and _can_copy(dst, src):
        dst.copy_(src)
        return dst
    return src.clone() if hasattr(src, "clone") else src


def _snapshot_linear_states(past: Any) -> list[tuple[int, Any, Any, Any]]:
    """Clone tiny GatedDeltaNet recurrent & conv states before a speculative verify step so rejected drafts roll back bit-exact."""
    return _snapshot_linear_states_into(past)


def _snapshot_linear_states_into(past: Any, snap_buf: list[tuple[int, Any, Any, Any]] | None = None) -> list[tuple[int, Any, Any, Any]]:
    """Snapshot tiny GatedDeltaNet recurrent & conv states, reusing pre-allocated snapshot buffers when shapes match.

    When `snap_buf` holds compatible per-layer buffers (same layer count and same per-tensor shapes), every tensor is
    filled in place with `.copy_()` instead of allocating fresh `.clone()` tensors each speculative round.
    Any shape mismatch falls back to per-tensor `.clone()` so restore parity is NEVER compromised.
    Returns the buffer actually used (the passed buffer when reusable, else a freshly built one).
    """
    snap: list[tuple[int, Any, Any, Any]] = []
    for idx, lyr in enumerate(getattr(past, "layers", None) or ()):
        if hasattr(lyr, "recurrent_states") and hasattr(lyr, "conv_states"):
            snap.append((idx, None, None, None))
    reusable = snap_buf is not None and len(snap_buf) == len(snap) and all(
        s[0] == p[0] for s, p in zip(snap, snap_buf)
    )
    layers = getattr(past, "layers", None) or ()

    def _compatible(got: Any, want: Any) -> bool:
        if want is None:
            return got is None
        if isinstance(want, dict):
            return isinstance(got, dict) and set(got.keys()) == set(want.keys()) and all(
                _compatible(got[k], want[k]) for k in want
            )
        if isinstance(want, (list, tuple)):
            return isinstance(got, (list, tuple)) and len(got) == len(want) and all(
                _compatible(g, w) for g, w in zip(got, want)
            )
        if isinstance(want, bool) or isinstance(got, bool):
            return isinstance(got, bool) and isinstance(want, bool) and (got == want)
        return (
            hasattr(want, "shape")
            and hasattr(got, "shape")
            and tuple(got.shape) == tuple(want.shape)
            and hasattr(want, "copy_")
            and hasattr(got, "clone")
        )

    def _fill_in_place(got: Any, want: Any) -> bool:
        if want is None:
            return got is None
        if isinstance(want, dict) and isinstance(got, dict):
            if set(got.keys()) != set(want.keys()):
                return False
            for k in want:
                if not _fill_in_place(got[k], want[k]):
                    return False
            return True
        if isinstance(want, (list, tuple)) and isinstance(got, (list, tuple)):
            if len(got) != len(want):
                return False
            for g, w in zip(got, want):
                if not _fill_in_place(g, w):
                    return False
            return True
        if isinstance(want, bool) or isinstance(got, bool):
            return isinstance(got, bool) and isinstance(want, bool) and (got == want)
        if _compatible(got, want):
            want.copy_(got)
            return True
        return False

    def _clone_state(got: Any) -> Any:
        if isinstance(got, dict):
            return {k: _clone_state(v) for k, v in got.items()}
        if isinstance(got, list):
            return [_clone_state(v) for v in got]
        if isinstance(got, tuple):
            return tuple(_clone_state(v) for v in got)
        return got.clone() if hasattr(got, "clone") else got

    def _snapshot_into(got: Any, buf: Any) -> Any:
        """Return the snapshot of `got`, filling `buf` in place when compatible (buf may be None)."""
        if isinstance(got, dict):
            if isinstance(buf, dict):
                if all(_fill_in_place(got[k], buf.get(k)) for k in got):
                    return buf
                return {k: _snapshot_into(v, None) for k, v in got.items()}
            return {k: _snapshot_into(v, None) for k, v in got.items()}
        if isinstance(got, list):
            if isinstance(buf, list) and len(buf) == len(got):
                if all(_fill_in_place(got[i], buf[i]) for i in range(len(got))):
                    return buf
                return [_snapshot_into(v, None) for v in got]
            return [_snapshot_into(v, None) for v in got]
        if isinstance(got, bool):
            return got
        if buf is not None:
            if _fill_in_place(got, buf):
                return buf
            return _clone_state(got)
        return _clone_state(got)

    if reusable:
        out: list[tuple[int, Any, Any, Any]] = []
        for (idx, _r, _c, _p), (p_idx, p_recs, p_convs, p_prevs) in zip(snap, snap_buf):
            lyr = layers[idx]
            recs = _snapshot_into(lyr.recurrent_states, p_recs)
            convs = _snapshot_into(lyr.conv_states, p_convs)
            prevs = _snapshot_into(getattr(lyr, "has_previous_state", None), p_prevs)
            out.append((idx, recs, convs, prevs))
        return out
    out = []
    for (idx, _r, _c, _p) in snap:
        lyr = layers[idx]
        recs = _snapshot_into(lyr.recurrent_states, None)
        convs = _snapshot_into(lyr.conv_states, None)
        prevs = _snapshot_into(getattr(lyr, "has_previous_state", None), None)
        out.append((idx, recs, convs, prevs))
    return out


def _restore_linear_states(past: Any, snap: list[tuple[int, Any, Any, Any]]) -> None:
    layers = getattr(past, "layers", None) or ()
    for idx, recs, convs, prevs in snap:
        lyr = layers[idx]
        # conv_states are mutated in place by every decoder forward (conv state append), so they restore in place too.
        lyr.recurrent_states = _restore_state_container(lyr.recurrent_states, recs, in_place=True)
        lyr.conv_states = _restore_state_container(lyr.conv_states, convs, in_place=True)
        if prevs is not None and hasattr(lyr, "has_previous_state"):
            lyr.has_previous_state = prevs


def _crop_attention_only(past: Any, tokens_to_remove: int) -> None:
    """Crop attention KV layers by `-tokens_to_remove` (leaving restored linear states untouched)."""
    if tokens_to_remove <= 0:
        return
    for lyr in getattr(past, "layers", None) or ():
        if hasattr(lyr, "recurrent_states"):
            continue
        if hasattr(lyr, "crop"):
            lyr.crop(-tokens_to_remove)


def _crop_native_recurrent_cache(past: Any, tokens_to_remove: int) -> bool:
    """Call past.crop(-tokens_to_remove) when tokens_to_remove > 0, or past.crop(0) to trim/clear linear history."""
    if not hasattr(past, "crop"):
        return False
    try:
        arg = -int(tokens_to_remove) if int(tokens_to_remove) > 0 else 0
        past.crop(arg)
        return True
    except Exception:
        return False


def _crop_cache_if_supported(past: Any, cand_len: int, keep_len: int) -> Any:
    """Safely truncate pure-attention HF DynamicCache from `cand_len` back to `keep_len` (never corrupts linear recurrent states)."""
    if past is None:
        return None
    tokens_to_remove = int(cand_len) - int(keep_len)
    if tokens_to_remove < 0:
        return None
    if _has_linear_attention_layers(past):
        # Hybrid GatedDeltaNet caches cannot crop recurrent_states via HF `.crop()`; only valid when 0 tokens removed!
        if tokens_to_remove == 0:
            if hasattr(past, "crop"):
                try:
                    past.crop(0)
                except Exception:
                    pass
            return past
        return None
    is_v5_cache = hasattr(past, "activate_past_recording")
    if tokens_to_remove == 0 and not is_v5_cache:
        # Never call `crop(0)` on Transformers 4.x caches (it truncates to length 0!)
        return past
    if hasattr(past, "crop"):
        try:
            # Transformers 5.x `Cache.crop` expects a non-positive int (`-tokens_to_remove` or `0`)
            past.crop(-tokens_to_remove if tokens_to_remove > 0 else 0)
            return past
        except Exception:
            if not is_v5_cache:
                try:
                    # Legacy Transformers 4.x fallback (`crop(max_length)`)
                    past.crop(int(keep_len))
                    return past
                except Exception:
                    return None
            return None
    return None

def _draft_top1_prob(logits_1d: Any) -> float:
    """Compute softmax top-1 probability from a 1D logits tensor (EAGLE-2 confidence gate)."""
    import torch
    x = logits_1d.float()
    return float(torch.exp(x.max() - torch.logsumexp(x, dim=-1)).item())


def _capture_static_drafter_graph(
    drafter: Any,
    d_kv: Any,
    dev: Any,
    *,
    compile_step: bool = True,
) -> dict[str, Any] | None:
    """Capture `drafter.forward_step_static_pos` into a `torch.cuda.CUDAGraph` for ultra-low-latency
    1-token autoregressive drafting. Returns `None` on non-CUDA devices, a drafter without
    `forward_step_static_pos`, a missing/empty KV cache, or ANY capture failure (safe fallback to
    the eager/compiled `kv_fast_fn` path).
    """
    import torch

    if dev.type != "cuda":
        return None
    if not hasattr(drafter, "forward_step_static_pos"):
        return None
    if d_kv is None:
        return None
    if getattr(getattr(drafter, "cfg", None), "use_engram", False):
        return None
    try:
        k_bufs = [kb for kb, _, _ in d_kv]
        v_bufs = [vb for _, vb, _ in d_kv]
        cap = int(k_bufs[0].shape[2])
        cg_tok = torch.zeros((1, 1), dtype=torch.long, device=dev)
        cg_pos = torch.zeros((1,), dtype=torch.long, device=dev)
        cg_arange = torch.arange(cap, dtype=torch.long, device=dev)

        # Optionally compile the static-step function before warmup / capture.
        step_fn: Any = drafter.forward_step_static_pos
        if compile_step and hasattr(torch, 'compile'):
            try:
                step_fn = torch.compile(drafter.forward_step_static_pos, mode='default')
            except Exception:
                step_fn = drafter.forward_step_static_pos

        # 3 warmup calls on the default stream (settles allocator / compile paths).
        # no_grad: capture must NEVER build an autograd graph (captured buffers would be
        # retained via grad_fn, inflating memory and breaking replay semantics).
        with torch.no_grad():
            for _ in range(3):
                _ = step_fn(cg_tok, cg_pos, k_bufs, v_bufs, cg_arange)
            torch.cuda.synchronize(dev)

            # Warmup on a side stream (capture-legal: allocator/streams settled before capture starts).
            s = torch.cuda.Stream(device=dev)
            s.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s):
                for _ in range(2):
                    _wl = step_fn(cg_tok, cg_pos, k_bufs, v_bufs, cg_arange)
            torch.cuda.synchronize(dev)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                cg_logits = step_fn(cg_tok, cg_pos, k_bufs, v_bufs, cg_arange)
                cg_next = cg_logits[:, -1, :].argmax(dim=-1, keepdim=True)

            # Zero k/v buffers so warmup/capture writes don't pollute real prompt KV state.
            for kb in k_bufs:
                kb.zero_()
            for vb in v_bufs:
                vb.zero_()
    except Exception:
        return None
    return {
        "graph": g,
        "tok": cg_tok,
        "pos": cg_pos,
        # Lifetime anchors: the captured CUDAGraph holds RAW device pointers to these
        # buffers. Keeping them in the returned dict means Python NEVER garbage-collects
        # them while replay() runs; if the caching allocator freed cg_arange after return,
        # its memory could be reallocated/overwritten and corrupt attn_mask during
        # graph.replay(). Same for step_fn (compiled closure + any captured tensors).
        "arange": cg_arange,
        "step_fn": step_fn,
        "logits": cg_logits,
        "next_tok": cg_next,
        "cap": cap,
    }


def _should_continue_draft(
    n_drafted: int,
    p_top1: float,
    cur_k: int,
    cur_k_max: int,
    stop_prob: float,
    extend_prob: float,
) -> bool:
    """EAGLE-2 confidence-gated dynamic draft depth decision.

    Returns False (stop) when hard-capped at cur_k_max, when n_drafted < cur_k and
    confidence is below stop_prob, or when n_drafted >= cur_k and confidence is below
    extend_prob. Returns True (continue) otherwise.
    """
    if n_drafted >= cur_k_max:
        return False
    if n_drafted < cur_k:
        return p_top1 >= stop_prob
    return p_top1 >= extend_prob


def run_spec_decode_benchmark(
    *,
    teacher_dir: Path = DEFAULT_TEACHER_DIR,
    drafter_link: Path = DEFAULT_DRAFTER_LINK,
    device: str = "cuda:0",
    k: int = 4,
    max_new_tokens: int = 32,
    use_kv_verify: bool = True,
    compile_drafter: bool = False,
    replay_threshold: int = 6,
    eagle_hidden_dim: int = 0,
    out_json: Path = DEFAULT_OUT_JSON,
    adaptive_k: bool = False,
    k_max: int = 10,
    stop_prob: float = 0.45,
    extend_prob: float = 0.78,
    native_recurrent_crop: bool = False,
    cuda_graph_drafter: bool = False,
    triton_gdn: bool = False,
) -> dict[str, Any]:
    """Run live lossless greedy speculative decoding benchmark on GPU 0 and write receipt JSON."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    asm.assert_gpu0_only(device)
    dev = torch.device(device)
    drafter_dir = drafter_link.resolve()
    tok = AutoTokenizer.from_pretrained(str(teacher_dir), trust_remote_code=True)
    teacher = AutoModelForCausalLM.from_pretrained(
        str(teacher_dir),
        dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
        trust_remote_code=True,
    ).to(dev).eval()
    drafter, dcfg = asm.load_smallmodel_checkpoint(drafter_dir, device=device)
    # Hidden-State-Conditioned (EAGLE/DFlash) drafter: detect directly from the loaded checkpoint
    # (NEVER rebuild/wipe loaded weights!). Optional `eagle_hidden_dim` override preserves loaded weights.
    if eagle_hidden_dim > 0 and int(getattr(dcfg, "eagle_hidden_dim", 0)) != int(eagle_hidden_dim):
        old_sd = {k: v.detach().cpu() for k, v in drafter.state_dict().items() if k != "eagle_proj.weight"}
        dcfg = dataclasses.replace(dcfg, eagle_hidden_dim=int(eagle_hidden_dim))
        drafter = asm.build_axon_smallmodel(dcfg)
        drafter.load_state_dict(old_sd, strict=False)
        if getattr(drafter, "eagle_proj", None) is not None:
            torch.nn.init.zeros_(drafter.eagle_proj.weight)
        drafter = drafter.to(dev).eval()
    eagle_dim = int(getattr(dcfg, "eagle_hidden_dim", 0))
    eagle_active = bool(eagle_dim > 0 and getattr(drafter, "eagle_proj", None) is not None)
    tok_vocab = int(len(tok))
    if int(dcfg.vocab_size) < tok_vocab:
        raise ValueError(
            f"Drafter vocab_size ({dcfg.vocab_size}) < teacher tokenizer vocab ({tok_vocab}); "
            f"pass a matching-vocab drafter checkpoint instead of {drafter_dir}"
        )
    if dev.type == "cuda":
        drafter = drafter.to(dtype=torch.bfloat16)
    drafter.eval()
    has_last_logits = hasattr(drafter, "forward_last_logits")
    draft_step_fn = drafter.forward_last_logits if has_last_logits else (lambda s: drafter(s, return_logits=True)[0][:, -1:, :])
    compiled_ok = False
    total_drafted = 0
    rounds_done = 0
    if compile_drafter and dev.type == "cuda" and hasattr(torch, "compile"):
        try:
            draft_step_fn = torch.compile(draft_step_fn, mode="default", dynamic=True)
            compiled_ok = True
        except Exception:
            compiled_ok = False

    # Compile the static-KV drafter fast path too (`reduce-overhead` w/ CUDA-graph-friendly fallback).
    # Safe try/except: any compile failure simply keeps the eager `forward_last_logits_kv` path.
    kv_fast_fn = getattr(drafter, "forward_last_logits_kv", None)
    kv_compiled_ok = False
    if compile_drafter and dev.type == "cuda" and hasattr(torch, "compile") and kv_fast_fn is not None:
        try:
            kv_fast_fn = torch.compile(kv_fast_fn, mode="default", dynamic=True, fullgraph=False)
            kv_compiled_ok = True
        except Exception:
            kv_compiled_ok = False

    # Per-prompt CUDA-graph drafter state (captured once per prompt inside `_spec_decode`; None = fallback).
    cg_state: dict[str, Any] = {"active": False}

    # Shared static-KV drafter + CUDA graph captured ONCE before the prompt loop
    # (capture overhead paid once, not per prompt). None = fallback to per-prompt allocation.
    shared_d_kv: Any = None
    shared_cg: dict[str, Any] | None = None
    if cuda_graph_drafter and dev.type == 'cuda' and hasattr(drafter, 'alloc_static_kv_cache') and not bool(getattr(dcfg, 'use_gated_deltanet', False)):
        shared_cap = min(dcfg.max_seq_len, 256)
        shared_d_kv = drafter.alloc_static_kv_cache(
            batch_size=1, max_len=shared_cap, device=dev,
            dtype=torch.bfloat16 if dev.type == 'cuda' else torch.float32,
        )
        shared_cg = _capture_static_drafter_graph(drafter, shared_d_kv, dev, compile_step=True)

    @torch.no_grad()
    def _greedy_baseline(input_ids: Any, n_new: int) -> tuple[Any, float]:
        ids = input_ids.clone()
        past = None
        t0 = time.perf_counter()
        for _ in range(n_new):
            inp = ids if past is None else ids[:, -1:]
            out = teacher(input_ids=inp, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        return ids, time.perf_counter() - t0

    @torch.no_grad()
    def _spec_decode(input_ids: Any, n_new: int) -> tuple[Any, float, int, int, int, float, bool]:
        ids = input_ids.clone()
        target_len = ids.shape[1] + n_new
        target_calls = 0
        acc_total = 0
        draft_total = 0
        draft_wall_s = 0.0
        kv_used = False
        past = None
        cached_len = 0
        lin_snap_buf: list[tuple[int, Any, Any, Any]] | None = None
        # Hidden-State-Conditioned (EAGLE/DFlash): committed teacher hidden states `[1, L_h, eagle_dim]`
        # aligned 1-to-1 with `ids[:, :L_h]`. Trailing bonus tokens not yet seen by the teacher are zero-padded.
        committed_h: Any = None
        h_ver: Any = None  # final-layer hidden states from the last teacher forward (norm-hook or fallback)
        nonlocal total_drafted, rounds_done
        _nr_crop_done = False  # set True in the verify branch when native-recurrent-crop path is active
        max_round_k = max(k, k_max) if adaptive_k else k
        # Reuse shared static-KV buffer + CUDA graph when available (zeroed + cursor reset per prompt);
        # fall back to per-prompt allocation when the shared cap is too small or conditions unmet.
        _use_shared = (
            shared_cg is not None
            and shared_d_kv is not None
            and (target_len + max_round_k + 4) <= shared_cg['cap']
        )
        if _use_shared:
            for kb, vb, _ in shared_d_kv:
                kb.zero_()
                vb.zero_()
            d_kv = [(kb, vb, 0) for kb, vb, _ in shared_d_kv]
        else:
            d_kv = (
                drafter.alloc_static_kv_cache(
                    batch_size=1,
                    max_len=min(dcfg.max_seq_len, target_len + max_round_k + 4),
                    device=dev,
                    dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
                )
                if (hasattr(drafter, "alloc_static_kv_cache") and not bool(getattr(dcfg, "use_gated_deltanet", False)))
                else None
            )
        d_cached_len = 0
        can_d_kv = d_kv is not None
        cg: dict[str, Any] | None = shared_cg if _use_shared else None
        if cg is None and cuda_graph_drafter and can_d_kv and d_kv is not None:
            cg = _capture_static_drafter_graph(drafter, d_kv, dev)
        t0 = time.perf_counter()
        draft_events: list[tuple[Any, Any]] = []
        if use_kv_verify and ids.shape[1] < target_len and (native_recurrent_crop or eagle_active):
            # One full-prompt prefill on Round 0: captures committed_h with identical prefill to _greedy_baseline.
            _last_h_nr: list[Any] = [None]
            with _eagle_final_norm_hook(teacher, _last_h_nr) as _hooked_nr:
                pref_out_nr = teacher(
                    input_ids=ids,
                    use_cache=True,
                    output_hidden_states=bool(eagle_active) and not _hooked_nr,
                )
            target_calls += 1
            past = pref_out_nr.past_key_values
            cached_len = ids.shape[1]
            h_nr = _last_h_nr[0] if (_hooked_nr and _last_h_nr[0] is not None) else (
                pref_out_nr.hidden_states[-1] if getattr(pref_out_nr, "hidden_states", None) else None
            )
            if eagle_active and h_nr is not None:
                if int(h_nr.shape[-1]) == eagle_dim:
                    committed_h = h_nr.detach()
            # Rename to `tok0`: `t0` is the float start timestamp used by the final elapsed-time calculation.
            tok0 = pref_out_nr.logits[:, -1:, :].argmax(dim=-1)
            ids = torch.cat([ids, tok0], dim=1)
        while ids.shape[1] < target_len:
            rem = target_len - ids.shape[1]
            cur_k = min(k, rem)
            cur_k_max = min(max_round_k, rem) if adaptive_k else cur_k
            rounds_done += 1
            drafted_t: list[Any] = []
            drafted_ids: list[int] = []
            if dev.type == "cuda":
                # Event pair per draft round: timing without any mid-loop synchronize() stall.
                _ev_start = torch.cuda.Event(enable_timing=True)
                _ev_end = torch.cuda.Event(enable_timing=True)
                _ev_start.record()
                draft_events.append((_ev_start, _ev_end))
            else:
                td0 = time.perf_counter()
            if can_d_kv and d_kv is not None and (ids.shape[1] + cur_k) <= d_kv[0][0].shape[2]:
                # Zero-allocation O(1) static KV-cached drafter: rewind cursor to committed `d_cached_len`,
                # sync newly committed tokens, then step 1 token per draft!
                d_kv = [(kb, vb, d_cached_len) for kb, vb, _ in d_kv]
                sync_inp = ids[:, d_cached_len:]
                if sync_inp.shape[1] > 0:
                    th_sync = None
                    if eagle_active and committed_h is not None and int(committed_h.shape[-1]) == eagle_dim:
                        # EXACT 1-token EAGLE shift: token position `p` is conditioned on
                        # `committed_h[:, p - 1, :]` (zeros only at `p == 0`), so the bonus token
                        # `p = ids.shape[1] - 1` pairs with the fully-committed hidden at `p - 1`.
                        th_sync = _eagle_sync_hidden(
                            committed_h, d_cached_len, int(sync_inp.shape[1]), eagle_dim, dev
                        )
                    d_logits, d_kv = drafter.forward_last_logits_kv(
                        sync_inp, past_kv=d_kv, teacher_hidden=th_sync
                    )
                    d_cached_len = ids.shape[1]
                else:
                    d_kv = [(kb, vb, ids.shape[1] - 1) for kb, vb, _ in d_kv]
                    d_logits, d_kv = drafter.forward_last_logits_kv(ids[:, -1:], past_kv=d_kv)
                    d_cached_len = ids.shape[1]
                dt = d_logits[:, -1, :].argmax(dim=-1, keepdim=True)
                drafted_t.append(dt)
                draft_kv = d_kv
                cur_pos = ids.shape[1]
                # CUDA-graph 1-token autoregressive drafting: only for subsequent draft steps while
                # every slot stays inside the captured KV buffer capacity; otherwise the exact
                # existing kv_fast_fn loop runs untouched. Each loop replays the graph once per
                # draft token, with the identical `cur_k` / adaptive-gate structure as the eager
                # loops below (never an extra unconditional token).
                if cg is not None and (cur_pos + cur_k_max) <= cg["cap"]:
                    cg_state["active"] = True
                    if not adaptive_k:
                        for _ in range(cur_k - 1):
                            cg["tok"].copy_(dt)
                            cg["pos"].fill_(cur_pos)
                            cg["graph"].replay()
                            cur_pos += 1
                            dt = cg["next_tok"].clone()
                            drafted_t.append(dt)
                    else:
                        # Mirror the eager adaptive path: the first gate decision reads the
                        # first-drafted token's logits (`d_logits`); subsequent decisions read
                        # the last replay's captured logits.
                        last_logits = d_logits
                        for _ in range(cur_k_max - 1):
                            if len(drafted_t) >= cur_k_max:
                                break
                            p_top1 = _draft_top1_prob(last_logits[0, -1, :])
                            if not _should_continue_draft(len(drafted_t), p_top1, cur_k, cur_k_max, stop_prob, extend_prob):
                                break
                            cg["tok"].copy_(dt)
                            cg["pos"].fill_(cur_pos)
                            cg["graph"].replay()
                            cur_pos += 1
                            dt = cg["next_tok"].clone()
                            drafted_t.append(dt)
                            last_logits = cg["logits"]
                elif not adaptive_k:
                    for _ in range(cur_k - 1):
                        d_logits, draft_kv = kv_fast_fn(dt, past_kv=draft_kv)
                        dt = d_logits[:, -1, :].argmax(dim=-1, keepdim=True)
                        drafted_t.append(dt)
                else:
                    for _ in range(cur_k_max - 1):
                        if len(drafted_t) >= cur_k_max:
                            break
                        p_top1 = _draft_top1_prob(d_logits[0, -1, :])
                        if not _should_continue_draft(len(drafted_t), p_top1, cur_k, cur_k_max, stop_prob, extend_prob):
                            break
                        d_logits, draft_kv = kv_fast_fn(dt, past_kv=draft_kv)
                        dt = d_logits[:, -1, :].argmax(dim=-1, keepdim=True)
                        drafted_t.append(dt)
                # `d_cached_len` stays at committed length; next round overwrites rejected slots in-place!
            else:
                d_kv = None
                d_cached_len = 0
                d_seq = ids[:, -min(ids.shape[1], max(1, dcfg.max_seq_len - cur_k_max)) :]
                if not adaptive_k:
                    for _ in range(cur_k):
                        d_logits = draft_step_fn(d_seq)
                        dt = d_logits[:, -1, :].argmax(dim=-1, keepdim=True)
                        drafted_t.append(dt)
                        d_seq = torch.cat([d_seq, dt], dim=1)
                        if d_seq.shape[1] > dcfg.max_seq_len:
                            d_seq = d_seq[:, -dcfg.max_seq_len :]
                else:
                    for _ in range(cur_k_max):
                        d_logits = draft_step_fn(d_seq)
                        dt = d_logits[:, -1, :].argmax(dim=-1, keepdim=True)
                        drafted_t.append(dt)
                        d_seq = torch.cat([d_seq, dt], dim=1)
                        if d_seq.shape[1] > dcfg.max_seq_len:
                            d_seq = d_seq[:, -dcfg.max_seq_len :]
                        if len(drafted_t) >= cur_k_max:
                            break
                        p_top1 = _draft_top1_prob(d_logits[0, -1, :])
                        if not _should_continue_draft(len(drafted_t), p_top1, cur_k, cur_k_max, stop_prob, extend_prob):
                            break
            # NO per-token `.item()` syncs and NO mid-loop torch.cuda.synchronize(): drafted tokens stay
            # on the GPU; `drafted_ids` is materialized ONCE per round AFTER teacher verify below.
            if dev.type == "cuda":
                draft_events[-1][1].record()
            if dev.type == "cuda":
                cand = torch.cat([ids] + drafted_t, dim=1)
            else:
                draft_wall_s += time.perf_counter() - td0
                cand = torch.cat([ids] + drafted_t, dim=1)
            linear_snap = None
            used_incremental = False
            _nr_crop_done = False
            if use_kv_verify and past is not None and cached_len > 0 and cached_len <= ids.shape[1] - 1:
                verify_inp = cand[:, cached_len:]
                if native_recurrent_crop and hasattr(past, "activate_past_recording"):
                    # Native recurrent-state recording path: activate recording, skip manual snapshot,
                    # crop via past.crop() after verify (zero replay teacher calls).
                    past.activate_past_recording(recurrent_states_to_keep=int(verify_inp.shape[1]))
                    _nr_crop_done = True
                else:
                    # Snapshot tiny GatedDeltaNet recurrent/conv states before verify so rejected drafts roll back bit-exact
                    if _has_linear_attention_layers(past):
                        # Reuse the pre-allocated snapshot buffer (in-place .copy_(), zero fresh .clone() allocations).
                        linear_snap = _snapshot_linear_states_into(past, lin_snap_buf)
                        lin_snap_buf = linear_snap
                # Zero-overhead EAGLE hidden capture: hook the teacher's FINAL RMSNorm instead of
                # `output_hidden_states=True` (which materializes all 32+ intermediate layer tensors
                # on every verify step). The hook is removed cleanly in the `finally` block; the
                # `output_hidden_states=True` fallback only fires when no `.model.norm` exists.
                _last_h: list[Any] = [None]
                with _eagle_final_norm_hook(teacher, _last_h) as _hooked:
                    out = teacher(
                        input_ids=verify_inp,
                        past_key_values=past,
                        use_cache=True,
                        output_hidden_states=bool(eagle_active) and not _hooked,
                    )
                    if eagle_active and _hooked and _last_h[0] is not None:
                        h_ver = _last_h[0]
                    elif eagle_active and getattr(out, "hidden_states", None):
                        h_ver = out.hidden_states[-1]
                    else:
                        h_ver = None
                past = out.past_key_values
                # Compute acceptance from the PRE-verify `cached_len`/`pred_off` slice FIRST.
                pred_off = ids.shape[1] - 1 - cached_len
                n_drafted = len(drafted_t)
                total_drafted += n_drafted
                t_preds = out.logits[:, pred_off : pred_off + n_drafted + 1, :].argmax(dim=-1)[0].tolist()
                kv_used = True
                used_incremental = True
            else:
                # Prefill prompt[:-1] cleanly first so `past` holds exact prefix state before speculative verify
                if use_kv_verify and ids.shape[1] > 1:
                    _last_h_p: list[Any] = [None]
                    with _eagle_final_norm_hook(teacher, _last_h_p) as _hooked_p:
                        pref_out = teacher(
                            input_ids=ids[:, :-1],
                            use_cache=True,
                            output_hidden_states=bool(eagle_active) and not _hooked_p,
                        )
                    target_calls += 1
                    past = pref_out.past_key_values
                    cached_len = ids.shape[1] - 1
                    h_pref = _last_h_p[0] if (_hooked_p and _last_h_p[0] is not None) else (
                        pref_out.hidden_states[-1] if getattr(pref_out, "hidden_states", None) else None
                    )
                    if eagle_active and h_pref is not None:
                        if int(h_pref.shape[-1]) == eagle_dim:
                            committed_h = h_pref.detach()
                    if _has_linear_attention_layers(past):
                        linear_snap = _snapshot_linear_states_into(past, lin_snap_buf)
                        lin_snap_buf = linear_snap
                    verify_inp = cand[:, cached_len:]
                    _last_h: list[Any] = [None]
                    with _eagle_final_norm_hook(teacher, _last_h) as _hooked:
                        out = teacher(
                            input_ids=verify_inp,
                            past_key_values=past,
                            use_cache=True,
                            output_hidden_states=bool(eagle_active) and not _hooked,
                        )
                        if eagle_active and _hooked and _last_h[0] is not None:
                            h_ver = _last_h[0]
                        elif eagle_active and getattr(out, "hidden_states", None):
                            h_ver = out.hidden_states[-1]
                        else:
                            h_ver = None
                    past = out.past_key_values
                    pred_off = 0
                    n_drafted = len(drafted_t)
                    total_drafted += n_drafted
                    t_preds = out.logits[:, : n_drafted + 1, :].argmax(dim=-1)[0].tolist()
                    kv_used = True
                    used_incremental = True
                else:
                    _last_h: list[Any] = [None]
                    with _eagle_final_norm_hook(teacher, _last_h) as _hooked:
                        out = teacher(
                            input_ids=cand,
                            use_cache=False,
                            output_hidden_states=bool(eagle_active) and not _hooked,
                        )
                        if eagle_active and _hooked and _last_h[0] is not None:
                            h_ver = _last_h[0]
                        elif eagle_active and getattr(out, "hidden_states", None):
                            h_ver = out.hidden_states[-1]
                        else:
                            h_ver = None
                    past = None
                    pred_off = ids.shape[1] - 1
                    n_drafted = len(drafted_t)
                    total_drafted += n_drafted
                    t_preds = out.logits[:, pred_off : pred_off + n_drafted + 1, :].argmax(dim=-1)[0].tolist()
            target_calls += 1

            # Single GPU->CPU sync of the draft round, AFTER teacher verify (never inside the draft loop).
            drafted_ids = [int(x) for x in torch.cat(drafted_t, dim=1)[0].tolist()]

            emitted, accepted = verify_spec_step_exact(drafted_ids, t_preds, rem)
            acc_total += accepted
            draft_total += n_drafted
            # Update committed teacher hidden states AFTER `accepted` is known (exact 1-to-1 alignment with `ids`).
            if eagle_active and h_ver is not None:
                if int(h_ver.shape[-1]) == eagle_dim:
                    n_ver_valid = min(int(h_ver.shape[1]), pred_off + accepted + 1)
                    if used_incremental and committed_h is not None and int(committed_h.shape[1]) >= cached_len:
                        committed_h = torch.cat([committed_h[:, :cached_len, :], h_ver[:, :n_ver_valid, :]], dim=1)
                    elif not used_incremental:
                        committed_h = h_ver[:, :n_ver_valid, :]
            new_t = torch.tensor([emitted], dtype=torch.long, device=dev)
            new_len = ids.shape[1] + len(emitted)
            ids = torch.cat([ids, new_t], dim=1)
            if use_kv_verify and past is not None and ids.shape[1] < target_len:
                keep = new_len - 1
                if _nr_crop_done:
                    # Native-recurrent-crop path: retain `keep = new_len - 1` tokens by removing
                    # `cand.shape[1] - keep` rejected draft tokens (0 removes trims linear history).
                    if _crop_native_recurrent_cache(past, int(cand.shape[1]) - keep):
                        cached_len = keep
                    else:
                        past = None
                        cached_len = 0
                elif used_incremental and linear_snap is not None:
                    if keep == cand.shape[1]:
                        # All drafted tokens accepted: recurrent + KV cache already exact at `keep`!
                        cached_len = keep
                    else:
                        # Roll back recurrent/conv + attention KV to `cached_len`.
                        # Zero-extra-replay fusion: defer advancing `cached_len` into the NEXT verify call
                        # while backlog < 4 tokens — avoids redundant teacher calls while preserving exact bf16 parity!
                        _restore_linear_states(past, linear_snap)
                        _crop_attention_only(past, cand.shape[1] - cached_len)
                        if (keep - cached_len) >= replay_threshold:
                            replay_inp = ids[:, cached_len:keep]
                            r_out = teacher(input_ids=replay_inp, past_key_values=past, use_cache=True)
                            target_calls += 1
                            past = r_out.past_key_values
                            cached_len = keep
                else:
                    past = _crop_cache_if_supported(past, cand.shape[1], keep)
                    cached_len = keep if past is not None else 0
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            # Sum event pairs AFTER the single end-of-prompt synchronize: zero mid-loop pipeline stalls,
            # still an accurate GPU-side draft wall time.
            draft_wall_s = sum(float(s.elapsed_time(e)) for s, e in draft_events) / 1000.0
        return ids[:, :target_len], time.perf_counter() - t0, target_calls, acc_total, draft_total, draft_wall_s, kv_used

    rows: list[dict[str, Any]] = []
    exact_matches = 0
    tot_base_s = 0.0
    tot_spec_s = 0.0
    tot_draft_s = 0.0
    tot_new = 0
    tot_tcalls = 0
    tot_acc = 0
    tot_draft = 0
    any_kv = False

    with patch_qwen35_triton_gdn(enabled=triton_gdn) as triton_gdn_active:
        # Warmup
        w = tok.encode(BENCH_PROMPTS[0][1], return_tensors="pt").to(dev)
        _ = _greedy_baseline(w, 4)
        _ = _spec_decode(w, 4)

        for lang, prompt in BENCH_PROMPTS:
            inp = tok.encode(prompt, return_tensors="pt").to(dev)
            b_ids, b_s = _greedy_baseline(inp, max_new_tokens)
            s_ids, s_s, tc, acc, dr, d_s, kv_ok = _spec_decode(inp, max_new_tokens)
            exact = bool(torch.equal(b_ids, s_ids))
            exact_matches += int(exact)
            tot_base_s += b_s
            tot_spec_s += s_s
            tot_draft_s += d_s
            tot_new += max_new_tokens
            tot_tcalls += tc
            tot_acc += acc
            tot_draft += dr
            any_kv = any_kv or kv_ok
            rows.append(
                {
                    "lang": lang,
                    "prompt": prompt[:48],
                    "exact_parity": exact,
                    "base_tok_s": round(max_new_tokens / b_s, 2),
                    "spec_tok_s": round(max_new_tokens / s_s, 2),
                    "wall_speedup_x": round(b_s / s_s, 3),
                    "target_calls": tc,
                    "eff_tok_per_target_call": round(max_new_tokens / max(tc, 1), 3),
                    "draft_accept_rate": round(acc / max(dr, 1), 4),
                }
            )

    peak_vram = round(torch.cuda.max_memory_allocated(dev) / (1024**2), 1) if dev.type == "cuda" else 0.0
    report = {
        "schema": "axon.spec_decode_bench/2",
        "ts_et": _now_et(),
        "teacher": str(teacher_dir),
        "drafter": str(drafter_dir),
        "drafter_params": sum(p.numel() for p in drafter.parameters()),
        "device": device,
        "k": k,
        "max_new_tokens": max_new_tokens,
        "kv_verify_active": any_kv,
        "drafter_last_logits_fastpath": has_last_logits,
        "drafter_compiled": compiled_ok,
        "drafter_kv_fastpath_compiled": kv_compiled_ok,
        "eagle_hidden_active": eagle_active,
        "replay_threshold": int(replay_threshold),
        "exact_parity_count": exact_matches,
        "total_prompts": len(BENCH_PROMPTS),
        "wrong_acc": len(BENCH_PROMPTS) - exact_matches,
        "baseline_kv_tok_s": round(tot_new / tot_base_s, 2),
        "spec_tok_s": round(tot_new / tot_spec_s, 2),
        "wall_speedup_x": round(tot_base_s / tot_spec_s, 3),
        "mean_eff_tok_per_target_step": round(tot_new / max(tot_tcalls, 1), 3),
        "target_forward_reduction_x": round(tot_new / max(tot_tcalls, 1), 3),
        "draft_acceptance_rate": round(tot_acc / max(tot_draft, 1), 4),
        "draft_ms_per_tok": round((tot_draft_s * 1000.0) / max(tot_draft, 1), 3),
        "peak_vram_mib": peak_vram,
        "adaptive_k": adaptive_k,
        "k_max": int(k_max),
        "stop_prob": float(stop_prob),
        "extend_prob": float(extend_prob),
        "mean_drafted_per_round": round(total_drafted / max(rounds_done, 1), 3),
        "native_recurrent_crop": bool(native_recurrent_crop),
        "cuda_graph_drafter": bool(cuda_graph_drafter),
        "cuda_graph_active": bool(cg_state["active"]),
        "triton_gdn_active": bool(triton_gdn_active),
        "rows": rows,
    }
    if report["wrong_acc"] == 0:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


class _SelfTest(unittest.TestCase):
    def test_verify_spec_step_exact_and_gpu1_refusal(self) -> None:
        # All 4 accepted -> emit 4 + 1 bonus token
        emitted, acc = verify_spec_step_exact([10, 20, 30, 40], [10, 20, 30, 40, 50], remaining_budget=10)
        self.assertEqual(emitted, [10, 20, 30, 40, 50])
        self.assertEqual(acc, 4)
        # Mismatch at index 2 -> emit 2 accepted + teacher correction at index 2
        emitted2, acc2 = verify_spec_step_exact([10, 20, 30, 40], [10, 20, 99, 40, 50], remaining_budget=10)
        self.assertEqual(emitted2, [10, 20, 99])
        self.assertEqual(acc2, 2)
        # Respect remaining_budget cap
        emitted3, acc3 = verify_spec_step_exact([10, 20, 30, 40], [10, 20, 30, 40, 50], remaining_budget=4)
        self.assertEqual(emitted3, [10, 20, 30, 40])
        self.assertEqual(acc3, 4)
        with self.assertRaises(ValueError):
            asm.assert_gpu0_only("cuda:1")
        # Full-reject case: every drafted token wrong, only teacher token emitted
        self.assertEqual(
            verify_spec_step_exact([1, 2, 3], [9, 9, 9, 9], 4),
            ([9], 0),
        )
        # Boundary: zero remaining budget emits nothing
        self.assertEqual(
            verify_spec_step_exact([1, 2], [9, 9, 9], 0),
            ([], 0),
        )
        # Contract: teacher predictions must cover every draft plus one bonus token
        with self.assertRaises(ValueError):
            verify_spec_step_exact([1, 2, 3], [9], 4)
        # Strictly enforce zero overlap between unseen BENCH_PROMPTS and KD training SEED_CODE_PROMPTS
        import axon_drafter_distill_kd as kd

        seed_blob = "\n".join(kd.SEED_CODE_PROMPTS).lower()
        self.assertEqual(len(BENCH_PROMPTS), 8)
        for _lang, prompt in BENCH_PROMPTS:
            sig = prompt.strip().splitlines()[-1].strip().lower()
            self.assertNotIn(sig, seed_blob, f"Unseen spec-decode prompt leaked into KD seed prompts: {sig}")

        # Verify Transformers 5.x negative-delta crop(-tokens_to_remove) and crop(0), and v4 no-op on 0
        class _FakeV5Cache:
            def __init__(self) -> None:
                self.calls: list[int] = []

            def activate_past_recording(self) -> None:
                pass

            def crop(self, n: int) -> None:
                if n > 0:
                    raise ValueError("must be <= 0")
                self.calls.append(n)

        fc = _FakeV5Cache()
        self.assertIs(_crop_cache_if_supported(fc, cand_len=20, keep_len=17), fc)
        self.assertIs(_crop_cache_if_supported(fc, cand_len=20, keep_len=20), fc)
        self.assertEqual(fc.calls, [-3, 0])

        class _FakeV4Cache:
            def __init__(self) -> None:
                self.calls: list[int] = []

            def crop(self, n: int) -> None:
                self.calls.append(n)

        fc4 = _FakeV4Cache()
        self.assertIs(_crop_cache_if_supported(fc4, cand_len=20, keep_len=20), fc4)
        self.assertEqual(fc4.calls, [])

        # Verify hybrid GatedDeltaNet linear state snapshot & bit-exact restore
        class _FakeTensor:
            def __init__(self, val: int, shape: tuple[int, ...] = (1,)) -> None:
                self.val = val
                self.shape = shape

            def clone(self) -> "_FakeTensor":
                return _FakeTensor(self.val, self.shape)

            def copy_(self, other: "_FakeTensor") -> None:
                self.val = other.val

        class _FakeLinLayer:
            def __init__(self) -> None:
                self.recurrent_states = {0: _FakeTensor(7)}
                self.conv_states = {0: _FakeTensor(11)}
                self.has_previous_state = {0: True}

        class _FakeAttnLayer:
            def __init__(self) -> None:
                self.cropped: list[int] = []

            def crop(self, n: int) -> None:
                self.cropped.append(n)

        class _FakeHybridCache:
            def __init__(self) -> None:
                self.layers = [_FakeLinLayer(), _FakeAttnLayer()]

        hc = _FakeHybridCache()
        self.assertTrue(_has_linear_attention_layers(hc))
        snap = _snapshot_linear_states(hc)
        hc.layers[0].recurrent_states[0].val = 999
        hc.layers[0].conv_states[0].val = 888
        _restore_linear_states(hc, snap)
        _crop_attention_only(hc, 3)
        self.assertEqual(hc.layers[0].recurrent_states[0].val, 7)
        self.assertEqual(hc.layers[0].conv_states[0].val, 11)
        self.assertEqual(hc.layers[1].cropped, [-3])

        # Also verify bare-tensor / bare-bool state attributes roll back cleanly
        class _BareLinLayer:
            def __init__(self) -> None:
                self.recurrent_states = _FakeTensor(3)
                self.conv_states = _FakeTensor(5)
                self.has_previous_state = False

        class _BareCache:
            def __init__(self) -> None:
                self.layers = [_BareLinLayer()]

        bc = _BareCache()
        bsnap = _snapshot_linear_states(bc)
        bc.layers[0].recurrent_states.val = 99
        bc.layers[0].conv_states.val = 88
        bc.layers[0].has_previous_state = True
        _restore_linear_states(bc, bsnap)
        self.assertEqual(bc.layers[0].recurrent_states.val, 3)
        self.assertEqual(bc.layers[0].conv_states.val, 5)
        self.assertFalse(bc.layers[0].has_previous_state)

    def test_eagle_final_norm_hook_and_shifted_sync(self) -> None:
        """Zero-overhead final-RMSNorm hidden capture + exact 1-token EAGLE shift for `th_sync`."""
        import torch

        # --- `_eagle_sync_hidden`: exact 1-token shift (position p pairs with committed_h[:, p-1, :]) ---
        committed = torch.tensor(
            [[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]], dtype=torch.float32
        )  # [1, 4, 2], RAW per-position states
        # Sync positions p in [0, 4): zeros only at p == 0; p >= 4 pairs with zeros (beyond committed span)
        th = _eagle_sync_hidden(committed, 0, 6, 2, torch.device("cpu"))
        self.assertEqual(tuple(th.shape), (1, 6, 2))
        self.assertEqual(th[0, 0].tolist(), [0.0, 0.0])  # p == 0 -> zeros
        self.assertEqual(th[0, 1].tolist(), [1.0, 2.0])  # p == 1 -> committed_h[:, 0]
        self.assertEqual(th[0, 4].tolist(), [7.0, 8.0])  # p == 4 -> committed_h[:, 3]
        self.assertEqual(th[0, 5].tolist(), [0.0, 0.0])  # p == 5 beyond committed span -> zeros
        # Mid-stream sync at d_cached_len=3: positions p in [3, 5)
        th2 = _eagle_sync_hidden(committed, 3, 2, 2, torch.device("cpu"))
        self.assertEqual(th2[0, 0].tolist(), [5.0, 6.0])  # p == 3 -> committed_h[:, 2]
        self.assertEqual(th2[0, 1].tolist(), [7.0, 8.0])  # p == 4 -> committed_h[:, 3]
        # Bonus-token invariant: at p = ids.shape[1] - 1 with committed span covering p - 1, ZERO MISSING
        # BONUS-TOKEN HIDDEN STATE (no zeros anywhere except the true p == 0 position).
        th3 = _eagle_sync_hidden(committed, 0, 4, 2, torch.device("cpu"))
        self.assertTrue(torch.equal(th3[0, 1:], committed[0, :3]))

        # --- `_eagle_final_norm_hook`: captures ONLY the final norm output, hook removed cleanly ---
        class _FakeNorm(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.calls = 0
                self.lin = torch.nn.Linear(3, 3, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                self.calls += 1
                return self.lin(x)

        class _FakeTeacher:
            def __init__(self, with_norm: bool) -> None:
                if with_norm:
                    self.model = type("M", (), {"norm": _FakeNorm()})()
                else:
                    self.model = type("M", (), {})()

        ft = _FakeTeacher(True)
        last_h: list[Any] = [None]
        with _eagle_final_norm_hook(ft, last_h) as hooked:
            self.assertTrue(hooked)
            _ = ft.model.norm(torch.ones(3))
            self.assertIsNotNone(last_h[0])
            self.assertEqual(last_h[0].shape, (3,))
        # Hook removed cleanly in the `finally` block: further forwards do NOT capture.
        self.assertEqual(ft.model.norm.calls, 1)
        _ = ft.model.norm(torch.ones(3))
        self.assertEqual(ft.model.norm.calls, 2)
        self.assertEqual(last_h[0].shape, (3,))  # unchanged: hook is gone
        self.assertNotIn("last_h", dir(_eagle_final_norm_hook))

        # Fallback: no `.model.norm` -> caller must use `output_hidden_states=True`.
        ft_no = _FakeTeacher(False)
        with _eagle_final_norm_hook(ft_no, last_h) as hooked_no:
            self.assertFalse(hooked_no)
        # Bare tensors (torch.compile'd teachers) also take the fallback.
        with _eagle_final_norm_hook(torch.nn.Linear(2, 2), last_h) as hooked_bare:
            self.assertFalse(hooked_bare)

    def test_replay_threshold_handling(self) -> None:
        # Default threshold is 6 (replacing the old hardcoded >= 4) and is forwarded by main().
        import inspect

        sig = inspect.signature(run_spec_decode_benchmark)
        self.assertEqual(sig.parameters["replay_threshold"].default, 6)
        src = inspect.getsource(run_spec_decode_benchmark)
        self.assertIn(">= replay_threshold", src)
        self.assertNotIn(">= 4", src)

        # The static-KV drafter fast path exists on the drafter model (compiled under --compile-drafter).
        self.assertIn("def forward_last_logits_kv", inspect.getsource(asm))

        # --replay-threshold CLI contract: default 6, explicit value forwarded to the runner.
        argv_captured: list[dict[str, object]] = []
        _orig = globals()["run_spec_decode_benchmark"]

        def _spy(**kwargs: object) -> None:
            argv_captured.append(kwargs)

        globals()["run_spec_decode_benchmark"] = _spy
        try:
            try:
                main(["--device", "cuda:0"])
            except TypeError:
                # The runner was swapped; main() builds its report from the spy's (None) return value.
                pass
            self.assertEqual(argv_captured[-1]["replay_threshold"], 6)
            argv_captured.clear()
            try:
                main(["--device", "cuda:0", "--replay-threshold", "4"])
            except TypeError:
                pass
            self.assertEqual(argv_captured[-1]["replay_threshold"], 4)
            argv_captured.clear()
        finally:
            globals()["run_spec_decode_benchmark"] = _orig

    def test_in_place_linear_state_snapshot_restore_parity(self) -> None:
        # Reusable-buffer snapshot: second call must reuse the buffer (in-place .copy_, no fresh .clone())
        # and _restore_linear_states must recover the exact pre-draft state bit-for-bit.
        class _FakeTensor:
            def __init__(self, val: int, shape: tuple[int, ...] = (1,)) -> None:
                self.val = val
                self.shape = shape

            def clone(self) -> "_FakeTensor":
                return _FakeTensor(self.val, self.shape)

            def copy_(self, other: "_FakeTensor") -> None:
                self.val = other.val

        class _FakeLinLayer:
            def __init__(self) -> None:
                self.recurrent_states = _FakeTensor(7)
                self.conv_states = _FakeTensor(11)
                self.has_previous_state = True

        class _FakePast:
            def __init__(self) -> None:
                self.layers = [_FakeLinLayer(), _FakeLinLayer()]

        past = _FakePast()
        before = [(l.recurrent_states.val, l.conv_states.val, l.has_previous_state) for l in past.layers]
        buf1 = _snapshot_linear_states(past)
        # Simulate the draft advancing the recurrent/conv states, then roll back
        for lyr in past.layers:
            lyr.recurrent_states.val += 5
            lyr.conv_states.val += 5
            lyr.has_previous_state = False
        _restore_linear_states(past, buf1)
        self.assertEqual(
            [(l.recurrent_states.val, l.conv_states.val, l.has_previous_state) for l in past.layers], before
        )

        # Second snapshot into the SAME pre-allocated buffer: per-slot buffer identities preserved,
        # tensors filled via in-place .copy_() rather than fresh .clone() allocations.
        rec_ids = [id(l.recurrent_states) for l in past.layers]
        conv_ids = [id(l.conv_states) for l in past.layers]
        buf2 = _snapshot_linear_states_into(past, buf1)
        self.assertEqual([s[0] for s in buf2], [s[0] for s in buf1])
        for e1, e2 in zip(buf1, buf2):
            # buffer slots are recycled: the snap tensors ARE the buf1 slots (identity preserved)
            self.assertIs(e2[1], e1[1])
            self.assertIs(e2[2], e1[2])
        self.assertEqual([id(l.recurrent_states) for l in past.layers], rec_ids)
        self.assertEqual([id(l.conv_states) for l in past.layers], conv_ids)
        for lyr in past.layers:
            lyr.recurrent_states.val += 5
            lyr.conv_states.val += 5
            lyr.has_previous_state = False
        _restore_linear_states(past, buf2)
        self.assertEqual(
            [(l.recurrent_states.val, l.conv_states.val, l.has_previous_state) for l in past.layers], before
        )
        self.assertEqual([id(l.recurrent_states) for l in past.layers], rec_ids)
        self.assertEqual([id(l.conv_states) for l in past.layers], conv_ids)

        # Shape-mismatch fallback: fresh clone path (returns a NEW buffer), restore still bit-exact
        p2 = _FakePast()
        p2.layers[0].recurrent_states.val = 999
        p2.layers[1].recurrent_states.val = 1
        p2.layers[1].conv_states.val = 1
        snap3 = _snapshot_linear_states_into(p2, buf1)
        self.assertIsNot(snap3, buf1)
        p2.layers[0].recurrent_states.val = 0
        p2.layers[1].conv_states.val = 0
        _restore_linear_states(p2, snap3)
        self.assertEqual(p2.layers[0].recurrent_states.val, 999)
        self.assertEqual(p2.layers[1].conv_states.val, 1)

        # dict/tuple nested real-tensor GDN state: in-place reuse via .copy_()
        import torch as _t

        class _DictLayer:
            def __init__(self) -> None:
                self.recurrent_states = {"q": _t.zeros(1, 2), "k": _t.ones(1, 2)}
                self.conv_states = (_t.full((1,), 3.0), _t.full((1,), 4.0))
                self.has_previous_state = False

        p3 = type("P3", (), {"layers": [_DictLayer(), _DictLayer()]})()
        snap_a = _snapshot_linear_states_into(p3, None)
        snap_b = _snapshot_linear_states_into(p3, snap_a)
        self.assertEqual(len(snap_b), len(snap_a))
        for (i0, r0, c0, _p0), (i1, r1, c1, _p1) in zip(snap_a, snap_b):
            self.assertEqual(i0, i1)  # reused structurally: tensors filled in place via .copy_()
            self.assertIs(r0["q"], r1["q"])
            self.assertIs(c0[0], c1[0])
        for lyr in p3.layers:
            lyr.recurrent_states["q"].fill_(11.0)
            lyr.recurrent_states["k"].fill_(-11.0)
            lyr.conv_states[0].fill_(99.0)
        _restore_linear_states(p3, snap_b)
        for lyr in p3.layers:
            self.assertTrue(_t.equal(lyr.recurrent_states["q"], _t.zeros(1, 2)))
            self.assertTrue(_t.equal(lyr.recurrent_states["k"], _t.ones(1, 2)))
            self.assertTrue(_t.equal(lyr.conv_states[0], _t.full((1,), 3.0)))
            self.assertTrue(_t.equal(lyr.conv_states[1], _t.full((1,), 4.0)))

    def test_crop_native_recurrent_cache(self) -> None:
        """_crop_native_recurrent_cache: negative int for >0 removed, 0 for 0 removed (trims linear history)."""
        class _FakeCache:
            def __init__(self) -> None:
                self.calls: list[int] = []
            def crop(self, n: int) -> None:
                self.calls.append(n)
        fc = _FakeCache()
        self.assertTrue(_crop_native_recurrent_cache(fc, 3))
        self.assertEqual(fc.calls, [-3])
        self.assertTrue(_crop_native_recurrent_cache(fc, 0))
        self.assertEqual(fc.calls, [-3, 0])
        self.assertFalse(_crop_native_recurrent_cache(object(), 3))
        class _BadCrop:
            def crop(self, n: int) -> None:
                raise RuntimeError("crop failed")
        self.assertFalse(_crop_native_recurrent_cache(_BadCrop(), 3))

    def test_should_continue_draft(self) -> None:
        # Hard cap: stop when n_drafted >= k_max
        self.assertFalse(_should_continue_draft(10, 0.99, 4, 10, 0.45, 0.78))
        # n_drafted < cur_k: stop when p_top1 < stop_prob
        self.assertFalse(_should_continue_draft(2, 0.30, 4, 10, 0.45, 0.78))
        self.assertTrue(_should_continue_draft(2, 0.50, 4, 10, 0.45, 0.78))
        # n_drafted >= cur_k: extend only when p_top1 >= extend_prob
        self.assertFalse(_should_continue_draft(4, 0.60, 4, 10, 0.45, 0.78))
        self.assertTrue(_should_continue_draft(4, 0.80, 4, 10, 0.45, 0.78))

    def test_capture_static_drafter_graph_cpu_refusal(self) -> None:
        """CUDA-graph drafter capture: CPU devices (and unsupported drafters) refuse cleanly with None."""
        import torch

        # Non-CUDA device: clean None refusal, never touches the drafter or raises.
        self.assertIsNone(_capture_static_drafter_graph(object(), [], torch.device("cpu")))

        # A CUDA-capable drafter with a real KV cache still refuses cleanly on CPU (dev.type != 'cuda').
        class _FakeDrafter:
            cfg = type("Cfg", (), {"use_engram": False})()

            def forward_step_static_pos(self, tok: Any, pos: Any, k_bufs: Any, v_bufs: Any, arange: Any) -> Any:
                raise AssertionError("capture must never run on CPU")

        class _FakeKB:
            shape = (1, 4, 8)

        d_kv = [(_FakeKB(), _FakeKB(), 0)]
        self.assertIsNone(_capture_static_drafter_graph(_FakeDrafter(), d_kv, torch.device("cpu")))

        # Missing drafter hook / missing KV cache: clean None refusals on CPU too.
        self.assertIsNone(_capture_static_drafter_graph(object(), d_kv, torch.device("cpu")))
        self.assertIsNone(_capture_static_drafter_graph(_FakeDrafter(), None, torch.device("cpu")))

    def test_triton_gdn_patch_disabled_noop(self) -> None:
        """`patch_qwen35_triton_gdn(enabled=False)` is a clean no-op yielding False (no transformers import needed)."""
        with patch_qwen35_triton_gdn(enabled=False) as active:
            self.assertIs(active, False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GPU 0 Speculative Decoding Parity & Throughput Benchmarker")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--teacher", type=Path, default=DEFAULT_TEACHER_DIR)
    ap.add_argument("--drafter", type=Path, default=DEFAULT_DRAFTER_LINK)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--no-kv-verify", action="store_true")
    ap.add_argument("--compile-drafter", action="store_true", help="Compile drafter forward_last_logits with torch.compile")
    ap.add_argument(
        "--replay-threshold",
        type=int,
        default=6,
        help="Deferred GatedDeltaNet replay backlog threshold in tokens (>= threshold forces one exact replay teacher forward)",
    )
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--adaptive-k", action="store_true", help="Enable EAGLE-2 confidence-gated dynamic draft depth")
    ap.add_argument("--k-max", type=int, default=10, help="Maximum draft depth when adaptive_k is enabled")
    ap.add_argument("--stop-prob", type=float, default=0.45, help="Early-stop threshold when uncertain (n_drafted < cur_k)")
    ap.add_argument("--extend-prob", type=float, default=0.78, help="Extend-beyond-k threshold when highly confident (n_drafted >= cur_k)")
    ap.add_argument("--native-recurrent-crop", action="store_true", help="Use native Qwen3.5/Hybrid recurrent-state recording + zero-replay crop path")
    ap.add_argument("--cuda-graph-drafter", action="store_true", help="Capture the drafter's forward_step_static_pos into a CUDA graph for ultra-low-latency 1-token drafting")
    ap.add_argument("--triton-gdn", action="store_true", help="Patch Qwen3.5 GatedDeltaNet recurrence with fused Blackwell Triton kernel")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    rep = run_spec_decode_benchmark(
        teacher_dir=args.teacher,
        drafter_link=args.drafter,
        device=args.device,
        k=args.k,
        max_new_tokens=args.max_new_tokens,
        use_kv_verify=not args.no_kv_verify,
        compile_drafter=args.compile_drafter,
        replay_threshold=args.replay_threshold,
        out_json=args.out_json,
        adaptive_k=args.adaptive_k,
        k_max=args.k_max,
        stop_prob=args.stop_prob,
        extend_prob=args.extend_prob,
        native_recurrent_crop=args.native_recurrent_crop,
        cuda_graph_drafter=args.cuda_graph_drafter,
        triton_gdn=args.triton_gdn,
    )
    print(json.dumps(rep, indent=2))
    return 0 if rep["wrong_acc"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
