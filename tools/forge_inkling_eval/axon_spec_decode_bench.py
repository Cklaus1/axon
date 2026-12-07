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


def _has_linear_attention_layers(past: Any) -> bool:
    if past is None:
        return False
    return any(hasattr(lyr, "recurrent_states") for lyr in (getattr(past, "layers", None) or ()))


def _clone_state_container(container: Any) -> Any:
    if isinstance(container, dict):
        return {k: (v.clone() if hasattr(v, "clone") else v) for k, v in container.items()}
    if isinstance(container, list):
        return [v.clone() if hasattr(v, "clone") else v for v in container]
    return container.clone() if hasattr(container, "clone") else container


def _restore_state_container(dst: Any, src: Any, *, in_place: bool) -> Any:
    if isinstance(dst, dict) and isinstance(src, dict):
        for k, v in src.items():
            if in_place and k in dst and hasattr(dst[k], "copy_") and hasattr(v, "clone"):
                dst[k].copy_(v)
            else:
                dst[k] = v.clone() if hasattr(v, "clone") else v
        return dst
    if isinstance(dst, list) and isinstance(src, list):
        for idx, v in enumerate(src):
            if in_place and idx < len(dst) and hasattr(dst[idx], "copy_") and hasattr(v, "clone"):
                dst[idx].copy_(v)
            elif idx < len(dst):
                dst[idx] = v.clone() if hasattr(v, "clone") else v
        return dst
    if in_place and hasattr(dst, "copy_") and hasattr(src, "clone"):
        dst.copy_(src)
        return dst
    return src.clone() if hasattr(src, "clone") else src


def _snapshot_linear_states(past: Any) -> list[tuple[int, Any, Any, Any]]:
    """Clone tiny GatedDeltaNet recurrent & conv states before a speculative verify step so rejected drafts roll back bit-exact."""
    snap: list[tuple[int, Any, Any, Any]] = []
    for idx, lyr in enumerate(getattr(past, "layers", None) or ()):
        if hasattr(lyr, "recurrent_states") and hasattr(lyr, "conv_states"):
            recs = _clone_state_container(lyr.recurrent_states)
            convs = _clone_state_container(lyr.conv_states)
            prevs = _clone_state_container(getattr(lyr, "has_previous_state", None))
            snap.append((idx, recs, convs, prevs))
    return snap


def _restore_linear_states(past: Any, snap: list[tuple[int, Any, Any, Any]]) -> None:
    layers = getattr(past, "layers", None) or ()
    for idx, recs, convs, prevs in snap:
        lyr = layers[idx]
        lyr.recurrent_states = _restore_state_container(lyr.recurrent_states, recs, in_place=True)
        lyr.conv_states = _restore_state_container(lyr.conv_states, convs, in_place=False)
        if prevs is not None and hasattr(lyr, "has_previous_state"):
            lyr.has_previous_state = _restore_state_container(lyr.has_previous_state, prevs, in_place=False)


def _crop_attention_only(past: Any, tokens_to_remove: int) -> None:
    """Crop attention KV layers by `-tokens_to_remove` (leaving restored linear states untouched)."""
    if tokens_to_remove <= 0:
        return
    for lyr in getattr(past, "layers", None) or ():
        if hasattr(lyr, "recurrent_states"):
            continue
        if hasattr(lyr, "crop"):
            lyr.crop(-tokens_to_remove)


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


def run_spec_decode_benchmark(
    *,
    teacher_dir: Path = DEFAULT_TEACHER_DIR,
    drafter_link: Path = DEFAULT_DRAFTER_LINK,
    device: str = "cuda:0",
    k: int = 4,
    max_new_tokens: int = 32,
    use_kv_verify: bool = True,
    compile_drafter: bool = False,
    out_json: Path = DEFAULT_OUT_JSON,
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
    if compile_drafter and dev.type == "cuda" and hasattr(torch, "compile"):
        try:
            draft_step_fn = torch.compile(draft_step_fn, mode="default", dynamic=True)
            compiled_ok = True
        except Exception:
            compiled_ok = False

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
        d_kv = (
            drafter.alloc_static_kv_cache(
                batch_size=1,
                max_len=min(dcfg.max_seq_len, target_len + k + 4),
                device=dev,
                dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
            )
            if (hasattr(drafter, "alloc_static_kv_cache") and not bool(getattr(dcfg, "use_gated_deltanet", False)))
            else None
        )
        d_cached_len = 0
        can_d_kv = d_kv is not None
        t0 = time.perf_counter()
        while ids.shape[1] < target_len:
            rem = target_len - ids.shape[1]
            cur_k = min(k, rem)
            td0 = time.perf_counter()
            drafted_t: list[Any] = []
            drafted_ids: list[int] = []
            if can_d_kv and d_kv is not None and (ids.shape[1] + cur_k) <= d_kv[0][0].shape[2]:
                # Zero-allocation O(1) static KV-cached drafter: rewind cursor to committed `d_cached_len`,
                # sync newly committed tokens, then step 1 token per draft!
                d_kv = [(kb, vb, d_cached_len) for kb, vb, _ in d_kv]
                sync_inp = ids[:, d_cached_len:]
                if sync_inp.shape[1] > 0:
                    d_logits, d_kv = drafter.forward_last_logits_kv(sync_inp, past_kv=d_kv)
                    d_cached_len = ids.shape[1]
                else:
                    d_kv = [(kb, vb, ids.shape[1] - 1) for kb, vb, _ in d_kv]
                    d_logits, d_kv = drafter.forward_last_logits_kv(ids[:, -1:], past_kv=d_kv)
                    d_cached_len = ids.shape[1]
                dt = d_logits[:, -1, :].argmax(dim=-1, keepdim=True)
                drafted_t.append(dt)
                drafted_ids.append(int(dt[0, 0].item()))
                draft_kv = d_kv
                for _ in range(cur_k - 1):
                    d_logits, draft_kv = drafter.forward_last_logits_kv(dt, past_kv=draft_kv)
                    dt = d_logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    drafted_t.append(dt)
                    drafted_ids.append(int(dt[0, 0].item()))
                # `d_cached_len` stays at committed length; next round overwrites rejected slots in-place!
            else:
                d_kv = None
                d_cached_len = 0
                d_seq = ids[:, -min(ids.shape[1], max(1, dcfg.max_seq_len - cur_k)) :]
                for _ in range(cur_k):
                    d_logits = draft_step_fn(d_seq)
                    dt = d_logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    drafted_t.append(dt)
                    drafted_ids.append(int(dt[0, 0].item()))
                    d_seq = torch.cat([d_seq, dt], dim=1)
                    if d_seq.shape[1] > dcfg.max_seq_len:
                        d_seq = d_seq[:, -dcfg.max_seq_len :]
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            draft_wall_s += time.perf_counter() - td0

            cand = torch.cat([ids] + drafted_t, dim=1)
            linear_snap = None
            used_incremental = False
            if use_kv_verify and past is not None and cached_len > 0 and cached_len <= ids.shape[1] - 1:
                # Snapshot tiny GatedDeltaNet recurrent/conv states before verify so rejected drafts roll back bit-exact
                if _has_linear_attention_layers(past):
                    linear_snap = _snapshot_linear_states(past)
                verify_inp = cand[:, cached_len:]
                out = teacher(input_ids=verify_inp, past_key_values=past, use_cache=True)
                past = out.past_key_values
                pred_off = ids.shape[1] - 1 - cached_len
                t_preds = out.logits[:, pred_off : pred_off + cur_k + 1, :].argmax(dim=-1)[0].tolist()
                kv_used = True
                used_incremental = True
            else:
                # Prefill prompt[:-1] cleanly first so `past` holds exact prefix state before speculative verify
                if use_kv_verify and ids.shape[1] > 1:
                    pref_out = teacher(input_ids=ids[:, :-1], use_cache=True)
                    target_calls += 1
                    past = pref_out.past_key_values
                    cached_len = ids.shape[1] - 1
                    if _has_linear_attention_layers(past):
                        linear_snap = _snapshot_linear_states(past)
                    verify_inp = cand[:, cached_len:]
                    out = teacher(input_ids=verify_inp, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    t_preds = out.logits[:, : cur_k + 1, :].argmax(dim=-1)[0].tolist()
                    kv_used = True
                    used_incremental = True
                else:
                    out = teacher(input_ids=cand, use_cache=False)
                    past = None
                    base = ids.shape[1] - 1
                    t_preds = out.logits[:, base : base + cur_k + 1, :].argmax(dim=-1)[0].tolist()
            target_calls += 1

            emitted, accepted = verify_spec_step_exact(drafted_ids, t_preds, rem)
            acc_total += accepted
            draft_total += cur_k
            new_t = torch.tensor([emitted], dtype=torch.long, device=dev)
            new_len = ids.shape[1] + len(emitted)
            ids = torch.cat([ids, new_t], dim=1)
            if use_kv_verify and past is not None and ids.shape[1] < target_len:
                keep = new_len - 1
                if used_incremental and linear_snap is not None:
                    if keep == cand.shape[1]:
                        # All drafted tokens accepted: recurrent + KV cache already exact at `keep`!
                        cached_len = keep
                    else:
                        # Roll back recurrent/conv + attention KV to `cached_len`.
                        # Zero-extra-replay fusion: defer advancing `cached_len` into the NEXT verify call
                        # while backlog < 4 tokens — avoids redundant teacher calls while preserving exact bf16 parity!
                        _restore_linear_states(past, linear_snap)
                        _crop_attention_only(past, cand.shape[1] - cached_len)
                        if (keep - cached_len) >= 4:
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
        return ids[:, :target_len], time.perf_counter() - t0, target_calls, acc_total, draft_total, draft_wall_s, kv_used

    # Warmup
    w = tok.encode(BENCH_PROMPTS[0][1], return_tensors="pt").to(dev)
    _ = _greedy_baseline(w, 4)
    _ = _spec_decode(w, 4)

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
            def __init__(self, val: int) -> None:
                self.val = val

            def clone(self) -> "_FakeTensor":
                return _FakeTensor(self.val)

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
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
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
        out_json=args.out_json,
    )
    print(json.dumps(rep, indent=2))
    return 0 if rep["wrong_acc"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
