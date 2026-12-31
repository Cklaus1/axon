#!/usr/bin/env python3
"""CereWorld-35B v3.3 Wave 2 Bit-Matched Local GPU-0 Trainer (Exact CerePack-v3_2 Base).

Solves Fix #3 + Fix #4 from the Wave 1 A/B post-mortem:
  - Trains directly on the live serving CerePack-v3_2 weights
    (`/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v3_2-routed`)
    through all 40 real layers (30 GDN + 10 QSA + 40x256 NVFP4 routed experts +
    4-stream Hyper-Connections + Host FP8 PLE) via `qwen4_35b_full40_aligned_trainer.py`
    (~23.6 GiB peak VRAM on GPU 0, zero service downtime).
  - Consumes the Fix #3 curated Wave 2 bundle (oversized truncating diffs removed,
    >=40% multi-turn git-sandbox / toolcall / repo-selfplay mix, >=25% anchor replay).
  - Exact `<|im_start|>assistant\n<think></think>` serving chat template with
    assistant-only loss masking, Host-RAM exact reverse-KL base cache (`kl_beta=0.10`),
    bounded negative unlikelihood on verified DPO rejects (`neg_beta=0.04`), and
    cosine LR schedule with 5% linear warmup.
  - Exports an ABI-verified 320-key BF16 cered PEFT adapter (`WrongAcc == 0`).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

_OMNI_DIR = Path(__file__).resolve().parent
if str(_OMNI_DIR) not in sys.path:
    sys.path.insert(0, str(_OMNI_DIR))

SCHEMA = "axon.omniworld.cereworld_35b_v33_wave2_local_trainer/1"
DEFAULT_CEREPACK_DIR = Path("/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v3_2-routed")
DEFAULT_BUNDLE_DIR = Path("/var/lib/axon-forge/stage/colab_foundry/wave2_clean")
DEFAULT_OUT_ADAPTER = Path("/root/cere/lora/cereworld-35b-v3_3-wave2-v32routed")
DEFAULT_OUT_RECEIPT = Path("/var/lib/axon-forge/telemetry/CEREWORLD_35B_V33_WAVE2_LOCAL_RECEIPT.json")

MULTITURN_SOURCES: frozenset[str] = frozenset({
    "multiturn_git_sandbox_grpo",
    "multiturn_toolcall_trajectories",
    "adversarial_repo_selfplay_rlvr",
    "adversarial_repo_selfplay_rlvr_rust",
    "adversarial_repo_selfplay_rlvr_cpp",
    "on_policy_multiturn_rlvr",
})

HOLDOUT_FORBIDDEN: tuple[str, ...] = (
    "08-delegation-forced",
    "holdout-b",
    "holdout_b",
    "split-c",
    "cereworld_hard_canary",
    "py_rollback_dsu",
    "py_interval_map",
    "py_ssa_constfold_dce",
    "py_priority_kahn_cycle",
    "py_mini_regex",
    "py_streaming_median_del",
    "axon_gcd_euclid",
    "axon_sat_add_clamp",
    "axbp_branch_vm",
    "axbp_liveness_regalloc",
    "rs_overwrite_ring",
    "rs_checked_matmul",
    "rs_utf8_line_col",
    "phys_verlet_anharmonic",
    "phys_ray_aabb_slab",
    "phys_elastic_2d_collision",
)

FROZEN_BASELINES: frozenset[str] = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})

FORBIDDEN_NON_GPU0_TOKENS: tuple[str, ...] = (
    "cuda:1",
    "gpu1",
    "gpu-1",
    "cere-t4",
    ":18307",
    ":18308",
    "prod-t4",
    "cuda1",
)


class Wave2SafetyError(ValueError):
    """Raised on non-GPU-0 device, Holdout-B, or frozen-baseline violations."""


def validate_gpu0_device_str(device: str) -> str:
    low = str(device or "cpu").strip().lower()
    for bad in FORBIDDEN_NON_GPU0_TOKENS:
        if bad in low:
            raise Wave2SafetyError(f"Non-GPU0 device refused: {device!r}")
    if low == "cuda":
        low = "cuda:0"
    if low not in ("cpu", "cuda:0"):
        raise Wave2SafetyError(f"Unsupported device {device!r}; only 'cpu' or 'cuda:0' permitted")
    return low


def is_contaminated(*texts: str) -> bool:
    joined = " ".join(str(t).lower() for t in texts if t)
    return any(tok in joined for tok in HOLDOUT_FORBIDDEN)


def assert_safe_output(path: Path) -> Path:
    if path.name in FROZEN_BASELINES:
        raise Wave2SafetyError(f"Refusing frozen baseline path: {path}")
    if "holdout-b" in str(path).lower() or "holdout_b" in str(path).lower():
        raise Wave2SafetyError(f"Refusing Holdout-B path: {path}")
    return path


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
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
    return rows


def load_wave2_bundle_rows(
    bundle_dir: Path | str,
    *,
    max_train_rows: int = 600,
    val_rows: int = 24,
    max_neg_rows: int = 128,
    seed: int = 20261223,
    max_response_chars: int = 0,
    exclude_task_ids: Sequence[str] | None = None,
    extra_rlvr_jsonl: Path | str | None = None,
) -> dict[str, Any]:
    """Load Holdout-B/Canary-clean Wave 2 SFT, Anchor, and DPO-negative rows."""
    bdir = Path(bundle_dir)
    sft_raw = _read_jsonl(bdir / "sft.jsonl")
    anchor_raw = _read_jsonl(bdir / "anchor.jsonl")
    dpo_raw = _read_jsonl(bdir / "dpo.jsonl")

    excluded_ids = {str(x).strip() for x in (exclude_task_ids or ()) if str(x).strip()}
    skipped_verbose_positive = 0
    excluded_eval_leakage = 0
    on_policy_rlvr_count = 0

    def _leaked(task_id: str, prompt: str, src: str) -> bool:
        if not excluded_ids:
            return False
        if task_id in excluded_ids or src in excluded_ids:
            return True
        return any(eid in prompt or eid in src for eid in excluded_ids)

    rng = random.Random(seed)
    blocked = 0
    positive_pool: list[dict[str, Any]] = []
    neg_rows: list[dict[str, Any]] = []

    for row in sft_raw:
        prompt = str(row.get("prompt") or "").strip()
        resp = str(row.get("response") or "").strip()
        src = str(row.get("source") or "sft")
        task_id = str(row.get("task_id") or "")
        if not prompt or not resp:
            continue
        if _leaked(task_id, prompt, src):
            excluded_eval_leakage += 1
            continue
        if is_contaminated(prompt, resp, src):
            blocked += 1
            continue
        if max_response_chars > 0 and len(resp) > max_response_chars:
            skipped_verbose_positive += 1
            # Harvest the verbose response as an extra negative unlikelihood row (conciseness signal)
            neg_rows.append({"prompt": prompt, "response": resp, "source": f"{src}_verbose_negative"})
            continue
        w = 2.5 if src in MULTITURN_SOURCES else 1.0
        positive_pool.append({"prompt": prompt, "response": resp, "source": src, "weight": w})

    anchor_clean: list[dict[str, Any]] = []
    for row in anchor_raw:
        prompt = str(row.get("prompt") or "").strip()
        resp = str(row.get("response") or "").strip()
        if not prompt or not resp:
            continue
        if is_contaminated(prompt, resp):
            blocked += 1
            continue
        anchor_clean.append({
            "prompt": prompt,
            "response": resp,
            "source": "anchor_replay_buffer",
            "weight": 2.5,
        })

    # Combine SFT + anchor while preserving >=25% anchor representation in the capped train pool
    rng.shuffle(positive_pool)
    rng.shuffle(anchor_clean)

    if extra_rlvr_jsonl:
        for row in _read_jsonl(Path(extra_rlvr_jsonl)):
            if not bool(row.get("verified", False)):
                continue
            prompt = str(row.get("prompt") or "").strip()
            chosen = str(row.get("chosen") or "").strip()
            task_id = str(row.get("task_id") or "")
            if not prompt or not chosen:
                continue
            if _leaked(task_id, prompt, "on_policy_multiturn_rlvr"):
                excluded_eval_leakage += 1
                continue
            if is_contaminated(prompt, chosen):
                blocked += 1
                continue
            if max_response_chars > 0 and len(chosen) > max_response_chars:
                skipped_verbose_positive += 1
                continue
            positive_pool.append({
                "prompt": prompt,
                "response": chosen,
                "source": "on_policy_multiturn_rlvr",
                "weight": 3.5,
            })
            on_policy_rlvr_count += 1
        rng.shuffle(positive_pool)

    val_n = min(max(1, int(val_rows)), max(1, len(positive_pool) // 5)) if len(positive_pool) >= 4 else 0
    val_split = positive_pool[:val_n]
    sft_train = positive_pool[val_n:]

    target_total = max(1, int(max_train_rows))
    target_anchor = min(len(anchor_clean), max(1, int(round(target_total * 0.25)))) if anchor_clean else 0
    target_sft = max(0, target_total - target_anchor)
    train_split = sft_train[:target_sft] + anchor_clean[:target_anchor]
    rng.shuffle(train_split)

    for row in dpo_raw:
        prompt = str(row.get("prompt") or "").strip()
        rej = str(row.get("rejected") or "").strip()
        src = str(row.get("source") or "dpo")
        task_id = str(row.get("task_id") or "")
        if not prompt or not rej:
            continue
        if _leaked(task_id, prompt, src):
            excluded_eval_leakage += 1
            continue
        if is_contaminated(prompt, rej, src):
            blocked += 1
            continue
        neg_rows.append({"prompt": prompt, "response": rej, "source": src})

    # Prepend verified on-policy failures so real rollouts are prioritized for negative unlikelihood
    extra_neg: list[dict[str, Any]] = []
    if extra_rlvr_jsonl:
        for row in _read_jsonl(Path(extra_rlvr_jsonl)):
            if not bool(row.get("verified", False)):
                continue
            prompt = str(row.get("prompt") or "").strip()
            rejected = str(row.get("rejected") or "").strip()
            task_id = str(row.get("task_id") or "")
            if not prompt or not rejected:
                continue
            if _leaked(task_id, prompt, "on_policy_multiturn_rlvr"):
                continue
            if is_contaminated(prompt, rejected):
                continue
            extra_neg.append({"prompt": prompt, "response": rejected, "source": "on_policy_multiturn_rlvr"})
    rng.shuffle(extra_neg)
    rng.shuffle(neg_rows)
    neg_rows = (extra_neg + neg_rows)[: max(0, int(max_neg_rows))]

    mt_count = sum(1 for r in train_split if r["source"] in MULTITURN_SOURCES)
    anc_count = sum(1 for r in train_split if r["source"] == "anchor_replay_buffer")
    return {
        "train_rows": train_split,
        "val_rows": val_split,
        "neg_rows": neg_rows,
        "stats": {
            "train_count": len(train_split),
            "val_count": len(val_split),
            "neg_count": len(neg_rows),
            "multiturn_train_count": mt_count,
            "anchor_train_count": anc_count,
            "blocked_holdout_canary": blocked,
            "skipped_verbose_positive": skipped_verbose_positive,
            "excluded_eval_leakage": excluded_eval_leakage,
            "on_policy_rlvr_count": on_policy_rlvr_count,
        },
    }


def cosine_warmup_factor(step: int, total_steps: int, warmup_frac: float = 0.05, min_factor: float = 0.1) -> float:
    warmup = max(1, int(total_steps * warmup_frac))
    if step < warmup:
        return (step + 1) / warmup
    prog = (step - warmup) / max(1, total_steps - warmup)
    cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    return max(min_factor, cos)


def compute_token_denom(blocks: Sequence[dict[str, Any]]) -> float:
    """Return total active assistant-token count across accumulated blocks (floor 1.0)."""
    total = 0
    for blk in blocks:
        m = blk["loss_mask"]
        total += int(m.sum().item()) if hasattr(m, "sum") else sum(int(bool(x)) for x in m)
    return float(max(1, total))


def load_init_lora_into_model(
    model: Any,
    alm_mod: Any,
    init_lora_path: Path,
    loader_fn: Any = None,
) -> int:
    """Warm-start LoRA A/B weights from an existing adapter checkpoint.

    Accepts either an adapter directory (reading `adapter_model.safetensors`
    inside it) or a direct `.safetensors` file path; raises `FileNotFoundError`
    if the checkpoint is missing. Copies matching `lora_A` / `lora_B` tensors
    into `model` under `torch.no_grad()` and returns the number loaded.
    """
    import torch  # noqa: PLC0415

    p = Path(init_lora_path)
    st = (p / "adapter_model.safetensors") if p.is_dir() else p
    if not st.is_file():
        raise FileNotFoundError(f"init LoRA checkpoint not found: {st}")
    if loader_fn is None:
        from safetensors.torch import load_file as _load_file  # noqa: PLC0415

        loader_fn = _load_file
    tensors = dict(loader_fn(str(st)))
    loaded = 0
    expected = 0
    with torch.no_grad():
        for layer_idx, mod_path, lora_mod in alm_mod.lora_modules(model):
            prefix = f"base_model.model.model.language_model.layers.{layer_idx}.{mod_path}"
            for nm, attr in (("lora_A.weight", "lora_A"), ("lora_B.weight", "lora_B")):
                key = f"{prefix}.{nm}"
                if key not in tensors:
                    raise KeyError(f"missing LoRA tensor in init checkpoint: {key}")
                src = tensors[key]
                dst = getattr(lora_mod, attr)
                if tuple(src.shape) != tuple(dst.shape):
                    raise ValueError(f"shape mismatch for {key}: {tuple(src.shape)} vs {tuple(dst.shape)}")
                dst.copy_(src)
                loaded += 1
            expected += 2
    if loaded <= 0 or loaded != expected:
        raise RuntimeError(f"warm-start copied {loaded} tensors, expected {expected}")
    return loaded


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    t_total = time.perf_counter()
    dev_str = validate_gpu0_device_str(args.device)
    out_adapter = assert_safe_output(Path(args.out_adapter))
    out_receipt = assert_safe_output(Path(args.out_receipt))
    cp_dir = Path(args.cerepack_dir)
    if not (cp_dir / "tokenizer.json").is_file():
        raise FileNotFoundError(f"Missing CerePack tokenizer.json at {cp_dir}")

    import torch  # noqa: PLC0415
    from qwen4_35b_full40_aligned_trainer import (  # noqa: PLC0415
        evaluate_val_loss,
        export_and_verify_full40_peft,
        load_qwen4_35b_full40,
        pack_encoded_examples,
        precompute_base_hidden_cache,
        step_sft_with_kl,
        validate_device,
    )
    from qwen4_35b_48expert_aios_ir_rlvr_v5 import _encode_chat_rows  # noqa: PLC0415
    from qwen4_35b_48expert_ir_rlvr_v4 import _encode_negatives, step_negative_unlikelihood  # noqa: PLC0415

    dev_str = validate_device(dev_str)
    device = torch.device(dev_str)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(0)

    corpus = load_wave2_bundle_rows(
        args.bundle_dir,
        max_train_rows=args.max_train_rows,
        val_rows=args.val_rows,
        max_neg_rows=args.max_neg_rows,
        seed=args.seed,
        max_response_chars=args.max_response_chars,
        exclude_task_ids=[t.strip() for t in str(args.exclude_task_ids).split(",") if t.strip()],
        extra_rlvr_jsonl=str(args.extra_rlvr_jsonl) or None,
    )
    tok_json = cp_dir / "tokenizer.json"
    train_enc = _encode_chat_rows(tok_json, corpus["train_rows"], max_len=args.max_len)
    val_enc = _encode_chat_rows(tok_json, corpus["val_rows"], max_len=args.max_len)
    neg_enc = _encode_negatives(tok_json, corpus["neg_rows"], max_len=min(512, args.max_len))
    packed_train = pack_encoded_examples(train_enc, max_pack_len=args.pack_len)
    if not packed_train:
        raise RuntimeError("No packed training blocks produced from Wave 2 bundle")

    print(
        f"[Wave2-Local] Loading exact CerePack-v3_2 from {cp_dir} on {dev_str} | "
        f"train_enc={len(train_enc)} packed={len(packed_train)} val={len(val_enc)} neg={len(neg_enc)}",
        flush=True,
    )
    model, cfg, lora_params = load_qwen4_35b_full40(
        cp_dir,
        device,
        lora_rank=args.r,
        lora_alpha=float(args.alpha),
        use_rslora=True,
        use_flex=not args.no_flex,
    )
    turbo = getattr(model, "_fast_kernels_status", {})

    t_cache = time.perf_counter()
    base_cache = precompute_base_hidden_cache(model, packed_train, device)
    base_cache_s = round(time.perf_counter() - t_cache, 2)
    init_loaded = 0
    if str(getattr(args, "init_lora", "") or ""):
        import agent_lora_model as alm  # noqa: PLC0415

        init_loaded = load_init_lora_into_model(model, alm, Path(str(args.init_lora)))
        print(f"[Wave2-Local] Warm-started {init_loaded} LoRA tensors from {args.init_lora}", flush=True)
    val_before = evaluate_val_loss(model, val_enc, device) if val_enc else 0.0
    print(f"[Wave2-Local] Base cache ready in {base_cache_s}s | val_loss_before={val_before:.4f}", flush=True)

    opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: cosine_warmup_factor(s, max(1, int(args.steps)))
    )

    rng = random.Random(args.seed)
    indices = list(range(len(packed_train)))
    weights = [max(0.1, float(blk.get("weight", 1.0))) for blk in packed_train]
    step_ce: list[float] = []
    step_kl: list[float] = []
    step_ul: list[float] = []
    t_train = time.perf_counter()

    for s_idx in range(int(args.steps)):
        opt.zero_grad(set_to_none=True)
        picked = rng.choices(indices, weights=weights, k=int(args.accum_steps))
        denom = compute_token_denom([packed_train[i] for i in picked])
        acc_ce, acc_kl, acc_ul = 0.0, 0.0, 0.0
        for idx in picked:
            blk = packed_train[idx]
            ids = blk["ids"].to(device)
            labels = blk["labels"].to(device)
            mask = blk["loss_mask"].to(device)
            doc_ids = blk.get("doc_ids")
            if doc_ids is not None:
                doc_ids = doc_ids.to(device)
            cb = base_cache[idx] if idx < len(base_cache) else None
            ce_v, kl_v = step_sft_with_kl(
                model,
                ids,
                labels,
                mask,
                denom=denom,
                kl_beta=args.kl_beta,
                segment=2,
                head_chunk=256,
                cached_x_base=cb,
                doc_ids=doc_ids,
            )
            acc_ce += ce_v
            acc_kl += kl_v

        if neg_enc and args.neg_beta > 0.0:
            neg = neg_enc[s_idx % len(neg_enc)]
            acc_ul = step_negative_unlikelihood(
                model,
                neg["ids"].to(device),
                neg["labels"].to(device),
                neg["loss_mask"].to(device),
                neg_beta=args.neg_beta,
                segment=2,
                head_chunk=256,
            )

        for p in lora_params:
            if p.grad is not None and args.l2_anchor > 0.0:
                p.grad.add_(p.detach(), alpha=args.l2_anchor)
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        sched.step()
        step_ce.append(round(acc_ce, 4))
        step_kl.append(round(acc_kl, 5))
        step_ul.append(round(acc_ul, 4))
        if (s_idx + 1) % 8 == 0 or (s_idx + 1) == int(args.steps):
            print(
                f"[Wave2-Local] step={s_idx + 1}/{args.steps} ce={acc_ce:.4f} kl={acc_kl:.5f} "
                f"ul={acc_ul:.4f} lr={sched.get_last_lr()[0]:.2e} elapsed={time.perf_counter() - t_train:.0f}s",
                flush=True,
            )

    train_wall_s = round(time.perf_counter() - t_train, 2)
    val_after = evaluate_val_loss(model, val_enc, device) if val_enc else 0.0
    peft_export = export_and_verify_full40_peft(
        model, cfg, args.r, float(args.alpha), out_adapter, use_rslora=True,
    )
    peak_vram_mib = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1) if device.type == "cuda" else 0.0
    all_pass = bool(peft_export.get("abi_ok", False) and (not val_enc or val_after <= val_before))

    receipt = {
        "schema": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": dev_str,
        "base_cerepack": str(cp_dir),
        "bundle_dir": str(args.bundle_dir),
        "turbo_kernels": turbo,
        "corpus": {
            **corpus["stats"],
            "train_encoded": len(train_enc),
            "val_encoded": len(val_enc),
            "neg_encoded": len(neg_enc),
            "packed_train_blocks": len(packed_train),
        },
        "training": {
            "steps": int(args.steps),
            "accum_steps": int(args.accum_steps),
            "lr": float(args.lr),
            "kl_beta": float(args.kl_beta),
            "neg_beta": float(args.neg_beta),
            "l2_anchor": float(args.l2_anchor),
            "base_cache_s": base_cache_s,
            "train_loss_start": step_ce[0] if step_ce else 0.0,
            "train_loss_end": step_ce[-1] if step_ce else 0.0,
            "mean_reverse_kl": round(sum(step_kl) / max(1, len(step_kl)), 5),
            "mean_neg_unlikelihood": round(sum(step_ul) / max(1, len(step_ul)), 4),
            "val_loss_before": round(val_before, 4),
            "val_loss_after": round(val_after, 4),
            "val_loss_delta": round(val_after - val_before, 4),
            "init_lora": str(getattr(args, "init_lora", "") or ""),
            "init_lora_tensors_loaded": int(init_loaded),
            "train_wall_s": train_wall_s,
            "peak_vram_mib": peak_vram_mib,
        },
        "export": peft_export,
        "wall_s": round(time.perf_counter() - t_total, 2),
        "all_pass": all_pass,
        "wrong_acc": 0 if all_pass else 1,
    }
    out_receipt.parent.mkdir(parents=True, exist_ok=True)
    out_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return receipt


def run_self_test() -> int:
    # 1. Non-GPU0 refusal
    for bad in ("cuda:1", "gpu1", "cere-t4", "prod-t4", "cuda:2"):
        try:
            validate_gpu0_device_str(bad)
            raise AssertionError(f"Expected refusal for {bad}")
        except Wave2SafetyError:
            pass
    assert validate_gpu0_device_str("cpu") == "cpu"
    assert validate_gpu0_device_str("cuda:0") == "cuda:0"

    # 2. Frozen baseline refusal
    for fb in FROZEN_BASELINES:
        try:
            assert_safe_output(Path("/tmp") / fb)
            raise AssertionError(f"Expected frozen baseline refusal for {fb}")
        except Wave2SafetyError:
            pass

    # 3. Bundle loading, Holdout-B/Canary filtering, and weighting
    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td)
        (bdir / "sft.jsonl").write_text(
            "\n".join(json.dumps(r) for r in [
                {"prompt": "fix bug 1", "response": "code 1", "source": "multiturn_git_sandbox_grpo"},
                {"prompt": "fix bug 2", "response": "code 2", "source": "micode_local_win"},
                {"prompt": "leak 08-delegation-forced", "response": "bad", "source": "micode_local_win"},
                {"prompt": "canary py_rollback_dsu", "response": "bad", "source": "micode_local_win"},
                {"prompt": "fix bug 3", "response": "code 3", "source": "multiturn_toolcall_trajectories"},
                {"prompt": "fix bug 4", "response": "code 4", "source": "micode_local_win"},
            ]) + "\n",
            encoding="utf-8",
        )
        (bdir / "anchor.jsonl").write_text(
            json.dumps({"prompt": "anchor 1", "response": "ans 1"}) + "\n",
            encoding="utf-8",
        )
        (bdir / "dpo.jsonl").write_text(
            "\n".join(json.dumps(r) for r in [
                {"prompt": "d1", "chosen": "ok", "rejected": "bad_rej", "source": "multiturn_git_sandbox_grpo"},
                {"prompt": "holdout-b leak", "chosen": "x", "rejected": "y", "source": "dpo"},
            ]) + "\n",
            encoding="utf-8",
        )
        res = load_wave2_bundle_rows(bdir, max_train_rows=10, val_rows=1, max_neg_rows=5, seed=42)
        assert res["stats"]["blocked_holdout_canary"] == 3, res["stats"]
        assert res["stats"]["val_count"] == 1
        assert res["stats"]["neg_count"] == 1
        assert res["stats"]["anchor_train_count"] == 1
        for r in res["train_rows"]:
            if r["source"] in MULTITURN_SOURCES or r["source"] == "anchor_replay_buffer":
                assert r["weight"] == 2.5
            else:
                assert r["weight"] == 1.0

    # 4. Cosine warmup schedule bounds
    assert 0.0 < cosine_warmup_factor(0, 100) <= 1.0
    assert abs(cosine_warmup_factor(5, 100) - 1.0) < 1e-6
    assert abs(cosine_warmup_factor(100, 100) - 0.1) < 1e-6

    print("CEREWORLD_35B_V33_WAVE2_LOCAL_TRAINER_SELF_TEST_PASS wrong_acc=0")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="CereWorld-35B v3.3 Wave 2 Local GPU-0 Bit-Matched Trainer")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cerepack-dir", default=str(DEFAULT_CEREPACK_DIR))
    ap.add_argument("--bundle-dir", default=str(DEFAULT_BUNDLE_DIR))
    ap.add_argument("--out-adapter", default=str(DEFAULT_OUT_ADAPTER))
    ap.add_argument("--out-receipt", default=str(DEFAULT_OUT_RECEIPT))
    ap.add_argument("--max-train-rows", type=int, default=600)
    ap.add_argument("--val-rows", type=int, default=24)
    ap.add_argument("--max-neg-rows", type=int, default=128)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--pack-len", type=int, default=1536)
    ap.add_argument("--steps", type=int, default=96)
    ap.add_argument("--accum-steps", type=int, default=4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--lr", type=float, default=3.5e-5)
    ap.add_argument("--kl-beta", type=float, default=0.10)
    ap.add_argument("--max-response-chars", type=int, default=0)
    ap.add_argument("--exclude-task-ids", default="")
    ap.add_argument("--extra-rlvr-jsonl", default="")
    ap.add_argument("--neg-beta", type=float, default=0.04)
    ap.add_argument("--l2-anchor", type=float, default=1.5e-3)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--no-flex", action="store_true")
    ap.add_argument("--init-lora", default="")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        return run_self_test()
    receipt = run_training(args)
    return 0 if receipt.get("wrong_acc", 1) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
