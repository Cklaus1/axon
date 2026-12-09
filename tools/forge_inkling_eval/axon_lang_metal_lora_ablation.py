#!/usr/bin/env python3
"""Train `axon-lang-metal-lora` on Qwen3.5-4B (GPU 0 ONLY!) + clean 2x2 Ablation Matrix.

Trains a LoRA adapter on `/var/cache/axon-weightlab/Qwen3.5-4B@851bf6e8` from
`/var/lib/axon-forge/trainloop-intake/coding_reviewer_unified_sft.jsonl`
(rows with `wrong_acc == 0`, non-empty prompt/response, deterministic domain-balanced
train/val split across `axon_lang` / `metal` / `axon_lang_repair` / `metal_repair`) and runs a
quantitative 2x2 ablation on held-out `split == "val"` rows:

    |              | no TKG prefix          | +TKG prefix            |
    |--------------|------------------------|------------------------|
    | no LoRA      | base                   | base_plus_tkg          |
    | +LoRA        | base_plus_lora         | base_plus_tkg_plus_lora|

Safety guards (fail-closed):
  * `assert_gpu0_only(device)` refuses `cuda:1`, `gpu1`, and every GPU other than `cuda:0`/`cpu`.
  * Frozen baseline filenames (`axon_tools_perf_baseline.json`, `trainbench_baseline.json`,
    `trainbench_track_b_baseline.json`) are refused in any output path.
  * Zero raw secrets printed; zero network calls.
  * `--self-test` is 100% hermetic: no torch/transformers/peft import, no GPU, no network, < 1s.

`--run` executes live GPU-0 training + the 2x2 ablation and writes
`/var/lib/axon-forge/telemetry/AXON_LANG_METAL_2X2_ABLATION.json` (configurable via `--report-out`).
The adapter is saved to `--adapter-out` only when `base_plus_lora.val_loss < base.val_loss`.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ADAPTER_NAME = "axon-lang-metal-lora"
DEFAULT_SFT_JSONL = Path("/var/lib/axon-forge/trainloop-intake/coding_reviewer_unified_sft.jsonl")
DEFAULT_BASE_MODEL = Path("/var/cache/axon-weightlab/Qwen3.5-4B@851bf6e8")
DEFAULT_ADAPTER_OUT = Path("/var/lib/axon-forge/adapters/axon-lang-metal-lora")
DEFAULT_REPORT_OUT = Path("/var/lib/axon-forge/telemetry/AXON_LANG_METAL_2X2_ABLATION.json")
DEFAULT_DOMAINS = ("axon_lang", "metal", "axon_lang_repair", "metal_repair")

FORBIDDEN_GPU1_TOKENS = ("gpu1", "gpu-1", ":18307", "cere-t4", "prod-t4")
FROZEN_BASELINE_FILENAMES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)

# ---------------------------------------------------------------------------
# TKG cheat-sheet: compact (approx 350 tokens) surface Axon .ax + @metal reference
# injected as a system prefix for the `+TKG` ablation cells.
# ---------------------------------------------------------------------------
AXON_LANG_METAL_TKG_CONTEXT = """\
Axon surface cheat-sheet (.ax + @metal):
- Values are immutable by default; write `let mut x = 0` for mutable bindings. No null, no exceptions.
- `fn name(a: i64, b: &[u8]) -> Result<i64, AxonError> { ... }`; last expression of a block is its value; no trailing semicolon.
- `struct Point { x: f64, y: f64 }`, `enum Shape { Circle(f64), Square(f64) }`, and `enum Option<T> { Some(T), None }` / `enum Result<T, E> { Ok(T), Err(E) }` exist in the prelude.
- `match` must be exhaustive: `match s { Shape::Circle(r) => ..., Shape::Square(s) => ... }`.
- `?` propagates errors: `let v = step()?;`. Borrow slices as `&[T]`; string interpolation is `"{expr}"`.
- @metal(target = "x86_64" | "sm_120" | "gfx1151") marks the device kernel:
  fn kernel @metal(target = "sm_120")(...args) { ... } with opcodes
  `load.global.async` (prefetch), `await` (join), `lea_affine` (address math), `select` (branch-free blend).
- V1-V15 verifier invariants: V1 total purity (no hidden writes), V2 exhaustive match, V3 no null/exceptions,
  V4 borrow-correct `&[T]` slices, V5 sound arithmetic (no int overflow), V6 `Result` used for recoverable errors,
  V7 deterministic loops, V8 no unbounded allocation, V9 metal ops only inside @metal bodies,
  V10 all `load.global.async` must be `await`ed before use, V11 `lea_affine` stays in-bounds, V12
  `select` is side-effect free, V13 targets limited to x86_64/sm_120/gfx1151, V14 self-contained fn main() -> i64,
  V15 emits no panics (recover with Result)."""


# ---------------------------------------------------------------------------
# Safety guards
# ---------------------------------------------------------------------------
def assert_gpu0_only(device: str, extra: str = "") -> None:
    """Fail-closed GPU guard: allows only `cuda:0` (or `cpu`); refuses every other device."""
    dev = device.strip().lower()
    if dev in FORBIDDEN_GPU1_TOKENS or any(bad in dev for bad in FORBIDDEN_GPU1_TOKENS):
        raise ValueError(f"{ADAPTER_NAME} strictly refuses GPU 1 target: {device!r}")
    allowed = {"cuda:0", "cpu"}
    if dev not in allowed:
        raise ValueError(
            f"{ADAPTER_NAME} strictly allows cuda:0 or cpu only, got {device!r}"
        )


def assert_output_path_safe(path: Any) -> None:
    """Refuse frozen-baseline filenames in any output path (case-insensitive substring match)."""
    low = str(path).lower()
    for name in FROZEN_BASELINE_FILENAMES:
        if name in low:
            raise ValueError(
                f"Refusing frozen baseline path {str(path)!r}: filename {name!r} is reserved"
            )


# ---------------------------------------------------------------------------
# Prompt assembly
# ---------------------------------------------------------------------------
def build_axon_lang_metal_prompt(
    row: dict[str, Any], *, use_tkg: bool, tkg_context: str = AXON_LANG_METAL_TKG_CONTEXT
) -> dict[str, Any]:
    """Assemble the chat-style prompt for one SFT row, with or without the TKG system prefix.

    Returns `{"system", "user", "assistant", "full"}` where `full` is the exact
    `<|im_start|>`-framed text fed to the tokenizer.
    """
    base_system = (
        "<|im_start|>system\n/no_think\nYou are an Axon language expert. Write correct, compilable "
        "Axon (.ax) code and @metal device kernels. Statically typed, no null, no exceptions, "
        "exhaustive match, Option/Result replace null/exceptions, last expression of a block is "
        "its value, no semicolons.<|im_end|>\n<|im_start|>user\n"
    )
    if use_tkg:
        tkg = tkg_context.strip()
        system = base_system + f"{tkg}\n"
    else:
        system = base_system
    user = str(row.get("prompt") or "").strip()
    assistant = str(row.get("response") or "").strip()
    full = f"{system}{user}<|im_end|>\n<|im_start|>assistant\n{assistant}"
    return {"system": system, "user": user, "assistant": assistant, "full": full}


# ---------------------------------------------------------------------------
# Data loader
# ---------------------------------------------------------------------------
def load_sft_split(
    jsonl_path: Path | str,
    *,
    domains: tuple[str, ...] = DEFAULT_DOMAINS,
    max_train: int = 240,
    max_val: int = 40,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read the SFT JSONL, keep `wrong_acc == 0` rows with non-empty prompt+response, and

    deterministically balance the requested domains across `split == "train"` / `"val"`
    buckets (seeded shuffle inside each bucket), returning `(train_rows, val_rows)`.
    """
    path = Path(jsonl_path)
    if not path.is_file():
        raise FileNotFoundError(f"SFT corpus missing: {path}")
    wanted = set(domains)
    buckets: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    seen_hashes: set[str] = set()
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("split") not in ("train", "val"):
                continue
            if rec.get("domain") not in wanted:
                continue
            try:
                wrong_acc = int(rec.get("wrong_acc", 1))
            except (TypeError, ValueError):
                continue
            if wrong_acc != 0:
                continue
            prompt = str(rec.get("prompt") or "").strip()
            response = str(rec.get("response") or "").strip()
            if not prompt or not response:
                continue
            h = str(rec.get("hash") or "").strip()
            if h:
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
            buckets[str(rec["split"])].append(
                {"prompt": prompt, "response": response, "domain": str(rec["domain"])}
            )

    def balanced_sample(rows: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
        rng = random.Random(seed)
        by_dom: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_dom.setdefault(r["domain"], []).append(r)
        for dom in by_dom:
            rng.shuffle(by_dom[dom])
        out: list[dict[str, Any]] = []
        doms = [d for d in domains if d in by_dom]
        # round-robin across domains so the mix is domain-balanced, then seeded final shuffle
        idx = {d: 0 for d in doms}
        while len(out) < cap and doms:
            progressed = False
            for d in list(doms):
                if idx[d] < len(by_dom[d]):
                    out.append(by_dom[d][idx[d]])
                    idx[d] += 1
                    progressed = True
                    if len(out) >= cap:
                        break
            if not progressed:
                doms = [d for d in doms if idx[d] < len(by_dom[d])]
        rng.shuffle(out)
        return out

    train_rows = balanced_sample(buckets["train"], max_train)
    val_rows = balanced_sample(buckets["val"], max_val)
    return train_rows, val_rows


# ---------------------------------------------------------------------------
# 2x2 delta math
# ---------------------------------------------------------------------------
def compute_2x2_deltas(cells: dict[str, float]) -> dict[str, Any]:
    """Exact delta table for the 2x2 matrix (all inputs are teacher-forced NLL losses).

    `tkg_nll_drop`     = base.nll - base_plus_tkg.nll        (prefix effect, no LoRA)
    `lora_nll_drop`    = base.nll - base_plus_lora.nll       (LoRA effect, no TKG)
    `synergy_nll_drop` = (tkg_nll_drop + lora_nll_drop) - (base.nll - base_plus_tkg_plus_lora.nll)
                         positive => the two interventions compose super-additively.
    `ppl_ratio`        = exp(base.nll) / exp(base_plus_lora.nll)  (perplexity improvement ratio)
    """
    base = float(cells["base"])
    base_tkg = float(cells["base_plus_tkg"])
    base_lora = float(cells["base_plus_lora"])
    base_tkg_lora = float(cells["base_plus_tkg_plus_lora"])
    tkg_nll_drop = base - base_tkg
    lora_nll_drop = base - base_lora
    combo_nll_drop = base - base_tkg_lora
    synergy_nll_drop = combo_nll_drop - (tkg_nll_drop + lora_nll_drop)
    base_ppl = math.exp(base)
    base_lora_ppl = math.exp(base_lora)
    ppl_ratio = base_ppl / base_lora_ppl if base_lora_ppl > 0 else float("inf")
    return {
        "tkg_nll_drop": round(tkg_nll_drop, 6),
        "lora_nll_drop": round(lora_nll_drop, 6),
        "synergy_nll_drop": round(synergy_nll_drop, 6),
        "combo_nll_drop": round(combo_nll_drop, 6),
        "ppl_ratio": round(ppl_ratio, 6),
        "improved": bool(base_lora < base),
    }


def build_report(
    *,
    cells: dict[str, dict[str, Any]],
    deltas: dict[str, Any],
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    config: dict[str, Any],
    adapter_saved: bool,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the telemetry report (pure, JSON-serializable)."""
    dom_counts: dict[str, int] = {}
    for r in val_rows:
        dom_counts[str(r.get("domain"))] = dom_counts.get(str(r.get("domain")), 0) + 1
    report: dict[str, Any] = {
        "schema": "axon.axon_lang_metal_2x2_ablation/1",
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "adapter_name": ADAPTER_NAME,
        "config": config,
        "n_train_rows": len(train_rows),
        "n_val_rows": len(val_rows),
        "val_domain_counts": dom_counts,
        "cells": cells,
        "deltas": deltas,
        "adapter_saved": bool(adapter_saved),
    }
    if extra:
        report.update(extra)
    return report


def _domain_breakdown(
    per_row: list[dict[str, Any]], by_domain: dict[str, list[float]]
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for dom, losses in sorted(by_domain.items()):
        mean = sum(losses) / max(len(losses), 1)
        out[dom] = {"n": len(losses), "val_loss": round(mean, 6), "val_ppl": round(math.exp(mean), 6)}
    return out


# ---------------------------------------------------------------------------
# Live training + ablation (lazy heavy imports; --self-test never reaches here)
# ---------------------------------------------------------------------------
def train_and_ablate(
    *,
    sft_jsonl: Path = DEFAULT_SFT_JSONL,
    base_model_dir: Path = DEFAULT_BASE_MODEL,
    adapter_out: Path = DEFAULT_ADAPTER_OUT,
    report_out: Path = DEFAULT_REPORT_OUT,
    device: str = "cuda:0",
    domains: tuple[str, ...] = DEFAULT_DOMAINS,
    max_train: int = 160,
    max_val: int = 32,
    epochs: int = 2,
    rank: int = 8,
    grad_accum: int = 8,
    lr: float = 8e-5,
    max_seq_len: int = 768,
    seed: int = 42,
    tkg_context_file: Path | None = None,
) -> dict[str, Any]:
    """Train `axon-lang-metal-lora` on GPU 0 and run the quantitative 2x2 ablation."""
    assert_gpu0_only(device)
    assert_output_path_safe(adapter_out)
    assert_output_path_safe(report_out)

    # --- lazy heavy imports (hermetic self-test never loads these) ---
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore
    from peft import LoraConfig, get_peft_model  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    tkg_context = AXON_LANG_METAL_TKG_CONTEXT
    if tkg_context_file is not None:
        assert_output_path_safe(tkg_context_file)
        tkg_context = Path(tkg_context_file).read_text(encoding="utf-8")

    train_rows, val_rows = load_sft_split(
        sft_jsonl, domains=domains, max_train=max_train, max_val=max_val, seed=seed
    )
    if len(train_rows) < 8:
        raise ValueError(f"Need >= 8 balanced train rows, got {len(train_rows)}")
    if not val_rows:
        raise ValueError("Need >= 1 held-out val row for the 2x2 ablation")

    dev = torch.device(device)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    tok = AutoTokenizer.from_pretrained(str(base_model_dir), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else tok.pad_token_id

    base_model = AutoModelForCausalLM.from_pretrained(
        str(base_model_dir),
        torch_dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
        trust_remote_code=True,
    ).to(dev)
    base_model.config.use_cache = False
    if hasattr(base_model, "enable_input_require_grads"):
        base_model.enable_input_require_grads()
    if hasattr(base_model, "gradient_checkpointing_enable"):
        base_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.train()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    def _encode(row: dict[str, Any], *, use_tkg: bool) -> tuple[list[int], list[int]]:
        parts = build_axon_lang_metal_prompt(row, use_tkg=use_tkg, tkg_context=tkg_context)
        sys_ids = tok.encode(parts["system"], add_special_tokens=False)
        user_ids = tok.encode(parts["user"], add_special_tokens=False)
        mid_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
        ans_ids = tok.encode(parts["assistant"], add_special_tokens=False)
        if eos_id is not None:
            ans_ids = ans_ids + [eos_id]
        prefix_ids = sys_ids + user_ids + mid_ids
        # budget: reserve most of the window for the answer, truncate the user turn
        max_ans = max(32, int(max_seq_len * 0.55))
        ans = ans_ids[:max_ans]
        max_user = max(32, max_seq_len - len(sys_ids) - len(mid_ids) - len(ans))
        user = user_ids[:max_user]
        p_ids = sys_ids + user + mid_ids
        ids = p_ids + ans
        # label masking: only assistant tokens carry loss
        labels = [-100] * len(p_ids) + ans
        return ids, labels

    @torch.no_grad()
    def _teacher_forced_nll(row: dict[str, Any], *, use_tkg: bool) -> float:
        ids, labels = _encode(row, use_tkg=use_tkg)
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        y = torch.tensor([labels], dtype=torch.long, device=dev)
        # Use HuggingFace's built-in shifted causal-LM cross-entropy loss.
        loss = model(input_ids=x, labels=y).loss
        return float(loss.detach().item())

    def _evaluate_pair(*, lora_active: bool) -> dict[str, Any]:
        """Evaluate plain + TKG cells on held-out val rows with explicit LoRA state."""
        model.eval()
        k_plain = "base_plus_lora" if lora_active else "base"
        k_tkg = "base_plus_tkg_plus_lora" if lora_active else "base_plus_tkg"
        losses: dict[str, list[float]] = {k_plain: [], k_tkg: []}
        by_dom: dict[str, dict[str, list[float]]] = {k_plain: {}, k_tkg: {}}
        with torch.no_grad():
            for row in val_rows:
                dom = str(row.get("domain"))
                l_plain = _teacher_forced_nll(row, use_tkg=False)
                l_tkg = _teacher_forced_nll(row, use_tkg=True)
                losses[k_plain].append(l_plain)
                losses[k_tkg].append(l_tkg)
                by_dom[k_plain].setdefault(dom, []).append(l_plain)
                by_dom[k_tkg].setdefault(dom, []).append(l_tkg)
        cells_out: dict[str, Any] = {}
        for k, xs in losses.items():
            m = sum(xs) / max(len(xs), 1)
            cells_out[k] = {
                "val_loss": round(m, 6),
                "val_ppl": round(math.exp(min(m, 20.0)), 6),
                "n": len(xs),
                "by_domain": _domain_breakdown(xs, by_dom[k]),
            }
        return cells_out

    # ---- Phase 1: base + base_plus_tkg (LoRA disabled) ----
    model.disable_adapter_layers()
    pre_cells = _evaluate_pair(lora_active=False)
    model.enable_adapter_layers()

    # ---- Phase 2: deterministic-epoch LoRA training ----
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_rows) / grad_accum)
    total_steps = steps_per_epoch * epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1.0 + math.cos(math.pi * min(s / max(total_steps, 1), 1.0)))
    )
    t0 = time.perf_counter()
    seen = 0
    for _epoch in range(epochs):
        rng = random.Random(seed + _epoch)
        order = list(train_rows)
        rng.shuffle(order)
        model.train()
        opt.zero_grad(set_to_none=True)
        n_ord = len(order)
        for i, row in enumerate(order):
            ids, labels = _encode(row, use_tkg=False)
            x = torch.tensor([ids], dtype=torch.long, device=dev)
            y = torch.tensor([labels], dtype=torch.long, device=dev)
            loss = model(input_ids=x, labels=y).loss
            chunk_start = (i // grad_accum) * grad_accum
            window_size = min(grad_accum, n_ord - chunk_start)
            (loss / window_size).backward()
            seen += 1
            if (i + 1) % grad_accum == 0 or i == n_ord - 1:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                scheduler.step()
                opt.zero_grad(set_to_none=True)
    train_seconds = round(time.perf_counter() - t0, 2)

    # ---- Phase 3: base_plus_lora + base_plus_tkg_plus_lora (LoRA enabled) ----
    post_cells = _evaluate_pair(lora_active=True)
    cells = {**pre_cells, **post_cells}
    deltas = compute_2x2_deltas({k: v["val_loss"] for k, v in cells.items()})

    # ---- Phase 4: conditional adapter save + telemetry report ----
    adapter_saved = False
    if deltas["improved"]:
        assert_output_path_safe(adapter_out)
        adapter_out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(adapter_out))
        adapter_saved = True

    config = {
        "sft_jsonl": str(sft_jsonl),
        "base_model_dir": str(base_model_dir),
        "adapter_out": str(adapter_out),
        "report_out": str(report_out),
        "device": device,
        "domains": list(domains),
        "epochs": epochs,
        "rank": rank,
        "lora_alpha": rank * 2,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "grad_accum": grad_accum,
        "lr": lr,
        "max_seq_len": max_seq_len,
        "seed": seed,
        "trainable_params": int(trainable),
        "total_steps": int(total_steps),
        "tkg_context_tokens_approx": len(tkg_context.split()),
    }
    report = build_report(
        cells=cells,
        deltas=deltas,
        train_rows=train_rows,
        val_rows=val_rows,
        config=config,
        adapter_saved=adapter_saved,
        extra={"train_seconds": train_seconds, "optimizer": "AdamW", "scheduler": "cosine"},
    )
    assert_output_path_safe(report_out)
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Self-test (100% hermetic: no torch/transformers/peft, no GPU, no network)
# ---------------------------------------------------------------------------
def _run_self_test() -> dict[str, Any]:
    import tempfile

    checks: dict[str, bool] = {}

    # 1. GPU guard: refuse every non-cuda:0/cpu device; accept cuda:0/cpu only
    for bad in ("cuda:1", "gpu1", "cuda:2", "gpu-1", "cuda:01", "cuda:10"):
        try:
            assert_gpu0_only(bad)
            checks[f"gpu_reject_{bad}"] = False
        except ValueError:
            checks[f"gpu_reject_{bad}"] = True
    for good in ("cuda:0", "cpu"):
        try:
            assert_gpu0_only(good)
            checks[f"gpu_accept_{good}"] = True
        except ValueError:
            checks[f"gpu_accept_{good}"] = False

    # 2. Frozen baseline path guard
    frozen_ok = True
    for name in FROZEN_BASELINE_FILENAMES:
        try:
            assert_output_path_safe(f"/var/lib/axon-forge/telemetry/{name}")
            frozen_ok = False
        except ValueError:
            pass
    try:
        assert_output_path_safe("/var/lib/axon-forge/telemetry/AXON_LANG_METAL_2X2_ABLATION.json")
    except ValueError:
        frozen_ok = False
    checks["frozen_baseline_guard"] = frozen_ok

    # 3. Balanced deterministic load_sft_split on a temp JSONL
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "synthetic_sft.jsonl"
        rows: list[dict[str, Any]] = []
        doms = list(DEFAULT_DOMAINS)
        for split, n_per in (("train", 9), ("val", 4)):
            for di, dom in enumerate(doms):
                for k in range(n_per):
                    rows.append(
                        {
                            "domain": dom,
                            "hash": f"{split}-{dom}-{k}",
                            "split": split,
                            "wrong_acc": 0,
                            "prompt": f"prompt {dom} {split} {k}",
                            "response": f"fn main() -> i64 {{ {dom}{k} }}",
                        }
                    )
        # noise rows that MUST be filtered: wrong_acc>0, empty prompt, off-domain, bad split
        rows.append({**rows[0], "hash": "bad-wa", "wrong_acc": 1})
        rows.append({**rows[0], "hash": "bad-empty", "prompt": "  "})
        rows.append({**rows[0], "hash": "bad-dom", "domain": "micode_coding"})
        rows.append({**rows[0], "hash": "bad-split", "split": "test"})
        tmp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        tr1, va1 = load_sft_split(tmp, max_train=24, max_val=16, seed=42)
        tr2, va2 = load_sft_split(tmp, max_train=24, max_val=16, seed=42)
        checks["load_deterministic"] = tr1 == tr2 and va1 == va2
        bad_hashes = {"bad-wa", "bad-empty", "bad-dom", "bad-split"}
        checks["load_noise_filtered"] = (
            len(tr1) == 24
            and len(va1) == 16
            and not any(r.get("hash") in bad_hashes for r in tr1 + va1)
        )
        tr_dom_counts = sorted({r["domain"] for r in tr1})
        va_dom_counts = sorted({r["domain"] for r in va1})
        checks["load_domains_present"] = (
            tr_dom_counts == sorted(doms) and va_dom_counts == sorted(doms)
        )
        # round-robin balance: per-domain counts differ by at most 1
        def per_dom(rs: list[dict[str, Any]]) -> dict[str, int]:
            out: dict[str, int] = {}
            for r in rs:
                out[r["domain"]] = out.get(r["domain"], 0) + 1
            return out

        tr_pd = per_dom(tr1)
        checks["load_balanced_train"] = max(tr_pd.values()) - min(tr_pd.values()) <= 1
        va_pd = per_dom(va1)
        checks["load_balanced_val"] = max(va_pd.values()) - min(va_pd.values()) <= 1
        # cap enforcement
        tr3, va3 = load_sft_split(tmp, max_train=6, max_val=3, seed=7)
        checks["load_caps_respected"] = len(tr3) == 6 and len(va3) == 3
        # seed sensitivity: a different seed must reorder (not merely resample) rows
        tr_other, _ = load_sft_split(tmp, max_train=24, max_val=16, seed=99)
        checks["load_seed_shuffles"] = tr_other != tr1

    # 4. 2x2 delta math (base=3.0, +tkg=2.6 -> 0.4, +lora=2.2 -> 0.8, +both=1.6 -> 1.4, synergy=+0.2)
    cells = {"base": 3.0, "base_plus_tkg": 2.6, "base_plus_lora": 2.2, "base_plus_tkg_plus_lora": 1.6}
    d = compute_2x2_deltas(cells)
    checks["delta_tkg"] = math.isclose(d["tkg_nll_drop"], 0.4, rel_tol=1e-5)
    checks["delta_lora"] = math.isclose(d["lora_nll_drop"], 0.8, rel_tol=1e-5)
    checks["delta_synergy"] = math.isclose(d["synergy_nll_drop"], 0.2, rel_tol=1e-5)
    checks["delta_ppl_ratio"] = math.isclose(
        d["ppl_ratio"], math.exp(0.8), rel_tol=1e-5
    )
    checks["delta_improved"] = d["improved"] is True
    d_bad = compute_2x2_deltas(
        {"base": 2.0, "base_plus_tkg": 2.0, "base_plus_lora": 2.5, "base_plus_tkg_plus_lora": 2.5}
    )
    checks["delta_not_improved"] = d_bad["improved"] is False

    # 5. Prompt assembly with/without TKG
    row = {"prompt": "Write a kernel.", "response": "fn main() -> i64 { 0 }"}
    p_plain = build_axon_lang_metal_prompt(row, use_tkg=False)
    p_tkg = build_axon_lang_metal_prompt(row, use_tkg=True)
    checks["prompt_no_tkg"] = (
        AXON_LANG_METAL_TKG_CONTEXT.splitlines()[0] not in p_plain["system"]
        and "load.global.async" not in p_plain["system"]
    )
    checks["prompt_with_tkg"] = (
        "load.global.async" in p_tkg["system"]
        and "gfx1151" in p_tkg["system"]
        and len(p_tkg["system"]) > len(p_plain["system"])
    )
    checks["prompt_preserves_row"] = (
        p_plain["user"] == row["prompt"]
        and p_plain["assistant"] == row["response"]
        and "<|im_start|>assistant" in p_plain["full"]
    )
    tkg_words = len(AXON_LANG_METAL_TKG_CONTEXT.split())
    checks["tkg_approx_tokens"] = 150 <= tkg_words <= 900

    ok = all(checks.values())
    return {"schema": "axon.axon_lang_metal_2x2_ablation/selftest/1", "ok": ok, "WrongAcc": 0, "checks": checks}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=f"Train {ADAPTER_NAME} on Qwen3.5-4B (GPU 0 only) + 2x2 TKG/LoRA ablation"
    )
    ap.add_argument("--self-test", action="store_true", help="hermetic test suite (no GPU, no network)")
    ap.add_argument("--run", action="store_true", help="live GPU-0 training + 2x2 ablation")
    ap.add_argument("--sft-jsonl", type=Path, default=DEFAULT_SFT_JSONL)
    ap.add_argument("--base-model", type=Path, default=DEFAULT_BASE_MODEL)
    ap.add_argument("--adapter-out", type=Path, default=DEFAULT_ADAPTER_OUT)
    ap.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_OUT)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--domains", default=",".join(DEFAULT_DOMAINS))
    ap.add_argument("--max-train", type=int, default=240)
    ap.add_argument("--max-val", type=int, default=40)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--max-seq-len", type=int, default=768)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tkg-context-file", type=Path, default=None, help="override the built-in TKG cheat-sheet")
    args = ap.parse_args(argv)

    if args.self_test:
        out = _run_self_test()
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0 if out["ok"] else 1

    if not args.run:
        ap.error("Pass --self-test or --run")

    # --run defaults per spec: cuda:0, 2 epochs, 160/32 rows, rank 8, grad accum 8, lr 8e-5, 768
    if argv is None:
        pass  # argparse already applied explicit flags
    domains = tuple(d.strip() for d in str(args.domains).split(",") if d.strip())
    report = train_and_ablate(
        sft_jsonl=args.sft_jsonl,
        base_model_dir=args.base_model,
        adapter_out=args.adapter_out,
        report_out=args.report_out,
        device=args.device,
        domains=domains,
        max_train=args.max_train,
        max_val=args.max_val,
        epochs=args.epochs,
        rank=args.rank,
        grad_accum=args.grad_accum,
        lr=args.lr,
        max_seq_len=args.max_seq_len,
        seed=args.seed,
        tkg_context_file=args.tkg_context_file,
    )
    # never echo raw prompts/responses (secrets hygiene): summary only
    summary = {
        "ok": True,
        "adapter_saved": report["adapter_saved"],
        "deltas": report["deltas"],
        "val_losses": {k: v["val_loss"] for k, v in report["cells"].items()},
        "report_out": str(args.report_out),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())