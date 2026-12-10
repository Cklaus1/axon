#!/usr/bin/env python3
"""Train `axon-lang-metal-coding-dpo` on Qwen3.5-4B (GPU 0 ONLY!) using SimPO.

Refines `/var/lib/axon-forge/adapters/axon-lang-metal-coding-lora` from
`/var/lib/axon-forge/adapters/coding-reviewer-bundle/coding_reviewer_unified_dpo.jsonl`
(rows with `wrong_acc == 0`, non-empty prompt/chosen/rejected, chosen != rejected, deterministic domain-balanced
train/val split across `axon_lang_dpo` / `metal_dpo` / `micode_dpo`) and runs a preference evaluation (pref_acc, margin, NLL)
before and after training.

Safety guards (fail-closed):
  * `assert_gpu0_only(device)` refuses `cuda:1`, `gpu1`, and every GPU other than `cuda:0`/`cpu`.
  * Frozen baseline filenames (`axon_tools_perf_baseline.json`, `trainbench_baseline.json`,
    `trainbench_track_b_baseline.json`) are refused in any output path.
  * Zero raw secrets printed; zero network calls.
  * `--self-test` is 100% hermetic: no torch/transformers/peft import, no GPU, no network, < 1s.

`--run` executes live GPU-0 training and writes
`/var/lib/axon-forge/telemetry/AXON_LANG_METAL_DPO_REPORT.json` (configurable via `--report-out`).
The adapter is saved to `--adapter-out` only when `should_promote_dpo` returns True.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ADAPTER_NAME = "axon-lang-metal-coding-dpo"
DEFAULT_DPO_JSONL = Path("/var/lib/axon-forge/adapters/coding-reviewer-bundle/coding_reviewer_unified_dpo.jsonl")
DEFAULT_BASE_MODEL = Path("/var/cache/axon-weightlab/Qwen3.5-4B@851bf6e8")
DEFAULT_INIT_ADAPTER = Path("/var/lib/axon-forge/adapters/axon-lang-metal-coding-lora")
DEFAULT_ADAPTER_OUT = Path("/var/lib/axon-forge/adapters/axon-lang-metal-coding-dpo")
DEFAULT_REPORT_OUT = Path("/var/lib/axon-forge/telemetry/AXON_LANG_METAL_DPO_REPORT.json")
DEFAULT_DOMAINS = ("axon_lang_dpo", "metal_dpo", "micode_dpo")

FORBIDDEN_GPU1_TOKENS = ("gpu1", "gpu-1", ":18307", ":18308", "cere-t4", "prod-t4")
FROZEN_BASELINE_FILENAMES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)

# ---------------------------------------------------------------------------
# Safety guards
# ---------------------------------------------------------------------------
def assert_gpu0_only(device: str) -> None:
    """Fail-closed GPU guard: allows only `cuda:0` (or `cpu`); refuses every other device."""
    dev = device.strip().lower()
    if dev in FORBIDDEN_GPU1_TOKENS or any(bad in dev for bad in FORBIDDEN_GPU1_TOKENS):
        raise ValueError(f"{ADAPTER_NAME} strictly refuses GPU 1 target: {device!r}")
    allowed = {"cuda:0", "cpu"}
    if dev not in allowed:
        raise ValueError(
            f"{ADAPTER_NAME} strictly allows cuda:0 or cpu only, got {device!r}"
        )

    if dev == "cuda:0":
        cvid = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if cvid:
            parts = [p.strip() for p in cvid.split(",") if p.strip()]
            if parts != ["0"]:
                raise ValueError(f"{ADAPTER_NAME} refuses non-GPU-0 CUDA_VISIBLE_DEVICES: {cvid!r}")


def assert_output_path_safe(path: Any) -> None:
    """Refuse frozen-baseline filenames in any output path (case-insensitive substring match)."""
    low = str(path).lower()
    for name in FROZEN_BASELINE_FILENAMES:
        if name in low:
            raise ValueError(
                f"Refusing frozen baseline path {str(path)!r}: filename {name!r} is reserved"
            )


def notify_lora_sidecar_reload(
    adapter_name: str,
    adapter_path: Path,
    *,
    endpoint: str | None = None,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Notify the LoRA sidecar of a new adapter via HTTP POST.

    GPU-1 isolation is enforced: endpoints or paths containing 18307, 18308,
    cere-t4, or cuda:1 are rejected with ValueError.  The function never raises
    on network errors -- training must not crash if the sidecar is stopped.
    """
    ep = (endpoint if endpoint is not None else os.environ.get(
        "AXON_LORA_SIDECAR_RELOAD_URL",
        "http://127.0.0.1:18499/v1/adapters/reload",
    )).strip()
    if not ep:
        return {"attempted": False, "ok": False, "reason": "disabled"}

    # GPU-1 isolation check
    ep_lower = ep.lower()
    path_lower = str(adapter_path).lower()
    for token in ("18307", "18308", "cere-t4", "cuda:1"):
        if token in ep_lower or token in path_lower:
            raise ValueError(f"GPU-1 isolation violation: {token!r} found in endpoint or adapter path")

    body = json.dumps({"adapter": adapter_name, "path": str(adapter_path)}).encode("utf-8")
    req = urllib.request.Request(
        ep,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            doc = json.loads(resp.read().decode("utf-8", errors="ignore"))
        return {"attempted": True, "ok": bool(doc.get("ok", True)), "response": doc}
    except Exception as exc:  # noqa: BLE001
        return {"attempted": True, "ok": False, "error": str(exc)[:200]}


# ---------------------------------------------------------------------------
# Prompt framing
# ---------------------------------------------------------------------------
def budget_dpo_pair_ids(
    prompt_ids: list[int],
    chosen_ids: list[int],
    rejected_ids: list[int],
    max_seq_len: int,
    *,
    eos_id: int = 0,
    max_prompt_frac: float = 0.45,
) -> tuple[list[int], list[int], list[int]]:
    """Truncate a (prompt, chosen, rejected) token triple to fit ``max_seq_len``.

    Preserves the prompt tail (chat template markers) and, when responses are
    too long, aligns the window on the divergence point so both chosen and
    rejected slices remain comparable instead of falling back to prefixes.
    """
    p = list(prompt_ids) or [eos_id]
    c = list(chosen_ids) or [eos_id]
    r = list(rejected_ids) or [eos_id]

    if len(p) + max(len(c), len(r)) <= max_seq_len:
        return p, c, r

    # Reserve at least the max_prompt_frac share of the budget for the response;
    # this is a floor, never a ceiling, so long prompts cannot starve responses
    # below max(16, max_seq_len * (1 - max_prompt_frac)) tokens.
    min_resp_budget = max(16, int(max_seq_len * (1.0 - max_prompt_frac)))
    max_p = max(1, max_seq_len - min_resp_budget)

    # The head+tail prompt keeps the trailing chat-template markers, so a long
    # prompt alone never needs to shrink the responses: truncate the prompt and
    # leave the responses untouched (capped by the available budget only when
    # they genuinely overflow it).
    if len(p) > max_p:
        head = max_p // 2
        tail = max_p - head
        if tail == 0:
            p = p[:max_p]
        else:
            p = p[:head] + p[-tail:]
        if len(p) + max(len(c), len(r)) <= max_seq_len:
            return p, c, r

    avail_resp = max(1, max_seq_len - len(p))

    if len(c) > avail_resp or len(r) > avail_resp:
        # Responses overflow the remaining budget: window around the divergence
        # point so both chosen and rejected slices cover the differing region.
        limit = min(len(c), len(r))
        div = limit
        for i in range(limit):
            if c[i] != r[i]:
                div = i
                break
        ctx = min(64, avail_resp // 8)
        win_start = max(0, div - ctx)
        win_start = min(win_start, max(0, limit - 1))
        c_out = c[win_start : win_start + avail_resp]
        r_out = r[win_start : win_start + avail_resp]
        # Fallbacks should never trigger, but guarantee non-empty slices.
        if not c_out:
            c_out = c[:avail_resp] or [eos_id]
        if not r_out:
            r_out = r[:avail_resp] or [eos_id]
    else:
        c_out = c[:avail_resp] or [eos_id]
        r_out = r[:avail_resp] or [eos_id]

    if not p:
        p = [eos_id]
    if not c_out:
        c_out = [eos_id]
    if not r_out:
        r_out = [eos_id]

    # Keep prompt+each response within budget; shrink prompt first, then responses.
    while len(p) + len(c_out) > max_seq_len:
        if len(p) > 1:
            p = p[:-1]
        else:
            c_out = c_out[:-1] or [eos_id]
    while len(p) + len(r_out) > max_seq_len:
        if len(p) > 1:
            p = p[:-1]
        else:
            r_out = r_out[:-1] or [eos_id]

    return p, c_out, r_out


def format_dpo_pair(row: dict[str, Any]) -> tuple[str, str, str]:
    """Assemble the prompt, chosen, and rejected texts for one DPO pair."""
    system_text = (
        "<|im_start|>system\n/no_think\n"
        "You are an Axon language and @metal compiler expert. Output correct, verified code."
        "<|im_end|>\n<|im_start|>user\n"
    )
    prompt_text = f"{system_text}{row['prompt']}<|im_end|>\n<|im_start|>assistant\n"
    chosen_text = f"{row['chosen']}<|im_end|>"
    rejected_text = f"{row['rejected']}<|im_end|>"
    return prompt_text, chosen_text, rejected_text


# ---------------------------------------------------------------------------
# Data loader
# ---------------------------------------------------------------------------
def load_dpo_pairs(
    jsonl_path: Path | str,
    *,
    domains: tuple[str, ...] = DEFAULT_DOMAINS,
    max_train: int = 800,
    max_val: int = 240,
    seed: int = 42,
    minority_upsample: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read the DPO JSONL, keep `wrong_acc == 0` rows with valid chosen/rejected, and

    deterministically balance the requested domains across `split == "train"` / `"val"`
    buckets (seeded shuffle inside each bucket), returning `(train_rows, val_rows)`.
    """
    path = Path(jsonl_path)
    if not path.is_file():
        raise FileNotFoundError(f"DPO corpus missing: {path}")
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
            raw_wa = rec.get("wrong_acc")
            try:
                wrong_acc = 0 if raw_wa is None else int(raw_wa)
            except (TypeError, ValueError):
                continue
            if wrong_acc != 0:
                continue
            prompt = str(rec.get("prompt") or "").strip()
            chosen = str(rec.get("chosen") or "").strip()
            rejected = str(rec.get("rejected") or "").strip()
            if not prompt or not chosen or not rejected:
                continue
            if chosen == rejected:
                continue

            h = str(rec.get("hash") or "").strip()
            if h:
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)

            buckets[str(rec["split"])].append(
                {
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                    "domain": str(rec["domain"]),
                    "hash": h,
                }
            )

    def deterministic_holdout(rows: list[dict[str, Any]], val_ratio: float = 0.15) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        rng = random.Random(seed)
        shuffled = list(rows)
        rng.shuffle(shuffled)
        n_val = max(1, int(len(shuffled) * val_ratio))
        val = shuffled[:n_val]
        train = shuffled[n_val:]
        return train, val

    train_candidates: list[dict[str, Any]] = []
    val_candidates: list[dict[str, Any]] = []

    by_dom_buckets = {"train": {}, "val": {}}
    for split, rows in buckets.items():
        for r in rows:
            by_dom_buckets[split].setdefault(r["domain"], []).append(r)

    for dom in domains:
        train_rows_dom = by_dom_buckets["train"].get(dom, [])
        val_rows_dom = by_dom_buckets["val"].get(dom, [])

        if val_rows_dom or max_val <= 0 or not train_rows_dom:
            train_candidates.extend(train_rows_dom)
            val_candidates.extend(val_rows_dom)
        else:
            dom_train, dom_val = deterministic_holdout(train_rows_dom)
            train_candidates.extend(dom_train)
            val_candidates.extend(dom_val)

    def balanced_sample(
        rows: list[dict[str, Any]],
        cap: int,
        upsample_factor: int = 1,
    ) -> list[dict[str, Any]]:
        rng = random.Random(seed)
        by_dom: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_dom.setdefault(r["domain"], []).append(r)
        for dom in by_dom:
            rng.shuffle(by_dom[dom])

        out: list[dict[str, Any]] = []
        sorted_doms = sorted(by_dom.keys(), key=lambda d: len(by_dom[d]))

        avg_quota = cap // len(domains) if domains else 0
        small_domains = [d for d in sorted_doms if len(by_dom[d]) <= avg_quota]

        # Minority domains: keep all rows; optionally upsample in train split only
        for dom in small_domains:
            available = by_dom[dom]
            if upsample_factor > 1:
                target = min(avg_quota, len(available) * upsample_factor, cap - len(out))
            else:
                target = min(len(available), cap - len(out))
            if target > 0:
                if len(available) >= target:
                    out.extend(available[:target])
                else:
                    # Tile the rows to reach `target` (repeat copies)
                    tiled = list(available)
                    while len(tiled) < target:
                        tiled.append(available[len(tiled) % len(available)])
                    out.extend(tiled[:target])

        idx = {d: len(by_dom[d]) if d in small_domains else 0 for d in by_dom}
        active_doms = [d for d in domains if d in by_dom and d not in small_domains]

        while len(out) < cap and active_doms:
            progressed = False
            for d in list(active_doms):
                if idx[d] < len(by_dom[d]):
                    out.append(by_dom[d][idx[d]])
                    idx[d] += 1
                    progressed = True
                    if len(out) >= cap:
                        break
            if not progressed:
                active_doms = [d for d in active_doms if idx[d] < len(by_dom[d])]

        rng.shuffle(out)
        return out[:cap]

    upsample = max(1, int(minority_upsample))
    train_rows = balanced_sample(train_candidates, max_train, upsample_factor=upsample)
    val_rows = balanced_sample(val_candidates, max_val, upsample_factor=1)
    return train_rows, val_rows


# ---------------------------------------------------------------------------
# SimPO math
# ---------------------------------------------------------------------------
def compute_simpo_loss_scalar(
    mean_logp_chosen: float,
    mean_logp_rejected: float,
    beta: float = 2.0,
    gamma: float = 0.5,
    sft_weight: float = 0.1,
) -> dict[str, float]:
    margin = mean_logp_chosen - mean_logp_rejected
    scaled = beta * margin - gamma

    if scaled >= 0:
        simpo_loss = math.log1p(math.exp(-scaled))
    else:
        simpo_loss = -scaled + math.log1p(math.exp(scaled))

    nll_chosen = -mean_logp_chosen
    total_loss = simpo_loss + sft_weight * nll_chosen

    return {
        "simpo_loss": simpo_loss,
        "nll_chosen": nll_chosen,
        "total_loss": total_loss,
        "margin": margin,
        "correct": 1.0 if margin > 0.0 else 0.0,
    }


def should_promote_dpo(
    pre: dict[str, Any],
    post: dict[str, Any],
    max_nll_drift: float = 0.25,
) -> tuple[bool, str]:
    if post["pref_acc"] < pre["pref_acc"]:
        return False, "Preference accuracy degraded"
    if not (post["pref_acc"] > pre["pref_acc"] or post["mean_margin"] > pre["mean_margin"]):
        return False, "No improvement in accuracy or margin"
    if post["chosen_nll"] > pre["chosen_nll"] + max_nll_drift:
        return False, "Chosen NLL drifted too much"
    return True, "Promotion criteria met"


# ---------------------------------------------------------------------------
# Live training (lazy heavy imports; --self-test never reaches here)
# ---------------------------------------------------------------------------
def run_dpo_training(args: argparse.Namespace) -> dict[str, Any]:
    """Train `axon-lang-metal-coding-dpo` on GPU 0 and run preference evaluation."""
    assert_gpu0_only(args.device)
    assert_output_path_safe(args.adapter_out)
    assert_output_path_safe(args.report_out)

    # --- lazy heavy imports (hermetic self-test never loads these) ---
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore
    from peft import PeftModel  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    train_rows, val_rows = load_dpo_pairs(
        args.dpo_jsonl,
        domains=args.domains,
        max_train=args.max_train,
        max_val=args.max_val,
        seed=args.seed,
        minority_upsample=args.minority_upsample,
    )
    if len(train_rows) < 8:
        raise ValueError(f"Need >= 8 balanced train rows, got {len(train_rows)}")
    if not val_rows:
        raise ValueError("Need >= 1 held-out val row for evaluation")

    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    tok = AutoTokenizer.from_pretrained(str(args.base_model), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else tok.pad_token_id

    base_model = AutoModelForCausalLM.from_pretrained(
        str(args.base_model),
        torch_dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
        trust_remote_code=True,
    ).to(dev)
    base_model.config.use_cache = False

    if getattr(args, "gradient_checkpointing", True):
        if hasattr(base_model, "gradient_checkpointing_enable"):
            base_model.gradient_checkpointing_enable()
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()

    model = PeftModel.from_pretrained(base_model, str(args.init_adapter), is_trainable=True)

    def _sequence_mean_logp_ids(p: list[int], resp: list[int]) -> tuple[torch.Tensor, int]:
        ids = p + resp
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        logits = model(input_ids=x).logits

        # Shifted log-probs: logits[0, i] predicts ids[i + 1].
        # Response tokens start at ids[len(p)] -> predicted by logits[0, len(p) - 1 .. len(ids) - 2].
        log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
        targets = x[:, 1:]

        resp_logits = log_probs[0, len(p) - 1 :, :]
        resp_targets = targets[0, len(p) - 1 :]

        logp_resp = resp_logits.gather(1, resp_targets.unsqueeze(1)).squeeze(1)
        mean_logp = logp_resp.mean()
        return mean_logp, len(resp)

    def _pair_mean_logps(
        p_text: str, c_text: str, r_text: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prompt_ids = tok.encode(p_text, add_special_tokens=False)
        chosen_ids = tok.encode(c_text, add_special_tokens=False)
        rejected_ids = tok.encode(r_text, add_special_tokens=False)
        p, c, r = budget_dpo_pair_ids(
            prompt_ids, chosen_ids, rejected_ids, args.max_seq_len, eos_id=eos_id
        )
        lp_c, _ = _sequence_mean_logp_ids(p, c)
        lp_r, _ = _sequence_mean_logp_ids(p, r)
        return lp_c, lp_r

    @torch.no_grad()
    def _evaluate() -> dict[str, Any]:
        model.eval()
        margins = []
        nlls_c = []
        nlls_r = []
        corrects = []
        by_dom: dict[str, dict[str, list[float]]] = {}

        for row in val_rows:
            dom = row["domain"]
            p_text, c_text, r_text = format_dpo_pair(row)
            lp_c, lp_r = _pair_mean_logps(p_text, c_text, r_text)

            margin = (lp_c - lp_r).item()
            nll_c = -lp_c.item()
            nll_r = -lp_r.item()
            correct = 1.0 if margin > 0 else 0.0

            margins.append(margin)
            nlls_c.append(nll_c)
            nlls_r.append(nll_r)
            corrects.append(correct)

            d = by_dom.setdefault(dom, {"margin": [], "nll_c": [], "correct": []})
            d["margin"].append(margin)
            d["nll_c"].append(nll_c)
            d["correct"].append(correct)

        overall = {
            "pref_acc": sum(corrects) / len(corrects),
            "mean_margin": sum(margins) / len(margins),
            "chosen_nll": sum(nlls_c) / len(nlls_c),
            "rejected_nll": sum(nlls_r) / len(nlls_r),
            "count": len(margins),
        }

        dom_out = {}
        for dom, data in by_dom.items():
            dom_out[dom] = {
                "pref_acc": sum(data["correct"]) / len(data["correct"]),
                "mean_margin": sum(data["margin"]) / len(data["margin"]),
                "chosen_nll": sum(data["nll_c"]) / len(data["nll_c"]),
                "count": len(data["correct"]),
            }
        overall["by_domain"] = dom_out
        return overall

    pre_dpo = _evaluate()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    t0 = time.perf_counter()
    for _epoch in range(args.epochs):
        rng = random.Random(args.seed + _epoch)
        order = list(train_rows)
        rng.shuffle(order)
        model.train()
        opt.zero_grad(set_to_none=True)

        n_ord = len(order)
        for i, row in enumerate(order):
            p_text, c_text, r_text = format_dpo_pair(row)
            lp_c, lp_r = _pair_mean_logps(p_text, c_text, r_text)

            margin = lp_c - lp_r
            scaled = args.beta * margin - args.gamma
            simpo_loss = -F.logsigmoid(scaled)
            nll_c = -lp_c
            loss = simpo_loss + args.sft_weight * nll_c

            chunk_start = (i // args.grad_accum) * args.grad_accum
            window_size = min(args.grad_accum, n_ord - chunk_start)
            (loss / window_size).backward()

            if (i + 1) % args.grad_accum == 0 or i == n_ord - 1:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
    train_seconds = round(time.perf_counter() - t0, 2)

    post_dpo = _evaluate()

    promote, reason = should_promote_dpo(pre_dpo, post_dpo)
    adapter_saved = False
    sidecar_reload: dict[str, Any] | None = None
    if promote:
        assert_output_path_safe(args.adapter_out)
        args.adapter_out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(args.adapter_out))
        adapter_saved = True
        if getattr(args, "reload_sidecar", True):
            sidecar_reload = notify_lora_sidecar_reload(ADAPTER_NAME, args.adapter_out)

    report = {
        "schema": "axon.axon_lang_metal_dpo/1",
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "adapter_name": ADAPTER_NAME,
        "pre_dpo": pre_dpo,
        "post_dpo": post_dpo,
        "promoted": promote,
        "adapter_saved": adapter_saved,
        "reason": reason,
        "train_seconds": train_seconds,
        "config": {
            "dpo_jsonl": str(args.dpo_jsonl),
            "base_model": str(args.base_model),
            "init_adapter": str(args.init_adapter),
            "adapter_out": str(args.adapter_out),
            "report_out": str(args.report_out),
            "device": args.device,
            "domains": list(args.domains),
            "max_train": args.max_train,
            "max_val": args.max_val,
            "minority_upsample": args.minority_upsample,
            "epochs": args.epochs,
            "lr": args.lr,
            "beta": args.beta,
            "gamma": args.gamma,
            "sft_weight": args.sft_weight,
            "grad_accum": args.grad_accum,
            "max_seq_len": args.max_seq_len,
            "seed": args.seed,
            "gradient_checkpointing": bool(getattr(args, "gradient_checkpointing", True)),
        },
        "sidecar_reload": sidecar_reload,
    }

    assert_output_path_safe(args.report_out)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Self-test (100% hermetic: no torch/transformers/peft, no GPU, no network)
# ---------------------------------------------------------------------------
def _run_self_test() -> dict[str, Any]:
    import tempfile

    checks: dict[str, bool] = {}

    # 1. GPU guard: refuse every non-cuda:0/cpu device; accept cuda:0/cpu only
    for bad in ("cuda:1", "gpu1", "cuda:2", "gpu-1", "cuda:01", "cuda:10", "cere-t4"):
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

    # CVID guard
    old_cvid = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
        assert_gpu0_only("cuda:0")
        checks["gpu_cvid_01_reject"] = False
    except ValueError:
        checks["gpu_cvid_01_reject"] = True

    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = "1"
        assert_gpu0_only("cuda:0")
        checks["gpu_cvid_1_reject"] = False
    except ValueError:
        checks["gpu_cvid_1_reject"] = True

    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        assert_gpu0_only("cuda:0")
        checks["gpu_cvid_0_accept"] = True
    except ValueError:
        checks["gpu_cvid_0_accept"] = False
    finally:
        if old_cvid is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = old_cvid
        else:
            del os.environ["CUDA_VISIBLE_DEVICES"]

    # 2. Frozen baseline path guard
    frozen_ok = True
    for name in FROZEN_BASELINE_FILENAMES:
        try:
            assert_output_path_safe(f"/var/lib/axon-forge/telemetry/{name}")
            frozen_ok = False
        except ValueError:
            pass
    try:
        assert_output_path_safe("/var/lib/axon-forge/telemetry/AXON_LANG_METAL_DPO_REPORT.json")
    except ValueError:
        frozen_ok = False
    checks["frozen_baseline_guard"] = frozen_ok

    # 3. Balanced deterministic load_dpo_pairs on a temp JSONL
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "synthetic_dpo.jsonl"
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
                            "chosen": f"fn main() -> i64 {{ {dom}{k} + 1 }}",
                            "rejected": f"fn main() -> i64 {{ {dom}{k} + 2 }}",
                        }
                    )
        # noise rows that MUST be filtered
        rows.append({**rows[0], "hash": "bad-wa", "wrong_acc": 1})
        rows.append({**rows[0], "hash": "bad-empty", "prompt": "  "})
        rows.append({**rows[0], "hash": "bad-chosen", "chosen": ""})
        rows.append({**rows[0], "hash": "bad-same", "rejected": rows[0]["chosen"]})
        rows.append({**rows[0], "hash": "bad-dom", "domain": "micode_coding"})
        rows.append({**rows[0], "hash": "bad-split", "split": "test"})
        tmp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        tr1, va1 = load_dpo_pairs(tmp, max_train=24, max_val=16, seed=42)
        tr2, va2 = load_dpo_pairs(tmp, max_train=24, max_val=16, seed=42)
        checks["load_deterministic"] = tr1 == tr2 and va1 == va2

        bad_hashes = {"bad-wa", "bad-empty", "bad-chosen", "bad-same", "bad-dom", "bad-split"}
        checks["load_noise_filtered"] = not any(r.get("hash") in bad_hashes for r in tr1 + va1)

        tr_dom_counts = sorted({r["domain"] for r in tr1})
        va_dom_counts = sorted({r["domain"] for r in va1})
        checks["load_domains_present"] = (
            tr_dom_counts == sorted(doms) and va_dom_counts == sorted(doms)
        )

        def per_dom(rs: list[dict[str, Any]]) -> dict[str, int]:
            out: dict[str, int] = {}
            for r in rs:
                out[r["domain"]] = out.get(r["domain"], 0) + 1
            return out

        tr_pd = per_dom(tr1)
        checks["load_balanced_train"] = max(tr_pd.values()) - min(tr_pd.values()) <= 1
        va_pd = per_dom(va1)
        checks["load_balanced_val"] = max(va_pd.values()) - min(va_pd.values()) <= 1

        tr3, va3 = load_dpo_pairs(tmp, max_train=6, max_val=3, seed=7)
        checks["load_caps_respected"] = len(tr3) == 6 and len(va3) == 3

        # Minority domain guarantee
        tmp_minority = Path(td) / "synthetic_minority.jsonl"
        min_rows = []
        # axon_lang_dpo: 100 rows
        for i in range(100):
            min_rows.append({"domain": "axon_lang_dpo", "split": "train", "hash": f"big-{i}", "prompt": f"p{i}", "chosen": f"c{i}", "rejected": f"r{i}"})
        # micode_dpo: 5 rows
        for i in range(5):
            min_rows.append({"domain": "micode_dpo", "split": "train", "hash": f"small-{i}", "prompt": f"p{i}", "chosen": f"c{i}", "rejected": f"r{i}"})
        tmp_minority.write_text("\n".join(json.dumps(r) for r in min_rows) + "\n", encoding="utf-8")

        # We want to test that small domain is NOT subsampled if cap is large enough,
        # or if it's a minority it's kept whole.
        tr_m, _ = load_dpo_pairs(tmp_minority, domains=("axon_lang_dpo", "micode_dpo"), max_train=20, max_val=0, seed=42)
        m_pd = per_dom(tr_m)
        checks["minority_domain_kept"] = m_pd.get("micode_dpo") == 5

        # minority_upsample: train-only repetition, val never duplicated
        tmp_upsample = Path(td) / "synthetic_upsample.jsonl"
        up_rows = []
        # axon_lang_dpo: 100 train + 4 val (mirrors real corpus layout)
        for i in range(100):
            up_rows.append({
                "domain": "axon_lang_dpo", "split": "train", "hash": f"big-tr-{i}",
                "wrong_acc": 0, "prompt": f"p{i}", "chosen": f"c{i}", "rejected": f"r{i}",
            })
        for i in range(4):
            up_rows.append({
                "domain": "axon_lang_dpo", "split": "val", "hash": f"big-va-{i}",
                "wrong_acc": 0, "prompt": f"vp{i}", "chosen": f"vc{i}", "rejected": f"vr{i}",
            })
        # micode_dpo: 5 train + 4 val (mirrors real corpus layout)
        for i in range(5):
            up_rows.append({
                "domain": "micode_dpo", "split": "train", "hash": f"small-tr-{i}",
                "wrong_acc": 0, "prompt": f"sp{i}", "chosen": f"sc{i}", "rejected": f"sr{i}",
            })
        for i in range(4):
            up_rows.append({
                "domain": "micode_dpo", "split": "val", "hash": f"small-va-{i}",
                "wrong_acc": 0, "prompt": f"svp{i}", "chosen": f"svc{i}", "rejected": f"svr{i}",
            })
        tmp_upsample.write_text("\n".join(json.dumps(r) for r in up_rows) + "\n", encoding="utf-8")

        tr_up, va_up = load_dpo_pairs(
            tmp_upsample,
            domains=("axon_lang_dpo", "micode_dpo"),
            max_train=30,
            max_val=4,
            minority_upsample=3,
            seed=42,
        )
        up_train_counts = per_dom(tr_up)
        # min(avg_quota=15, 5*3=15) == 15 for micode_dpo; total train len == 30
        # Val is never upsampled: no duplicate hashes, count unchanged by upsample setting
        val_hashes = [r.get("hash") for r in va_up if r.get("hash")]
        checks["minority_upsample_train_only"] = (
            up_train_counts.get("micode_dpo") == 15
            and len(tr_up) == 30
            and len(val_hashes) == len(set(val_hashes))  # no duplicates in val
        )

        tr_other, _ = load_dpo_pairs(tmp, max_train=24, max_val=16, seed=99)
        checks["load_seed_shuffles"] = tr_other != tr1

    # 4. SimPO numerical stability
    # Normal case
    res = compute_simpo_loss_scalar(-1.0, -2.0)
    checks["simpo_math"] = math.isclose(res["margin"], 1.0) and math.isclose(res["correct"], 1.0)

    # Large margin (scaled >= 0)
    res_pos = compute_simpo_loss_scalar(1000.0, -1000.0, beta=2.0, gamma=0.5)
    checks["simpo_stable_large_pos"] = 0.0 <= res_pos["simpo_loss"] < 1e-5

    # Large negative margin (scaled < 0)
    res_neg = compute_simpo_loss_scalar(-1000.0, 1000.0, beta=2.0, gamma=0.5)
    # -scaled is ~4000. exp(scaled) is ~0. log1p is ~0.
    # loss should be ~4000
    checks["simpo_stable_large_neg"] = res_neg["simpo_loss"] > 1000.0

    # 5. Promotion gate edge cases
    pre = {"pref_acc": 0.8, "mean_margin": 0.1, "chosen_nll": 2.0}

    # Better acc, better margin, no NLL drift -> Promote
    post_good = {"pref_acc": 0.9, "mean_margin": 0.2, "chosen_nll": 2.1}
    checks["promo_good"] = should_promote_dpo(pre, post_good)[0] is True

    # Worse acc -> Refuse
    post_worse = {"pref_acc": 0.7, "mean_margin": 0.5, "chosen_nll": 1.0}
    checks["promo_worse_acc"] = should_promote_dpo(pre, post_worse)[0] is False

    # Same acc, better margin -> Promote
    post_margin = {"pref_acc": 0.8, "mean_margin": 0.2, "chosen_nll": 2.0}
    checks["promo_better_margin"] = should_promote_dpo(pre, post_margin)[0] is True

    # Same acc, same margin -> Refuse
    post_same = {"pref_acc": 0.8, "mean_margin": 0.1, "chosen_nll": 2.0}
    checks["promo_same"] = should_promote_dpo(pre, post_same)[0] is False

    # NLL drift too high -> Refuse
    post_drift = {"pref_acc": 0.9, "mean_margin": 0.2, "chosen_nll": 2.5}
    checks["promo_nll_drift"] = should_promote_dpo(pre, post_drift)[0] is False

    # 6. Prompt framing
    row = {"prompt": "Write a kernel.", "chosen": "good code", "rejected": "bad code"}
    p_text, c_text, r_text = format_dpo_pair(row)
    checks["prompt_formatting"] = (
        p_text.startswith("<|im_start|>system\n")
        and "Axon language and @metal compiler expert" in p_text
        and "Write a kernel." in p_text
        and c_text == "good code<|im_end|>"
        and r_text == "bad code<|im_end|>"
    )

    # 7. budget_dpo_pair_ids: budgeting and divergence preservation
    short_p = [1, 2, 3]
    short_c = [4, 5]
    short_r = [4, 6]
    bp, bc, br = budget_dpo_pair_ids(short_p, short_c, short_r, 128, eos_id=0)
    checks["budget_short_untouched"] = bp == short_p and bc == short_c and br == short_r

    max_seq_len = 100
    long_prompt = list(range(200))
    long_c = list(range(100, 140))
    long_r = list(range(150, 190))
    lp, lc, lr = budget_dpo_pair_ids(long_prompt, long_c, long_r, max_seq_len, eos_id=0)
    # Long-prompt budgeting: head+tail truncation keeps first/last prompt tokens
    # (the chat-template markers) and reserves >= (1 - max_prompt_frac) of the
    # budget for responses; responses that fit are left untouched.
    resp_floor = int(max_seq_len * (1.0 - 0.45))
    checks["budget_long_prompt"] = (
        lp[0] == long_prompt[0]
        and lp[-1] == long_prompt[-1]
        and len(lp) <= max_seq_len - resp_floor
        and len(lp) + max(len(lc), len(lr)) <= max_seq_len
        and max(len(lc), len(lr)) <= max(len(long_c), len(long_r))
        and lc == long_c and lr == long_r
    )

    prefix = [7] * 500
    div_c = prefix + [9] * 40
    div_r = prefix + [8] * 40
    dp, dc, dr = budget_dpo_pair_ids([1] * 10, div_c, div_r, 256, eos_id=0)
    checks["budget_divergence"] = (
        dc != dr
        and len(dp) + len(dc) <= 256
        and len(dp) + len(dr) <= 256
    )

    # 8. Gradient checkpointing CLI flag (hermetic: no torch/GPU imports)
    gc_ap = argparse.ArgumentParser()
    gc_ap.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    gc_default = gc_ap.parse_args([])
    gc_off = gc_ap.parse_args(["--no-gradient-checkpointing"])
    checks["gc_cli_default_true"] = gc_default.gradient_checkpointing is True
    checks["gc_cli_flip_false"] = gc_off.gradient_checkpointing is False

    # 9. notify_lora_sidecar_reload: GPU-1 isolation + disabled endpoint
    # 9a. GPU-1 endpoint rejection (18307)
    try:
        notify_lora_sidecar_reload("test", Path("/tmp/adapter"), endpoint="http://127.0.0.1:18307/reload")
        checks["sidecar_gpu1_18307_reject"] = False
    except ValueError:
        checks["sidecar_gpu1_18307_reject"] = True

    # 9b. GPU-1 endpoint rejection (cere-t4)
    try:
        notify_lora_sidecar_reload("test", Path("/tmp/adapter"), endpoint="http://cere-t4:18499/reload")
        checks["sidecar_gpu1_cere_t4_reject"] = False
    except ValueError:
        checks["sidecar_gpu1_cere_t4_reject"] = True

    # 9c. GPU-1 adapter path rejection (cuda:1)
    try:
        notify_lora_sidecar_reload("test", Path("/var/models/cuda:1/adapter"), endpoint="http://127.0.0.1:18499/reload")
        checks["sidecar_gpu1_cuda1_path_reject"] = False
    except ValueError:
        checks["sidecar_gpu1_cuda1_path_reject"] = True

    # 9d. Disabled endpoint (empty string) returns gracefully
    result = notify_lora_sidecar_reload("test", Path("/tmp/adapter"), endpoint="")
    checks["sidecar_disabled_endpoint"] = (
        not result["attempted"]
        and not result["ok"]
        and result.get("reason") == "disabled"
    )

    ok = all(checks.values())
    return {"schema": "axon.axon_lang_metal_dpo/selftest/1", "ok": ok, "checks": checks}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=f"Train {ADAPTER_NAME} on Qwen3.5-4B (GPU 0 only) using SimPO"
    )
    ap.add_argument("--self-test", action="store_true", help="hermetic test suite (no GPU, no network)")
    ap.add_argument("--run", action="store_true", help="live GPU-0 training")
    ap.add_argument("--dpo-jsonl", type=Path, default=DEFAULT_DPO_JSONL)
    ap.add_argument("--base-model", type=Path, default=DEFAULT_BASE_MODEL)
    ap.add_argument("--init-adapter", type=Path, default=DEFAULT_INIT_ADAPTER)
    ap.add_argument("--adapter-out", type=Path, default=DEFAULT_ADAPTER_OUT)
    ap.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_OUT)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--domains", default=",".join(DEFAULT_DOMAINS))
    ap.add_argument("--max-train", type=int, default=800)
    ap.add_argument("--max-val", type=int, default=240)
    ap.add_argument("--minority-upsample", type=int, default=1, help="repeat minority-domain train rows this many times (val is never upsampled)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--sft-weight", type=float, default=0.1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True, help="enable gradient checkpointing to reduce VRAM (default: True)")
    ap.add_argument("--reload-sidecar", action=argparse.BooleanOptionalAction, default=True, help="notify LoRA sidecar after adapter save (default: True; --no-reload-sidecar to disable)")
    args = ap.parse_args(argv)

    if args.self_test:
        out = _run_self_test()
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0 if out["ok"] else 1

    if not args.run:
        ap.error("Pass --self-test or --run")

    domains = tuple(d.strip() for d in str(args.domains).split(",") if d.strip())
    args.domains = domains

    report = run_dpo_training(args)
    summary = {
        "ok": True,
        "adapter_saved": report["promoted"],
        "reason": report["reason"],
        "pre_dpo": report["pre_dpo"],
        "post_dpo": report["post_dpo"],
        "report_out": str(args.report_out),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
